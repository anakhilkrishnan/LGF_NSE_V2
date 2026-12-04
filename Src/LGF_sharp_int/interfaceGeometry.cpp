#include <AMReX_BLProfiler.H>
#include <AMReX_FabArrayUtility.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_Loop.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>

#include <InterfaceGeometry.H>
#include <LevelSetSampling.H>
#include <SurfaceFit.H>

namespace
{
    // items found on the valid cells of one box, appended to found: count_at(i, j, k) bounds the
    // items a cell yields, fill_at(i, j, k, out, slot) writes them, taking places from slot.
    // Returns how many were written
    template <typename T, typename Count, typename Fill>
    int collectFromBox(const amrex::Box& bx, Count const& count_at, Fill const& fill_at, amrex::Vector<T>& found)
    {
        amrex::Gpu::DeviceScalar<int> n_bound(0);
        int* p_bound = n_bound.dataPtr();
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int n = count_at(i, j, k);
            if (n > 0) { amrex::HostDevice::Atomic::Add(p_bound, n); }
        });
        const int bound = n_bound.dataValue();
        if (bound == 0) { return 0; }

        amrex::Gpu::DeviceVector<T> d_found(bound);
        T* p_found = d_found.dataPtr();
        amrex::Gpu::DeviceScalar<int> n_written(0);
        int* p_written = n_written.dataPtr();
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            fill_at(i, j, k, p_found, p_written);
        });
        const int written = n_written.dataValue();

        const std::size_t old_size = found.size();
        found.resize(old_size + written);
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_found.begin(), d_found.begin() + written, found.begin() + old_size);
        return written;
    }

    // every rank's items, in rank order, on every rank
    template <typename T>
    amrex::Vector<T> gatherOnAllRanks(const amrex::Vector<T>& local)
    {
#ifdef AMREX_USE_MPI
        const int n_rank = amrex::ParallelDescriptor::NProcs();
        if (n_rank == 1) { return local; }

        MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
        const int n_byte_local = static_cast<int>(local.size() * sizeof(T));
        amrex::Vector<int> n_byte(n_rank, 0);
        amrex::Vector<int> offset(n_rank, 0);
        MPI_Allgather(&n_byte_local, 1, MPI_INT, n_byte.data(), 1, MPI_INT, comm);
        for (int r = 1; r < n_rank; ++r) { offset[r] = offset[r - 1] + n_byte[r - 1]; }

        amrex::Vector<T> all((offset.back() + n_byte.back()) / sizeof(T));
        MPI_Allgatherv(local.data(), n_byte_local, MPI_BYTE, all.data(), n_byte.data(), offset.data(),
                       MPI_BYTE, comm);
        return all;
#else
        return local;
#endif
    }

    // a host vector on the device
    template <typename T>
    void copyToDevice(const amrex::Vector<T>& host, amrex::Gpu::DeviceVector<T>& device)
    {
        device.resize(host.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, host.begin(), host.end(), device.begin());
        amrex::Gpu::streamSynchronize();
    }

    // true when the arm from iv along dir changes the sign of component c of psi
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    bool isCrossingArm(amrex::Array4<amrex::Real const> const& psi, const amrex::IntVect& iv, int dir, int c)
    {
        const amrex::IntVect jv = iv + amrex::IntVect::TheDimensionVector(dir);
        return (psi(iv, c) > 0.0) != (psi(jv, c) > 0.0);
    }

    // the crossing on the arm from low along dir, of one component psi_c of psi; false when the
    // interpolant's stencil leaves psi's box
    template <int P>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    bool makeCrossing(amrex::Array4<amrex::Real const> const& psi_c, const amrex::IntVect& low, int dir,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& problo,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dx,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& invdx, CrossingPoint& cp)
    {
        constexpr int first = 1 - P / 2;
        const amrex::IntVect e_dir = amrex::IntVect::TheDimensionVector(dir);
        amrex::Real q[P];
        for (int m = 0; m < P; ++m)
        {
            const amrex::IntVect iv = low + (first + m) * e_dir;
            if (!psi_c.contains(iv)) { return false; }
            q[m] = psi_c(iv);
        }

        const amrex::Real t = armRoot<P>(q);
        cp.low_node = low;
        cp.dir = dir;
        cp.is_exterior_high = (psi_c(low) > 0.0) ? 1 : 0;
        cp.arm_fraction = t;
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            cp.position[d] = problo[d] + (low[d] + 0.5) * dx[d] + ((d == dir) ? t * dx[d] : 0.0);
        }

        LevelSetSample f;
        if (!sampleLevelSet<P>(psi_c, cp.position, problo, invdx, f)) { return false; }
        surfaceNormal(f, cp.normal, cp.tangent);
        surfaceCurvature(f, cp.normal, dir, cp.curvature, cp.curvature_arm);
        return true;
    }

    // this rank's crossings, unsorted; n_failed counts arms whose interpolant left psi's box
    template <int P>
    amrex::Vector<CrossingPoint> findCrossingsOnRank(const amrex::MultiFab& psi, const amrex::Geometry& geom,
                                                     int& n_failed)
    {
        const int n_interface = psi.nComp();
        const auto problo = geom.ProbLoArray();
        const auto dx = geom.CellSizeArray();
        const auto invdx = geom.InvCellSizeArray();

        amrex::Vector<CrossingPoint> found;
        amrex::Gpu::DeviceScalar<int> failed(0);
        int* p_failed = failed.dataPtr();

        for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
        {
            const auto psi_all = psi.const_array(mfi);
            const int owner = mfi.index();

            auto count_at = [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                int n = 0;
                for (int c = 0; c < n_interface; ++c)
                {
                    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) { n += isCrossingArm(psi_all, iv, dir, c) ? 1 : 0; }
                }
                return n;
            };

            auto fill_at = [=] AMREX_GPU_DEVICE (int i, int j, int k, CrossingPoint* out, int* slot) noexcept
            {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                for (int c = 0; c < n_interface; ++c)
                {
                    const amrex::Array4<amrex::Real const> psi_c(psi_all, c);
                    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
                    {
                        if (!isCrossingArm(psi_all, iv, dir, c)) { continue; }
                        CrossingPoint cp;
                        if (!makeCrossing<P>(psi_c, iv, dir, problo, dx, invdx, cp))
                        {
                            amrex::HostDevice::Atomic::Add(p_failed, 1);
                            continue;
                        }
                        cp.interface_id = c;
                        cp.owner_box = owner;
                        out[amrex::Gpu::Atomic::Add(slot, 1)] = cp;
                    }
                }
            };

            collectFromBox<CrossingPoint>(mfi.validbox(), count_at, fill_at, found);
        }

        n_failed = failed.dataValue();
        return found;
    }

    // this rank's marker candidates, unsorted: the closest points of the nodes within band_width
    // cells of an interface; n_failed counts the band nodes whose closest point was not found
    template <int P>
    amrex::Vector<MarkerCandidate> findCandidatesOnRank(const amrex::MultiFab& psi, const amrex::Geometry& geom,
                                                        amrex::Real band_width, amrex::Real reach, int& n_failed)
    {
        const int n_interface = psi.nComp();
        const auto problo = geom.ProbLoArray();
        const auto dx = geom.CellSizeArray();
        const auto invdx = geom.InvCellSizeArray();
        const amrex::Real h = dx[0];
        const amrex::Real band = band_width * h;
        const amrex::Real reach_length = reach * h;
        const amrex::Box domain = geom.Domain();

        amrex::Vector<MarkerCandidate> found;
        amrex::Gpu::DeviceScalar<int> failed(0);
        int* p_failed = failed.dataPtr();

        for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
        {
            const auto psi_all = psi.const_array(mfi);

            auto count_at = [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                int n = 0;
                for (int c = 0; c < n_interface; ++c) { n += (amrex::Math::abs(psi_all(iv, c)) < band) ? 1 : 0; }
                return n;
            };

            auto fill_at = [=] AMREX_GPU_DEVICE (int i, int j, int k, MarkerCandidate* out, int* slot) noexcept
            {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                for (int c = 0; c < n_interface; ++c)
                {
                    if (!(amrex::Math::abs(psi_all(iv, c)) < band)) { continue; }

                    const amrex::Array4<amrex::Real const> psi_c(psi_all, c);
                    amrex::Real x[AMREX_SPACEDIM], y[AMREX_SPACEDIM];
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { x[d] = problo[d] + (iv[d] + 0.5) * dx[d]; }

                    LevelSetSample f;
                    if (!projectToLevelSet<P>(psi_c, x, y, problo, invdx, h, reach_length)
                        || !sampleLevelSet<P>(psi_c, y, problo, invdx, f))
                    {
                        amrex::HostDevice::Atomic::Add(p_failed, 1);
                        continue;
                    }

                    MarkerCandidate mc;
                    mc.node_key = domain.index(iv);
                    mc.point.interface_id = c;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { mc.point.position[d] = y[d]; }
                    surfaceNormal(f, mc.point.normal, mc.point.tangent);
                    out[amrex::Gpu::Atomic::Add(slot, 1)] = mc;
                }
            };

            collectFromBox<MarkerCandidate>(mfi.validbox(), count_at, fill_at, found);
        }

        n_failed = failed.dataValue();
        return found;
    }

    // the exterior node of a crossing, and the step along its arm away from the interface
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::IntVect exteriorNode(const CrossingPoint& cp, int& step_out)
    {
        const amrex::IntVect e_dir = amrex::IntVect::TheDimensionVector(cp.dir);
        step_out = cp.is_exterior_high ? 1 : -1;
        return cp.is_exterior_high ? cp.low_node + e_dir : cp.low_node;
    }

    // rows of a fit at every crossing through its n_fit nearest points of bins (same interface):
    // the value rows into value, the slope rows into slope (either may be null)
    void buildCrossingFits(const amrex::Vector<CrossingPoint>& crossings, const PointBins& bins, int n_fit,
                           amrex::Real h, const std::string& what, SparseRows* value,
                           amrex::Vector<SparseRows>* slope)
    {
        const int n_crossing = static_cast<int>(crossings.size());
        amrex::Vector<int> row_start(n_crossing + 1, 0);
        amrex::Vector<int> column;
        amrex::Vector<amrex::Real> value_entries;
        amrex::Array<amrex::Vector<amrex::Real>, SHARP_N_TANGENT> slope_entries;

        amrex::Vector<amrex::Real> w_value;
        amrex::Array<amrex::Vector<amrex::Real>, SHARP_N_TANGENT> w_slope;
        for (int a = 0; a < n_crossing; ++a)
        {
            const CrossingPoint& cp = crossings[a];
            amrex::Vector<int> nb = bins.nearest(cp.position, cp.interface_id, n_fit);
            std::sort(nb.begin(), nb.end());

            amrex::Vector<const amrex::Real*> src;
            for (int index : nb) { src.push_back(bins.position(index)); }
            if (!surfaceFitWeights(cp.position, cp.tangent, src, h, w_value, w_slope))
            {
                amrex::Abort("InterfaceGeometry: the " + what + " near the crossing at node "
                             + std::to_string(cp.low_node[0]) + ", ... of interface " + std::to_string(cp.interface_id)
                             + " do not determine a quadratic fit; the interface is too small for this grid");
            }

            for (int q = 0; q < static_cast<int>(nb.size()); ++q)
            {
                column.push_back(nb[q]);
                value_entries.push_back(w_value[q]);
                for (int t = 0; t < SHARP_N_TANGENT; ++t) { slope_entries[t].push_back(w_slope[t][q]); }
            }
            row_start[a + 1] = static_cast<int>(column.size());
        }

        if (value != nullptr) { *value = SparseRows(bins.size(), row_start, column, value_entries); }
        if (slope != nullptr)
        {
            slope->clear();
            for (int t = 0; t < SHARP_N_TANGENT; ++t)
            {
                slope->push_back(SparseRows(bins.size(), row_start, column, slope_entries[t]));
            }
        }
    }
}

InterfaceGeometry::InterfaceGeometry(const amrex::Geometry& geom_in, const amrex::BoxArray& ba_in,
                                     const amrex::DistributionMapping& dm_in, const amrex::MultiFab& psi,
                                     const SharpInterfaceConfig& config_in)
    : geom(geom_in),
      ba(ba_in),
      dm(dm_in),
      config(config_in),
      n_interface(psi.nComp()),
      h(geom_in.CellSize(0))
{
    BL_PROFILE("<Setup> InterfaceGeometry()");

    for (int d = 1; d < AMREX_SPACEDIM; ++d)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(amrex::Math::abs(geom.CellSize(d) - h) <= 1.0e-12 * h,
            "InterfaceGeometry: the lattice must have the same spacing in every direction");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(psi.ixType().cellCentered() && psi.boxArray() == ba
                                     && psi.DistributionMap() == dm,
        "InterfaceGeometry: psi must be cell centred, on the layout of the solve");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(psi.nGrow() >= config.psiGhost(),
        "InterfaceGeometry: psi needs SharpInterfaceConfig::psiGhost() = " + std::to_string(config.psiGhost())
        + " filled ghost cells");

    checkLayoutMargin(psi);
    buildCrossings(psi);
    buildMarkers(psi);
    buildHoleMask(psi);
    checkExteriorNodes();
    countIrregularNodes();
    buildFits();
}

void InterfaceGeometry::checkLayoutMargin(const amrex::MultiFab& psi) const
{
    // the cells within SHARP_LAYOUT_MARGIN cells of the edge of the layout must lie outside every
    // interface; then every arm, correction and trace stays inside the layout
    amrex::Gpu::DeviceScalar<int> n_close(0);
    int* p_close = n_close.dataPtr();
    const int n_comp = n_interface;

    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box bx = mfi.validbox();
        const amrex::BoxList uncovered = ba.complementIn(amrex::grow(bx, SHARP_LAYOUT_MARGIN));
        const auto psi_all = psi.const_array(mfi);

        for (const amrex::Box& outside : uncovered)
        {
            const amrex::Box near_edge = bx & amrex::grow(outside, SHARP_LAYOUT_MARGIN);
            if (!near_edge.ok()) { continue; }
            amrex::ParallelFor(near_edge, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                for (int c = 0; c < n_comp; ++c)
                {
                    if (psi_all(i, j, k, c) >= 0.0) { amrex::HostDevice::Atomic::Add(p_close, 1); }
                }
            });
        }
    }

    int n_close_all = n_close.dataValue();
    amrex::ParallelDescriptor::ReduceIntSum(n_close_all);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(n_close_all == 0,
        "InterfaceGeometry: an interface comes within " + std::to_string(SHARP_LAYOUT_MARGIN)
        + " cells of the edge of the layout; grow the layout around it");
}

void InterfaceGeometry::buildCrossings(const amrex::MultiFab& psi)
{
    BL_PROFILE("InterfaceGeometry::buildCrossings()");

    int n_failed = 0;
    amrex::Vector<CrossingPoint> local = (config.levelset_degree == 3) ? findCrossingsOnRank<4>(psi, geom, n_failed)
                                                                       : findCrossingsOnRank<6>(psi, geom, n_failed);
    amrex::ParallelDescriptor::ReduceIntSum(n_failed);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(n_failed == 0,
        "InterfaceGeometry: " + std::to_string(n_failed) + " crossing(s) could not be placed; psi has too few ghost cells");

    h_crossings = gatherOnAllRanks(local);
    std::sort(h_crossings.begin(), h_crossings.end(), [] (const CrossingPoint& a, const CrossingPoint& b)
    {
        if (a.owner_box != b.owner_box) { return a.owner_box < b.owner_box; }
        if (a.interface_id != b.interface_id) { return a.interface_id < b.interface_id; }
        if (a.dir != b.dir) { return a.dir < b.dir; }
        for (int d = AMREX_SPACEDIM - 1; d >= 0; --d)
        {
            if (a.low_node[d] != b.low_node[d]) { return a.low_node[d] < b.low_node[d]; }
        }
        return false;
    });

    box_crossing_start.assign(ba.size() + 1, 0);
    for (const CrossingPoint& cp : h_crossings) { ++box_crossing_start[cp.owner_box + 1]; }
    for (int b = 0; b < static_cast<int>(ba.size()); ++b) { box_crossing_start[b + 1] += box_crossing_start[b]; }

    copyToDevice(h_crossings, d_crossings);

    amrex::Vector<int> n_per_interface(n_interface, 0);
    for (const CrossingPoint& cp : h_crossings) { ++n_per_interface[cp.interface_id]; }
    for (int c = 0; c < n_interface; ++c)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(n_per_interface[c] > 0,
            "InterfaceGeometry: interface " + std::to_string(c) + " crosses no grid line; is psi > 0 anywhere?");
    }
}

void InterfaceGeometry::buildMarkers(const amrex::MultiFab& psi)
{
    BL_PROFILE("InterfaceGeometry::buildMarkers()");

    int n_failed = 0;
    const amrex::Real reach = config.closestPointReach();
    amrex::Vector<MarkerCandidate> local = (config.levelset_degree == 3)
        ? findCandidatesOnRank<4>(psi, geom, config.band_width, reach, n_failed)
        : findCandidatesOnRank<6>(psi, geom, config.band_width, reach, n_failed);
    amrex::ParallelDescriptor::ReduceIntSum(n_failed);

    amrex::Vector<MarkerCandidate> candidates = gatherOnAllRanks(local);
    std::sort(candidates.begin(), candidates.end(), [] (const MarkerCandidate& a, const MarkerCandidate& b)
    {
        return std::tie(a.point.interface_id, a.node_key) < std::tie(b.point.interface_id, b.node_key);
    });
    n_candidate = static_cast<int>(candidates.size());
    n_candidate_failed = n_failed;

    // greedy Poisson-disk thinning in the sorted order: a candidate is kept when no kept marker of
    // its interface is within marker_spacing cells
    const amrex::Real spacing = config.marker_spacing * h;
    PointBins kept(spacing);
    h_markers.clear();
    for (const MarkerCandidate& mc : candidates)
    {
        if (!kept.within(mc.point.position, mc.point.interface_id, spacing * (1.0 - 1.0e-12)).empty()) { continue; }
        kept.insert(mc.point.position, mc.point.interface_id);
        h_markers.push_back(mc.point);
    }

    copyToDevice(h_markers, d_markers);
}

void InterfaceGeometry::buildHoleMask(const amrex::MultiFab& psi)
{
    hole_mask.define(ba, dm, 1, SHARP_TRACE_GHOST);
    const int n_comp = n_interface;

    for (amrex::MFIter mfi(hole_mask); mfi.isValid(); ++mfi)
    {
        const auto psi_all = psi.const_array(mfi);
        const auto mask = hole_mask.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            bool is_hole = false;
            for (int c = 0; c < n_comp; ++c) { is_hole = is_hole || (psi_all(i, j, k, c) > 0.0); }
            mask(i, j, k) = is_hole ? 1.0 : 0.0;
        });
    }
}

void InterfaceGeometry::checkExteriorNodes() const
{
    // the trace of a crossing reads its exterior node and the two beyond it, which must all be
    // outside every interface
    amrex::Gpu::DeviceScalar<int> n_bad(0);
    int* p_bad = n_bad.dataPtr();
    const CrossingPoint* crossings = d_crossings.dataPtr();

    for (amrex::MFIter mfi(hole_mask); mfi.isValid(); ++mfi)
    {
        const auto [first, last] = crossingRange(mfi.index());
        if (last == first) { continue; }
        const auto mask = hole_mask.const_array(mfi);

        amrex::ParallelFor(last - first, [=] AMREX_GPU_DEVICE (int a) noexcept
        {
            const CrossingPoint& cp = crossings[first + a];
            int step = 0;
            const amrex::IntVect e0 = exteriorNode(cp, step);
            const amrex::IntVect e_dir = amrex::IntVect::TheDimensionVector(cp.dir);
            for (int m = 0; m < 3; ++m)
            {
                if (mask(e0 + (m * step) * e_dir) != 0.0) { amrex::HostDevice::Atomic::Add(p_bad, 1); }
            }
        });
    }

    int n_bad_all = n_bad.dataValue();
    amrex::ParallelDescriptor::ReduceIntSum(n_bad_all);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(n_bad_all == 0,
        "InterfaceGeometry: " + std::to_string(n_bad_all) + " crossing(s) have a hole within three nodes on their "
        "exterior side; interfaces must be at least three cells apart along every grid line");
}

void InterfaceGeometry::countIrregularNodes()
{
    // component 0 marks exterior ends of arms, component 1 interior ends
    amrex::MultiFab marks(ba, dm, 2, 1);
    marks.setVal(0.0);
    const CrossingPoint* crossings = d_crossings.dataPtr();

    for (amrex::MFIter mfi(marks); mfi.isValid(); ++mfi)
    {
        const auto [first, last] = crossingRange(mfi.index());
        if (last == first) { continue; }
        const auto mark = marks.array(mfi);

        amrex::ParallelFor(last - first, [=] AMREX_GPU_DEVICE (int a) noexcept
        {
            const CrossingPoint& cp = crossings[first + a];
            const amrex::IntVect high = cp.low_node + amrex::IntVect::TheDimensionVector(cp.dir);
            const amrex::IntVect exterior = cp.is_exterior_high ? high : cp.low_node;
            const amrex::IntVect interior = cp.is_exterior_high ? cp.low_node : high;
            amrex::HostDevice::Atomic::Add(&mark(exterior, 0), amrex::Real(1.0));
            amrex::HostDevice::Atomic::Add(&mark(interior, 1), amrex::Real(1.0));
        });
    }
    marks.SumBoundary(geom.periodicity());

    for (int comp = 0; comp < 2; ++comp)
    {
        amrex::Long n_marked = amrex::ReduceSum(marks, 0,
            [=] AMREX_GPU_HOST_DEVICE (amrex::Box const& bx, amrex::Array4<amrex::Real const> const& mark) -> amrex::Long
        {
            amrex::Long n = 0;
            amrex::Loop(bx, [&] (int i, int j, int k) noexcept { n += (mark(i, j, k, comp) > 0.0) ? 1 : 0; });
            return n;
        });
        amrex::ParallelDescriptor::ReduceLongSum(n_marked);
        ((comp == 0) ? n_exterior_irregular : n_interior_irregular) = n_marked;
    }

    // boxes holding an end of some arm
    amrex::Vector<int> is_correction_box(ba.size(), 0);
    for (amrex::MFIter mfi(marks); mfi.isValid(); ++mfi)
    {
        const amrex::Real m0 = marks[mfi].max<amrex::RunOn::Device>(mfi.validbox(), 0);
        const amrex::Real m1 = marks[mfi].max<amrex::RunOn::Device>(mfi.validbox(), 1);
        is_correction_box[mfi.index()] = (m0 > 0.0 || m1 > 0.0) ? 1 : 0;
    }
    amrex::ParallelDescriptor::ReduceIntMax(is_correction_box.data(), static_cast<int>(is_correction_box.size()));

    amrex::BoxList correction_boxes;
    for (int b = 0; b < static_cast<int>(ba.size()); ++b)
    {
        if (is_correction_box[b] != 0) { correction_boxes.push_back(ba[b]); }
    }
    correction_ba = amrex::BoxArray(std::move(correction_boxes));

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nMarker() < n_exterior_irregular,
        "InterfaceGeometry: " + std::to_string(nMarker()) + " markers for " + std::to_string(n_exterior_irregular)
        + " exterior irregular nodes; the solve for sigma would be singular. Raise interface.marker_spacing");
}

void InterfaceGeometry::buildFits()
{
    BL_PROFILE("InterfaceGeometry::buildFits()");

    const amrex::Real bin_width = 2.0 * config.marker_spacing * h;

    PointBins marker_bins(bin_width);
    for (const MarkerPoint& mp : h_markers) { marker_bins.insert(mp.position, mp.interface_id); }
    buildCrossingFits(h_crossings, marker_bins, config.fit_points, h, "markers",
                      &marker_to_crossing, &marker_to_crossing_slope);
    crossing_to_marker = marker_to_crossing.transpose();

    PointBins crossing_bins(bin_width);
    for (const CrossingPoint& cp : h_crossings) { crossing_bins.insert(cp.position, cp.interface_id); }
    buildCrossingFits(h_crossings, crossing_bins, config.slope_fit_points, h, "crossings",
                      nullptr, &crossing_slope);
}

amrex::Array<amrex::Real, 3> InterfaceGeometry::markerSpacing() const
{
    PointBins bins(2.0 * config.marker_spacing * h);
    for (const MarkerPoint& mp : h_markers) { bins.insert(mp.position, mp.interface_id); }

    amrex::Real least = std::numeric_limits<amrex::Real>::max();
    amrex::Real largest = 0.0;
    amrex::Real sum = 0.0;
    int n_counted = 0;
    for (int m = 0; m < nMarker(); ++m)
    {
        const amrex::Vector<int> nb = bins.nearest(h_markers[m].position, h_markers[m].interface_id, 2);
        if (nb.size() < 2) { continue; }
        const amrex::Real* p = bins.position(nb[1]);
        amrex::Real r2 = 0.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { r2 += (p[d] - h_markers[m].position[d]) * (p[d] - h_markers[m].position[d]); }
        const amrex::Real r = std::sqrt(r2) / h;
        least = amrex::min(least, r);
        largest = amrex::max(largest, r);
        sum += r;
        ++n_counted;
    }
    if (n_counted == 0) { return {0.0, 0.0, 0.0}; }
    return {least, sum / n_counted, largest};
}

void InterfaceGeometry::printSummary() const
{
    const auto spacing = markerSpacing();
    amrex::Print() << "    interface geometry: " << n_interface << " interface(s), " << nCrossing() << " crossings, "
                   << nMarker() << " markers (from " << n_candidate << " band nodes";
    if (n_candidate_failed > 0) { amrex::Print() << ", " << n_candidate_failed << " without a closest point"; }
    amrex::Print() << "), irregular nodes " << n_exterior_irregular << " exterior / " << n_interior_irregular
                   << " interior, correction boxes " << correction_ba.size() << " of " << ba.size() << "\n"
                   << "    marker spacing (cells): least " << spacing[0] << ", mean " << spacing[1]
                   << ", largest " << spacing[2] << "\n";
}
