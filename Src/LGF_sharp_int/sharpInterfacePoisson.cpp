#include <AMReX_BLProfiler.H>
#include <AMReX_GMRES.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>
#include <string>

#include <JumpCorrection.H>
#include <SharpInterfacePoisson.H>
#include <SharpInterfaceUtils.H>

SharpInterfacePoisson::SharpInterfacePoisson(const InterfaceGeometry& geometry_in, VolumeSolver& volume_solver_in,
                                             const amrex::Vector<BoundaryType>& boundary_types_in)
    : geometry(geometry_in),
      volume_solver(volume_solver_in),
      boundary_types(boundary_types_in)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(boundary_types.size()) == geometry.nInterface(),
        "SharpInterfacePoisson: one boundary type per interface, " + std::to_string(geometry.nInterface()) + " needed");

    bool has_dirichlet = false;
    amrex::Vector<int> h_types;
    for (BoundaryType type : boundary_types)
    {
        h_types.push_back(static_cast<int>(type));
        has_dirichlet = has_dirichlet || (type == BoundaryType::dirichlet);
        has_neumann = has_neumann || (type == BoundaryType::neumann);
    }
    d_boundary_types.resize(h_types.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, h_types.begin(), h_types.end(), d_boundary_types.begin());

    is_constant_unknown = volume_solver.hasFreeConstant() && has_dirichlet;

    const int n_crossing = geometry.nCrossing();
    boundary_data.resize(n_crossing, 0.0);
    f_jump.resize(n_crossing, 0.0);
    sigma_crossing.resize(n_crossing, 0.0);
    sigma_slope.resize(SHARP_N_TANGENT * n_crossing, 0.0);
    trace_value.resize(n_crossing, 0.0);
    trace_slope.resize(n_crossing, 0.0);
    trace_surface_slope.resize(SHARP_N_TANGENT * n_crossing, 0.0);
    row_value.resize(n_crossing, 0.0);

    const amrex::BoxArray& ba = geometry.getBoxArray();
    const amrex::DistributionMapping& dm = geometry.getDistributionMap();
    f_tilde.define(ba, dm, 1, SHARP_TRACE_GHOST);
    volume_source.define(ba, dm, 1, 1);
    volume_field.define(ba, dm, 1, SHARP_TRACE_GHOST);

    is_cell_correction = (geometry.getConfig().gradient_correction == "cell");
    if (is_cell_correction) { ghost_shift.define(ba, dm, 2, 1); }
}

void SharpInterfacePoisson::setFarField(amrex::Real charge, amrex::Real constant)
{
    far_field_charge = charge;
    far_field_constant = constant;
}

void SharpInterfacePoisson::setBoundaryDataAtCrossings(const amrex::Gpu::DeviceVector<amrex::Real>& value)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(value.size()) == geometry.nCrossing(),
        "SharpInterfacePoisson::setBoundaryDataAtCrossings(): one value per crossing");

    const CrossingPoint* crossings = geometry.deviceCrossings();
    const int* types = d_boundary_types.dataPtr();
    const amrex::Real* in = value.dataPtr();
    amrex::Real* out = boundary_data.dataPtr();
    constexpr int neumann = static_cast<int>(BoundaryType::neumann);

    amrex::ParallelFor(geometry.nCrossing(), [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        const CrossingPoint& cp = crossings[a];
        out[a] = (types[cp.interface_id] == neumann) ? amrex::Math::abs(cp.normal[cp.dir]) * in[a] : in[a];
    });
    amrex::Gpu::streamSynchronize();

    is_boundary_data_set = true;
}

void SharpInterfacePoisson::setInitialDensity(const amrex::Vector<amrex::Real>& sigma_marker)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(sigma_marker.size()) == geometry.nMarker(),
        "SharpInterfacePoisson::setInitialDensity(): one value per marker");

    unknowns = InterfaceVector(nUnknown());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, sigma_marker.begin(), sigma_marker.end(), unknowns.deviceVector().begin());
}

amrex::Vector<amrex::Real> SharpInterfacePoisson::densityAtMarkers() const
{
    amrex::Vector<amrex::Real> density(geometry.nMarker(), 0.0);
    if (unknowns.size() >= geometry.nMarker())
    {
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, unknowns.deviceVector().begin(),
                         unknowns.deviceVector().begin() + geometry.nMarker(), density.begin());
    }
    return density;
}

void SharpInterfacePoisson::buildVolumeSource(const amrex::Real* sigma_marker, bool is_with_source, amrex::MultiFab& out)
{
    BL_PROFILE("SharpInterfacePoisson::buildVolumeSource()");

    const int n_crossing = geometry.nCrossing();
    const bool is_with_density = (sigma_marker != nullptr);
    if (is_with_density)
    {
        geometry.markerToCrossing().apply(sigma_marker, sigma_crossing.dataPtr());
        for (int t = 0; t < SHARP_N_TANGENT; ++t)
        {
            geometry.markerToCrossingSlope(t).apply(sigma_marker, sigma_slope.dataPtr() + t * n_crossing);
        }
    }

    out.setVal(0.0);
    const CrossingPoint* crossings = geometry.deviceCrossings();
    const amrex::Real* sigma = sigma_crossing.dataPtr();
    const amrex::Real* slope = sigma_slope.dataPtr();
    const amrex::Real* jump = f_jump.dataPtr();
    const amrex::Real h = geometry.cellSize();

    for (amrex::MFIter mfi(out); mfi.isValid(); ++mfi)
    {
        const auto [first, last] = geometry.crossingRange(mfi.index());
        if (last == first) { continue; }
        const auto s = out.array(mfi);

        amrex::ParallelFor(last - first, [=] AMREX_GPU_DEVICE (int q) noexcept
        {
            const int a = first + q;
            const CrossingPoint& cp = crossings[a];
            amrex::Real sigma_a = 0.0;
            amrex::Real slope_a[SHARP_N_TANGENT] = {};
            if (is_with_density)
            {
                sigma_a = sigma[a];
                for (int t = 0; t < SHARP_N_TANGENT; ++t) { slope_a[t] = slope[t * n_crossing + a]; }
            }
            const amrex::Real jump_a = is_with_source ? jump[a] : 0.0;

            amrex::Real s_low = 0.0, s_high = 0.0;
            armCorrection(cp, h, sigma_a, slope_a, jump_a, s_low, s_high);
            const amrex::IntVect high = cp.low_node + amrex::IntVect::TheDimensionVector(cp.dir);
            amrex::HostDevice::Atomic::Add(&s(cp.low_node), s_low);
            amrex::HostDevice::Atomic::Add(&s(high), s_high);
        });
    }

    // the high end of an arm may sit in a neighbouring box's valid cells
    const amrex::Periodicity period = geometry.getGeom().periodicity();
    out.SumBoundary(period);
    if (is_with_source) { amrex::MultiFab::Add(out, f_tilde, 0, 0, 1, 0); }
    out.FillBoundary(period);
}

void SharpInterfacePoisson::extractTraces(const amrex::MultiFab& u, amrex::Gpu::DeviceVector<amrex::Real>& value,
                                          amrex::Gpu::DeviceVector<amrex::Real>* slope)
{
    BL_PROFILE("SharpInterfacePoisson::extractTraces()");

    const bool is_with_slope = (slope != nullptr);
    amrex::Real* p_value = value.dataPtr();
    amrex::Real* p_slope = is_with_slope ? slope->dataPtr() : nullptr;
    const int n_crossing = geometry.nCrossing();
    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        p_value[a] = 0.0;
        if (is_with_slope) { p_slope[a] = 0.0; }
    });

    const CrossingPoint* crossings = geometry.deviceCrossings();
    const amrex::Real h = geometry.cellSize();
    const int n_trace = geometry.getConfig().trace_points;
    for (amrex::MFIter mfi(u); mfi.isValid(); ++mfi)
    {
        const auto [first, last] = geometry.crossingRange(mfi.index());
        if (last == first) { continue; }
        const auto field = u.const_array(mfi);

        amrex::ParallelFor(last - first, [=] AMREX_GPU_DEVICE (int q) noexcept
        {
            const int a = first + q;
            const CrossingPoint& cp = crossings[a];
            const ArmTrace tr = armTrace(cp, h, n_trace);
            const amrex::IntVect e_dir = amrex::IntVect::TheDimensionVector(cp.dir);

            amrex::Real v = 0.0, dv = 0.0;
            for (int m = 0; m < tr.n_point; ++m)
            {
                const amrex::Real u_m = field(tr.e0 + (m * tr.step) * e_dir);
                v += tr.value_weight[m] * u_m;
                dv += tr.slope_weight[m] * u_m;
            }
            p_value[a] = v;
            if (is_with_slope) { p_slope[a] = dv; }
        });
    }

    sumOverRanks(value);
    if (is_with_slope) { sumOverRanks(*slope); }
}

void SharpInterfacePoisson::assembleRows(const amrex::Real* constant)
{
    const int n_crossing = geometry.nCrossing();
    if (has_neumann)
    {
        for (int t = 0; t < SHARP_N_TANGENT; ++t)
        {
            geometry.crossingSlope(t).apply(trace_value.dataPtr(), trace_surface_slope.dataPtr() + t * n_crossing);
        }
    }

    const CrossingPoint* crossings = geometry.deviceCrossings();
    const int* types = d_boundary_types.dataPtr();
    const amrex::Real* value = trace_value.dataPtr();
    const amrex::Real* slope = trace_slope.dataPtr();
    const amrex::Real* surface_slope = trace_surface_slope.dataPtr();
    amrex::Real* rows = row_value.dataPtr();
    const bool is_with_constant = (constant != nullptr);
    constexpr int neumann = static_cast<int>(BoundaryType::neumann);

    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        const CrossingPoint& cp = crossings[a];
        if (types[cp.interface_id] != neumann)
        {
            rows[a] = value[a] + (is_with_constant ? *constant : 0.0);
            return;
        }

        // n_d dphi/dn = d_d phi - sum_t t_d d_t phi, the tangential slopes from the trace
        const int d = cp.dir;
        amrex::Real tangential = 0.0;
        for (int t = 0; t < SHARP_N_TANGENT; ++t) { tangential += cp.tangent[t][d] * surface_slope[t * n_crossing + a]; }
        const amrex::Real sign_n = (cp.normal[d] >= 0.0) ? 1.0 : -1.0;
        rows[a] = sign_n * (slope[a] - tangential);
    });
}

void SharpInterfacePoisson::computeNormalDerivative(const amrex::MultiFab& u)
{
    const int n_crossing = geometry.nCrossing();
    extractTraces(u, trace_value, &trace_slope);
    for (int t = 0; t < SHARP_N_TANGENT; ++t)
    {
        geometry.crossingSlope(t).apply(trace_value.dataPtr(), trace_surface_slope.dataPtr() + t * n_crossing);
    }

    // n_d dphi/dn = d_d phi - sum_t t_d d_t phi, as in the Neumann rows
    const CrossingPoint* crossings = geometry.deviceCrossings();
    const amrex::Real* slope = trace_slope.dataPtr();
    const amrex::Real* surface_slope = trace_surface_slope.dataPtr();
    amrex::Real* out = row_value.dataPtr();
    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        const CrossingPoint& cp = crossings[a];
        const int d = cp.dir;
        amrex::Real tangential = 0.0;
        for (int t = 0; t < SHARP_N_TANGENT; ++t) { tangential += cp.tangent[t][d] * surface_slope[t * n_crossing + a]; }
        out[a] = (cp.normal[d] != 0.0) ? (slope[a] - tangential) / cp.normal[d]
                                       : std::numeric_limits<amrex::Real>::quiet_NaN();
    });

    normal_derivative.resize(n_crossing);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, row_value.begin(), row_value.end(), normal_derivative.begin());
}

void SharpInterfacePoisson::setNeumannVelocityRows(bool is_on)
{
    is_neumann_velocity = is_on;
    if (!is_on) { return; }

    const amrex::BoxArray& ba = geometry.getBoxArray();
    const amrex::DistributionMapping& dm = geometry.getDistributionMap();
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        face_gradient[d].define(amrex::convert(ba, amrex::IntVect::TheDimensionVector(d)), dm, 1, 0);
        face_gradient[d].setVal(0.0);
    }
    cell_gradient.define(ba, dm, AMREX_SPACEDIM, SHARP_TRACE_GHOST);
    gradient_component.define(ba, dm, 1, SHARP_TRACE_GHOST);
    cell_gradient.setVal(0.0);
    gradient_component.setVal(0.0);

    const int n_crossing = geometry.nCrossing();
    component_trace.resize(n_crossing, 0.0);
    normal_gradient.resize(n_crossing, 0.0);
    arm_correction.resize(n_crossing, 0.0);
}

void SharpInterfacePoisson::correctFaceGradient(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& grad,
                                                bool is_with_density, bool is_with_source)
{
    BL_PROFILE("SharpInterfacePoisson::correctFaceGradient()");

    // the correction at the exterior end of every arm, from what the last buildVolumeSource() used
    const int n_crossing = geometry.nCrossing();
    arm_correction.resize(n_crossing);
    const CrossingPoint* crossings = geometry.deviceCrossings();
    const amrex::Real* sigma = sigma_crossing.dataPtr();
    const amrex::Real* slope = sigma_slope.dataPtr();
    const amrex::Real* jump = f_jump.dataPtr();
    const amrex::Real h = geometry.cellSize();
    amrex::Real* correction = arm_correction.dataPtr();

    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        const CrossingPoint& cp = crossings[a];
        amrex::Real sigma_a = 0.0;
        amrex::Real slope_a[SHARP_N_TANGENT] = {};
        if (is_with_density)
        {
            sigma_a = sigma[a];
            for (int t = 0; t < SHARP_N_TANGENT; ++t) { slope_a[t] = slope[t * n_crossing + a]; }
        }
        const amrex::Real jump_a = is_with_source ? jump[a] : 0.0;

        amrex::Real s_low = 0.0, s_high = 0.0;
        armCorrection(cp, h, sigma_a, slope_a, jump_a, s_low, s_high);
        correction[a] = (cp.is_exterior_high == 1) ? s_high : s_low;
    });

    if (is_cell_correction)
    {
        addGhostShiftGradient(grad);
        return;
    }

    // L_h = D G: the face of an arm is the high face of its low node and the low face of its high
    // node, so h s_ext comes off it when the exterior node is the low end, and on when the high
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        for (amrex::MFIter mfi(grad[d]); mfi.isValid(); ++mfi)
        {
            const amrex::Box face_box = mfi.validbox();
            auto const& g = grad[d].array(mfi);

            amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
            {
                const CrossingPoint& cp = crossings[a];
                if (cp.dir != d) { return; }
                const amrex::IntVect face = cp.low_node + amrex::IntVect::TheDimensionVector(d);
                if (!face_box.contains(face)) { return; }
                g(face) += (cp.is_exterior_high == 1) ? h * correction[a] : -h * correction[a];
            });
        }
    }
    amrex::Gpu::streamSynchronize();
}

void SharpInterfacePoisson::addGhostShiftGradient(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& grad)
{
    BL_PROFILE("SharpInterfacePoisson::addGhostShiftGradient()");

    // an arm's interior node moves to its ghost value, phi - h^2 s_ext: its crossing face then
    // reads h s_ext more when the exterior node is the high end and less when the low, as the face
    // correction does, and so does every other face of that node
    const int n_crossing = geometry.nCrossing();
    const CrossingPoint* crossings = geometry.deviceCrossings();
    const amrex::Real* correction = arm_correction.dataPtr();
    const amrex::Real h = geometry.cellSize();

    ghost_shift.setVal(0.0);
    for (amrex::MFIter mfi(ghost_shift); mfi.isValid(); ++mfi)
    {
        const amrex::Box cell_box = mfi.validbox();
        auto const& shift = ghost_shift.array(mfi);
        amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
        {
            const CrossingPoint& cp = crossings[a];
            const amrex::IntVect interior = (cp.is_exterior_high == 1)
                                          ? cp.low_node : cp.low_node + amrex::IntVect::TheDimensionVector(cp.dir);
            if (!cell_box.contains(interior)) { return; }
            amrex::Gpu::Atomic::AddNoRet(&shift(interior, 0), -h * h * correction[a]);
            amrex::Gpu::Atomic::AddNoRet(&shift(interior, 1), amrex::Real(1.0));
        });
    }

    // one value per node: the mean over the arms it ends
    for (amrex::MFIter mfi(ghost_shift, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.tilebox();
        auto const& shift = ghost_shift.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (shift(i, j, k, 1) > 1.0) { shift(i, j, k, 0) /= shift(i, j, k, 1); }
        });
    }
    ghost_shift.FillBoundary(0, 1, geometry.getGeom().periodicity());

    // its gradient on every face: zero away from the interfaces, the arm's correction on a crossing
    // face, and the step between interior nodes on the faces among them
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(grad[d].boxArray().CellEqual(ghost_shift.boxArray())
                                         && grad[d].DistributionMap() == ghost_shift.DistributionMap(),
            "addGhostShiftGradient: the gradient must be on the interface geometry's layout");

        const amrex::IntVect e_d = amrex::IntVect::TheDimensionVector(d);
        for (amrex::MFIter mfi(grad[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.tilebox();
            auto const& g = grad[d].array(mfi);
            auto const& shift = ghost_shift.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                g(iv) += (shift(iv, 0) - shift(iv - e_d, 0)) / h;
            });
        }
    }
    amrex::Gpu::streamSynchronize();
}

void SharpInterfacePoisson::assembleVelocityRows(const amrex::MultiFab& phi, bool is_with_density, bool is_with_source)
{
    BL_PROFILE("SharpInterfacePoisson::assembleVelocityRows()");

    // G phi on the faces (phi carries SHARP_TRACE_GHOST filled ghost cells), corrected across the
    // interfaces
    const auto invdx = geometry.getGeom().InvCellSizeArray();
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        const amrex::IntVect e_d = amrex::IntVect::TheDimensionVector(d);
        const amrex::Real inv_h = invdx[d];
        for (amrex::MFIter mfi(face_gradient[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.tilebox();
            auto const& g = face_gradient[d].array(mfi);
            auto const& p = phi.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                g(iv) = (p(iv) - p(iv - e_d)) * inv_h;
            });
        }
    }
    correctFaceGradient(face_gradient, is_with_density, is_with_source);

    // averaged to cell centres and read at the crossings like a velocity: n . (each component's trace)
    amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> faces;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { faces[d] = &face_gradient[d]; }
    amrex::average_face_to_cellcenter(cell_gradient, 0, faces);
    cell_gradient.FillBoundary(geometry.getGeom().periodicity());

    const int n_crossing = geometry.nCrossing();
    const CrossingPoint* crossings = geometry.deviceCrossings();
    amrex::Real* normal = normal_gradient.dataPtr();
    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept { normal[a] = 0.0; });
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        amrex::MultiFab::Copy(gradient_component, cell_gradient, d, 0, 1, SHARP_TRACE_GHOST);
        extractTraces(gradient_component, component_trace, nullptr);
        const amrex::Real* trace = component_trace.dataPtr();
        amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept { normal[a] += crossings[a].normal[d] * trace[a]; });
    }

    // the Neumann rows, sign-weighted like the plain ones: sgn(n_d) n_d dphi/dn = |n_d| dphi/dn
    const int* types = d_boundary_types.dataPtr();
    amrex::Real* rows = row_value.dataPtr();
    constexpr int neumann = static_cast<int>(BoundaryType::neumann);
    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        const CrossingPoint& cp = crossings[a];
        if (types[cp.interface_id] == neumann) { rows[a] = amrex::Math::abs(cp.normal[cp.dir]) * normal[a]; }
    });
    amrex::Gpu::streamSynchronize();
}

void SharpInterfacePoisson::applyOperator(const InterfaceVector& x, InterfaceVector& y)
{
    applyGalerkinOperator(x, y);
    scaleRows(y);
}

void SharpInterfacePoisson::scaleRows(InterfaceVector& y) const
{
    if (!is_row_scale_set) { return; }
    const amrex::Real* scale = row_scale.dataPtr();
    amrex::Real* p_y = y.data();
    amrex::ParallelFor(geometry.nMarker(), [=] AMREX_GPU_DEVICE (int m) noexcept { p_y[m] *= scale[m]; });
}

void SharpInterfacePoisson::computeRowScale()
{
    BL_PROFILE("SharpInterfacePoisson::computeRowScale()");

    const int n_marker = geometry.nMarker();
    const int n_probe = geometry.getConfig().row_scale_probes;
    const amrex::Vector<MarkerPoint>& markers = geometry.hostMarkers();

    interface_row_scale.assign(geometry.nInterface(), 1.0);
    if (n_probe > 0)
    {
        InterfaceVector unit(nUnknown());
        InterfaceVector column(nUnknown());
        for (int id = 0; id < geometry.nInterface(); ++id)
        {
            amrex::Vector<int> on_interface;
            for (int m = 0; m < n_marker; ++m) { if (markers[m].interface_id == id) { on_interface.push_back(m); } }

            // markers come sorted by the node they were seeded from: evenly spaced indices are
            // spread over the interface
            const int n_sample = amrex::min(n_probe, static_cast<int>(on_interface.size()));
            amrex::Real diagonal_sum = 0.0;
            for (int q = 0; q < n_sample; ++q)
            {
                const int m = on_interface[(q * static_cast<int>(on_interface.size())) / n_sample];
                InterfaceVectorOperations::setToZero(unit);
                amrex::Real* p_unit = unit.data();
                amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE (int) noexcept { p_unit[m] = 1.0; });

                applyGalerkinOperator(unit, column);
                amrex::Real diagonal = 0.0;
                amrex::Gpu::copy(amrex::Gpu::deviceToHost, column.deviceVector().begin() + m,
                                 column.deviceVector().begin() + m + 1, &diagonal);
                diagonal_sum += diagonal;
            }
            const amrex::Real mean_diagonal = agreeOverRanks(diagonal_sum / amrex::max(n_sample, 1));
            if (n_sample > 0 && mean_diagonal != 0.0) { interface_row_scale[id] = 1.0 / mean_diagonal; }
        }
    }

    amrex::Vector<amrex::Real> h_scale(n_marker);
    for (int m = 0; m < n_marker; ++m) { h_scale[m] = interface_row_scale[markers[m].interface_id]; }
    row_scale.resize(n_marker);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, h_scale.begin(), h_scale.end(), row_scale.begin());
    is_row_scale_set = true;
}

void SharpInterfacePoisson::applyGalerkinOperator(const InterfaceVector& x, InterfaceVector& y)
{
    BL_PROFILE("SharpInterfacePoisson::applyGalerkinOperator()");

    buildVolumeSource(x.data(), false, volume_source);
    volume_solver.solve(volume_source, volume_field, geometry.correctionBoxArray(), true);
    extractTraces(volume_field, trace_value, &trace_slope);
    assembleRows(is_constant_unknown ? x.data() + geometry.nMarker() : nullptr);
    if (is_neumann_velocity) { assembleVelocityRows(volume_field, true, false); }

    geometry.crossingToMarker().apply(row_value.dataPtr(), y.data());

    if (is_constant_unknown)
    {
        const amrex::Real h = geometry.cellSize();
        const amrex::Real charge = std::pow(h, AMREX_SPACEDIM) * volume_source.sum(0);
        amrex::Real* p_y = y.data() + geometry.nMarker();
        amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE (int) noexcept { *p_y = charge; });
    }
}

void SharpInterfacePoisson::solve(const amrex::MultiFab& source, amrex::MultiFab& phi)
{
    BL_PROFILE("SharpInterfacePoisson::solve()");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(is_boundary_data_set, "SharpInterfacePoisson::solve(): call setBoundaryData() first");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(source.boxArray() == geometry.getBoxArray() && phi.boxArray() == geometry.getBoxArray(),
        "SharpInterfacePoisson::solve(): source and phi must live on the layout of the geometry");

    const amrex::Periodicity period = geometry.getGeom().periodicity();
    const int n_marker = geometry.nMarker();
    const amrex::Real h = geometry.cellSize();

    // f~: f outside the holes, zero in them; and where it, or a correction, lives
    f_tilde.setVal(0.0);
    amrex::MultiFab::Copy(f_tilde, source, 0, 0, 1, 0);
    for (amrex::MFIter mfi(f_tilde); mfi.isValid(); ++mfi)
    {
        const auto f = f_tilde.array(mfi);
        const auto mask = geometry.holeMask().const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            f(i, j, k) *= (1.0 - mask(i, j, k));
        });
    }
    f_tilde.FillBoundary(period);
    source_ba = layoutUnion(geometry.getBoxArray(), nonzeroBoxes(f_tilde, 0, 1), geometry.correctionBoxArray());

    // [f] at the crossings, then the first volume solve and the rows it leaves unmet
    extractTraces(f_tilde, f_jump, nullptr);
    buildVolumeSource(nullptr, true, volume_source);
    volume_solver.solve(volume_source, volume_field, source_ba, false);
    extractTraces(volume_field, trace_value, &trace_slope);
    assembleRows(nullptr);
    if (is_neumann_velocity) { assembleVelocityRows(volume_field, false, true); }

    InterfaceVector rhs(nUnknown());
    {
        amrex::Real* rows = row_value.dataPtr();
        const amrex::Real* data = boundary_data.dataPtr();
        amrex::ParallelFor(geometry.nCrossing(), [=] AMREX_GPU_DEVICE (int a) noexcept { rows[a] = data[a] - rows[a]; });
        geometry.crossingToMarker().apply(row_value.dataPtr(), rhs.data());
    }
    if (is_constant_unknown)
    {
        const amrex::Real charge_left = far_field_charge - std::pow(h, AMREX_SPACEDIM) * volume_source.sum(0);
        amrex::Real* p_rhs = rhs.data() + n_marker;
        amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE (int) noexcept { *p_rhs = charge_left; });
    }

    // sigma (and c), with each interface's rows scaled
    if (!is_row_scale_set) { computeRowScale(); }
    scaleRows(rhs);
    const SharpInterfaceConfig& config = geometry.getConfig();
    InterfaceDensityOperator density_operator(*this);
    amrex::GMRES<InterfaceVector, InterfaceDensityOperator> gmres;
    gmres.setRestartLength(config.gmres_restart);
    gmres.setMaxIters(config.gmres_max_iter);
    gmres.setVerbose(config.gmres_verbose > 1 ? 2 : 0);
    gmres.define(density_operator);

    // a warm start keeps the last sigma as the first guess and asks for the accuracy a cold start
    // would reach, gmres_tol times the right-hand side (a zero right-hand side has sigma = 0)
    const amrex::Real rhs_norm = InterfaceVectorOperations::norm2(rhs);
    const bool is_guess = is_warm_start && unknowns.size() == nUnknown() && rhs_norm > 0.0;
    if (!is_guess) { unknowns = InterfaceVector(nUnknown()); }
    gmres.setInitialGuessNonzero(is_guess);
    if (is_warm_start) { gmres.solve(unknowns, rhs, 0.0, config.gmres_tol * rhs_norm); }
    else               { gmres.solve(unknowns, rhs, config.gmres_tol, 0.0); }
    n_iteration = gmres.getNumIters();
    gmres_status = gmres.getStatus();
    initial_residual = gmres.getInitialResidualNorm();
    final_residual = gmres.getResidualNorm();

    if (config.gmres_verbose > 0 || gmres_status != 0)
    {
        amrex::Print() << "    SharpInterfacePoisson: GMRES " << ((gmres_status == 0) ? "converged" : "did NOT converge")
                       << " in " << n_iteration << " iterations, residual " << initial_residual << " -> "
                       << final_residual << " (" << nUnknown() << " unknowns)\n";
    }

    // the answer
    buildVolumeSource(unknowns.data(), true, volume_source);
    volume_solver.solve(volume_source, volume_field, source_ba, false);

    free_constant = 0.0;
    if (is_constant_unknown)
    {
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, unknowns.deviceVector().begin() + n_marker,
                         unknowns.deviceVector().begin() + n_marker + 1, &free_constant);
    }
    else if (volume_solver.hasFreeConstant())
    {
        free_constant = far_field_constant;
    }

    computeNormalDerivative(volume_field);

    const int n_ghost = amrex::min(phi.nGrow(), SHARP_TRACE_GHOST);
    amrex::MultiFab::Copy(phi, volume_field, 0, 0, 1, n_ghost);
    if (free_constant != 0.0) { phi.plus(free_constant, 0, 1, n_ghost); }
}
