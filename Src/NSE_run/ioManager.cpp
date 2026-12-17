#include <IOManager.H>

#include <limits>

namespace
{
    // file scope only

    // names of checkpoint fields, used by both readChkData and writeChkFiles
    const char* vel_file_names[3] = {"vel_x", "vel_y", "vel_z"};
    const char* psi_file_name = "psi";

    // Switches AMReX's FAB output format for the lifetime of the object, then restores it, so only
    // plotfiles are written in single precision (checkpoints use the same VisMF path and stay double).
    struct FabFormatGuard
    {
        amrex::FABio::Format saved = amrex::FArrayBox::getFormat();
        explicit FabFormatGuard (amrex::FABio::Format fmt) { amrex::FArrayBox::setFormat(fmt); }
        ~FabFormatGuard () { amrex::FArrayBox::setFormat(saved); }
    };
}

void averageCellToNode (amrex::MultiFab& nd, int dcomp, const amrex::MultiFab& cc, int scomp)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cc.nGrowVect().allGE(1), "averageCellToNode: cc needs >= 1 ghost");
    constexpr amrex::Real w = amrex::Real(1.0) / amrex::Real(1 << AMREX_SPACEDIM);

    LGF_NSE_OMP_MFITER
    for (amrex::MFIter mfi(nd, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.tilebox();
        auto const& out = nd.array(mfi);
        auto const& in  = cc.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
#if AMREX_SPACEDIM == 3
            out(i,j,k,dcomp) = w * ( in(i-1,j-1,k-1,scomp) + in(i,j-1,k-1,scomp) + in(i-1,j,k-1,scomp) + in(i,j,k-1,scomp)
                                   + in(i-1,j-1,k  ,scomp) + in(i,j-1,k  ,scomp) + in(i-1,j,k  ,scomp) + in(i,j,k  ,scomp) );
#else
            out(i,j,k,dcomp) = w * ( in(i-1,j-1,k,scomp) + in(i,j-1,k,scomp) + in(i-1,j,k,scomp) + in(i,j,k,scomp) );
#endif
        });
    }
}

IOManager::IOManager(const IOConfig& io_config, const SolverConfig& sol_config) : io_cfg(io_config), sol_cfg(sol_config)
{
    better_dir = "";
}

void IOManager::writeMyChkFile(bool writeMainChk, int step, amrex::Real time, const FlowField& state, const amrex::BoxArray& supp_ba,
                               const InterfaceTracker* tracker)
{
    // PENDING: Modify to write checkpoints for AMR data

    // writing to either main or alt checkpoint
    std::string cur_chkdir = writeMainChk ? io_cfg.chk_dir : io_cfg.altchk_dir;

    // variables for filenames to be used
    std::string status_file = cur_chkdir + "/status.dat";
    std::string final_write_dir = cur_chkdir + io_cfg.chk_prefix;
    std::string temp_write_dir= final_write_dir + "_temp";

    amrex::Print() << "Writing checkpoint data to: " << cur_chkdir << "\n";

    // creating status.dat file with format: step \t time \t status
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        amrex::UtilCreateDirectory(cur_chkdir, 0755); 
        std::ofstream ofs(status_file, std::ios::out | std::ios::trunc);
        ofs << step << "\t" << time << "\t0\n"; // setting status to 0 while writing
        ofs.close();
    }

    // building temp dir and header
    amrex::PreBuildDirectorHierarchy(temp_write_dir, "Level_", 1, true);

    // populating plaintext header file
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        std::string HeaderFileName(temp_write_dir + "/Header");
        std::ofstream HeaderFile(HeaderFileName, std::ofstream::out | std::ofstream::trunc);

        HeaderFile.precision(17);
        HeaderFile << "LGF_NSE_Checkpoint_v2\n" << step << "\n" << time << "\n";
        state.getPres().boxArray().writeOn(HeaderFile);
        HeaderFile << "\n";
        supp_ba.writeOn(HeaderFile);
        HeaderFile << "\n";
        HeaderFile.close();
    }

    // write grid.dat and inputs dump table
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        // record what the run actually used: n_cell and domain from the state's Geometry
        const amrex::Geometry& g = state.getGeom();
        std::ofstream ofs(temp_write_dir + "/grid.dat");
        ofs.precision(17);
        auto put = [&](const char* key, auto const& v) {
            ofs << "chk." << key << " =";
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { ofs << " " << v[d]; }
            ofs << "\n";
        };
        ofs << "# LGF-NSE checkpoint grid description\n";
        put("n_cell_base", sol_cfg.n_cell_base);
        ofs << "chk.refine_ratio = " << sol_cfg.refine_ratio << "\n";
        put("n_cell",  g.Domain().length());
        put("prob_lo", g.ProbLo());
        put("prob_hi", g.ProbHi());
        ofs << "chk.dt = " << sol_cfg.set_dt << "\n";
        ofs << "chk.n_interface = " << (tracker ? tracker->getNInterface() : 0) << "\n";
        if (tracker) { ofs << "chk.psi_far = " << tracker->getPsiFar() << "\n"; }

        std::ofstream inp(temp_write_dir + "/inputs.used");
        amrex::ParmParse::dumpTable(inp, true);
    }

    // copying MultiFabs of importance (those that need previous time step data)
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        amrex::VisMF::Write(state.getVel(idim), amrex::MultiFabFileFullPrefix(0, temp_write_dir, "Level_", vel_file_names[idim]));
    }
    if (tracker)
    {
        amrex::VisMF::Write(tracker->getPsi(), amrex::MultiFabFileFullPrefix(0, temp_write_dir, "Level_", psi_file_name));
    }

    // renaming and deleting older variants
    amrex::ParallelDescriptor::Barrier();

    if (amrex::ParallelDescriptor::IOProcessor())
    {

        if (amrex::FileSystem::Exists(final_write_dir))
        {
            amrex::FileSystem::RemoveAll(final_write_dir);
        }

        std::rename(temp_write_dir.c_str(), final_write_dir.c_str());
        
        std::ofstream ofs(status_file, std::ios::out | std::ios::trunc);
        ofs << step << "\t" << time << "\t1\n"; // Flag as Safe
        ofs.close();
    }

    amrex::Print() << "Checkpoint data safely written to: " << cur_chkdir << "\n";
}

// directory to compare main and alt checkpoints
void IOManager::whichChkDirBetter()
{
    ChkStatus main_status = readCheckpointStatus(io_cfg.chk_dir);
    ChkStatus alt_status = readCheckpointStatus(io_cfg.altchk_dir);

    // checking for most recent checkpoint, provided both are safe
    if (main_status.is_safe == 1 && alt_status.is_safe == 1) 
    {
        better_dir = (main_status.step > alt_status.step) ? io_cfg.chk_dir : io_cfg.altchk_dir;
    }
    else if (main_status.is_safe == 1)
    {
        better_dir = io_cfg.chk_dir;
    }
    else if (alt_status.is_safe == 1)
    {
        better_dir = io_cfg.altchk_dir;
    }
    else
    {
        amrex::Abort("Restart Failed: No safe checkpoint found!");
    }
}

ChkMetadata IOManager::readChkMetadata()
{
    // read grid.dat file and populate ChkMetadata
    whichChkDirBetter();
    ChkMetadata chk;
    chk.curr_dir = better_dir + io_cfg.chk_prefix;
    amrex::Print() << "Restarting with metadata from: " << chk.curr_dir << "\n";

    // parse header file first
    amrex::Vector<char> buf;
    amrex::ParallelDescriptor::ReadAndBcastFile(chk.curr_dir + "/Header", buf);
    std::istringstream is(std::string(buf.dataPtr()));
    std::string tag;
    std::getline(is, tag);
    is >> chk.step >> chk.time;
    chk.ba.readFrom(is);
    chk.supp_ba.readFrom(is);

    // since grid.dat was introduced only in late October 2026, runs from before will not have said file
    if (tag == "LGF_NSE_Checkpoint_v2")
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(amrex::FileSystem::Exists(chk.curr_dir + "/grid.dat"),
            "restart: v2 checkpoint is missing grid.dat");
        amrex::ParmParse::addfile(chk.curr_dir + "/grid.dat");     // collective; keys land under "chk."
        amrex::ParmParse pp("chk");
        pp.getarr("n_cell_base", chk.n_cell_base);
        pp.get("refine_ratio", chk.refine_ratio);
        pp.getarr("n_cell", chk.n_cell);
        pp.getarr("prob_lo", chk.prob_lo);
        pp.getarr("prob_hi", chk.prob_hi);
        pp.get("dt", chk.dt);
        pp.query("n_interface", chk.n_interface);     // absent in checkpoints written before interface tracking
        pp.query("psi_far", chk.psi_far);
        chk.version = 2;
    }
    else if (tag == "LGF_NSE_Checkpoint")
    {
        amrex::Print() << "WARNING: legacy checkpoint without grid.dat; assuming refine_ratio 1"
                          " and the current inputs' n_cell_base and domain\n";
        chk.n_cell_base = sol_cfg.n_cell_base;
        chk.refine_ratio = 1;
        chk.n_cell = sol_cfg.n_cell_base;
        chk.prob_lo = sol_cfg.dom_lo;
        chk.prob_hi = sol_cfg.dom_hi;
        chk.version = 1;
    }
    else { amrex::Abort("restart: unrecognised checkpoint header tag '" + tag + "'"); }

    // same construction as updateGeomBaDm, at the checkpoint's own resolution
    amrex::Box domain(amrex::IntVect(0), chk.n_cell - 1);
    amrex::RealBox real_box(chk.prob_lo.dataPtr(), chk.prob_hi.dataPtr());
    amrex::Vector<int> is_periodic(AMREX_SPACEDIM, 0);
    chk.geom.define(domain, &real_box, amrex::CoordSys::cartesian, is_periodic.data());
    return chk;
}

void IOManager::readChkData(const ChkMetadata& chk, FlowField& chk_state)
{
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        amrex::VisMF::Read(chk_state.getVel(idim), amrex::MultiFabFileFullPrefix(0, chk.curr_dir, "Level_", vel_file_names[idim]));
    }
    amrex::Print() << "Read chk file data from: " << chk.curr_dir << "\n";
}

void IOManager::readChkInterface(const ChkMetadata& chk, InterfaceTracker& tracker)
{
    // psi is read onto the tracker's grid, which must be the checkpoint's (transfer ratio 1)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(chk.n_interface == tracker.getNInterface(),
        "restart: the checkpoint's number of interfaces (chk.n_interface in grid.dat; 0 if it has no psi)"
        " differs from N_INTERFACE of the active case in InitialSDF.H");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(chk.psi_far - tracker.getPsiFar()) <= 1.0e-12 * tracker.getPsiFar(),
        "restart: interface_psi_far differs from the checkpoint's (chk.psi_far in grid.dat)");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(tracker.getPsi().boxArray() == chk.ba,
        "restart: psi can only be read onto the checkpoint's own grid (transfer ratio 1)");

    amrex::VisMF::Read(tracker.getPsi(), amrex::MultiFabFileFullPrefix(0, chk.curr_dir, "Level_", psi_file_name));
    tracker.fillPsiBoundary(tracker.getPsi());
    tracker.checkBandInside(chk.ba, "IOManager::readChkInterface");
    amrex::Print() << "Read interface data (" << chk.n_interface << " psi component(s)) from: " << chk.curr_dir << "\n";
}

// One plot writer; the kind selects the fields and the filename suffix.
//   Lean       : velocity, |omega| (+ pressure if plot_pressure). Restricted to the support if
//                plot_only_support. Production output.
//   Dense      : velocity, pressure, divU, support mask, tag_vort, tag_divN, |omega|. Full grid.
//   RegridPre  : Dense fields, written after tagging but before the state moves: old grid,
//                tags computed from this state, and the support mask shows the NEW support on
//                the old grid (what is about to be kept).
//   RegridPost : Dense fields + velocity-refresh correction, after the move and refresh (new grid).
//                The refresh correction is only written here, where it belongs to this step.
// The grid is always taken from the STATE, not from dom_mgr: between checkAndUpdateSnugDomain
// and checkAndRefreshVelocity, dom_mgr already holds the new grid while the state is still on the old one.
void IOManager::writePlot(PlotKind kind, int step, amrex::Real time,
                          const FlowField& state, const DomainManager& dom_mgr,
                          const InterfaceTracker* tracker)
{
    BL_PROFILE("<IO> IOManager::writePlot()");
    FabFormatGuard single_precision(amrex::FABio::FAB_NATIVE_32);

    const bool dense        = (kind != PlotKind::Lean);
    const bool with_pres    = dense || io_cfg.plot_pressure;
    const bool with_refresh = (kind == PlotKind::RegridPost);
    const bool restrict_ba  = (kind == PlotKind::Lean) && io_cfg.plot_only_support;

    const char* suffix = (kind == PlotKind::Lean)      ? ""
                       : (kind == PlotKind::Dense)     ? "_dense"
                       : (kind == PlotKind::RegridPre) ? "_regrid_pre" : "_regrid_post";
    const std::string plotfile_name = amrex::Concatenate(io_cfg.plot_dir + io_cfg.plot_prefix, step, 5) + suffix;

    const amrex::BoxArray& ba = state.getPres().boxArray();
    const amrex::DistributionMapping& dm = state.getPres().DistributionMap();
    const amrex::Geometry& geom = state.getGeom();
    const amrex::BoxArray& supp_ba = dom_mgr.getSuppBoxArr();

    // ---- cell-centred fields, assembled on the full grid ----
    amrex::Vector<std::string> varnames_cc = {AMREX_D_DECL("x_velocity", "y_velocity", "z_velocity")};
    if (with_pres) { varnames_cc.push_back("pressure"); }
    const int n_psi = tracker ? tracker->getNInterface() : 0;
    for (int n = 0; n < n_psi; ++n) { varnames_cc.push_back("psi_" + std::to_string(n)); }
    const bool with_bodies = sol_cfg.immersed_body;
    if (with_bodies) { varnames_cc.push_back("body_psi"); }
    if (dense)
    {
        varnames_cc.push_back("divU");
        varnames_cc.push_back("support");
        varnames_cc.push_back("tag_vort");
        varnames_cc.push_back("tag_divN");
    }
    if (with_refresh)
    {
        for (const char* s : {AMREX_D_DECL("x_vel_refr_corr", "y_vel_refr_corr", "z_vel_refr_corr")})
        { varnames_cc.push_back(s); }
    }
    const int ncomp_cc = static_cast<int>(varnames_cc.size());

    amrex::MultiFab cc_full(ba, dm, ncomp_cc, 0);
    cc_full.setVal(0.0);
    int c = 0;

    amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> face_vels;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { face_vels[d] = &state.getVel(d); }
    amrex::average_face_to_cellcenter(cc_full, c, face_vels);
    c += AMREX_SPACEDIM;

    if (with_pres) { cc_full.ParallelCopy(state.getPres(), 0, c, 1, 0, 0); ++c; }

    // psi is on the same grid as the state at every plot call (it moves in the same step)
    if (n_psi > 0) { cc_full.ParallelCopy(tracker->getPsi(), 0, c, n_psi, 0, 0); c += n_psi; }

    // the immersed bodies' level set, the max over the bodies: > 0 inside one (ImmersedBodies.H),
    // for masking them out (VisIt: Threshold body_psi < 0)
    if (with_bodies)
    {
        const auto problo = geom.ProbLoArray();
        const auto dx = geom.CellSizeArray();
        const int comp = c;

        LGF_NSE_OMP_MFITER
        for (amrex::MFIter mfi(cc_full, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.tilebox();
            auto const& out = cc_full.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const amrex::Real x = problo[0] + (i + 0.5) * dx[0];
                const amrex::Real y = problo[1] + (j + 0.5) * dx[1];
#if AMREX_SPACEDIM == 3
                const amrex::Real z = problo[2] + (k + 0.5) * dx[2];
#else
                const amrex::Real z = 0.0;
#endif
                amrex::Real psi = immersedBodyLevelSet(0, x, y, z);
                for (int body = 1; body < N_IMMERSED_BODIES; ++body) { psi = amrex::max(psi, immersedBodyLevelSet(body, x, y, z)); }
                out(i, j, k, comp) = psi;
            });
        }
        ++c;
    }

    if (dense)
    {
        cc_full.ParallelCopy(computePlotDivU(state), 0, c, 1, 0, 0); ++c;

        LGF_NSE_OMP_MFITER
        for (amrex::MFIter mfi(cc_full, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.tilebox();
            cc_full[mfi].setVal<amrex::RunOn::Device>(supp_ba.intersects(mfi.validbox()) ? 1.0 : 0.0, bx, c, 1);
        }
        ++c;

        // tags live on the grid they were computed on; ParallelCopy maps them onto this one
        cc_full.ParallelCopy(dom_mgr.getTagVort(), 0, c, 1, 0, 0); ++c;
        cc_full.ParallelCopy(dom_mgr.getTagDivN(), 0, c, 1, 0, 0); ++c;
    }

    if (with_refresh)
    {
        amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> face_errs;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { face_errs[d] = &dom_mgr.getVelRefreshErrComp(d); }
        amrex::average_face_to_cellcenter(cc_full, c, face_errs);
        c += AMREX_SPACEDIM;
    }
    AMREX_ALWAYS_ASSERT(c == ncomp_cc);

    // ---- |omega| on nodes ----
    amrex::MultiFab nd_full(amrex::convert(ba, amrex::IntVect::TheNodeVector()), dm, 1, 0);
    nd_full.setVal(0.0);
    amrex::MultiFab vmag_cc(ba, dm, 1, 1);
    vmag_cc.setVal(0.0);
    amrex::MultiFab::Copy(vmag_cc, computeTagVorticity(state), 0, 0, 1, 0);
    vmag_cc.FillBoundary(geom.periodicity());
    averageCellToNode(nd_full, 0, vmag_cc, 0);

    amrex::Vector<std::string> varnames_nd;
#if AMREX_SPACEDIM == 2
    varnames_nd.push_back("vort");
#elif AMREX_SPACEDIM == 3
    varnames_nd.push_back("vort_mag");
#endif

    // ---- optionally restrict the written grid to the support ----
    amrex::MultiFab cc_restricted, nd_restricted;
    if (restrict_ba)
    {
        const amrex::BoxArray plot_ba = amrex::intersect(ba, supp_ba);
        const amrex::DistributionMapping plot_dm(plot_ba);

        cc_restricted.define(plot_ba, plot_dm, ncomp_cc, 0);
        cc_restricted.setVal(0.0);
        cc_restricted.ParallelCopy(cc_full, 0, 0, ncomp_cc, 0, 0);

        nd_restricted.define(amrex::convert(plot_ba, amrex::IntVect::TheNodeVector()), plot_dm, 1, 0);
        nd_restricted.setVal(0.0);
        nd_restricted.ParallelCopy(nd_full, 0, 0, 1, 0, 0);
    }
    const amrex::MultiFab& cc_out = restrict_ba ? cc_restricted : cc_full;
    const amrex::MultiFab& nd_out = restrict_ba ? nd_restricted : nd_full;

    amrex::Print() << "Writing plotfiles to: " << plotfile_name << "\n";
    amrex::WriteSingleLevelPlotfile(plotfile_name + "_cc", cc_out, varnames_cc, geom, time, step);
    amrex::WriteSingleLevelPlotfile(plotfile_name + "_nd", nd_out, varnames_nd, geom, time, step);
}

// GpuTuple -> std::array (for the reduction results below)
template <typename T, std::size_t... I>
std::array<amrex::Real, sizeof...(I)> tupleToArray (T const& t, std::index_sequence<I...>)
{
    return { amrex::get<I>(t)... };
}

// Lower-half sums (Saffman centroid of the ring in z < z_split, i.e. its approach speed) are
// compiled in when the case header (InitialVorticity.H) defines RING_DIAG_LOWER_HALF.

// Per-step vortex-ring diagnostics (Liska & Colonius 2016, Eq. 55), appended to
// <log_dir>/ring_diagnostics.txt:
//   E = 1/2 int |w|^2,  K = int u.(x cross w),  J = int u.w,  I = 1/2 int x cross w,
//   X = 1/2 int ((x cross w).I / |I|^2) x   (Saffman centroid; no freestream term)
// u (faces) and w (edges) are averaged to cell centres and x is the cell centre.
// Sums run over the support boxes only: the integrands are compact, no point is
// counted twice, and the zero-ghost layer at the edge of D_xsoln is skipped.
// U = dX/dt and dK/dt are left to post-processing (central differences between steps).
void IOManager::writeRingDiagnostics (int step, amrex::Real time, amrex::Real dt, amrex::Real nu,
                                      const FlowField& state, const DomainManager& dom_mgr)
{
#if AMREX_SPACEDIM == 3
    BL_PROFILE("<IO> IOManager::writeRingDiagnostics()");

    const amrex::Geometry geom  = dom_mgr.getGeom();
    const amrex::BoxArray supp_ba = dom_mgr.getSuppBoxArr();
    const auto dx  = geom.CellSizeArray();
    const auto plo = geom.ProbLoArray();
    const amrex::Real dV = dx[0] * dx[1] * dx[2];
    // u (state) is u' = u - u_inf. Positions are measured in the fluid frame, x - s(t) with
    // s = int_0^t u_inf, so X and its time derivative U are fluid-frame quantities (Eq. 55).
    // E, K, J, I are unaffected (Galilean invariant for compact vorticity).
    const auto uinf = freestreamVelocity(time);
    const auto sinf = freestreamDisplacement(time);

    const amrex::Array<amrex::MultiFab, N_VORT> vort = computeVorticity(state);

    // 15 sums (E, K, J, I[3], M[3][3] with M_ab = 1/2 int (x cross w)_a x_b) and 2 maxima (|u|, |w|)
    using S = amrex::ReduceOpSum;
    using M = amrex::ReduceOpMax;
    using R = amrex::Real;
#ifdef RING_DIAG_LOWER_HALF
    // + 12 sums over z < z_split (I[3], M[3][3]), appended after the maxima
    constexpr R z_split = 0.0;
    amrex::ReduceOps<S,S,S, S,S,S, S,S,S,S,S,S,S,S,S, M,M, S,S,S, S,S,S,S,S,S,S,S,S> reduce_op;
    amrex::ReduceData<R,R,R, R,R,R, R,R,R,R,R,R,R,R,R, R,R, R,R,R, R,R,R,R,R,R,R,R,R> reduce_data(reduce_op);
    constexpr int NR = 29;
#else
    amrex::ReduceOps<S,S,S, S,S,S, S,S,S,S,S,S,S,S,S, M,M> reduce_op;
    amrex::ReduceData<R,R,R, R,R,R, R,R,R,R,R,R,R,R,R, R,R> reduce_data(reduce_op);
    constexpr int NR = 17;
#endif
    using ReduceTuple = typename decltype(reduce_data)::Type;

    LGF_NSE_OMP_MFITER
    for (amrex::MFIter mfi(state.getPres(), amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        std::vector<std::pair<int, amrex::Box>> isects;
        supp_ba.intersections(mfi.tilebox(), isects);
        if (isects.empty()) { continue; }

        auto const& u  = state.getVel(0).const_array(mfi);
        auto const& v  = state.getVel(1).const_array(mfi);
        auto const& w  = state.getVel(2).const_array(mfi);
        auto const& ex = vort[0].const_array(mfi);
        auto const& ey = vort[1].const_array(mfi);
        auto const& ez = vort[2].const_array(mfi);

        for (auto const& is : isects)
        {
            reduce_op.eval(is.second, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                const R x[3]  = { plo[0] + (i + R(0.5)) * dx[0] - sinf[0],
                                  plo[1] + (j + R(0.5)) * dx[1] - sinf[1],
                                  plo[2] + (k + R(0.5)) * dx[2] - sinf[2] };
                // face -> cell centre
                const R uc[3] = { R(0.5) * (u(i,j,k) + u(i+1,j,k)),
                                  R(0.5) * (v(i,j,k) + v(i,j+1,k)),
                                  R(0.5) * (w(i,j,k) + w(i,j,k+1)) };
                // edge -> cell centre: the four edges of each direction bounding the cell
                const R wc[3] = { R(0.25) * (ex(i,j,k) + ex(i,j+1,k) + ex(i,j,k+1) + ex(i,j+1,k+1)),
                                  R(0.25) * (ey(i,j,k) + ey(i+1,j,k) + ey(i,j,k+1) + ey(i+1,j,k+1)),
                                  R(0.25) * (ez(i,j,k) + ez(i+1,j,k) + ez(i,j+1,k) + ez(i+1,j+1,k)) };
                const R xw[3] = { x[1]*wc[2] - x[2]*wc[1],
                                  x[2]*wc[0] - x[0]*wc[2],
                                  x[0]*wc[1] - x[1]*wc[0] };
                const R h = R(0.5) * dV;
#ifdef RING_DIAG_LOWER_HALF
                const R hl = (x[2] < z_split) ? h : R(0.0);
#endif
                return { h  * (wc[0]*wc[0] + wc[1]*wc[1] + wc[2]*wc[2]),           // E
                         dV * (uc[0]*xw[0] + uc[1]*xw[1] + uc[2]*xw[2]),           // K
                         dV * (uc[0]*wc[0] + uc[1]*wc[1] + uc[2]*wc[2]),           // J
                         h * xw[0], h * xw[1], h * xw[2],                          // I
                         h * xw[0] * x[0], h * xw[0] * x[1], h * xw[0] * x[2],     // M row 0
                         h * xw[1] * x[0], h * xw[1] * x[1], h * xw[1] * x[2],     // M row 1
                         h * xw[2] * x[0], h * xw[2] * x[1], h * xw[2] * x[2],     // M row 2
                         std::sqrt((uc[0]+uinf[0])*(uc[0]+uinf[0]) + (uc[1]+uinf[1])*(uc[1]+uinf[1])
                                 + (uc[2]+uinf[2])*(uc[2]+uinf[2])),                   // |u' + u_inf| (grid CFL)
                         std::sqrt(wc[0]*wc[0] + wc[1]*wc[1] + wc[2]*wc[2])        // |w|
#ifdef RING_DIAG_LOWER_HALF
                       , hl * xw[0], hl * xw[1], hl * xw[2],                       // I, z < z_split
                         hl * xw[0] * x[0], hl * xw[0] * x[1], hl * xw[0] * x[2],  // M row 0, z < z_split
                         hl * xw[1] * x[0], hl * xw[1] * x[1], hl * xw[1] * x[2],  // M row 1, z < z_split
                         hl * xw[2] * x[0], hl * xw[2] * x[1], hl * xw[2] * x[2]   // M row 2, z < z_split
#endif
                       };
            });
        }
    }

    const ReduceTuple hv = reduce_data.value(reduce_op);
    std::array<R, NR> r = tupleToArray(hv, std::make_index_sequence<NR>{});
    amrex::ParallelDescriptor::ReduceRealSum(r.data(), 15);
    amrex::ParallelDescriptor::ReduceRealMax(r[15]);
    amrex::ParallelDescriptor::ReduceRealMax(r[16]);

    // A centroid needs a nonzero impulse. With zero total impulse (e.g. two colliding rings)
    // I is round-off, ~1e-15 in Gamma0 R0^2 units, and M/I would be garbage: write nan instead.
    constexpr R I2_min = 1.0e-20;
    const R nan_R = std::numeric_limits<R>::quiet_NaN();
#ifdef RING_DIAG_LOWER_HALF
    amrex::ParallelDescriptor::ReduceRealSum(r.data() + 17, 12);
    const R Ilx = r[17], Ily = r[18], Ilz = r[19];
    const R Il2 = Ilx*Ilx + Ily*Ily + Ilz*Ilz;
    R Xl[3] = {nan_R, nan_R, nan_R};
    if (Il2 > I2_min) {
        for (int b = 0; b < 3; ++b) { Xl[b] = (Ilx * r[20 + b] + Ily * r[23 + b] + Ilz * r[26 + b]) / Il2; }
    }
#endif

    // Saffman centroid X_b = sum_a I_a M_ab / |I|^2
    const R Ix = r[3], Iy = r[4], Iz = r[5];
    const R I2 = Ix*Ix + Iy*Iy + Iz*Iz;
    R X[3] = {nan_R, nan_R, nan_R};
    if (I2 > I2_min) {
        for (int b = 0; b < 3; ++b) { X[b] = (Ix * r[6 + b] + Iy * r[9 + b] + Iz * r[12 + b]) / I2; }
    }
    const R cfl = r[15] * dt / amrex::min(dx[0], amrex::min(dx[1], dx[2]));

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        const std::string fname = io_cfg.log_dir + "/ring_diagnostics.txt";
        const bool new_file = !amrex::FileSystem::Exists(fname);
        if (new_file) { amrex::UtilCreateDirectory(io_cfg.log_dir, 0755); }

        std::ofstream ofs(fname, std::ios::out | std::ios::app);
        ofs << std::scientific << std::setprecision(16);
        if (new_file)
        {
            ofs << "# Liska & Colonius (2016) Eq. 55 ring diagnostics; cell-centre sums over supp_ba\n"
                << "# X in the fluid frame (x - int_0^t u_inf); lab position = X + s(t). u_max = max|u' + u_inf|\n"
                << "# nu = " << nu << "  dx = " << dx[0] << "  dt = " << dt << "\n"
                << "# step time dt E K J Ix Iy Iz Xx Xy Xz u_max cfl omega_max n_active n_supp"
#ifdef RING_DIAG_LOWER_HALF
                << " Il_x Il_y Il_z Xl_x Xl_y Xl_z"
#endif
                << "\n";
        }
        ofs << step << ' ' << time << ' ' << dt << ' '
            << r[0] << ' ' << r[1] << ' ' << r[2] << ' '
            << Ix << ' ' << Iy << ' ' << Iz << ' '
            << X[0] << ' ' << X[1] << ' ' << X[2] << ' '
            << r[15] << ' ' << cfl << ' ' << r[16] << ' '
            << dom_mgr.getBoxArr().numPts() << ' ' << supp_ba.numPts()
#ifdef RING_DIAG_LOWER_HALF
            << ' ' << Ilx << ' ' << Ily << ' ' << Ilz << ' ' << Xl[0] << ' ' << Xl[1] << ' ' << Xl[2]
#endif
            << '\n';
    }
#else
    amrex::ignore_unused(step, time, dt, nu, state, dom_mgr);
#endif
}