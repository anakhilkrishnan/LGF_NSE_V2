#include <MyFunctions.H>

#include <algorithm>
#include <memory>

using namespace amrex;

int main(int argc, char* argv[])
{
    amrex::Initialize(argc,argv);

    amrex::Print() << "Launching LGF-NSE solver..." << "\n";
#ifdef NSE_CASE_NAME
    amrex::Print() << "Case: " << NSE_CASE_NAME << "\n";
#endif
    extendedMain();

    amrex::Finalize();
    return 0;
}

// appends the immersed-body diagnostics to the per-step status line: the GMRES iterations of the
// step's pressure solves and the flow through the body surfaces, n . (u + u_inf) at the crossings
void printBodyStatus(const SolverConfig& config, const ProjectionWorkspace& workspace)
{
    if (!config.immersed_body) { return; }
    amrex::Print() << " | body_gmres: " << workspace.body_gmres_iterations
                   << " | body_un_max: " << workspace.body_wall_flow.max
                   << " | body_un_rms: " << workspace.body_wall_flow.rms;
}

// ends the per-step status line: appends the CFL number of the psi transport when
// tracking, and warns when it nears the stability limit of the upwind scheme with
// this three-stage tableau (about 1.4 for the linear fifth-order stencil)
void printInterfaceCFL(const InterfaceTracker* tracker, const FlowField& state, amrex::Real time, amrex::Real dt)
{
    if (tracker == nullptr) { amrex::Print() << "\n"; return; }

    const amrex::Real psi_cfl = tracker->computeCFL(state.getVelArr(), freestreamVelocity(time), dt);
    amrex::Print() << " | psi_cfl: " << psi_cfl << "\n";
    if (psi_cfl > 1.0)
    {
        amrex::Print() << "WARNING: psi_cfl = " << psi_cfl << " > 1, near the stability limit of the"
                          " interface transport; reduce set_dt_base\n";
    }
}

// one line of the body refresh check (body_refresh_check), within the support: |omega| on the
// nodes (edges in 3D) beside a body surface, with fluid and body cells around them, inside the
// bodies and in the fluid; the flow through the walls; D u on the fluid cells; and, after a refresh,
// the largest change the refresh and the re-projection made to u on a face between two fluid cells
void printBodyRefreshCheck(const std::string& label, const FlowField& state, DomainManager& dmgr,
                           const ProjectionWorkspace& workspace, bool has_change)
{
    const amrex::MultiFab& fluid = workspace.body_projection->fluidMask();
    amrex::MultiFab mask(fluid.boxArray(), fluid.DistributionMap(), 1, 1);
    mask.setVal(1.0);   // beyond the domain counts as fluid
    amrex::MultiFab::Copy(mask, fluid, 0, 0, 1, 0);
    mask.FillBoundary(state.getGeom().periodicity());

    const amrex::BoxArray& supp_ba = dmgr.getSuppBoxArr();
    const amrex::Real h = state.getGeom().CellSize(0);
    const amrex::Real cell_volume = AMREX_D_TERM(h, *h, *h);

    // |omega| beside a surface (max, sum), inside the bodies (max), in the fluid (max)
    amrex::Real omega[4] = {0.0, 0.0, 0.0, 0.0};
    const auto vort = computeVorticity(state);
    for (int icomp = 0; icomp < N_VORT; ++icomp)
    {
        const amrex::IntVect nodal = TheVortEdgeVector(icomp);
        amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpMax, amrex::ReduceOpMax> reduce_op;
        amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        for (amrex::MFIter mfi(vort[icomp]); mfi.isValid(); ++mfi)
        {
            const amrex::Box cells = amrex::enclosedCells(mfi.validbox());   // each node or edge once
            if (!supp_ba.contains(cells)) { continue; }
            auto const& w = vort[icomp].const_array(mfi);
            auto const& m = mask.const_array(mfi);
            reduce_op.eval(cells, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                // the cells around the node or edge: two along each of its nodal directions
                int n_cell = 0, n_fluid = 0;
                for (int c = 0; c < (1 << AMREX_SPACEDIM); ++c)
                {
                    amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                    bool is_around = true;
                    for (int dd = 0; dd < AMREX_SPACEDIM; ++dd)
                    {
                        const int bit = (c >> dd) & 1;
                        if (bit == 1 && nodal[dd] == 0) { is_around = false; }
                        iv[dd] -= bit;
                    }
                    if (!is_around) { continue; }
                    ++n_cell;
                    if (m(iv) > 0.5) { ++n_fluid; }
                }
                const amrex::Real a = amrex::Math::abs(w(i, j, k));
                const amrex::Real zero = 0.0;
                if (n_fluid == n_cell) { return {zero, zero, zero, a}; }
                if (n_fluid == 0)      { return {zero, zero, a, zero}; }
                return {a, a, zero, zero};
            });
        }
        const ReduceTuple t = reduce_data.value(reduce_op);
        omega[0] = std::max(omega[0], amrex::get<0>(t));
        omega[1] += amrex::get<1>(t) * cell_volume;
        omega[2] = std::max(omega[2], amrex::get<2>(t));
        omega[3] = std::max(omega[3], amrex::get<3>(t));
    }
    amrex::ParallelDescriptor::ReduceRealSum(omega[1]);
    amrex::Real omega_max[3] = {omega[0], omega[2], omega[3]};
    amrex::ParallelDescriptor::ReduceRealMax(omega_max, 3);

    // the change on the faces between two fluid cells
    amrex::Real change = 0.0;
    if (has_change)
    {
        const auto& err = dmgr.getVelRefreshErr();
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            const amrex::IntVect e_d = amrex::IntVect::TheDimensionVector(d);
            amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
            amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            for (amrex::MFIter mfi(err[d]); mfi.isValid(); ++mfi)
            {
                if (!supp_ba.contains(amrex::enclosedCells(mfi.validbox()))) { continue; }
                auto const& e = err[d].const_array(mfi);
                auto const& m = mask.const_array(mfi);
                reduce_op.eval(mfi.validbox(), reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
                {
                    const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                    const bool is_fluid_face = m(iv) > 0.5 && m(iv - e_d) > 0.5;
                    return { is_fluid_face ? amrex::Math::abs(e(iv)) : amrex::Real(0.0) };
                });
            }
            change = std::max(change, amrex::get<0>(reduce_data.value(reduce_op)));
        }
        amrex::ParallelDescriptor::ReduceRealMax(change);
    }

    const amrex::Real div_fluid = computeDivUMaxNorm(state, &supp_ba, &fluid);

    amrex::Print() << "[body refresh check] " << label
                   << " | |omega| beside the surface: max " << omega_max[0] << ", sum*h^" << AMREX_SPACEDIM
                   << " " << omega[1] << " | inside: max " << omega_max[1] << " | fluid: max " << omega_max[2]
                   << " | wall flow max " << workspace.body_wall_flow.max << ", rms " << workspace.body_wall_flow.rms
                   << " | D u on fluid cells: max " << div_fluid;
    if (has_change) { amrex::Print() << " | change of u on fluid faces: max " << change; }
    amrex::Print() << "\n";
}

// body_refresh_check = N: N velocity refreshes of the initial state, each followed by the
// re-projection onto the bodies, with no time step between. The refresh keeps the vorticity and
// drops the bodies' potential flow, which the re-projection rebuilds: a projection that writes
// vorticity of its own (interface.gradient_correction = face) adds it again each time
void runBodyRefreshCheck(int n_refresh, FlowField& state, DomainManager& dmgr, ProjectionWorkspace& workspace,
                         amrex::Real time)
{
    printBodyRefreshCheck("initial projection", state, dmgr, workspace, false);

    dmgr.did_snug_domain_change = false;   // the initial layout throughout
    for (int r = 1; r <= n_refresh; ++r)
    {
        dmgr.checkAndRefreshVelocity(state, *workspace.lgf_poisson_solver, 0);   // step 0: always a refresh
        workspace.projectOntoBodies(state, time, &dmgr.getVelRefreshErr());
        printBodyRefreshCheck("refresh " + std::to_string(r) + " + re-projection", state, dmgr, workspace, true);
    }
}

void extendedMain()
{
    BL_PROFILE("extendedMain()");

    amrex::Gpu::streamSynchronize();
    auto overall_start_time = amrex::second();

    // creating solver configuration object and reading inputs
    SolverConfig sol_cfg;
    sol_cfg.readInputs();

    // the free stream is compiled in with the case (FreestreamVelocity.H): say which one this is
    const auto uinf_start = freestreamVelocity(sol_cfg.t_start);
    amrex::Print() << "Free stream u_inf(t_start) = (" AMREX_D_TERM(<< uinf_start[0], << ", " << uinf_start[1],
                                                                    << ", " << uinf_start[2]) << ")\n";

    DomainManager dmgr(sol_cfg);

    // immersed bodies are felt through the projection, so their boxes must always be in the grid
    if (sol_cfg.immersed_body) { dmgr.keepInSupport(immersedBodiesBoundingBox()); }
    
    // creating io config object and reading inputs
    IOConfig io_cfg;
    io_cfg.readInputs(sol_cfg.refine_ratio); 

    // force VisMF to use only n_files_per_MF number of files for each plotdir
    amrex::VisMF::SetNOutFiles(io_cfg.n_files_per_MF);

    // initializing io manager object
    IOManager io(io_cfg, sol_cfg);

    // creating timestepping variables beforehand
    amrex::Real time_keeper = 0.0;
    amrex::Real dt_master = sol_cfg.set_dt; // master, not to be confused with workspace.dt
    int step_keeper = 0;

    // checkpoint metadata
    ChkMetadata chk;
    int transfer_ratio = 1; // ratio of cfg.refine_ratio to chk.refine_ratio
    
    // check if BoxArray comes from domain search and initialization, or checkpoint
    if (io_cfg.start_from_chk)
    {
        chk = io.readChkMetadata();
        transfer_ratio = restartTransferRatio(chk, sol_cfg);

        // psi cannot be refined yet: fail before any expensive restart work
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!sol_cfg.track_interface || transfer_ratio == 1,
            "restart: interface tracking cannot restart at a finer resolution yet (psi refinement is not"
            " implemented); restart at the checkpoint's refine_ratio");

        step_keeper = chk.step * transfer_ratio;   // steps of the current dt since t_start
        time_keeper = chk.time;

        // transfer ratio determins if refinement happens
        dmgr.restartSnugDomain(chk.ba, chk.supp_ba, transfer_ratio);
    }
    else
    {
        // extract correct region and update geom, boxarrs and distmap
        dmgr.initializeSnugDomain(sol_cfg.t_start);
    }

    // create flow field object
    FlowField state_n(dmgr.getGeom(), dmgr.getBoxArr(), dmgr.getDistMap(), sol_cfg.n_comp, sol_cfg.n_ghost);
    // create solver object
    ProjectionWorkspace workspace(dmgr.getGeom(), dmgr.getBoxArr(), dmgr.getDistMap(), sol_cfg);
    // create interface tracker (optional): psi lives on the same snug domain as the flow
    std::unique_ptr<InterfaceTracker> tracker;
    if (sol_cfg.track_interface)
    {
        tracker = std::make_unique<InterfaceTracker>(dmgr.getGeom(), dmgr.getBoxArr(), dmgr.getDistMap(), sol_cfg);
    }

    if (io_cfg.start_from_chk)
    {
        if (transfer_ratio == 1)
        {
            // no refinement needed, directly read chkdata and store in state_n
            io.readChkData(chk, state_n);
        }
        else
        {
            FlowField chk_state(chk.geom, chk.ba, amrex::DistributionMapping(chk.ba), sol_cfg.n_comp, sol_cfg.n_ghost);
            io.readChkData(chk, chk_state);
            chk_state.setBoundary();
            dmgr.refineVelField(state_n, chk_state, transfer_ratio, *workspace.lgf_poisson_solver);
        }

        // the bodies' potential flow, which a refined restart rebuilds without
        workspace.projectOntoBodies(state_n, time_keeper);

        // initialize pressure fields
        workspace.initializePresField(state_n, dmgr.getSuppBoxArr(), time_keeper);
        state_n.setBoundary();

        workspace.divU_max_norm = 0.0;
        const amrex::MultiFab* body_mask = workspace.body_projection ? &workspace.body_projection->fluidMask() : nullptr;
        workspace.divU_at_end_max_norm = computeDivUMaxNorm(state_n, nullptr, body_mask);
        const amrex::BoxArray restart_supp_ba = dmgr.getSuppBoxArr(); // initialized to send as pointer to computeDivUMaxNorm
        workspace.divU_at_end_max_norm_support = computeDivUMaxNorm(state_n, &restart_supp_ba, body_mask);

        // psi from the checkpoint (transfer ratio 1 guaranteed above)
        if (tracker) { io.readChkInterface(chk, *tracker); }
    }
    else
    {
        time_keeper = sol_cfg.t_start;
        step_keeper = 0;

        // populate initial conditions: the velocity of the initial vorticity, then the immersed
        // bodies' potential flow on top (Biot-Savart knows nothing of them)
        dmgr.initializeVelField(state_n, *workspace.lgf_poisson_solver);
        workspace.projectOntoBodies(state_n, time_keeper);

        // a check instead of a run (body_refresh_check): refreshes and re-projections, then stop
        if (sol_cfg.immersed_body && sol_cfg.body_refresh_check > 0)
        {
            runBodyRefreshCheck(sol_cfg.body_refresh_check, state_n, dmgr, workspace, time_keeper);
            return;
        }

        // populating pressure based on divergence of Navier-Stokes at initial conditions
        workspace.initializePresField(state_n, dmgr.getSuppBoxArr(), time_keeper);
        state_n.setBoundary();

        // populate psi from the active case in InitialSDF.H; with reinitialization on, start
        // from the distance to its zero level set (a perturbed case's psi is only near one)
        if (tracker)
        {
            tracker->initializeSDF();
            if (tracker->reinitEnabled()) { tracker->reinitializeAndReport(step_keeper, "initial condition"); }
        }
    }
    
    io.writeRingDiagnostics(step_keeper, time_keeper, dt_master, sol_cfg.invRe, state_n, dmgr);

    // plotting initial conditions
    if (step_keeper == 0)
    {
        BL_PROFILE("<IO> Initial Plot()");
        if (io_cfg.write_plot) { io.writePlot(PlotKind::Lean,  step_keeper, time_keeper, state_n, dmgr, tracker.get()); }
        if (io_cfg.plot_dense) { io.writePlot(PlotKind::Dense, step_keeper, time_keeper, state_n, dmgr, tracker.get()); }
    }

    // switch for main and alt chk files
    bool writeMainChk = true;

    // tracking solver initialization time, from the moment 
    amrex::Gpu::streamSynchronize();
    auto init_stop_time = amrex::second();
    auto init_duration = init_stop_time - overall_start_time;
    amrex::Print() << "Step: " << step_keeper << " | Time: " << time_keeper << " | dt: " << dt_master 
                    << " | WallTime: " << (init_duration) << "s | divU_star_max: " << workspace.divU_max_norm 
                    << " | divU_max: " << workspace.divU_at_end_max_norm
                    << " | divU_max_support: " << workspace.divU_at_end_max_norm_support;
    printBodyStatus(sol_cfg, workspace);
    printInterfaceCFL(tracker.get(), state_n, time_keeper, dt_master);

    // check if max_steps is to be used or not
    const bool use_max_steps = (sol_cfg.max_steps >= 0);
    const bool use_t_stop    = (sol_cfg.t_stop > sol_cfg.t_start);  

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(use_max_steps || use_t_stop,
        "No stopping criterion: set max_steps >= 0 or t_stop > t_start");

    // timestepping logic begins
    while ((!use_max_steps || step_keeper < sol_cfg.max_steps) &&
            (!use_t_stop    || time_keeper < sol_cfg.t_stop))
    {
        amrex::Gpu::streamSynchronize();
        auto step_start_time = amrex::second();

        // IF-HERK integrator
        workspace.advanceTimeStep(state_n, dmgr.getSuppBoxArr(), time_keeper, tracker.get());   // time at start of step

        // update counters
        time_keeper += dt_master;
        step_keeper++;

        // closest-point reinitialization of psi, on its interval or when psi has drifted from
        // a distance function; before the snug domain management, whose band check reads psi
        if (tracker) { tracker->reinitializeIfDue(step_keeper); }

        // snug domain management after timestep
        amrex::Gpu::streamSynchronize();
        auto regrid_start_time = amrex::second();

        dmgr.checkAndUpdateSnugDomain(state_n, time_keeper);      // time of the new state

        // regrid pair: only on steps where the grid changes (the flag is known only from here on)
        const bool regrid_plots = io_cfg.plot_regrid && dmgr.did_snug_domain_change;
        if (regrid_plots) { io.writePlot(PlotKind::RegridPre, step_keeper, time_keeper, state_n, dmgr, tracker.get()); }

        if (dmgr.did_snug_domain_change)
        {
            workspace.regridOnto(dmgr.getGeom(), dmgr.getBoxArr(), dmgr.getDistMap());
            if (tracker) { tracker->regrid(dmgr.getGeom(), dmgr.getBoxArr(), dmgr.getDistMap()); }
        }

        dmgr.checkAndRefreshVelocity(state_n, *workspace.lgf_poisson_solver, step_keeper);

        // a refresh rebuilds u from the vorticity alone: put the immersed bodies back, and take the
        // same correction off the refresh error so that it still measures the refresh
        if (dmgr.did_refresh_velocity && sol_cfg.immersed_body)
        {
            workspace.projectOntoBodies(state_n, time_keeper, &dmgr.getVelRefreshErr());
            dmgr.printRefreshError("  with the immersed bodies put back:");
        }

        if (regrid_plots) { io.writePlot(PlotKind::RegridPost, step_keeper, time_keeper, state_n, dmgr, tracker.get()); }

        // solver time and output
        amrex::Gpu::streamSynchronize();
        auto regrid_stop_time = amrex::second();
        auto regrid_duration = regrid_stop_time - regrid_start_time;

        amrex::Print() << "Snug domain management at end of step " << step_keeper
                        << " complete | WallTime: " << (regrid_duration) << "s" << "\n";

        //  plot in specified intervals
        if (io_cfg.write_plot && step_keeper % io_cfg.plot_int == 0)
        {
            io.writePlot(PlotKind::Lean, step_keeper, time_keeper, state_n, dmgr, tracker.get());
        }
        if (io_cfg.plot_dense && step_keeper % io_cfg.plot_dense_int == 0)
        {
            io.writePlot(PlotKind::Dense, step_keeper, time_keeper, state_n, dmgr, tracker.get());
        }

        // refresh flag after all dependent processes are complete
        dmgr.did_snug_domain_change = false;

        // write out diagnostics for ring simulations
        io.writeRingDiagnostics(step_keeper, time_keeper, dt_master, sol_cfg.invRe, state_n, dmgr);

        // write checkpoints in specified intervals, write fallback 'alt' checkpoints
        // 5 steps after specified interval
        if ((step_keeper %io_cfg.chk_int == 0 || (step_keeper - 5) %io_cfg.chk_int == 0) && io_cfg.write_chk)
        {
            BL_PROFILE("<IO> Interval Checkpoint()");
            io.writeMyChkFile(writeMainChk, step_keeper, time_keeper, state_n, dmgr.getSuppBoxArr(), tracker.get());
            writeMainChk = !writeMainChk;
        }

        // track duration of timestep
        amrex::Gpu::streamSynchronize();
        auto step_stop_time = amrex::second();
        auto step_duration = step_stop_time - step_start_time;

        // print to terminal each timestep
        amrex::Print() << "Step: " << step_keeper << " | Time: " << time_keeper << " | dt: " << dt_master 
                        << " | WallTime: " << (step_duration) << "s | divU_star_max: " << workspace.divU_max_norm 
                        << " | divU_max: " << workspace.divU_at_end_max_norm
                        << " | divU_max_support: " << workspace.divU_at_end_max_norm_support;
        printBodyStatus(sol_cfg, workspace);
        printInterfaceCFL(tracker.get(), state_n, time_keeper, dt_master);
    }

    // overall code walltime tracking
    amrex::Gpu::streamSynchronize();
    auto overall_end_time = amrex::second();
    auto elapsed_time = overall_end_time - overall_start_time;

    // making copies to track slowest and fastest processor
    amrex::Real max_time = elapsed_time;
    amrex::Real min_time = elapsed_time;

    // performing a reduction over all the processors to track the slowest and
    // fastest MPI rank
    const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
    amrex::ParallelDescriptor::ReduceRealMax(max_time, IOProc);
    amrex::ParallelDescriptor::ReduceRealMin(min_time, IOProc);

    amrex::Print() << "Max compute time (Slowest Rank): " << max_time << " s\n"
                   << "Min compute time (Fastest Rank): " << min_time << " s\n"
                   << "Time spread (Load Imbalance)   : " << (max_time - min_time) << " s\n";
}