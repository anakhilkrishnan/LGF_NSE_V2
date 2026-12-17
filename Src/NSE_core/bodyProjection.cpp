#include <BodyProjection.H>

#include <AMReX_BLProfiler.H>
#include <AMReX_MultiFabUtil.H>

#include <algorithm>
#include <cmath>

#include <ImmersedBodies.H>
#include <LGFSolverFactory.H>
#include <SpatialDiscretization.H>

BodyProjection::BodyProjection(const amrex::Geometry& geom_in, const amrex::BoxArray& ba_in,
                               const amrex::DistributionMapping& dm_in, const SolverConfig& config)
    : wall_condition((config.immersed_body_bc == "zero_gradient") ? BodyWallCondition::zero_gradient
                                                                  : BodyWallCondition::no_penetration),
      n_lookup(config.n_lookup),
      geom(geom_in), ba(ba_in), dm(dm_in)
{
    sharp_config.readInputs();   // interface.* inputs
    build();
}

void BodyProjection::build()
{
    BL_PROFILE("<Setup> BodyProjection::build()");

    // the solve holds references to the geometry and the volume solver: it goes first
    poisson.reset();

    body_psi.define(ba, dm, N_IMMERSED_BODIES, sharp_config.psiGhost());
    fillLevelSet();
    geometry = std::make_unique<InterfaceGeometry>(geom, ba, dm, body_psi, sharp_config);

    if (volume_solver) { volume_solver->regridOnto(geom, ba, dm); }
    else
    {
        volume_solver = std::make_unique<LGFVolumeSolver>(makeLGFPoissonSolver(geom, ba, n_lookup, SHARP_TRACE_GHOST), geom);
    }

    // Neumann surfaces only: in 2D the far-field constant is then given, and the level of dhat
    // does not matter (only G dhat is used)
    poisson = std::make_unique<SharpInterfacePoisson>(*geometry, *volume_solver,
                                                       amrex::Vector<BoundaryType>(N_IMMERSED_BODIES, BoundaryType::neumann));
    poisson->setFarField(0.0, 0.0);
    poisson->setWarmStart(true);
    poisson->setNeumannVelocityRows(true);
    if (static_cast<int>(last_density.size()) == geometry->nMarker()) { poisson->setInitialDensity(last_density); }

    source.define(ba, dm, 1, 1);
    correction.define(ba, dm, 1, 1);
    cell_velocity.define(ba, dm, AMREX_SPACEDIM, SHARP_TRACE_GHOST);
    velocity_component.define(ba, dm, 1, SHARP_TRACE_GHOST);
    fluid_mask.define(ba, dm, 1, 0);
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        gradient[d].define(amrex::convert(ba, amrex::IntVect::TheDimensionVector(d)), dm, 1, 0);
        gradient[d].setVal(0.0);
    }
    source.setVal(0.0);
    correction.setVal(0.0);
    cell_velocity.setVal(0.0);
    velocity_component.setVal(0.0);
    fluid_mask.setVal(1.0);
    amrex::MultiFab::Subtract(fluid_mask, geometry->holeMask(), 0, 0, 1, 0);

    velocity_trace.resize(geometry->nCrossing());
    wall_normal_velocity.resize(geometry->nCrossing());
}

void BodyProjection::regridOnto(const amrex::Geometry& new_geom, const amrex::BoxArray& new_ba,
                                const amrex::DistributionMapping& new_dm)
{
    if (has_solved) { last_density = poisson->densityAtMarkers(); }

    geom = new_geom;
    ba = new_ba;
    dm = new_dm;
    build();
}

void BodyProjection::solveStage(const amrex::MultiFab& div_r, const amrex::BoxArray& supp_ba,
                                const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& r,
                                const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf, amrex::MultiFab& dhat)
{
    BL_PROFILE("BodyProjection::solveStage()");

    restrictToSupport(div_r, supp_ba);
    setWallData(r, uinf);
    poisson->solve(source, dhat);

    last_iterations = poisson->nIteration();
    has_solved = true;
}

void BodyProjection::projectVelocity(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                                     const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf,
                                     amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>* also_corrected)
{
    BL_PROFILE("BodyProjection::projectVelocity()");

    if (wall_condition != BodyWallCondition::no_penetration) { return; }

    // the velocity of a refresh is discretely divergence-free (D C^T = 0), so phi is harmonic
    // outside the bodies and the wall condition alone drives it
    source.setVal(0.0);
    setWallData(vel, uinf);
    poisson->solve(source, correction);

    last_iterations = poisson->nIteration();
    has_solved = true;

    computeGradient(correction);
    correctGradient(gradient);
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        amrex::MultiFab::Subtract(vel[d], gradient[d], 0, 0, 1, 0);
        if (also_corrected != nullptr) { amrex::MultiFab::Subtract((*also_corrected)[d], gradient[d], 0, 0, 1, 0); }
    }
}

void BodyProjection::correctGradient(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& grad)
{
    BL_PROFILE("BodyProjection::correctGradient()");

    // the last solve's answer was built from its sigma and its [f]
    poisson->correctFaceGradient(grad, true, true);
}

WallFlow BodyProjection::measureWallFlow(const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                                         const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf)
{
    BL_PROFILE("BodyProjection::measureWallFlow()");

    computeWallNormalVelocity(vel, uinf);

    // the crossings and their traces are held whole on every rank: no reduction over ranks
    amrex::Vector<amrex::Real> h_wall_normal_velocity(wall_normal_velocity.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, wall_normal_velocity.begin(), wall_normal_velocity.end(),
                     h_wall_normal_velocity.begin());

    WallFlow flow;
    if (h_wall_normal_velocity.empty()) { return flow; }
    for (amrex::Real un : h_wall_normal_velocity)
    {
        flow.max = std::max(flow.max, std::abs(un));
        flow.rms += un * un;
    }
    flow.rms = std::sqrt(flow.rms / static_cast<amrex::Real>(h_wall_normal_velocity.size()));
    return flow;
}

// ---------------------------------------------------------------------------
// the pieces
// ---------------------------------------------------------------------------

void BodyProjection::fillLevelSet()
{
    // psi is known everywhere, so the ghost cells are filled like the valid ones
    const auto problo = geom.ProbLoArray();
    const auto dx = geom.CellSizeArray();

    for (amrex::MFIter mfi(body_psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.fabbox();
        auto const& psi = body_psi.array(mfi);

        amrex::ParallelFor(bx, N_IMMERSED_BODIES, [=] AMREX_GPU_DEVICE (int i, int j, int k, int body) noexcept
        {
            const amrex::Real x = problo[0] + (i + 0.5) * dx[0];
            const amrex::Real y = problo[1] + (j + 0.5) * dx[1];
#if AMREX_SPACEDIM == 3
            const amrex::Real z = problo[2] + (k + 0.5) * dx[2];
#else
            const amrex::Real z = 0.0;
#endif
            psi(i, j, k, body) = immersedBodyLevelSet(body, x, y, z);
        });
    }
}

void BodyProjection::restrictToSupport(const amrex::MultiFab& in, const amrex::BoxArray& supp_ba)
{
    source.setVal(0.0);
    amrex::MultiFab::Copy(source, in, 0, 0, 1, 0);

    for (amrex::MFIter mfi(source); mfi.isValid(); ++mfi)
    {
        for (const amrex::Box& outside : supp_ba.complementIn(mfi.validbox()))
        {
            source[mfi].setVal<amrex::RunOn::Device>(0.0, outside);
        }
    }
    source.FillBoundary(geom.periodicity());
}

void BodyProjection::setWallData(const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                                 const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf)
{
    if (wall_condition == BodyWallCondition::zero_gradient)
    {
        poisson->setBoundaryData([=] AMREX_GPU_DEVICE (const amrex::Real* x, int body) noexcept
        {
            amrex::ignore_unused(x, body);
            return amrex::Real(0.0);
        });
        return;
    }

    computeWallNormalVelocity(vel, uinf);
    poisson->setBoundaryDataAtCrossings(wall_normal_velocity);
}

void BodyProjection::computeWallNormalVelocity(const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                                               const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf)
{
    // u at cell centres. The traces read exterior cells at most trace_points cells from a surface,
    // all inside the layout (InterfaceGeometry checks the margin), so FillBoundary is enough
    amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> face_velocity;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { face_velocity[d] = &vel[d]; }
    amrex::average_face_to_cellcenter(cell_velocity, 0, face_velocity);
    cell_velocity.FillBoundary(geom.periodicity());

    const int n_crossing = geometry->nCrossing();
    const CrossingPoint* crossings = geometry->deviceCrossings();
    amrex::Real* normal_velocity = wall_normal_velocity.dataPtr();
    amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept { normal_velocity[a] = 0.0; });

    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        amrex::MultiFab::Copy(velocity_component, cell_velocity, d, 0, 1, SHARP_TRACE_GHOST);
        poisson->extractTraces(velocity_component, velocity_trace, nullptr);

        const amrex::Real* trace = velocity_trace.dataPtr();
        const amrex::Real uinf_d = uinf[d];
        amrex::ParallelFor(n_crossing, [=] AMREX_GPU_DEVICE (int a) noexcept
        {
            normal_velocity[a] += crossings[a].normal[d] * (trace[a] + uinf_d);
        });
    }
    amrex::Gpu::streamSynchronize();
}

void BodyProjection::computeGradient(const amrex::MultiFab& phi)
{
    const auto invdx = geom.InvCellSizeArray();

    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        for (amrex::MFIter mfi(gradient[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.tilebox();
            auto const& g = gradient[d].array(mfi);
            auto const& p = phi.const_array(mfi);

            if (d == 0) {
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                { g(i, j, k) = discreteGradientC2F<0>(i, j, k, invdx, p); });
            } else if (d == 1) {
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                { g(i, j, k) = discreteGradientC2F<1>(i, j, k, invdx, p); });
            }
#if AMREX_SPACEDIM == 3
            else {
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                { g(i, j, k) = discreteGradientC2F<2>(i, j, k, invdx, p); });
            }
#endif
        }
    }
}
