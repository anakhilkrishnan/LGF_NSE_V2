#include <AMReX_BLProfiler.H>
#include <AMReX_MLMG.H>

#include <cmath>

#include <VolumeSolver.H>

LGFVolumeSolver::LGFVolumeSolver(std::unique_ptr<LGFPoissonSolver> lgf_solver_in, const amrex::Geometry& geom_in)
    : lgf_solver(std::move(lgf_solver_in)),
      geom(geom_in)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lgf_solver != nullptr, "LGFVolumeSolver: no LGF solver given");
}

void LGFVolumeSolver::regridOnto(const amrex::Geometry& new_geom, const amrex::BoxArray& new_ba,
                                 const amrex::DistributionMapping& new_dm)
{
    lgf_solver->regridOnto(new_geom, new_ba, new_dm);
    geom = new_geom;
}

amrex::Real LGFVolumeSolver::farFieldOffset(amrex::Real h)
{
#if (AMREX_SPACEDIM == 2)
    constexpr amrex::Real lattice_constant = 0.2573434264137;   // LGFKernels.H, farField2D
    constexpr amrex::Real two_pi = 6.283185307179586476925;
    return lattice_constant - std::log(h) / two_pi;
#else
    amrex::ignore_unused(h);
    return 0.0;
#endif
}

void LGFVolumeSolver::solve(const amrex::MultiFab& source, amrex::MultiFab& target, const amrex::BoxArray& support_ba,
                            bool is_homogeneous)
{
    BL_PROFILE("LGFVolumeSolver::solve()");
    amrex::ignore_unused(is_homogeneous);

    lgf_solver->solvePoisson(source, target, support_ba);

#if (AMREX_SPACEDIM == 2)
    const amrex::Real h = geom.CellSize(0);
    const amrex::Real charge = h * h * source.sum(0);
    target.plus(-charge * farFieldOffset(h), 0, 1, target.nGrow());
#endif
}

MLMGVolumeSolver::MLMGVolumeSolver(const amrex::Geometry& geom_in, const amrex::MultiFab& boundary_values_in,
                                   amrex::Real tol_rel_in)
    : geom(geom_in),
      tol_rel(tol_rel_in)
{
    const amrex::BoxArray& ba = boundary_values_in.boxArray();
    const amrex::DistributionMapping& dm = boundary_values_in.DistributionMap();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ba.contains(geom.Domain(), true) && boundary_values_in.nGrow() >= 1,
        "MLMGVolumeSolver: the layout must cover the whole domain, and the boundary values need a ghost cell");

    boundary_values.define(ba, dm, 1, 1);
    amrex::MultiFab::Copy(boundary_values, boundary_values_in, 0, 0, 1, 1);
    zero_values.define(ba, dm, 1, 1);
    zero_values.setVal(0.0);

    poisson_operator = std::make_unique<amrex::MLPoisson>(amrex::Vector<amrex::Geometry>{geom},
                                                          amrex::Vector<amrex::BoxArray>{ba},
                                                          amrex::Vector<amrex::DistributionMapping>{dm});
    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> dirichlet;
    dirichlet.fill(amrex::LinOpBCType::Dirichlet);
    poisson_operator->setDomainBC(dirichlet, dirichlet);
}

void MLMGVolumeSolver::solve(const amrex::MultiFab& source, amrex::MultiFab& target, const amrex::BoxArray& support_ba,
                             bool is_homogeneous)
{
    BL_PROFILE("MLMGVolumeSolver::solve()");
    amrex::ignore_unused(support_ba);

    poisson_operator->setLevelBC(0, is_homogeneous ? &zero_values : &boundary_values);

    target.setVal(0.0);
    amrex::MLMG mlmg(*poisson_operator);
    mlmg.setVerbose(0);
    mlmg.solve({&target}, {&source}, tol_rel, 0.0);

    target.FillBoundary(geom.periodicity());
}
