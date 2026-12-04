#include <AMReX_BLProfiler.H>

#include <cmath>

#include <VolumeSolver.H>

LGFVolumeSolver::LGFVolumeSolver(std::unique_ptr<LGFPoissonSolver> lgf_solver_in, const amrex::Geometry& geom_in)
    : lgf_solver(std::move(lgf_solver_in)),
      geom(geom_in)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lgf_solver != nullptr, "LGFVolumeSolver: no LGF solver given");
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
