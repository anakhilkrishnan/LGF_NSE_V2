#ifndef VOLUMESOLVER_H_
#define VOLUMESOLVER_H_

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MLPoisson.H>

#include <memory>
#include <string>

#include <LGFPoissonSolver.H>

/**
 * THE VOLUME SOLVE BEHIND THE SHARP-INTERFACE SOLVE
 *
 * The sharp-interface solve (SharpInterfacePoisson.H) never touches the interior of the lattice
 * itself: it corrects the source next to the interfaces and hands L_h u = source to a volume
 * solver, twice for the answer and once per GMRES iteration. Whatever solves L_h u = source on
 * the layout can sit here; the jump corrections do not care, which is what lets the same
 * interface code be checked against more than one volume solver.
 *
 * CONTRACT
 *
 *   - source and target are cell centred, on the layout the solver was built for; the source has
 *     at least one filled ghost cell, and support_ba (cell centred) names boxes holding all of it.
 *   - on return target is filled on its valid cells and on every ghost cell the layout covers.
 *   - is_homogeneous: the operator alone, without whatever outer data the solver adds (box
 *     boundary values for a bounded solve); GMRES applies the operator this way. The free-space
 *     solve has no outer data, so it ignores the flag.
 *   - hasFreeConstant(): the answer carries an additive constant that the solver cannot fix and
 *     the interface solve must close. Only the 2D free-space solve: its far field is
 *     Q ln(r) / (2 pi) + c, and c is not the solver's to choose.
 */
class VolumeSolver
{
    public:

        virtual ~VolumeSolver() = default;

        virtual void solve(const amrex::MultiFab& source, amrex::MultiFab& target, const amrex::BoxArray& support_ba,
                           bool is_homogeneous) = 0;

        virtual bool hasFreeConstant() const = 0;

        virtual std::string name() const = 0;
};

/**
 * The free-space LGF solve of LGF_core, u = h^2 G * f.
 *
 * In 2D the lattice Green's function grows like ln|n| / (2 pi) + C (C = 0.2573434264137, as in
 * LGFKernels.H's farField2D), so the LGF answer to a source of total charge Q = h^2 sum f is, far
 * away, Q ln(r) / (2 pi) + Q kappa_h with kappa_h = C - ln(h) / (2 pi). That offset is removed
 * here: the answer is the one whose far field has no constant, and the constant c of the problem
 * is added by the interface solve (hasFreeConstant()).
 */
class LGFVolumeSolver : public VolumeSolver
{
    private:

        std::unique_ptr<LGFPoissonSolver> lgf_solver;
        amrex::Geometry geom;

    public:

        LGFVolumeSolver(std::unique_ptr<LGFPoissonSolver> lgf_solver_in, const amrex::Geometry& geom_in);

        // onto a new layout of the same lattice (the LGF solver keeps what it can)
        void regridOnto(const amrex::Geometry& new_geom, const amrex::BoxArray& new_ba, const amrex::DistributionMapping& new_dm);

        void solve(const amrex::MultiFab& source, amrex::MultiFab& target, const amrex::BoxArray& support_ba,
                   bool is_homogeneous) override;

        bool hasFreeConstant() const override { return AMREX_SPACEDIM == 2; }

        std::string name() const override { return "lgf"; }

        // the 2D far-field offset per unit charge, C - ln(h) / (2 pi); zero in 3D
        static amrex::Real farFieldOffset(amrex::Real h);
};

/**
 * A bounded solve with AMReX's MLMG (MLPoisson): L_h u = f on a layout covering the whole
 * domain, u given on the domain faces. Not free space, so it says nothing about the far field;
 * it is here to check the interface code on its own. Given the exact solution on the faces, the
 * sharp-interface solve must converge to the same phi and sigma as with the LGF.
 *
 * boundary_values holds the Dirichlet data in its ghost cells, at the face centres (MLMG's
 * convention for cell-centred Dirichlet data); the homogeneous solve uses zero instead.
 */
class MLMGVolumeSolver : public VolumeSolver
{
    private:

        amrex::Geometry geom;
        amrex::MultiFab boundary_values;
        amrex::MultiFab zero_values;
        std::unique_ptr<amrex::MLPoisson> poisson_operator;
        amrex::Real tol_rel = 1.0e-12;

    public:

        MLMGVolumeSolver(const amrex::Geometry& geom_in, const amrex::MultiFab& boundary_values_in,
                         amrex::Real tol_rel_in = 1.0e-12);

        void solve(const amrex::MultiFab& source, amrex::MultiFab& target, const amrex::BoxArray& support_ba,
                   bool is_homogeneous) override;

        bool hasFreeConstant() const override { return false; }

        std::string name() const override { return "mlmg"; }
};

#endif
