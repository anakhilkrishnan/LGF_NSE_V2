#ifndef INTERFACEBENCH_H_
#define INTERFACEBENCH_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <limits>
#include <memory>
#include <string>

#include <InterfaceConditions.H>
#include <InterfaceGeometry.H>
#include <SharpInterfaceConfig.H>
#include <SharpInterfacePoisson.H>
#include <VolumeSolver.H>

/**
 * SHARP-INTERFACE BENCH (simulate_interface = yes)
 *
 * Exterior Poisson problems around holes with known exact solutions (InterfaceConditions.H),
 * each run on the grids interface.n_cells over the domain interface.domain_lo ... domain_hi, so
 * that every error comes with its observed order of convergence. Per case and grid:
 *
 *   1. psi, the exact signed distance of every interface, on the layout (ghost cells included);
 *   2. the interface geometry (InterfaceGeometry.H), checked against the exact interface:
 *        crossings and markers on the surface   |psi_exact(x)|
 *        normals                                |n - n_exact|
 *        curvature                              |kappa - kappa_exact|, |K_dd - K_dd,exact|
 *        markers                                spacing, and fewer than the exterior irregular nodes
 *      (the exact normal and curvature are finite differences of the exact psi, so any SDF works)
 *   3. the solve (SharpInterfacePoisson.H) with interface.volume_solver behind it, checked
 *      against the exact solution:
 *        lgf    the free-space LGF of lgf.solver: the real thing
 *        mlmg   AMReX's MLMG on the bench's box, with the exact solution on its faces: no far
 *               field, so it checks the interface code apart from the LGF (and from the 2D
 *               far-field constant, which it does not need)
 *        phi        max |phi - phi_exact| over the nodes outside every hole
 *        sigma      |sigma - sigma_exact| over the markers, max and rms, where sigma has a
 *                   closed form
 *        c          |c - c_exact|, the 2D far-field constant, when the solve finds it
 *        dphi/dn    |dphi/dn - exact| on the exterior side, rms and max, over the crossings whose
 *                   arm is as close to the normal as every surface point has one (|n_d| >= 1/sqrt(d)):
 *                   the surface flux, exact for every case and every hole shape
 *      and GMRES must converge.
 *
 * PASS: for every error, the order fitted over all grids or the order between the two finest grids
 * reaches interface.min_order (the fit rides out where the interface cuts each lattice, the finest
 * pair a coarsest grid that does not yet resolve the holes); the curvature, which the corrections
 * weigh by delta^2 / h^2 ~ h, needs one order less; GMRES converges on every grid; markers keep
 * their spacing. With a single grid only the sanity checks apply. Expect 4 (positions), 3 (normals) and 2 (curvature) with the cubic interpolant of psi,
 * and 2 for phi and sigma.
 *
 * dphi/dn is judged by its rms; its max need only converge at one order less. On the perturbed
 * bodies the max sits in the concave troughs of the most curved one and settles late (2D, orders
 * 1.7 then 2.2 on 256/512/1024, with the rms at 2.0 throughout); on the spheres it is 2.2 to 2.7.
 *
 * sigma is checked in both its max and its rms over the markers. With the quadratic trace
 * (interface.trace_points = 3) the max converges more slowly where sigma varies along the
 * interface (2D cos(theta) data: max order 1.5 to 1.75, rms 2.0, to 1024^2): its error is rough
 * from marker to marker. The cubic trace, the default, removes that.
 */

// one bench case: which problem, and what it is there to test
struct InterfaceTestCase
{
    std::string name;
    InterfaceCase id;
    std::string description;
    int min_cells = 0;    // coarser grids are skipped: the bodies would sit closer than the solve allows
};

// every input of an interface bench run (prefix "interface.", read once)
struct InterfaceBenchConfig
{
    amrex::Vector<std::string> case_names;
    amrex::Vector<int> n_cells;
    amrex::Array<amrex::Real, AMREX_SPACEDIM> domain_lo{};
    amrex::Array<amrex::Real, AMREX_SPACEDIM> domain_hi{};
    int max_grid_size = 16;

    amrex::Real min_order = 1.8;
    std::string volume_solver = "lgf";    // lgf | mlmg
    int n_lookup = 32;

    // plotfiles of f, phi, phi_exact, the error, the hole mask and psi (largest over the holes), with
    // two VTK point files beside each: the markers with sigma, the crossings with dphi/dn
    bool write_plot = false;
    std::string plot_prefix = "./Results/plt_interface";

    SharpInterfaceConfig solver_config;
};

// what one (case, grid) measured
struct InterfaceResult
{
    std::string case_name;
    int n_cell = 0;
    int n_crossing = 0;
    int n_marker = 0;
    amrex::Long n_exterior_irregular = 0;

    amrex::Real crossing_error = 0.0;     // max |psi_exact(x*)|
    amrex::Real marker_error = 0.0;       // max |psi_exact(marker)|
    amrex::Real normal_error = 0.0;       // max |n - n_exact| over crossings and markers
    amrex::Real curvature_error = 0.0;    // max |kappa - kappa_exact| and |K_dd - K_dd,exact| over crossings
    amrex::Array<amrex::Real, 3> marker_spacing{};

    amrex::Real phi_error = 0.0;          // max |phi - phi_exact| outside the holes
    amrex::Real density_error = std::numeric_limits<amrex::Real>::quiet_NaN();    // max |sigma - sigma_exact|
    amrex::Real density_rms = std::numeric_limits<amrex::Real>::quiet_NaN();      // rms of the same
    amrex::Real constant_error = std::numeric_limits<amrex::Real>::quiet_NaN();   // |c - c_exact|
    amrex::Real flux_error = std::numeric_limits<amrex::Real>::quiet_NaN();       // max |dphi/dn - exact| at crossings
    amrex::Real flux_rms = std::numeric_limits<amrex::Real>::quiet_NaN();         // rms of the same
    int n_iteration = 0;
    int gmres_status = -1;
    amrex::Real t_setup = 0.0;            // geometry and solver construction
    amrex::Real t_solve = 0.0;
};

// the cases
amrex::Vector<InterfaceTestCase> interfaceCatalogue();
amrex::Vector<InterfaceTestCase> loadInterfaceSuite(const amrex::Vector<std::string>& names);

// the run; returns the number of failed cases
int runInterfaceBench();
InterfaceBenchConfig readInterfaceBenchConfig();

// psi of every interface of the case at the cell centres of psi, ghost cells included
void fillLevelSet(amrex::MultiFab& psi, const amrex::Geometry& geom, InterfaceCase interface_case);

// f of the case at the cell centres of source (valid cells)
void fillInterfaceSource(amrex::MultiFab& source, const amrex::Geometry& geom, InterfaceCase interface_case);

// phi_exact of the case at the cell centres of phi_exact (valid cells)
void fillExactSolution(amrex::MultiFab& phi_exact, const amrex::Geometry& geom, InterfaceCase interface_case);

// phi_exact on the domain faces, in the ghost cells outside the domain (MLMG's Dirichlet data)
void fillFaceValues(amrex::MultiFab& face_values, const amrex::Geometry& geom, InterfaceCase interface_case);

// the volume solver named by interface.volume_solver, on the layout of geom and ba
std::unique_ptr<VolumeSolver> makeBenchVolumeSolver(const InterfaceBenchConfig& config, const amrex::Geometry& geom,
                                                    const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                                                    InterfaceCase interface_case);

// the geometry against the exact interface
void checkInterfaceGeometry(const InterfaceGeometry& geometry, InterfaceCase interface_case, InterfaceResult& result);

// the solution against the exact one: phi outside the holes, sigma at the markers, c, dphi/dn
void checkInterfaceSolution(const SharpInterfacePoisson& poisson, const amrex::MultiFab& phi,
                            const amrex::MultiFab& phi_exact, InterfaceCase interface_case, InterfaceResult& result);

// errors at or below this on the finest grid pass whatever their order: GMRES (interface.gmres_tol
// = 1e-10 of a right-hand side of norm ~10 to 1000) leaves about this much behind (the 2D far-field
// constant reaches it with the cubic trace)
inline constexpr amrex::Real ERROR_FLOOR = 1.0e-8;

// one error measured on every grid (NaN where it was not), and the order it must converge at
struct ErrorSeries
{
    std::string label;
    amrex::Vector<amrex::Real> errors;
    amrex::Real required_order = 0.0;
};

// log(e_coarse / e_fine) / log(n_fine / n_coarse)
amrex::Real observedOrder(amrex::Real e_coarse, amrex::Real e_fine, int n_coarse, int n_fine);

// the order fitted by least squares to every grid where the error was measured
amrex::Real fittedOrder(const amrex::Vector<amrex::Real>& errors, const amrex::Vector<int>& n_cells);

// n, the extra columns (one row of strings per grid), every error with its order between
// successive grids, then the fitted and finest-pair orders; true when, for each error, either
// meets its requirement
bool printConvergenceTable(const std::string& title, const amrex::Vector<int>& n_cells,
                           const amrex::Vector<std::string>& extra_header,
                           const amrex::Vector<amrex::Vector<std::string>>& extra_rows,
                           const amrex::Vector<ErrorSeries>& series);

#endif
