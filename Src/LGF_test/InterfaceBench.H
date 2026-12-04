#ifndef INTERFACEBENCH_H_
#define INTERFACEBENCH_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <string>

#include <InterfaceConditions.H>
#include <InterfaceGeometry.H>
#include <SharpInterfaceConfig.H>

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
 *
 * PASS: every error converges at interface.min_order or better between successive grids, except
 * the curvature, which the corrections weigh by delta^2 / h^2 ~ h and so needs one order less
 * (with a single grid, only the sanity checks of InterfaceGeometry apply). With the cubic
 * interpolant of psi expect 4 (positions), 3 (normals) and 2 (curvature).
 */

// one bench case: which problem, and what it is there to test
struct InterfaceTestCase
{
    std::string name;
    InterfaceCase id;
    std::string description;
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
};

// the cases
amrex::Vector<InterfaceTestCase> interfaceCatalogue();
amrex::Vector<InterfaceTestCase> loadInterfaceSuite(const amrex::Vector<std::string>& names);

// the run; returns the number of failed cases
int runInterfaceBench();
InterfaceBenchConfig readInterfaceBenchConfig();

// psi of every interface of the case at the cell centres of psi, ghost cells included
void fillLevelSet(amrex::MultiFab& psi, const amrex::Geometry& geom, InterfaceCase interface_case);

// the geometry against the exact interface
void checkInterfaceGeometry(const InterfaceGeometry& geometry, InterfaceCase interface_case, InterfaceResult& result);

// log(e_coarse / e_fine) / log(n_fine / n_coarse)
amrex::Real observedOrder(amrex::Real e_coarse, amrex::Real e_fine, int n_coarse, int n_fine);

#endif
