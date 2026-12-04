#ifndef SHARPINTERFACECONFIG_H_
#define SHARPINTERFACECONFIG_H_

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <cmath>

// settings of the sharp-interface solve, read from the inputs with prefix "interface."
//
//   interface.levelset_degree    3 | 5: the interpolant of psi is degree 3 (4^d cells) or 5 (6^d)
//                                                                              default 3
//   interface.marker_spacing     least distance between markers, in cells      default 1.5
//   interface.band_width         nodes with |psi| below this many cells seed marker candidates
//                                                                              default 1.0
//   interface.fit_points         markers in the fit of sigma at a crossing     default 7 (2D), 16 (3D)
//   interface.slope_fit_points   crossings in the fit of a trace's tangential derivative
//                                                                              default 7 (2D), 16 (3D)
//   interface.gmres_tol          relative tolerance of the solve for sigma     default 1e-6
//   interface.gmres_max_iter     iterations allowed                            default 500
//   interface.gmres_restart      Krylov vectors kept between restarts          default 60
//   interface.gmres_verbose      0 silent, 1 a line per solve, 2 every iteration
//                                                                              default 0
struct SharpInterfaceConfig
{
    int levelset_degree = 3;
    amrex::Real marker_spacing = 1.5;
    amrex::Real band_width = 1.0;
    int fit_points = (AMREX_SPACEDIM == 2) ? 7 : 16;
    int slope_fit_points = (AMREX_SPACEDIM == 2) ? 7 : 16;

    amrex::Real gmres_tol = 1.0e-6;
    int gmres_max_iter = 500;
    int gmres_restart = 60;
    int gmres_verbose = 0;

    // ghost cells psi must carry: a band node's closest-point iterates stay within closestPointReach()
    // of it, and the interpolant there reads levelset_degree / 2 + 1 cells beyond its own cell
    amrex::Real closestPointReach() const { return band_width + 1.0; }
    int psiGhost() const { return static_cast<int>(std::ceil(closestPointReach())) + levelset_degree / 2 + 2; }

    void readInputs()
    {
        amrex::ParmParse pp("interface");
        pp.query("levelset_degree", levelset_degree);
        pp.query("marker_spacing", marker_spacing);
        pp.query("band_width", band_width);
        pp.query("fit_points", fit_points);
        pp.query("slope_fit_points", slope_fit_points);
        pp.query("gmres_tol", gmres_tol);
        pp.query("gmres_max_iter", gmres_max_iter);
        pp.query("gmres_restart", gmres_restart);
        pp.query("gmres_verbose", gmres_verbose);

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(levelset_degree == 3 || levelset_degree == 5,
            "inputs: interface.levelset_degree must be 3 or 5");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(marker_spacing >= 1.0,
            "inputs: interface.marker_spacing below one cell leaves more markers than exterior irregular nodes");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(band_width > 0.0 && band_width <= 2.0,
            "inputs: interface.band_width must be in (0, 2] cells");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fit_points >= 2 * AMREX_SPACEDIM && slope_fit_points >= 2 * AMREX_SPACEDIM,
            "inputs: interface.fit_points and interface.slope_fit_points are too few for a quadratic fit");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gmres_tol > 0.0 && gmres_max_iter > 0 && gmres_restart > 0,
            "inputs: interface.gmres_tol, gmres_max_iter and gmres_restart must be positive");
    }
};

#endif
