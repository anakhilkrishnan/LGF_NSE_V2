#ifndef SHARPINTERFACECONFIG_H_
#define SHARPINTERFACECONFIG_H_

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <string>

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
//   interface.trace_points       3 | 4: exterior nodes in the one-sided polynomial along an arm
//                                that reads phi at a crossing (JumpCorrection.H)  default 4
//   interface.fit_weight_power   the marker fit weighs a marker by 1 / distance^power
//                                                                              default 4
//   interface.slope_fit_weight_power   the same, for the slope fit over crossings
//                                                                              default 0
//   interface.gmres_tol          relative tolerance of the solve for sigma     default 1e-10
//   interface.gmres_max_iter     iterations allowed                            default 500
//   interface.gmres_restart      Krylov vectors kept between restarts          default 60
//   interface.gmres_verbose      0 silent, 1 a line per solve, 2 every iteration
//                                                                              default 0
//   interface.row_scale_probes   markers per interface whose diagonal entry sets that
//                                interface's row scale; 0 leaves the rows unscaled
//                                                                              default 4
//   interface.gradient_correction   face | cell: how correctFaceGradient() corrects G phi next to
//                                an interface (SharpInterfacePoisson.H)         default face
struct SharpInterfaceConfig
{
    int levelset_degree = 3;
    amrex::Real marker_spacing = 1.5;
    amrex::Real band_width = 1.0;
    int fit_points = (AMREX_SPACEDIM == 2) ? 7 : 16;
    int slope_fit_points = (AMREX_SPACEDIM == 2) ? 7 : 16;

    // WHY THE FITS ARE WEIGHTED. The unknowns live at the markers, the conditions at the crossings,
    // and the fit Q between them is the only way a marker's sigma is seen. An unweighted fit
    // through several markers averages away patterns on the scale of the marker spacing (sigma
    // alternating from marker to marker): Q, and with it the Galerkin matrix Q^T A, all but
    // annihilates them, its condition number grows like 1e5 already at 100 markers, GMRES stalls,
    // and sigma does not converge although phi does. Weighting by distance^-4 keeps each fit close
    // to interpolating its nearest markers; the condition number then grows like 1/h, as it must
    // for a single-layer (first-kind) operator, and GMRES needs a few dozen iterations
    // the cubic trace (4 points) reads phi at O(h^4) and its slope at O(h^3), the quadratic one
    // order less of each. Both converge at second order; the cubic cuts the error several times on
    // coarse grids (3D, 64^3: phi 3.7e-3 -> 8.6e-4 for cos(theta) Neumann data), and needs holes
    // four cells apart instead of three
    int trace_points = 4;

    amrex::Real fit_weight_power = 4.0;

    // the slope fit is the opposite case: it differentiates a trace that is smooth along the
    // surface, and its errors enter the Neumann rows directly, so it should smooth. Unweighted it
    // gives clean second order to 1024^2; with the marker fit's weights it differentiated between
    // crossings that nearly coincide where the interface grazes a node, and sigma spiked there
    amrex::Real slope_fit_weight_power = 0.0;

    // the Galerkin system is of the first kind: its residual underestimates the error in sigma by
    // a factor ~ 1/h, so the tolerance must sit well below the discretization error (1e-6 leaves
    // phi stuck near 1e-5 on a 256^2 grid)
    amrex::Real gmres_tol = 1.0e-10;
    int gmres_max_iter = 500;
    int gmres_restart = 60;
    int gmres_verbose = 0;

    // WHY THE ROWS ARE SCALED. Dirichlet rows test a first-kind operator (single layer: entries
    // ~ h, negative definite), Neumann rows a second-kind one (entries ~ 1, positive definite).
    // With both in one system the spectrum straddles zero and spans an extra factor 1/h, and
    // GMRES slows threefold (two holes, 128^2: 160 iterations). Each interface's rows are scaled
    // by the reciprocal of its mean diagonal entry, sampled at a few markers (one homogeneous
    // volume solve each, once per geometry): both blocks then sit on the positive side at the
    // same scale, and the iterations return to what one hole needs (48)
    int row_scale_probes = 4;

    // WHY THERE ARE TWO GRADIENT CORRECTIONS. A face whose arm crosses an interface takes the
    // gradient of the exterior solution: the interior node's value is replaced by the exterior
    // solution's Taylor extension to it, its ghost value. "face" does this on the crossing face
    // only; the interior node's other faces keep its own value, so the corrected gradient is not
    // the gradient of any cell field and has a curl, (shift of one interior node - shift of its
    // neighbour) / h^2 on the node between two crossing faces. The shift ~ sigma times the node's
    // distance from the crossing, which jumps with the cut from row to row: a sawtooth of size
    // sigma / h along the surface. "cell" gives each interior node next to an interface one ghost
    // value (the mean over its arms) and adds the gradient of that cell field on every face: no
    // curl at all, the same correction on every crossing face whose interior node ends one arm,
    // and the mean where it ends two or more (D of the corrected gradient on the exterior nodes
    // next to such a node is then off by their spread / h^2). Faces between two interior nodes
    // change too; nothing on the exterior side reads them. In a flow the curl of "face" is
    // vorticity that each projection writes into the fluid next to the wall (BodyProjection.H)
    std::string gradient_correction = "face";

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
        pp.query("trace_points", trace_points);
        pp.query("fit_weight_power", fit_weight_power);
        pp.query("slope_fit_weight_power", slope_fit_weight_power);
        pp.query("gmres_tol", gmres_tol);
        pp.query("gmres_max_iter", gmres_max_iter);
        pp.query("gmres_restart", gmres_restart);
        pp.query("gmres_verbose", gmres_verbose);
        pp.query("row_scale_probes", row_scale_probes);
        pp.query("gradient_correction", gradient_correction);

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
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(row_scale_probes >= 0, "inputs: interface.row_scale_probes must not be negative");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(trace_points == 3 || trace_points == 4, "inputs: interface.trace_points must be 3 or 4");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gradient_correction == "face" || gradient_correction == "cell",
            "inputs: interface.gradient_correction must be face or cell");
    }
};

#endif
