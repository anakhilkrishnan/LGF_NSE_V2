#ifndef SOLVERCONFIG_H_
#define SOLVERCONFIG_H_

#include <LgfNseOmp.H> // provides LGF_NSE_OMP_MFITER and LGF_NSE_OMP_HOST to every file that includes this

#include <AMReX_ParmParse.H>
#include <AMReX_Array.H>
#include <string>

struct SolverConfig
{
    // refinement parameters
    int refine_ratio;
    amrex::IntVect n_cell;
    amrex::Real set_dt;

    // grid parameters
    // initial coarse search grid parameters
    int search_to_fine_refine_ratio;
    amrex::IntVect n_cell_search;
    amrex::IntVect max_grid_size_search;

    // base grid parameters
    amrex::IntVect n_cell_base;
    amrex::IntVect max_grid_size;
    int n_ghost;
    int n_ghost_max;
    int n_IF = 4;
    int n_comp = 1;
    int regrid_int = 5;
    int n_buffer_box = 2;
    int n_shed_box = 1;
    amrex::RealVect dom_lo, dom_hi;

    // time stepping parameters
    int max_steps;
    amrex::Real t_start, t_stop;
    amrex::Real set_dt_base, cfl;

    // physical parameters
    amrex::Real invRe;
    amrex::Real supp_tag_eps;
    amrex::Real int_fact_eps;

    // LGF kernel parameters
    int n_lookup;

    // interface tracking; the interfaces themselves are the active case in InitialSDF.H
    bool track_interface = false;
    std::string interface_scheme = "WENO5";   // WENO5 or HOUC5
    amrex::Real interface_psi_far = 0.0;      // clip magnitude of psi (physical units)
    int interface_reinit_int = 0;             // closest-point reinitialization every N steps (0: not on an interval)
    amrex::Real interface_reinit_drift = 0.0; // ... or when ||grad psi| - 1| next to the interface exceeds this (0: off)
    int interface_reinit_degree = 3;          // its interpolant: 3 (tricubic, 4^3 cells) or 5 (triquintic, 6^3)

    // static immersed bodies, the active case in ImmersedBodies.H, felt through the projection
    // (BodyProjection.H); interface.* inputs tune its sharp-interface solve (SharpInterfaceConfig.H)
    bool immersed_body = false;
    std::string immersed_body_bc = "no_penetration";   // no_penetration or zero_gradient
    // a check, not a run: after the initial projection, this many velocity refreshes, each put
    // back onto the bodies, with no time step between; reports and stops (0: off)
    int body_refresh_check = 0;

    void readInputs()
    {
        amrex::ParmParse pp;
        pp.get("refine_ratio", refine_ratio);

        pp.get("search_to_fine_refine_ratio", search_to_fine_refine_ratio);

        pp.getarr("n_cell_base", n_cell_base);
        pp.getarr("max_grid_size", max_grid_size);
        pp.get("n_ghost", n_ghost);
        pp.get("n_ghost_max", n_ghost_max);
        pp.query("n_IF", n_IF);
        pp.query("n_comp", n_comp);
        pp.query("regrid_int", regrid_int);
        pp.query("n_buffer_box", n_buffer_box);
        pp.query("n_shed_box", n_shed_box);
        pp.getarr("search_domain_lo", dom_lo);
        pp.getarr("search_domain_hi", dom_hi);

        pp.get("max_steps", max_steps);
        pp.get("t_start", t_start);
        pp.get("t_stop", t_stop);
        pp.get("set_dt_base", set_dt_base);
        pp.get("cfl", cfl);  

        pp.get("invRe", invRe);
        pp.get("support_threshold", supp_tag_eps);
        pp.get("int_fact_threshold", int_fact_eps);

        pp.get("n_lookup", n_lookup);

        pp.query("track_interface", track_interface);
        if (track_interface)
        {
            pp.query("interface_scheme", interface_scheme);
            pp.get("interface_psi_far", interface_psi_far);
            pp.query("interface_reinit_int", interface_reinit_int);
            pp.query("interface_reinit_drift", interface_reinit_drift);
            pp.query("interface_reinit_degree", interface_reinit_degree);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(interface_scheme == "WENO5" || interface_scheme == "HOUC5",
                "inputs: interface_scheme must be WENO5 or HOUC5");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(interface_reinit_int >= 0 && interface_reinit_drift >= 0.0,
                "inputs: interface_reinit_int and interface_reinit_drift must be >= 0");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(interface_reinit_degree == 3 || interface_reinit_degree == 5,
                "inputs: interface_reinit_degree must be 3 or 5");
        }

        pp.query("immersed_body", immersed_body);
        if (immersed_body)
        {
            pp.query("immersed_body_bc", immersed_body_bc);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(immersed_body_bc == "no_penetration" || immersed_body_bc == "zero_gradient",
                "inputs: immersed_body_bc must be no_penetration or zero_gradient");
            pp.query("body_refresh_check", body_refresh_check);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(body_refresh_check >= 0, "inputs: body_refresh_check must not be negative");
        }

        // refine_ratio related checks
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(refine_ratio >= 1, "refine_ratio < 1");

        // set actual grid parameters
        n_cell = n_cell_base * refine_ratio;
        set_dt = set_dt_base / refine_ratio;
        if (pp.contains("n_cell")) {
            amrex::IntVect nc; pp.getarr("n_cell", nc);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nc == n_cell, "inputs: n_cell != n_cell_base * refine_ratio");
        }
        if (pp.contains("set_dt")) {
            amrex::Real dt_in; pp.get("set_dt", dt_in);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(dt_in - set_dt) <= 1e-12 * set_dt,
                "inputs: set_dt != set_dt_base / refine_ratio");
        }
        max_steps *= refine_ratio;
        
        // compute search grid parameters
        n_cell_search = n_cell / search_to_fine_refine_ratio;
        max_grid_size_search = max_grid_size / search_to_fine_refine_ratio;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(n_cell_search * search_to_fine_refine_ratio == n_cell, "Search space refinement doesn't divide n_cell nicely!");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_grid_size_search * search_to_fine_refine_ratio == max_grid_size, "Search space refinement doesn't divide max_grid_size nicely!");

        // print out final grid
        amrex::Print() << "Resolution: refine_ratio " << refine_ratio
               << " | n_cell " << n_cell << " (base " << n_cell_base << ")"
               << " | n_cell_search " << n_cell_search
               << " | dt " << set_dt << " (base " << set_dt_base << ")\n";
        if (track_interface)
        {
            amrex::Print() << "Interface tracking: " << interface_scheme << " | psi_far " << interface_psi_far
                           << " | reinit every " << interface_reinit_int << " steps (0: off), drift trigger "
                           << interface_reinit_drift << " (0: off), degree " << interface_reinit_degree << "\n";
        }
        if (immersed_body)
        {
            amrex::Print() << "Immersed bodies: the active case in ImmersedBodies.H | wall condition of the projection "
                           << immersed_body_bc << "\n";
        }
    }
};

#endif