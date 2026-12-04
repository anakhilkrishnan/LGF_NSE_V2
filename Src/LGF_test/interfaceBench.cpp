#include <AMReX_BLProfiler.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <iomanip>
#include <sstream>

#include <InterfaceBench.H>
#include <LevelSetSampling.H>

amrex::Vector<InterfaceTestCase> interfaceCatalogue()
{
    return {
        {"dirichlet_constant", InterfaceCase::dirichlet_constant, "phi = 1 on a circle (sphere), f = 0: the capacitor"}
    };
}

amrex::Vector<InterfaceTestCase> loadInterfaceSuite(const amrex::Vector<std::string>& names)
{
    const amrex::Vector<InterfaceTestCase> catalogue = interfaceCatalogue();
    if (names.size() == 1 && names[0] == "all") { return catalogue; }

    amrex::Vector<InterfaceTestCase> suite;
    for (const std::string& name : names)
    {
        bool is_found = false;
        for (const InterfaceTestCase& test_case : catalogue)
        {
            if (test_case.name == name) { suite.push_back(test_case); is_found = true; }
        }
        if (!is_found)
        {
            std::string known;
            for (const InterfaceTestCase& test_case : catalogue) { known += " " + test_case.name; }
            amrex::Abort("interface.cases: unknown case '" + name + "'; known cases are" + known + ", or all");
        }
    }
    return suite;
}

InterfaceBenchConfig readInterfaceBenchConfig()
{
    InterfaceBenchConfig config;
    amrex::ParmParse pp("interface");

    config.case_names = {"dirichlet_constant"};
    pp.queryarr("cases", config.case_names);

    config.n_cells = {64, 128, 256};
    pp.queryarr("n_cells", config.n_cells);

    for (int d = 0; d < AMREX_SPACEDIM; ++d) { config.domain_lo[d] = -1.0; config.domain_hi[d] = 1.0; }
    pp.query("domain_lo", config.domain_lo);
    pp.query("domain_hi", config.domain_hi);

    // the bench's own max_grid_size falls back to the suite's
    amrex::ParmParse pp_top;
    pp_top.query("max_grid_size", config.max_grid_size);
    pp.query("max_grid_size", config.max_grid_size);

    pp.query("min_order", config.min_order);

    config.solver_config.readInputs();

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!config.n_cells.empty(), "interface.n_cells needs at least one grid");
    for (int d = 1; d < AMREX_SPACEDIM; ++d)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs((config.domain_hi[d] - config.domain_lo[d])
                                                  - (config.domain_hi[0] - config.domain_lo[0])) < 1.0e-12,
            "interface.domain_lo/hi must span a cube: the lattice has one spacing");
    }

    return config;
}

void fillLevelSet(amrex::MultiFab& psi, const amrex::Geometry& geom, InterfaceCase interface_case)
{
    const auto problo = geom.ProbLoArray();
    const auto dx = geom.CellSizeArray();
    const int n_comp = psi.nComp();

    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const auto psi_arr = psi.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real x = problo[0] + (i + 0.5) * dx[0];
            const amrex::Real y = problo[1] + (j + 0.5) * dx[1];
#if (AMREX_SPACEDIM == 3)
            const amrex::Real z = problo[2] + (k + 0.5) * dx[2];
#else
            const amrex::Real z = 0.0;
#endif
            for (int c = 0; c < n_comp; ++c) { psi_arr(i, j, k, c) = interfaceSDF(interface_case, c, x, y, z); }
        });
    }
}

namespace
{
    // psi of interface id, its gradient and Hessian, by central differences of the exact SDF
    LevelSetSample exactLevelSetSample(InterfaceCase interface_case, int id, const amrex::Real* p)
    {
        auto psi_at = [&] (const amrex::Real* x)
        {
#if (AMREX_SPACEDIM == 2)
            return interfaceSDF(interface_case, id, x[0], x[1], 0.0);
#else
            return interfaceSDF(interface_case, id, x[0], x[1], x[2]);
#endif
        };
        auto shifted = [&] (int a, amrex::Real sa, int b, amrex::Real sb)
        {
            amrex::Real x[AMREX_SPACEDIM];
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { x[d] = p[d]; }
            x[a] += sa;
            x[b] += sb;
            return psi_at(x);
        };

        // steps balancing truncation (step^2) against round-off (eps / step^order)
        constexpr amrex::Real eps_g = 1.0e-5;
        constexpr amrex::Real eps_h = 1.0e-4;

        LevelSetSample f;
        f.v = psi_at(p);
        for (int a = 0; a < AMREX_SPACEDIM; ++a)
        {
            f.g[a] = (shifted(a, eps_g, a, 0.0) - shifted(a, -eps_g, a, 0.0)) / (2.0 * eps_g);
        }

        int q = 0;
        for (int a = 0; a < AMREX_SPACEDIM; ++a, ++q)
        {
            f.h[q] = (shifted(a, eps_h, a, 0.0) - 2.0 * f.v + shifted(a, -eps_h, a, 0.0)) / (eps_h * eps_h);
        }
        for (int a = 0; a < AMREX_SPACEDIM; ++a)
        {
            for (int b = a + 1; b < AMREX_SPACEDIM; ++b, ++q)
            {
                f.h[q] = (shifted(a, eps_h, b, eps_h) - shifted(a, eps_h, b, -eps_h)
                          - shifted(a, -eps_h, b, eps_h) + shifted(a, -eps_h, b, -eps_h)) / (4.0 * eps_h * eps_h);
            }
        }
        return f;
    }

    amrex::Real normalDistance(const amrex::Real* n, const amrex::Real* n_exact)
    {
        amrex::Real r2 = 0.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { r2 += (n[d] - n_exact[d]) * (n[d] - n_exact[d]); }
        return std::sqrt(r2);
    }

    std::string formatCell(amrex::Real value, int width, bool is_order = false)
    {
        std::ostringstream cell;
        cell << std::setw(width);
        if (!std::isfinite(value)) { cell << "-"; }
        else if (is_order) { cell << std::fixed << std::setprecision(2) << value; }
        else { cell << std::scientific << std::setprecision(2) << value; }
        return cell.str();
    }

    // one case on one grid
    InterfaceResult runInterfaceCase(const InterfaceTestCase& test_case, const InterfaceBenchConfig& config, int n_cell)
    {
        BL_PROFILE("<Compute> runInterfaceCase()");

        amrex::Box domain(amrex::IntVect(0), amrex::IntVect(n_cell - 1));
        amrex::RealBox real_box(config.domain_lo, config.domain_hi);
        amrex::Array<int, AMREX_SPACEDIM> is_periodic{};
        amrex::Geometry geom(domain, real_box, amrex::CoordSys::cartesian, is_periodic);

        amrex::BoxArray ba(domain);
        ba.maxSize(config.max_grid_size);
        amrex::DistributionMapping dm(ba);

        const int n_interface = interfaceCount(test_case.id);
        amrex::MultiFab psi(ba, dm, n_interface, config.solver_config.psiGhost());
        fillLevelSet(psi, geom, test_case.id);

        const InterfaceGeometry geometry(geom, ba, dm, psi, config.solver_config);
        geometry.printSummary();

        InterfaceResult result;
        result.case_name = test_case.name;
        result.n_cell = n_cell;
        checkInterfaceGeometry(geometry, test_case.id, result);
        return result;
    }
}

void checkInterfaceGeometry(const InterfaceGeometry& geometry, InterfaceCase interface_case, InterfaceResult& result)
{
    result.n_crossing = geometry.nCrossing();
    result.n_marker = geometry.nMarker();
    result.n_exterior_irregular = geometry.nExteriorIrregular();
    result.marker_spacing = geometry.markerSpacing();

    for (const CrossingPoint& cp : geometry.hostCrossings())
    {
        const LevelSetSample f = exactLevelSetSample(interface_case, cp.interface_id, cp.position);
        amrex::Real n_exact[AMREX_SPACEDIM], t_exact[SHARP_N_TANGENT][AMREX_SPACEDIM];
        surfaceNormal(f, n_exact, t_exact);
        amrex::Real kappa_exact = 0.0, kappa_arm_exact = 0.0;
        surfaceCurvature(f, n_exact, cp.dir, kappa_exact, kappa_arm_exact);

        result.crossing_error = amrex::max(result.crossing_error, amrex::Math::abs(f.v));
        result.normal_error = amrex::max(result.normal_error, normalDistance(cp.normal, n_exact));
        result.curvature_error = amrex::max(result.curvature_error, amrex::Math::abs(cp.curvature - kappa_exact),
                                            amrex::Math::abs(cp.curvature_arm - kappa_arm_exact));
    }

    for (const MarkerPoint& mp : geometry.hostMarkers())
    {
        const LevelSetSample f = exactLevelSetSample(interface_case, mp.interface_id, mp.position);
        amrex::Real n_exact[AMREX_SPACEDIM], t_exact[SHARP_N_TANGENT][AMREX_SPACEDIM];
        surfaceNormal(f, n_exact, t_exact);

        result.marker_error = amrex::max(result.marker_error, amrex::Math::abs(f.v));
        result.normal_error = amrex::max(result.normal_error, normalDistance(mp.normal, n_exact));
    }
}

amrex::Real observedOrder(amrex::Real e_coarse, amrex::Real e_fine, int n_coarse, int n_fine)
{
    if (!(e_coarse > 0.0) || !(e_fine > 0.0)) { return std::numeric_limits<amrex::Real>::quiet_NaN(); }
    return std::log(e_coarse / e_fine) / std::log(amrex::Real(n_fine) / amrex::Real(n_coarse));
}

int runInterfaceBench()
{
    const InterfaceBenchConfig config = readInterfaceBenchConfig();
    const amrex::Vector<InterfaceTestCase> suite = loadInterfaceSuite(config.case_names);

    amrex::Print() << "Sharp-interface bench: " << suite.size() << " case(s) on " << config.n_cells.size()
                   << " grid(s), interpolant of psi of degree " << config.solver_config.levelset_degree
                   << ", marker spacing " << config.solver_config.marker_spacing << " cells\n";

    int n_fail = 0;
    for (const InterfaceTestCase& test_case : suite)
    {
        amrex::Print() << "\n== " << test_case.name << ": " << test_case.description << "\n";

        amrex::Vector<InterfaceResult> results;
        for (int n_cell : config.n_cells)
        {
            amrex::Print() << "  n_cell " << n_cell << "\n";
            results.push_back(runInterfaceCase(test_case, config, n_cell));
        }

        // the table, with orders between successive grids
        amrex::Print() << "\n  " << std::setw(6) << "n" << std::setw(10) << "crossings" << std::setw(9) << "markers"
                       << std::setw(10) << "|psi(x*)|" << std::setw(7) << "order"
                       << std::setw(10) << "|psi(m)|" << std::setw(7) << "order"
                       << std::setw(10) << "|n-n_ex|" << std::setw(7) << "order"
                       << std::setw(10) << "|K-K_ex|" << std::setw(7) << "order"
                       << "   spacing least/mean/largest\n";

        bool is_pass = true;
        for (int g = 0; g < static_cast<int>(results.size()); ++g)
        {
            const InterfaceResult& r = results[g];
            amrex::Real order[4] = {std::numeric_limits<amrex::Real>::quiet_NaN(), std::numeric_limits<amrex::Real>::quiet_NaN(),
                                    std::numeric_limits<amrex::Real>::quiet_NaN(), std::numeric_limits<amrex::Real>::quiet_NaN()};
            if (g > 0)
            {
                const InterfaceResult& c = results[g - 1];
                order[0] = observedOrder(c.crossing_error, r.crossing_error, c.n_cell, r.n_cell);
                order[1] = observedOrder(c.marker_error, r.marker_error, c.n_cell, r.n_cell);
                order[2] = observedOrder(c.normal_error, r.normal_error, c.n_cell, r.n_cell);
                order[3] = observedOrder(c.curvature_error, r.curvature_error, c.n_cell, r.n_cell);

                // the corrections weigh the curvature by delta^2 / h^2 ~ h, one order less than
                // the positions and normals that the traces use
                for (int q = 0; q < 3; ++q) { is_pass = is_pass && !(order[q] < config.min_order); }
                is_pass = is_pass && !(order[3] < config.min_order - 1.0);
            }
            is_pass = is_pass && (r.marker_spacing[0] >= config.solver_config.marker_spacing * (1.0 - 1.0e-9));

            amrex::Print() << "  " << std::setw(6) << r.n_cell << std::setw(10) << r.n_crossing << std::setw(9) << r.n_marker
                           << formatCell(r.crossing_error, 10) << formatCell(order[0], 7, true)
                           << formatCell(r.marker_error, 10) << formatCell(order[1], 7, true)
                           << formatCell(r.normal_error, 10) << formatCell(order[2], 7, true)
                           << formatCell(r.curvature_error, 10) << formatCell(order[3], 7, true)
                           << "   " << std::fixed << std::setprecision(2) << r.marker_spacing[0] << " / "
                           << r.marker_spacing[1] << " / " << r.marker_spacing[2] << std::defaultfloat << "\n";
        }

        amrex::Print() << "  geometry -> " << (is_pass ? "PASS" : "FAIL") << " (orders against interface.min_order = "
                       << config.min_order << ", curvature against one less)\n";
        n_fail += is_pass ? 0 : 1;
    }

    amrex::Print() << "\nSharp-interface bench: " << (static_cast<int>(suite.size()) - n_fail) << " of " << suite.size()
                   << " case(s) passed\n";
    return n_fail;
}
