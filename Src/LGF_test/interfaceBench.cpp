#include <fstream>
#include <iomanip>
#include <utility>

#include <MyFunctions.H>
#include <LevelSetSampling.H>

amrex::Vector<InterfaceTestCase> interfaceCatalogue()
{
    return {
        {"dirichlet_constant", InterfaceCase::dirichlet_constant, "phi = 1 on a circle (sphere), f = 0: the capacitor"},
        {"neumann_constant",   InterfaceCase::neumann_constant,   "dphi/dn = 1 on a circle (sphere), f = 0: a uniform source"},
        {"dirichlet_dipole",   InterfaceCase::dirichlet_dipole,   "phi = cos(theta) on a circle (sphere): data varying along it"},
        {"neumann_dipole",     InterfaceCase::neumann_dipole,     "dphi/dn = cos(theta) on a circle (sphere)"},
        {"dirichlet_source",   InterfaceCase::dirichlet_source,   "Dirichlet hole cutting a bump of source: f and its jump [f]"},
        {"neumann_source",     InterfaceCase::neumann_source,     "Neumann hole cutting a bump of source: f and its jump [f]"},
        {"mixed_pair",         InterfaceCase::mixed_pair,         "two holes, Dirichlet and Neumann, a source cutting the second"},
        {"perturbed_cluster",  InterfaceCase::perturbed_cluster,
         "three (3D: four) harmonically perturbed spheres, Dirichlet data from charges and dipoles inside them",
         (AMREX_SPACEDIM == 2) ? 128 : 64}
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

namespace
{
    // a list input replacing the default whole: ParmParse::queryarr writes over the first entries
    // of the vector it is given and keeps the rest, so a shorter list would keep stale defaults
    template <typename T>
    void queryList(const amrex::ParmParse& pp, const char* name, amrex::Vector<T>& list)
    {
        amrex::Vector<T> given;
        if (pp.queryarr(name, given)) { list = std::move(given); }
    }
}

InterfaceBenchConfig readInterfaceBenchConfig()
{
    InterfaceBenchConfig config;
    amrex::ParmParse pp("interface");

    config.case_names = {"all"};
    queryList(pp, "cases", config.case_names);

    // the default grids: past every case's coarse-grid regime in 2D, what a workstation holds in 3D
#if (AMREX_SPACEDIM == 2)
    config.n_cells = {128, 256, 512};
#else
    config.n_cells = {32, 64, 128};
#endif
    queryList(pp, "n_cells", config.n_cells);

    for (int d = 0; d < AMREX_SPACEDIM; ++d) { config.domain_lo[d] = -1.0; config.domain_hi[d] = 1.0; }
    pp.query("domain_lo", config.domain_lo);
    pp.query("domain_hi", config.domain_hi);

    // the bench's own max_grid_size falls back to the suite's
    amrex::ParmParse pp_top;
    pp_top.query("max_grid_size", config.max_grid_size);
    pp.query("max_grid_size", config.max_grid_size);

    pp.query("min_order", config.min_order);
    pp.query("volume_solver", config.volume_solver);
    pp.query("write_plot", config.write_plot);
    pp.query("plot_prefix", config.plot_prefix);

    // the LGF table size is the suite's
    pp_top.query("n_lookup", config.n_lookup);

    config.solver_config.readInputs();

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!config.n_cells.empty(), "interface.n_cells needs at least one grid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(config.volume_solver == "lgf" || config.volume_solver == "mlmg",
        "interface.volume_solver must be lgf or mlmg");
    for (int d = 1; d < AMREX_SPACEDIM; ++d)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs((config.domain_hi[d] - config.domain_lo[d])
                                                  - (config.domain_hi[0] - config.domain_lo[0])) < 1.0e-12,
            "interface.domain_lo/hi must span a cube: the lattice has one spacing");
    }

    return config;
}

namespace
{
    // value_at(c, x, y, z) into component c of mf at every cell centre of its valid cells, and of
    // its ghost cells too when is_with_ghosts
    template <typename F>
    void fillAtCellCentres(amrex::MultiFab& mf, const amrex::Geometry& geom, bool is_with_ghosts, F const& value_at)
    {
        const auto problo = geom.ProbLoArray();
        const auto dx = geom.CellSizeArray();
        const int n_comp = mf.nComp();

        for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
        {
            const auto arr = mf.array(mfi);
            const amrex::Box bx = is_with_ghosts ? mfi.fabbox() : mfi.validbox();
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const amrex::Real x = problo[0] + (i + 0.5) * dx[0];
                const amrex::Real y = problo[1] + (j + 0.5) * dx[1];
#if (AMREX_SPACEDIM == 3)
                const amrex::Real z = problo[2] + (k + 0.5) * dx[2];
#else
                const amrex::Real z = 0.0;
#endif
                for (int c = 0; c < n_comp; ++c) { arr(i, j, k, c) = value_at(c, x, y, z); }
            });
        }
    }
}

void fillLevelSet(amrex::MultiFab& psi, const amrex::Geometry& geom, InterfaceCase interface_case)
{
    fillAtCellCentres(psi, geom, true, [=] AMREX_GPU_DEVICE (int c, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
    {
        return interfaceSDF(interface_case, c, x, y, z);
    });
}

void fillInterfaceSource(amrex::MultiFab& source, const amrex::Geometry& geom, InterfaceCase interface_case)
{
    fillAtCellCentres(source, geom, false, [=] AMREX_GPU_DEVICE (int, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
    {
        return interfaceSource(interface_case, x, y, z);
    });
}

void fillExactSolution(amrex::MultiFab& phi_exact, const amrex::Geometry& geom, InterfaceCase interface_case)
{
    fillAtCellCentres(phi_exact, geom, false, [=] AMREX_GPU_DEVICE (int, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
    {
        return interfaceExactSolution(interface_case, x, y, z);
    });
}

void fillFaceValues(amrex::MultiFab& face_values, const amrex::Geometry& geom, InterfaceCase interface_case)
{
    const auto problo = geom.ProbLoArray();
    const auto probhi = geom.ProbHiArray();
    const auto dx = geom.CellSizeArray();
    const amrex::Box domain = geom.Domain();
    const auto dom_lo = amrex::lbound(domain);
    const auto dom_hi = amrex::ubound(domain);

    face_values.setVal(0.0);
    for (amrex::MFIter mfi(face_values); mfi.isValid(); ++mfi)
    {
        const auto values = face_values.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            // a ghost cell outside the domain stands for the face it touches
            const int index[3] = {i, j, k};
            const int lo[3] = {dom_lo.x, dom_lo.y, dom_lo.z};
            const int hi[3] = {dom_hi.x, dom_hi.y, dom_hi.z};
            amrex::Real x[3] = {0.0, 0.0, 0.0};
            bool is_outside = false;
            for (int d = 0; d < AMREX_SPACEDIM; ++d)
            {
                if (index[d] < lo[d]) { x[d] = problo[d]; is_outside = true; }
                else if (index[d] > hi[d]) { x[d] = probhi[d]; is_outside = true; }
                else { x[d] = problo[d] + (index[d] + 0.5) * dx[d]; }
            }
            if (is_outside) { values(i, j, k) = interfaceExactSolution(interface_case, x[0], x[1], x[2]); }
        });
    }
}

std::unique_ptr<VolumeSolver> makeBenchVolumeSolver(const InterfaceBenchConfig& config, const amrex::Geometry& geom,
                                                    const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                                                    InterfaceCase interface_case)
{
    if (config.volume_solver == "mlmg")
    {
        amrex::MultiFab face_values(ba, dm, 1, 1);
        fillFaceValues(face_values, geom, interface_case);
        return std::make_unique<MLMGVolumeSolver>(geom, face_values);
    }

    return std::make_unique<LGFVolumeSolver>(makeLGFPoissonSolver(geom, ba, config.n_lookup, SHARP_TRACE_GHOST), geom);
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

    // points with scalar fields, as a legacy-VTK file (VisIt and ParaView read it)
    void writePointFile(const std::string& file_name, const std::string& title,
                        const amrex::Vector<amrex::Array<amrex::Real, 3>>& points,
                        const amrex::Vector<std::pair<std::string, amrex::Vector<amrex::Real>>>& fields)
    {
        if (!amrex::ParallelDescriptor::IOProcessor()) { return; }

        std::ofstream out(file_name);
        out << std::setprecision(12);
        out << "# vtk DataFile Version 3.0\n" << title << "\nASCII\nDATASET POLYDATA\n";
        out << "POINTS " << points.size() << " double\n";
        for (const auto& p : points) { out << p[0] << " " << p[1] << " " << p[2] << "\n"; }
        out << "VERTICES " << points.size() << " " << 2 * points.size() << "\n";
        for (std::size_t q = 0; q < points.size(); ++q) { out << "1 " << q << "\n"; }
        out << "POINT_DATA " << points.size() << "\n";
        for (const auto& field : fields)
        {
            out << "SCALARS " << field.first << " double 1\nLOOKUP_TABLE default\n";
            for (amrex::Real value : field.second) { out << (std::isfinite(value) ? value : 0.0) << "\n"; }
        }
    }

    void writeInterfacePlot(const InterfaceBenchConfig& config, const InterfaceResult& result, const amrex::Geometry& geom,
                            const SharpInterfacePoisson& poisson, const amrex::MultiFab& psi, const amrex::MultiFab& source,
                            const amrex::MultiFab& phi, const amrex::MultiFab& phi_exact, InterfaceCase interface_case)
    {
        BL_PROFILE("<I/O> writeInterfacePlot");
        const InterfaceGeometry& geometry = poisson.getGeometry();

        amrex::MultiFab plot_mf(phi.boxArray(), phi.DistributionMap(), 6, 0);
        amrex::MultiFab::Copy(plot_mf, source, 0, 0, 1, 0);
        amrex::MultiFab::Copy(plot_mf, phi, 0, 1, 1, 0);
        amrex::MultiFab::Copy(plot_mf, phi_exact, 0, 2, 1, 0);
        amrex::MultiFab::Copy(plot_mf, phi, 0, 3, 1, 0);
        amrex::MultiFab::Subtract(plot_mf, phi_exact, 0, 3, 1, 0);
        amrex::MultiFab::Copy(plot_mf, geometry.holeMask(), 0, 4, 1, 0);

        // psi of the union of the holes: the largest component; its zero contour draws every body
        const int n_comp = psi.nComp();
        for (amrex::MFIter mfi(plot_mf); mfi.isValid(); ++mfi)
        {
            const auto out = plot_mf.array(mfi);
            const auto psi_arr = psi.const_array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                amrex::Real largest = psi_arr(i, j, k, 0);
                for (int c = 1; c < n_comp; ++c) { largest = amrex::max(largest, psi_arr(i, j, k, c)); }
                out(i, j, k, 5) = largest;
            });
        }

        const amrex::Vector<std::string> varnames = {"Source", "Phi", "Phi_Exact", "Error", "Hole", "Psi"};
        const std::string plotfile_name = amrex::Concatenate(config.plot_prefix + "_" + result.case_name + "_", result.n_cell);
        WriteSingleLevelPlotfile(plotfile_name, plot_mf, varnames, geom, 0.0, 0);

        // markers with sigma, crossings with dphi/dn and its error
        const amrex::Vector<amrex::Real> density = poisson.densityAtMarkers();
        amrex::Vector<amrex::Array<amrex::Real, 3>> points;
        amrex::Vector<amrex::Real> interface_id;
        for (const MarkerPoint& mp : geometry.hostMarkers())
        {
            points.push_back({mp.position[0], mp.position[1], (AMREX_SPACEDIM == 3) ? mp.position[AMREX_SPACEDIM - 1] : 0.0});
            interface_id.push_back(mp.interface_id);
        }
        writePointFile(plotfile_name + "_markers.vtk", "markers of " + result.case_name, points,
                       {{"sigma", density}, {"interface", interface_id}});

        const amrex::Vector<amrex::Real>& normal_derivative = poisson.normalDerivativeAtCrossings();
        amrex::Vector<amrex::Real> flux_exact, flux_error, alignment;
        points.clear();
        interface_id.clear();
        for (int a = 0; a < geometry.nCrossing(); ++a)
        {
            const CrossingPoint& cp = geometry.hostCrossings()[a];
            const amrex::Real z = (AMREX_SPACEDIM == 3) ? cp.position[AMREX_SPACEDIM - 1] : 0.0;
            points.push_back({cp.position[0], cp.position[1], z});
            interface_id.push_back(cp.interface_id);
            flux_exact.push_back(interfaceExactNormalDerivative(interface_case, cp.interface_id, cp.position[0], cp.position[1], z));
            flux_error.push_back(normal_derivative[a] - flux_exact.back());
            alignment.push_back(amrex::Math::abs(cp.normal[cp.dir]));
        }
        writePointFile(plotfile_name + "_crossings.vtk", "crossings of " + result.case_name, points,
                       {{"dphi_dn", normal_derivative}, {"dphi_dn_exact", flux_exact}, {"dphi_dn_error", flux_error},
                        {"arm_alignment", alignment}, {"interface", interface_id}});

        amrex::Print() << "    plotfile written to " << plotfile_name << " (with _markers.vtk, _crossings.vtk)\n";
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

        InterfaceResult result;
        result.case_name = test_case.name;
        result.n_cell = n_cell;

        const int n_interface = interfaceCount(test_case.id);
        amrex::Vector<BoundaryType> boundary_types;
        for (int id = 0; id < n_interface; ++id) { boundary_types.push_back(interfaceBoundaryType(test_case.id, id)); }

        // the geometry, and the volume solver behind the interface solve
        std::unique_ptr<InterfaceGeometry> geometry;
        std::unique_ptr<VolumeSolver> volume_solver;
        amrex::MultiFab psi(ba, dm, n_interface, config.solver_config.psiGhost());
        result.t_setup = timedCall([&] ()
        {
            fillLevelSet(psi, geom, test_case.id);
            geometry = std::make_unique<InterfaceGeometry>(geom, ba, dm, psi, config.solver_config);
            volume_solver = makeBenchVolumeSolver(config, geom, ba, dm, test_case.id);
        });
        geometry->printSummary();
        checkInterfaceGeometry(*geometry, test_case.id, result);

        SharpInterfacePoisson poisson(*geometry, *volume_solver, boundary_types);
        const InterfaceCase case_id = test_case.id;
        poisson.setBoundaryData([=] AMREX_GPU_DEVICE (const amrex::Real* x, int id) noexcept
        {
#if (AMREX_SPACEDIM == 2)
            return interfaceBoundaryValue(case_id, id, x[0], x[1], 0.0);
#else
            return interfaceBoundaryValue(case_id, id, x[0], x[1], x[2]);
#endif
        });
        const InterfaceFarField far_field = interfaceFarField(test_case.id);
        poisson.setFarField(far_field.charge, far_field.constant);

        amrex::MultiFab source(ba, dm, 1, 0);
        amrex::MultiFab phi(ba, dm, 1, 0);
        amrex::MultiFab phi_exact(ba, dm, 1, 0);
        fillInterfaceSource(source, geom, test_case.id);
        fillExactSolution(phi_exact, geom, test_case.id);

        result.t_solve = timedCall([&] () { poisson.solve(source, phi); });
        checkInterfaceSolution(poisson, phi, phi_exact, test_case.id, result);

        amrex::Print() << "    solve: " << poisson.nUnknown() << " unknowns, GMRES " << result.n_iteration << " iterations"
                       << ((result.gmres_status == 0) ? "" : " (NOT converged)") << ", setup " << result.t_setup
                       << " s, solve " << result.t_solve << " s\n";

        if (config.write_plot) { writeInterfacePlot(config, result, geom, poisson, psi, source, phi, phi_exact, test_case.id); }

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

void checkInterfaceSolution(const SharpInterfacePoisson& poisson, const amrex::MultiFab& phi,
                            const amrex::MultiFab& phi_exact, InterfaceCase interface_case, InterfaceResult& result)
{
    const InterfaceGeometry& geometry = poisson.getGeometry();
    result.n_iteration = poisson.nIteration();
    result.gmres_status = poisson.gmresStatus();

    // phi at the nodes outside every hole (inside, phi is the harmonic continuation)
    amrex::MultiFab difference(phi.boxArray(), phi.DistributionMap(), 1, 0);
    amrex::MultiFab::Copy(difference, phi, 0, 0, 1, 0);
    amrex::MultiFab::Subtract(difference, phi_exact, 0, 0, 1, 0);
    for (amrex::MFIter mfi(difference); mfi.isValid(); ++mfi)
    {
        const auto e = difference.array(mfi);
        const auto mask = geometry.holeMask().const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            e(i, j, k) *= (1.0 - mask(i, j, k));
        });
    }
    result.phi_error = difference.norm0(0, 0);

    // sigma at the markers, where it has a closed form
    const amrex::Vector<amrex::Real> density = poisson.densityAtMarkers();
    const amrex::Vector<MarkerPoint>& markers = geometry.hostMarkers();
    amrex::Real density_error = 0.0;
    amrex::Real density_square_sum = 0.0;
    bool is_density_known = !markers.empty();
    for (int m = 0; m < static_cast<int>(markers.size()); ++m)
    {
        const amrex::Real* p = markers[m].position;
#if (AMREX_SPACEDIM == 2)
        const amrex::Real exact = interfaceExactDensity(interface_case, markers[m].interface_id, p[0], p[1], 0.0);
#else
        const amrex::Real exact = interfaceExactDensity(interface_case, markers[m].interface_id, p[0], p[1], p[2]);
#endif
        if (!std::isfinite(exact)) { is_density_known = false; break; }
        density_error = amrex::max(density_error, amrex::Math::abs(density[m] - exact));
        density_square_sum += (density[m] - exact) * (density[m] - exact);
    }
    if (is_density_known)
    {
        result.density_error = density_error;
        result.density_rms = std::sqrt(density_square_sum / static_cast<amrex::Real>(markers.size()));
    }

    // dphi/dn on the exterior side, on the arms as close to the normal as every surface point has
    // one: dividing by n_d magnifies the trace's errors on the others
    const amrex::Vector<amrex::Real>& normal_derivative = poisson.normalDerivativeAtCrossings();
    const amrex::Real min_alignment = 1.0 / std::sqrt(amrex::Real(AMREX_SPACEDIM));
    amrex::Real flux_error = 0.0;
    amrex::Real flux_square_sum = 0.0;
    int n_flux = 0;
    for (int a = 0; a < geometry.nCrossing(); ++a)
    {
        const CrossingPoint& cp = geometry.hostCrossings()[a];
        if (amrex::Math::abs(cp.normal[cp.dir]) < min_alignment) { continue; }
        const amrex::Real* p = cp.position;
#if (AMREX_SPACEDIM == 2)
        const amrex::Real exact = interfaceExactNormalDerivative(interface_case, cp.interface_id, p[0], p[1], 0.0);
#else
        const amrex::Real exact = interfaceExactNormalDerivative(interface_case, cp.interface_id, p[0], p[1], p[2]);
#endif
        const amrex::Real error = amrex::Math::abs(normal_derivative[a] - exact);
        flux_error = amrex::max(flux_error, error);
        flux_square_sum += error * error;
        ++n_flux;
    }
    result.flux_error = flux_error;
    result.flux_rms = std::sqrt(flux_square_sum / amrex::max(n_flux, 1));

    // the 2D far-field constant, when the solve found it
    const amrex::Real exact_constant = interfaceFarField(interface_case).exact_constant;
    if (poisson.isConstantUnknown() && std::isfinite(exact_constant))
    {
        result.constant_error = amrex::Math::abs(poisson.freeConstant() - exact_constant);
    }
}

amrex::Real observedOrder(amrex::Real e_coarse, amrex::Real e_fine, int n_coarse, int n_fine)
{
    if (!(e_coarse > 0.0) || !(e_fine > 0.0)) { return std::numeric_limits<amrex::Real>::quiet_NaN(); }
    return std::log(e_coarse / e_fine) / std::log(amrex::Real(n_fine) / amrex::Real(n_coarse));
}

amrex::Real fittedOrder(const amrex::Vector<amrex::Real>& errors, const amrex::Vector<int>& n_cells)
{
    // least-squares slope of log(e) against log(n), over the grids where e was measured
    amrex::Real sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    int n_point = 0;
    for (int g = 0; g < static_cast<int>(errors.size()); ++g)
    {
        if (!(errors[g] > 0.0) || !std::isfinite(errors[g])) { continue; }
        const amrex::Real x = std::log(amrex::Real(n_cells[g]));
        const amrex::Real y = std::log(errors[g]);
        sx += x; sy += y; sxx += x * x; sxy += x * y;
        ++n_point;
    }
    if (n_point < 2) { return std::numeric_limits<amrex::Real>::quiet_NaN(); }
    return -(n_point * sxy - sx * sy) / (n_point * sxx - sx * sx);
}

bool printConvergenceTable(const std::string& title, const amrex::Vector<int>& n_cells,
                           const amrex::Vector<std::string>& extra_header,
                           const amrex::Vector<amrex::Vector<std::string>>& extra_rows,
                           const amrex::Vector<ErrorSeries>& series)
{
    constexpr int width_n = 7, width_extra = 16, width_error = 11, width_order = 7;
    const amrex::Real nan = std::numeric_limits<amrex::Real>::quiet_NaN();

    amrex::Print() << "\n  " << title << "\n  " << std::setw(width_n) << "n";
    for (const std::string& label : extra_header) { amrex::Print() << std::setw(width_extra) << label; }
    for (const ErrorSeries& e : series) { amrex::Print() << std::setw(width_error) << e.label << std::setw(width_order) << "order"; }
    amrex::Print() << "\n";

    for (int g = 0; g < static_cast<int>(n_cells.size()); ++g)
    {
        amrex::Print() << "  " << std::setw(width_n) << n_cells[g];
        for (const std::string& cell : extra_rows[g]) { amrex::Print() << std::setw(width_extra) << cell; }
        for (const ErrorSeries& e : series)
        {
            const amrex::Real order = (g > 0) ? observedOrder(e.errors[g - 1], e.errors[g], n_cells[g - 1], n_cells[g]) : nan;
            amrex::Print() << formatCell(e.errors[g], width_error) << formatCell(order, width_order, true);
        }
        amrex::Print() << "\n";
    }

    // an error passes when either the order fitted over every grid or the order between the two
    // finest grids reaches its requirement: the fit rides out where the interface happens to cut
    // each lattice, the finest pair a coarsest grid that does not yet resolve the holes. A method
    // of lower order fails both
    bool is_pass = true;
    amrex::Print() << "  orders (fitted / finest pair):";
    const int n_grid = static_cast<int>(n_cells.size());
    for (const ErrorSeries& e : series)
    {
        const amrex::Real fitted = fittedOrder(e.errors, n_cells);
        if (!std::isfinite(fitted)) { continue; }
        const amrex::Real finest = observedOrder(e.errors[n_grid - 2], e.errors[n_grid - 1],
                                                 n_cells[n_grid - 2], n_cells[n_grid - 1]);
        // an error already at the floor the GMRES tolerance leaves has no order left to show
        const bool is_at_floor = (e.errors[n_grid - 1] <= ERROR_FLOOR);
        const bool is_met = is_at_floor || (fitted >= e.required_order) || (finest >= e.required_order);
        is_pass = is_pass && is_met;
        amrex::Print() << " " << e.label << " " << std::fixed << std::setprecision(2) << fitted << "/" << finest
                       << std::defaultfloat << (is_at_floor ? " (at floor)" : "")
                       << (is_met ? "" : " (needs " + std::to_string(e.required_order).substr(0, 4) + ")");
    }
    amrex::Print() << " -> " << title << " " << (is_pass ? "PASS" : "FAIL") << "\n";
    return is_pass;
}

int runInterfaceBench()
{
    const InterfaceBenchConfig config = readInterfaceBenchConfig();
    const amrex::Vector<InterfaceTestCase> suite = loadInterfaceSuite(config.case_names);

    amrex::Print() << "Sharp-interface bench: " << suite.size() << " case(s) on " << config.n_cells.size()
                   << " grid(s), volume solver " << config.volume_solver << ", interpolant of psi of degree "
                   << config.solver_config.levelset_degree << ", marker spacing "
                   << config.solver_config.marker_spacing << " cells\n";

    int n_fail = 0;
    for (const InterfaceTestCase& test_case : suite)
    {
        amrex::Print() << "\n== " << test_case.name << ": " << test_case.description << "\n";

        amrex::Vector<InterfaceResult> results;
        for (int n_cell : config.n_cells)
        {
            if (n_cell < test_case.min_cells)
            {
                amrex::Print() << "  n_cell " << n_cell << " skipped: this case needs at least " << test_case.min_cells
                               << " cells per direction\n";
                continue;
            }
            amrex::Print() << "  n_cell " << n_cell << "\n";
            results.push_back(runInterfaceCase(test_case, config, n_cell));
        }
        if (results.empty())
        {
            amrex::Print() << "  " << test_case.name << " -> SKIPPED (no grid fine enough)\n";
            continue;
        }

        amrex::Vector<int> n_cells;
        amrex::Vector<amrex::Vector<std::string>> geometry_rows, solve_rows;
        ErrorSeries crossing_error{"|psi(x*)|", {}, config.min_order};
        ErrorSeries marker_error{"|psi(m)|", {}, config.min_order};
        ErrorSeries normal_error{"|n-n_ex|", {}, config.min_order};
        // the corrections weigh the curvature by delta^2 / h^2 ~ h: it needs one order less
        ErrorSeries curvature_error{"|K-K_ex|", {}, config.min_order - 1.0};
        ErrorSeries phi_error{"|phi-ex|", {}, config.min_order};
        ErrorSeries density_error{"max|sig|", {}, config.min_order};
        ErrorSeries density_rms{"rms|sig|", {}, config.min_order};
        ErrorSeries constant_error{"|c-ex|", {}, config.min_order};
        // dphi/dn by its rms; the max settles late on curved bodies (see InterfaceBench.H)
        ErrorSeries flux_rms{"rms|dn|", {}, config.min_order};
        ErrorSeries flux_error{"max|dn|", {}, config.min_order - 1.0};

        bool is_pass = true;
        for (const InterfaceResult& r : results)
        {
            n_cells.push_back(r.n_cell);
            crossing_error.errors.push_back(r.crossing_error);
            marker_error.errors.push_back(r.marker_error);
            normal_error.errors.push_back(r.normal_error);
            curvature_error.errors.push_back(r.curvature_error);
            phi_error.errors.push_back(r.phi_error);
            density_error.errors.push_back(r.density_error);
            density_rms.errors.push_back(r.density_rms);
            constant_error.errors.push_back(r.constant_error);
            flux_error.errors.push_back(r.flux_error);
            flux_rms.errors.push_back(r.flux_rms);

            std::ostringstream spacing;
            spacing << std::fixed << std::setprecision(2) << r.marker_spacing[0] << "/" << r.marker_spacing[1] << "/"
                    << r.marker_spacing[2];
            geometry_rows.push_back({std::to_string(r.n_crossing), std::to_string(r.n_marker), spacing.str()});

            std::ostringstream solve_time;
            solve_time << std::fixed << std::setprecision(3) << r.t_solve;
            solve_rows.push_back({std::to_string(r.n_marker), std::to_string(r.n_iteration)
                                  + ((r.gmres_status == 0) ? "" : "!"), solve_time.str()});

            is_pass = is_pass && (r.marker_spacing[0] >= config.solver_config.marker_spacing * (1.0 - 1.0e-9))
                              && (r.gmres_status == 0);
        }

        is_pass = printConvergenceTable("geometry", n_cells, {"crossings", "markers", "spacing"}, geometry_rows,
                                        {crossing_error, marker_error, normal_error, curvature_error}) && is_pass;
        is_pass = printConvergenceTable("solve", n_cells, {"markers", "GMRES", "solve(s)"}, solve_rows,
                                        {phi_error, density_rms, density_error, constant_error, flux_rms, flux_error})
                  && is_pass;

        amrex::Print() << "  " << test_case.name << " -> " << (is_pass ? "PASS" : "FAIL") << "\n";
        n_fail += is_pass ? 0 : 1;
    }

    amrex::Print() << "\nSharp-interface bench: " << (static_cast<int>(suite.size()) - n_fail) << " of " << suite.size()
                   << " case(s) passed\n";
    return n_fail;
}
