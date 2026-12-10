#ifndef INTERFACECONDITIONS_H_
#define INTERFACECONDITIONS_H_

#include <AMReX_REAL.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>

#include <cmath>
#include <limits>

#include <SharpInterfaceTypes.H>

// ---------------------------------------------------------------------------
// Interface problems for the sharp-interface bench (simulate_interface = yes). Each case is an
// exterior problem around one or more holes: spheres (circles), or spheres whose surface is
// perturbed by a spherical harmonic,
//
//     lap phi = f outside the holes,   phi = g (Dirichlet) or dphi/dn = h (Neumann) on each,
//
// with a free-space far field and a known exact solution. The exact solutions are built from
// a few pieces, so that a new case is a new set of numbers (interfaceProblem()):
//
//     phi = c + sum_i q_i G(x - x_i) + sum_j p_j . grad G(x - x_j) + sum_k A_k u(|x - b_k|; a_k)
//
//   G      the free-space Green's function: ln(r) / (2 pi) in 2D, -1 / (4 pi r) in 3D
//   q, p   point charges and dipoles, placed inside the holes, so phi is harmonic outside them
//   u      the free-space potential of the radial bump f = (1 - rho^2 / a^2)^3 (rho < a), which
//          is what puts a source f, and a jump [f] where a hole cuts the bump, into the problem
//
// and g, h are read off phi on each hole. The functions below are the bench's interface to all
// of it; every one follows the same contract:
//   x, y, z : physical coordinates (the 2D build passes z = 0)
//   id      : the interface (component of psi), 0 ... interfaceCount() - 1
// SIGN CONVENTION, as in SharpInterfaceTypes.H: psi > 0 in the hole, n points out of it.
//
// Since the charges and dipoles sit inside the holes, phi is exact for any hole shape: only g and
// h depend on the shape (h through the normal of the level set).
//
// PERTURBED HOLES. The surface is r = R (1 + eps Y(n)), n = (x - c) / r turned by the hole's
// angles, Y a spherical harmonic of degree l = mode with amplitude 1: smooth, star shaped, bumped
// l times around. psi = F / N with F = R (1 + eps Y(n)) - r, and N the length of grad F, except
// that its 1/r is softened to 1/sqrt(r^2 + R^2/4): |grad psi| is 1 to within a few percent on the
// surface (close to a signed distance where the solve reads psi), and psi stays near R deep
// inside instead of falling to zero where grad Y / r blows up. Y = H_l(n) with H_l a harmonic
// polynomial: 2D Re((x + i y)^k), k = mode; 3D mode 2 (3 z^2 - r^2) / 2, mode 3
// 3 sqrt(3) x y z, mode 4 (5/2)(x^4 + y^4 + z^4 - 3 r^4 / 5).
//
// sigma is the single-layer density the solve finds, [dphi/dn] with phi continued into the hole
// as the harmonic function with the same trace: exact for one spherical hole with constant or
// cos(theta) data, NaN for the rest. dphi/dn on the exterior side is exact everywhere
// (interfaceExactNormalDerivative()).
//
// FAR FIELD IN 2D: phi = Q ln(r) / (2 pi) + c + O(1/r). With a Dirichlet interface the solve is
// told Q and finds c; with Neumann interfaces only, Q follows from the data and the solve is told
// c (interfaceFarField()). 3D needs neither.
//
// The cases are laid out for the default bench domain [-1, 1]^d. Add a case by giving it an id
// below, its numbers in interfaceProblem(), and a line in interfaceCatalogue() (interfaceBench.cpp).
// ---------------------------------------------------------------------------

namespace lgf_interface
{
    static constexpr amrex::Real PI = 3.14159265358979323846;
    static constexpr int MAX_HOLES = 4;
    static constexpr int MAX_CHARGES = 4;
    static constexpr int MAX_DIPOLES = 4;
    static constexpr int MAX_BUMPS = 1;

    // the default hole: off the lattice in every direction
    static constexpr amrex::Real RADIUS = 0.5;
    static constexpr amrex::Real CENTER_X = 0.03, CENTER_Y = -0.02, CENTER_Z = 0.01;
}

enum class InterfaceCase : int
{
    dirichlet_constant = 0,
    neumann_constant,
    dirichlet_dipole,
    neumann_dipole,
    dirichlet_source,
    neumann_source,
    mixed_pair,
    perturbed_cluster
};

// one case, as numbers: the holes and their conditions, the pieces of phi, and sigma where it
// has a closed form
struct InterfaceProblem
{
    int n_hole = 1;
    amrex::Real hole_radius[lgf_interface::MAX_HOLES] = {};
    amrex::Real hole_center[lgf_interface::MAX_HOLES][3] = {};
    BoundaryType hole_type[lgf_interface::MAX_HOLES] = {};
    int hole_mode[lgf_interface::MAX_HOLES] = {};            // 0: a sphere; else the perturbation's degree l
    amrex::Real hole_amplitude[lgf_interface::MAX_HOLES] = {}; // eps
    amrex::Real hole_turn[lgf_interface::MAX_HOLES] = {};      // the perturbation turned about z ...
    amrex::Real hole_tilt[lgf_interface::MAX_HOLES] = {};      // ... then about x (3D only)

    amrex::Real constant = 0.0;
    int n_charge = 0;
    amrex::Real charge[lgf_interface::MAX_CHARGES] = {};
    amrex::Real charge_at[lgf_interface::MAX_CHARGES][3] = {};
    int n_dipole = 0;
    amrex::Real dipole[lgf_interface::MAX_DIPOLES][3] = {};
    amrex::Real dipole_at[lgf_interface::MAX_DIPOLES][3] = {};
    int n_bump = 0;
    amrex::Real bump_amplitude[lgf_interface::MAX_BUMPS] = {};
    amrex::Real bump_radius[lgf_interface::MAX_BUMPS] = {};
    amrex::Real bump_at[lgf_interface::MAX_BUMPS][3] = {};

    // sigma on hole 0 = density_mean + density_cos cos(theta), theta measured from +x about the
    // hole's centre; no closed form when is_density_known is false
    bool is_density_known = false;
    amrex::Real density_mean = 0.0;
    amrex::Real density_cos = 0.0;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void setHole (InterfaceProblem& problem, int id, amrex::Real radius, amrex::Real cx, amrex::Real cy, amrex::Real cz,
              BoundaryType type) noexcept
{
    problem.hole_radius[id] = radius;
    problem.hole_center[id][0] = cx;
    problem.hole_center[id][1] = cy;
    problem.hole_center[id][2] = cz;
    problem.hole_type[id] = type;
}

// the surface of hole id bumped by the harmonic of degree mode, amplitude eps (see the top)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void setPerturbation (InterfaceProblem& problem, int id, int mode, amrex::Real eps, amrex::Real turn,
                      amrex::Real tilt) noexcept
{
    problem.hole_mode[id] = mode;
    problem.hole_amplitude[id] = eps;
    problem.hole_turn[id] = turn;
    problem.hole_tilt[id] = tilt;
}

// a piece of phi (charge, dipole or bump) at the centre of hole id, offset by (dx, dy, dz)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void placeAtHole (const InterfaceProblem& problem, int id, amrex::Real dx, amrex::Real dy, amrex::Real dz,
                  amrex::Real at[3]) noexcept
{
    at[0] = problem.hole_center[id][0] + dx;
    at[1] = problem.hole_center[id][1] + dy;
    at[2] = problem.hole_center[id][2] + dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
InterfaceProblem interfaceProblem (InterfaceCase interface_case) noexcept
{
    using namespace lgf_interface;
    constexpr bool is_2d = (AMREX_SPACEDIM == 2);
    constexpr amrex::Real R = RADIUS;

    InterfaceProblem problem;
    switch (interface_case)
    {
        // phi = 1 on the hole, f = 0: the capacitor. 2D phi = 1 + ln(r/R) / (2 pi), Q = 1,
        // sigma = 1 / (2 pi R); 3D phi = R / r, sigma = -1 / R
        case InterfaceCase::dirichlet_constant:
            setHole(problem, 0, R, CENTER_X, CENTER_Y, CENTER_Z, BoundaryType::dirichlet);
            problem.n_charge = 1;
            problem.charge[0] = is_2d ? 1.0 : -4.0 * PI * R;
            placeAtHole(problem, 0, 0.0, 0.0, 0.0, problem.charge_at[0]);
            problem.constant = is_2d ? 1.0 - std::log(R) / (2.0 * PI) : 0.0;
            problem.is_density_known = true;
            problem.density_mean = is_2d ? 1.0 / (2.0 * PI * R) : -1.0 / R;
            break;

        // dphi/dn = 1 on the hole, f = 0: a uniform source. 2D phi = R ln(r), 3D phi = -R^2 / r;
        // sigma = 1
        case InterfaceCase::neumann_constant:
            setHole(problem, 0, R, CENTER_X, CENTER_Y, CENTER_Z, BoundaryType::neumann);
            problem.n_charge = 1;
            problem.charge[0] = is_2d ? 2.0 * PI * R : 4.0 * PI * R * R;
            placeAtHole(problem, 0, 0.0, 0.0, 0.0, problem.charge_at[0]);
            problem.is_density_known = true;
            problem.density_mean = 1.0;
            break;

        // phi = cos(theta) on the hole: 2D phi = R cos(theta) / r, sigma = -2 cos(theta) / R;
        // 3D phi = R^2 cos(theta) / r^2, sigma = -3 cos(theta) / R
        case InterfaceCase::dirichlet_dipole:
            setHole(problem, 0, R, CENTER_X, CENTER_Y, CENTER_Z, BoundaryType::dirichlet);
            problem.n_dipole = 1;
            problem.dipole[0][0] = is_2d ? 2.0 * PI * R : 4.0 * PI * R * R;
            placeAtHole(problem, 0, 0.0, 0.0, 0.0, problem.dipole_at[0]);
            problem.is_density_known = true;
            problem.density_cos = is_2d ? -2.0 / R : -3.0 / R;
            break;

        // dphi/dn = cos(theta) on the hole: 2D phi = -R^2 cos(theta) / r, sigma = 2 cos(theta);
        // 3D phi = -R^3 cos(theta) / (2 r^2), sigma = 1.5 cos(theta)
        case InterfaceCase::neumann_dipole:
            setHole(problem, 0, R, CENTER_X, CENTER_Y, CENTER_Z, BoundaryType::neumann);
            problem.n_dipole = 1;
            problem.dipole[0][0] = is_2d ? -2.0 * PI * R * R : -2.0 * PI * R * R * R;
            placeAtHole(problem, 0, 0.0, 0.0, 0.0, problem.dipole_at[0]);
            problem.is_density_known = true;
            problem.density_cos = is_2d ? 2.0 : 1.5;
            break;

        // a bump of source cut by the hole, on top of a charge and a dipole inside it
        case InterfaceCase::dirichlet_source:
        case InterfaceCase::neumann_source:
            setHole(problem, 0, R, CENTER_X, CENTER_Y, CENTER_Z,
                    (interface_case == InterfaceCase::dirichlet_source) ? BoundaryType::dirichlet : BoundaryType::neumann);
            problem.n_charge = 1;
            problem.charge[0] = 0.5;
            placeAtHole(problem, 0, 0.0, 0.0, 0.0, problem.charge_at[0]);
            problem.n_dipole = 1;
            problem.dipole[0][0] = 0.2; problem.dipole[0][1] = -0.3; problem.dipole[0][2] = 0.1;
            placeAtHole(problem, 0, 0.05, 0.05, 0.05, problem.dipole_at[0]);
            problem.n_bump = 1;
            problem.bump_amplitude[0] = 4.0;
            problem.bump_radius[0] = 0.35;
            placeAtHole(problem, 0, 0.45, 0.1, 0.05, problem.bump_at[0]);
            break;

        // two holes, Dirichlet and Neumann, with charges, a dipole and a bump cut by the second.
        // Sized so that the holes are 4 cells apart (interface.trace_points) and 10 cells across
        // on the coarsest 3D grid (32^3)
        case InterfaceCase::mixed_pair:
            problem.n_hole = 2;
            setHole(problem, 0, 0.33, -0.42, 0.05, 0.02, BoundaryType::dirichlet);
            setHole(problem, 1, 0.3, 0.47, -0.1, -0.03, BoundaryType::neumann);
            problem.n_charge = 2;
            problem.charge[0] = 0.7;
            problem.charge[1] = -0.4;
            placeAtHole(problem, 0, 0.03, 0.03, 0.03, problem.charge_at[0]);
            placeAtHole(problem, 1, -0.02, -0.02, -0.02, problem.charge_at[1]);
            problem.n_dipole = 1;
            problem.dipole[0][0] = 0.3; problem.dipole[0][1] = -0.2; problem.dipole[0][2] = 0.1;
            placeAtHole(problem, 1, 0.0, 0.0, 0.0, problem.dipole_at[0]);
            problem.n_bump = 1;
            problem.bump_amplitude[0] = -3.0;
            problem.bump_radius[0] = 0.3;
            placeAtHole(problem, 1, 0.0, 0.33, 0.03, problem.bump_at[0]);
            break;

        // three (3D: four) perturbed spheres, all Dirichlet, with data read off a charge near the
        // centre of each and a dipole at it: g varies along every surface, f = 0. Bodies are at
        // least 0.18 apart and 0.2 from the domain edge (6 cells on 64^3)
        case InterfaceCase::perturbed_cluster:
            problem.n_hole = is_2d ? 3 : 4;
            setHole(problem, 0, 0.25, -0.45, -0.35, -0.2, BoundaryType::dirichlet);
            setPerturbation(problem, 0, is_2d ? 3 : 2, 0.12, 0.3, 0.4);
            setHole(problem, 1, 0.22, 0.42, -0.32, 0.15, BoundaryType::dirichlet);
            setPerturbation(problem, 1, is_2d ? 5 : 3, 0.10, 1.1, -0.7);
            setHole(problem, 2, 0.24, 0.0, 0.42, 0.0, BoundaryType::dirichlet);
            setPerturbation(problem, 2, 4, 0.08, -0.5, 0.9);
            setHole(problem, 3, 0.18, 0.0, 0.02, 0.6, BoundaryType::dirichlet);   // 3D only
            setPerturbation(problem, 3, 3, 0.10, 0.8, 0.2);

            problem.n_charge = problem.n_hole;
            problem.charge[0] = 0.6;
            problem.charge[1] = -0.4;
            problem.charge[2] = 0.5;
            problem.charge[3] = 0.3;
            placeAtHole(problem, 0, 0.06, -0.04, 0.03, problem.charge_at[0]);
            placeAtHole(problem, 1, -0.05, 0.03, -0.02, problem.charge_at[1]);
            placeAtHole(problem, 2, 0.02, 0.06, 0.0, problem.charge_at[2]);
            placeAtHole(problem, 3, 0.0, 0.03, -0.03, problem.charge_at[3]);

            problem.n_dipole = problem.n_hole;
            problem.dipole[0][0] = 0.15;  problem.dipole[0][1] = 0.1;   problem.dipole[0][2] = -0.05;
            problem.dipole[1][0] = -0.1;  problem.dipole[1][1] = 0.2;   problem.dipole[1][2] = 0.1;
            problem.dipole[2][0] = 0.0;   problem.dipole[2][1] = -0.15; problem.dipole[2][2] = 0.12;
            problem.dipole[3][0] = 0.1;   problem.dipole[3][1] = 0.0;   problem.dipole[3][2] = 0.1;
            for (int b = 0; b < problem.n_hole; ++b) { placeAtHole(problem, b, 0.0, 0.0, 0.0, problem.dipole_at[b]); }
            break;
    }
    return problem;
}

// ---------------------------------------------------------------------------
// The pieces of phi: value and gradient at offset v from the piece's position
// ---------------------------------------------------------------------------

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real offsetLength (const amrex::Real v[3]) noexcept
{
    return std::sqrt(AMREX_D_TERM(v[0]*v[0], + v[1]*v[1], + v[2]*v[2]));
}

// G and grad G
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real greenFunction (const amrex::Real v[3], amrex::Real grad[3]) noexcept
{
    using namespace lgf_interface;
    const amrex::Real r = offsetLength(v);
#if (AMREX_SPACEDIM == 2)
    for (int d = 0; d < 2; ++d) { grad[d] = v[d] / (2.0 * PI * r * r); }
    grad[2] = 0.0;
    return std::log(r) / (2.0 * PI);
#else
    for (int d = 0; d < 3; ++d) { grad[d] = v[d] / (4.0 * PI * r * r * r); }
    return -1.0 / (4.0 * PI * r);
#endif
}

// p . grad G, and its gradient (the Hessian of G times p)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dipolePotential (const amrex::Real p[3], const amrex::Real v[3], amrex::Real grad[3]) noexcept
{
    using namespace lgf_interface;
    const amrex::Real r = offsetLength(v);
    const amrex::Real pv = AMREX_D_TERM(p[0]*v[0], + p[1]*v[1], + p[2]*v[2]);
#if (AMREX_SPACEDIM == 2)
    const amrex::Real scale = 1.0 / (2.0 * PI * r * r);
    for (int d = 0; d < 2; ++d) { grad[d] = scale * (p[d] - 2.0 * pv * v[d] / (r * r)); }
    grad[2] = 0.0;
#else
    const amrex::Real scale = 1.0 / (4.0 * PI * r * r * r);
    for (int d = 0; d < 3; ++d) { grad[d] = scale * (p[d] - 3.0 * pv * v[d] / (r * r)); }
#endif
    return scale * pv;
}

// the bump f = (1 - rho^2 / a^2)^3 for rho < a, zero beyond
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real bumpSource (amrex::Real rho, amrex::Real a) noexcept
{
    if (rho >= a) { return 0.0; }
    const amrex::Real s = 1.0 - rho * rho / (a * a);
    return s * s * s;
}

// its free-space potential u (lap u = f) and du/drho, from integrating the radial Laplacian:
//   2D  u = (a^2 / 8) ln(rho) beyond a;  3D  u = -(16 a^3 / 315) / rho beyond a
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real bumpPotential (amrex::Real rho, amrex::Real a, amrex::Real& du) noexcept
{
#if (AMREX_SPACEDIM == 2)
    if (rho >= a)
    {
        du = a * a / (8.0 * rho);
        return a * a * std::log(rho) / 8.0;
    }
    const amrex::Real s = rho * rho / (a * a);
    const amrex::Real m = 1.0 - s;
    const amrex::Real enclosed = a * a * (1.0 - m * m * m * m) / 8.0;          // int_0^rho t f dt
    const amrex::Real p_s = s * (4.0 - s * (3.0 - s * (4.0 / 3.0 - s / 4.0))); // int_0^s (1 - (1-t)^4) / t dt
    du = (rho > 0.0) ? enclosed / rho : 0.0;
    return a * a * std::log(a) / 8.0 - a * a * (25.0 / 12.0 - p_s) / 16.0;
#else
    constexpr amrex::Real enclosed_total = 16.0 / 315.0;
    if (rho >= a)
    {
        du = enclosed_total * a * a * a / (rho * rho);
        return -enclosed_total * a * a * a / rho;
    }
    const amrex::Real x = rho / a;
    const amrex::Real x2 = x * x;
    const amrex::Real enclosed = a * a * a * x2 * x * (1.0 / 3.0 - x2 * (3.0 / 5.0 - x2 * (3.0 / 7.0 - x2 / 9.0)));
    const amrex::Real r3 = x2 * (1.0 / 6.0 - x2 * (3.0 / 20.0 - x2 * (1.0 / 14.0 - x2 / 72.0)));
    du = (rho > 0.0) ? enclosed / (rho * rho) : 0.0;
    return -enclosed_total * a * a - a * a * (187.0 / 2520.0 - r3);
#endif
}

// phi_exact and its gradient
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real problemSolution (const InterfaceProblem& problem, const amrex::Real x[3], amrex::Real grad[3]) noexcept
{
    amrex::Real phi = problem.constant;
    for (int d = 0; d < 3; ++d) { grad[d] = 0.0; }

    amrex::Real v[3], g[3];
    for (int i = 0; i < problem.n_charge; ++i)
    {
        for (int d = 0; d < 3; ++d) { v[d] = x[d] - problem.charge_at[i][d]; }
        phi += problem.charge[i] * greenFunction(v, g);
        for (int d = 0; d < 3; ++d) { grad[d] += problem.charge[i] * g[d]; }
    }
    for (int j = 0; j < problem.n_dipole; ++j)
    {
        for (int d = 0; d < 3; ++d) { v[d] = x[d] - problem.dipole_at[j][d]; }
        phi += dipolePotential(problem.dipole[j], v, g);
        for (int d = 0; d < 3; ++d) { grad[d] += g[d]; }
    }
    for (int k = 0; k < problem.n_bump; ++k)
    {
        for (int d = 0; d < 3; ++d) { v[d] = x[d] - problem.bump_at[k][d]; }
        const amrex::Real rho = offsetLength(v);
        amrex::Real du = 0.0;
        phi += problem.bump_amplitude[k] * bumpPotential(rho, problem.bump_radius[k], du);
        if (rho > 0.0)
        {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { grad[d] += problem.bump_amplitude[k] * du * v[d] / rho; }
        }
    }
    return phi;
}

// distance from the centre of hole id, and the unit vector from it (n on the hole)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real holeOffset (const InterfaceProblem& problem, int id, const amrex::Real x[3], amrex::Real n[3]) noexcept
{
    for (int d = 0; d < 3; ++d) { n[d] = (d < AMREX_SPACEDIM) ? x[d] - problem.hole_center[id][d] : 0.0; }
    const amrex::Real r = offsetLength(n);
    for (int d = 0; d < 3; ++d) { n[d] /= r; }
    return r;
}

// v turned into the frame of hole id's perturbation (about z by turn, then about x by tilt), or
// back out of it when is_inverse
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void rotateToHoleFrame (const InterfaceProblem& problem, int id, const amrex::Real v[3], amrex::Real out[3],
                        bool is_inverse) noexcept
{
    const amrex::Real s = is_inverse ? -1.0 : 1.0;
    const amrex::Real ct = std::cos(problem.hole_turn[id]), st = s * std::sin(problem.hole_turn[id]);
#if (AMREX_SPACEDIM == 3)
    const amrex::Real ca = std::cos(problem.hole_tilt[id]), sa = s * std::sin(problem.hole_tilt[id]);
#else
    const amrex::Real ca = 1.0, sa = 0.0;
#endif
    auto turn = [&] (const amrex::Real a[3], amrex::Real b[3])
    {
        b[0] = ct * a[0] + st * a[1];
        b[1] = -st * a[0] + ct * a[1];
        b[2] = a[2];
    };
    auto tilt = [&] (const amrex::Real a[3], amrex::Real b[3])
    {
        b[0] = a[0];
        b[1] = ca * a[1] + sa * a[2];
        b[2] = -sa * a[1] + ca * a[2];
    };
    amrex::Real w[3];
    if (is_inverse) { tilt(v, w); turn(w, out); }
    else            { turn(v, w); tilt(w, out); }
}

// the harmonic polynomial H_mode at v (in the hole's frame) and its gradient (see the top)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real harmonicPolynomial (int mode, const amrex::Real v[3], amrex::Real grad[3]) noexcept
{
    grad[0] = grad[1] = grad[2] = 0.0;
#if (AMREX_SPACEDIM == 2)
    // Re((x + i y)^k): grad = (Re(k z^(k-1)), -Im(k z^(k-1)))
    amrex::Real zr = 1.0, zi = 0.0;     // z^(k-1)
    for (int m = 1; m < mode; ++m)
    {
        const amrex::Real tr = zr * v[0] - zi * v[1];
        zi = zr * v[1] + zi * v[0];
        zr = tr;
    }
    grad[0] = mode * zr;
    grad[1] = -mode * zi;
    return zr * v[0] - zi * v[1];
#else
    const amrex::Real x = v[0], y = v[1], z = v[2];
    const amrex::Real r2 = x * x + y * y + z * z;
    switch (mode)
    {
        case 2:
            grad[0] = -x; grad[1] = -y; grad[2] = 2.0 * z;
            return 0.5 * (3.0 * z * z - r2);
        case 3:
        {
            constexpr amrex::Real scale = 5.196152422706632;   // 3 sqrt(3): amplitude 1 on the unit sphere
            grad[0] = scale * y * z; grad[1] = scale * x * z; grad[2] = scale * x * y;
            return scale * x * y * z;
        }
        case 4:
            grad[0] = 10.0 * x * x * x - 6.0 * r2 * x;
            grad[1] = 10.0 * y * y * y - 6.0 * r2 * y;
            grad[2] = 10.0 * z * z * z - 6.0 * r2 * z;
            return 2.5 * (x * x * x * x + y * y * y * y + z * z * z * z - 0.6 * r2 * r2);
        default:
            return 0.0;
    }
#endif
}

// psi of hole id at x (> 0 inside, |grad psi| ~ 1 near the surface), and n = -grad F / |grad F|,
// the unit normal out of the hole through x (see the top)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real holeLevelSet (const InterfaceProblem& problem, int id, const amrex::Real x[3], amrex::Real n[3]) noexcept
{
    const amrex::Real radius = problem.hole_radius[id];
    amrex::Real v[3];
    for (int d = 0; d < 3; ++d) { v[d] = (d < AMREX_SPACEDIM) ? x[d] - problem.hole_center[id][d] : 0.0; }
    const amrex::Real r = offsetLength(v);
    if (!(r > 1.0e-14 * radius))
    {
        n[0] = 1.0; n[1] = 0.0; n[2] = 0.0;
        return radius;
    }

    amrex::Real direction[3], grad_f[3];
    for (int d = 0; d < 3; ++d) { direction[d] = v[d] / r; grad_f[d] = -direction[d]; }
    amrex::Real f = radius - r;
    amrex::Real scale = 1.0;
    if (problem.hole_mode[id] != 0)
    {
        // Y(n) and grad (Y(v / r)) = P grad H_l(n) / r, P = I - n n^T
        amrex::Real dir_hole[3], grad_hole[3], grad_h[3];
        rotateToHoleFrame(problem, id, direction, dir_hole, false);
        const amrex::Real y_harmonic = harmonicPolynomial(problem.hole_mode[id], dir_hole, grad_hole);
        rotateToHoleFrame(problem, id, grad_hole, grad_h, true);

        amrex::Real along = 0.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { along += grad_h[d] * direction[d]; }
        amrex::Real tangential2 = 0.0;
        const amrex::Real eps_r = problem.hole_amplitude[id] * radius;
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            const amrex::Real tangential = grad_h[d] - along * direction[d];
            grad_f[d] += eps_r * tangential / r;
            tangential2 += tangential * tangential;
        }
        f += eps_r * y_harmonic;
        scale = std::sqrt(1.0 + eps_r * eps_r * tangential2 / (r * r + 0.25 * radius * radius));
    }

    const amrex::Real norm = offsetLength(grad_f);
    for (int d = 0; d < 3; ++d) { n[d] = -grad_f[d] / norm; }
    return f / scale;
}

// ---------------------------------------------------------------------------
// The bench's interface
// ---------------------------------------------------------------------------

inline int interfaceCount (InterfaceCase interface_case) noexcept
{
    return interfaceProblem(interface_case).n_hole;
}

inline BoundaryType interfaceBoundaryType (InterfaceCase interface_case, int id) noexcept
{
    return interfaceProblem(interface_case).hole_type[id];
}

// psi of hole id, > 0 inside: the signed distance for a sphere, close to it near a perturbed one
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceSDF (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    const InterfaceProblem problem = interfaceProblem(interface_case);
    const amrex::Real p[3] = {x, y, z};
    amrex::Real n[3];
    return holeLevelSet(problem, id, p, n);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceExactSolution (InterfaceCase interface_case, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    const amrex::Real p[3] = {x, y, z};
    amrex::Real grad[3];
    return problemSolution(interfaceProblem(interface_case), p, grad);
}

// dphi/dn of the exact solution at x, n the normal out of hole id from its level set
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceExactNormalDerivative (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    const InterfaceProblem problem = interfaceProblem(interface_case);
    const amrex::Real p[3] = {x, y, z};
    amrex::Real grad[3], n[3];
    problemSolution(problem, p, grad);
    holeLevelSet(problem, id, p, n);
    return AMREX_D_TERM(grad[0]*n[0], + grad[1]*n[1], + grad[2]*n[2]);
}

// g on a Dirichlet interface, h = dphi/dn on a Neumann one
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceBoundaryValue (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    if (interfaceProblem(interface_case).hole_type[id] != BoundaryType::dirichlet)
    {
        return interfaceExactNormalDerivative(interface_case, id, x, y, z);
    }
    return interfaceExactSolution(interface_case, x, y, z);
}

// f outside the holes; its value inside them is never read
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceSource (InterfaceCase interface_case, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    const InterfaceProblem problem = interfaceProblem(interface_case);
    const amrex::Real p[3] = {x, y, z};
    amrex::Real f = 0.0;
    for (int k = 0; k < problem.n_bump; ++k)
    {
        amrex::Real v[3];
        for (int d = 0; d < 3; ++d) { v[d] = p[d] - problem.bump_at[k][d]; }
        f += problem.bump_amplitude[k] * bumpSource(offsetLength(v), problem.bump_radius[k]);
    }
    return f;
}

// exact sigma at a point of interface id; NaN where there is no closed form
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceExactDensity (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    const InterfaceProblem problem = interfaceProblem(interface_case);
    if (!problem.is_density_known || id != 0) { return std::numeric_limits<amrex::Real>::quiet_NaN(); }

    const amrex::Real p[3] = {x, y, z};
    amrex::Real n[3];
    holeOffset(problem, 0, p, n);
    return problem.density_mean + problem.density_cos * n[0];
}

// what the 2D solve is told about the far field (see the top of this file)
struct InterfaceFarField
{
    amrex::Real charge = 0.0;
    amrex::Real constant = 0.0;
    amrex::Real exact_constant = 0.0;
};

inline InterfaceFarField interfaceFarField (InterfaceCase interface_case) noexcept
{
    using namespace lgf_interface;
    const InterfaceProblem problem = interfaceProblem(interface_case);

    InterfaceFarField far_field;
    for (int i = 0; i < problem.n_charge; ++i) { far_field.charge += problem.charge[i]; }
    for (int k = 0; k < problem.n_bump; ++k)
    {
        // the bump's charge, int f = pi a^2 / 4 in 2D (only 2D uses it)
        far_field.charge += problem.bump_amplitude[k] * PI * problem.bump_radius[k] * problem.bump_radius[k] / 4.0;
    }
    far_field.constant = problem.constant;
    far_field.exact_constant = problem.constant;
    return far_field;
}

#endif
