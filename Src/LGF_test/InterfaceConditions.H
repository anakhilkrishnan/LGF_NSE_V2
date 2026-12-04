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
// exterior problem around one or more holes,
//
//     lap phi = f outside the holes,   phi = g (Dirichlet) or dphi/dn = h (Neumann) on each,
//
// free-space far field, with a known exact solution. Every case follows the same contract:
//   x, y, z : physical coordinates (the 2D build passes z = 0)
//   id      : the interface (component of psi), 0 ... interfaceCount() - 1
// SIGN CONVENTION, as in SharpInterfaceTypes.H: psi > 0 in the hole, n points out of it.
//
// sigma is the single-layer density the solve finds, [dphi/dn] with phi continued into the hole
// as the harmonic function with the same trace; exact where it has a closed form, NaN where not.
//
// FAR FIELD IN 2D: phi = Q ln(r) / (2 pi) + c + O(1/r). With a Dirichlet interface the solve is
// told Q (interfaceFarField().charge) and finds c; with Neumann interfaces only, Q follows from
// the data and the solve is told c (interfaceFarField().constant). 3D needs neither.
//
// The cases are laid out for the default bench domain [-1, 1]^d. Add a case by writing its
// functions, giving it an id below, a line in each dispatch function, and a line in
// interfaceCatalogue() (InterfaceBench.H).
// ---------------------------------------------------------------------------

namespace lgf_interface
{
    static constexpr amrex::Real PI = 3.14159265358979323846;

    // the default hole: off the lattice in every direction
    static constexpr amrex::Real RADIUS = 0.5;
    static constexpr amrex::Real CENTER_X = 0.03, CENTER_Y = -0.02, CENTER_Z = 0.01;
}

// distance from the centre of the default hole
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real holeDistance (amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    using namespace lgf_interface;
    amrex::ignore_unused(z);
    return std::sqrt(AMREX_D_TERM((x - CENTER_X)*(x - CENTER_X), + (y - CENTER_Y)*(y - CENTER_Y),
                                  + (z - CENTER_Z)*(z - CENTER_Z)));
}

// signed distance to the default hole, > 0 inside
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real holeSDF (amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    return lgf_interface::RADIUS - holeDistance(x, y, z);
}

// ---------------------------------------------------------------------------
// dirichlet_constant: phi = 1 on the circle (sphere), f = 0. The capacitor problem:
//   2D  phi = 1 + ln(r/R) / (2 pi)    Q = 1, c = 1 - ln(R) / (2 pi), sigma = 1 / (2 pi R)
//   3D  phi = R / r                                                  sigma = -1 / R
// (inside, phi continues as the constant 1, so sigma is the outer normal derivative)
// ---------------------------------------------------------------------------
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dirichletConstantSolution (amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    using namespace lgf_interface;
    const amrex::Real r = holeDistance(x, y, z);
#if (AMREX_SPACEDIM == 2)
    return 1.0 + std::log(r / RADIUS) / (2.0 * PI);
#else
    return RADIUS / r;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dirichletConstantDensity () noexcept
{
    using namespace lgf_interface;
#if (AMREX_SPACEDIM == 2)
    return 1.0 / (2.0 * PI * RADIUS);
#else
    return -1.0 / RADIUS;
#endif
}

// ---------------------------------------------------------------------------
// neumann_constant: dphi/dn = h0 = 1 on the circle (sphere), f = 0. A uniform source:
//   2D  phi = h0 R ln(r)              Q = 2 pi R h0 follows, c = 0 is given
//   3D  phi = -h0 R^2 / r
// and sigma = h0 (inside, phi continues as the constant phi(R))
// ---------------------------------------------------------------------------
namespace lgf_interface
{
    static constexpr amrex::Real NEUMANN_FLUX = 1.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real neumannConstantSolution (amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    using namespace lgf_interface;
    const amrex::Real r = holeDistance(x, y, z);
#if (AMREX_SPACEDIM == 2)
    return NEUMANN_FLUX * RADIUS * std::log(r);
#else
    return -NEUMANN_FLUX * RADIUS * RADIUS / r;
#endif
}

// ---------------------------------------------------------------------------
// The cases, by id, and the dispatch functions
// ---------------------------------------------------------------------------
enum class InterfaceCase : int
{
    dirichlet_constant = 0,
    neumann_constant
};

// what the 2D solve is told about the far field (see the top of this file)
struct InterfaceFarField
{
    amrex::Real charge = 0.0;
    amrex::Real constant = 0.0;
    amrex::Real exact_constant = std::numeric_limits<amrex::Real>::quiet_NaN();   // c, for the check
};

inline int interfaceCount (InterfaceCase interface_case) noexcept
{
    switch (interface_case)
    {
        default: return 1;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceSDF (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    amrex::ignore_unused(interface_case, id);
    return holeSDF(x, y, z);
}

inline BoundaryType interfaceBoundaryType (InterfaceCase interface_case, int id) noexcept
{
    amrex::ignore_unused(id);
    switch (interface_case)
    {
        case InterfaceCase::neumann_constant: return BoundaryType::neumann;
        default:                              return BoundaryType::dirichlet;
    }
}

// g on a Dirichlet interface, h = dphi/dn on a Neumann one
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceBoundaryValue (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    amrex::ignore_unused(id, x, y, z);
    switch (interface_case)
    {
        case InterfaceCase::neumann_constant: return lgf_interface::NEUMANN_FLUX;
        default:                              return 1.0;
    }
}

// f outside the holes; its value inside them is never read
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceSource (InterfaceCase interface_case, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    amrex::ignore_unused(interface_case, x, y, z);
    return 0.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceExactSolution (InterfaceCase interface_case, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    switch (interface_case)
    {
        case InterfaceCase::neumann_constant: return neumannConstantSolution(x, y, z);
        default:                              return dirichletConstantSolution(x, y, z);
    }
}

// exact sigma at a point of interface id; NaN where there is no closed form
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interfaceExactDensity (InterfaceCase interface_case, int id, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    amrex::ignore_unused(id, x, y, z);
    switch (interface_case)
    {
        case InterfaceCase::neumann_constant: return lgf_interface::NEUMANN_FLUX;
        default:                              return dirichletConstantDensity();
    }
}

inline InterfaceFarField interfaceFarField (InterfaceCase interface_case) noexcept
{
    using namespace lgf_interface;
    InterfaceFarField far_field;
    switch (interface_case)
    {
        case InterfaceCase::neumann_constant:
            far_field.constant = 0.0;
            break;
        default:
            far_field.charge = 1.0;
            far_field.exact_constant = 1.0 - std::log(RADIUS) / (2.0 * PI);
            break;
    }
    return far_field;
}

#endif
