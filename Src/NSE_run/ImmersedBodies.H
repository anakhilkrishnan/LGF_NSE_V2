#ifndef IMMERSEDBODIES_H_
#define IMMERSEDBODIES_H_

#include <AMReX_REAL.H>
#include <AMReX_RealBox.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>

#include <algorithm>

#include <InitialSDF.H>     // SphereSDF and sphereSDF; InitialVorticity.H comes with it

// Static immersed bodies, felt by the flow through the projection (BodyProjection.H) when
// immersed_body = true. Same sign convention as InitialSDF.H: psi > 0 inside a body, psi < 0
// outside, |psi| = distance to its surface. Every body is a sphere (a circle in 2D) for now.
//
// Every case follows the same contract:
//   N_IMMERSED_BODIES : the number of bodies, one psi component each
//   immersedBody(b)   : body b, for b in [0, N_IMMERSED_BODIES)
// The geometry of a case that pairs bodies with a flow lives with the flow, in
// InitialVorticity.H, so that the two cannot drift apart.

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

// the cylinder of the 2D dipole-cylinder case (InitialVorticity.H)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SphereSDF dipoleCylinderBody () noexcept
{
    SphereSDF body;
    body.radius    = dipole_cylinder::body_radius;
    body.center[0] = dipole_cylinder::body_x;
    body.center[1] = dipole_cylinder::body_y;
    return body;
}

// ---------------------------------------------------------------------------
// The active case. The pipeline only ever calls N_IMMERSED_BODIES and immersedBody().
// ---------------------------------------------------------------------------
inline constexpr int N_IMMERSED_BODIES = 1;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SphereSDF immersedBody (int body) noexcept
{
    amrex::ignore_unused(body);
    return dipoleCylinderBody();
}

// ---------------------------------------------------------------------------
// Derived from the active case
// ---------------------------------------------------------------------------

// psi of body `body` at (x, y, z); the 2D build passes z = 0
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real immersedBodyLevelSet (int body, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    return sphereSDF(x, y, z, immersedBody(body));
}

// the box holding every body, for the domain manager to keep in the support
inline amrex::RealBox immersedBodiesBoundingBox ()
{
    amrex::Real lo[AMREX_SPACEDIM], hi[AMREX_SPACEDIM];
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { lo[d] = immersedBody(0).center[d]; hi[d] = lo[d]; }

    for (int body = 0; body < N_IMMERSED_BODIES; ++body)
    {
        const SphereSDF s = immersedBody(body);
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            lo[d] = std::min(lo[d], s.center[d] - s.radius);
            hi[d] = std::max(hi[d], s.center[d] + s.radius);
        }
    }
    return amrex::RealBox(lo, hi);
}

#endif
