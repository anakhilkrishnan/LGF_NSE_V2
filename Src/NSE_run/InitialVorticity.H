#ifndef INITIALVORTICITY_H_
#define INITIALVORTICITY_H_

#include <AMReX_REAL.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>

#include <cmath>

// uncomment below for running colliding rings test
#define RING_DIAG_LOWER_HALF

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real archerHashUniform (unsigned int x) noexcept          // lowbias32 integer hash -> [0, 1)
{
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return static_cast<amrex::Real>(x) * amrex::Real(2.3283064365386963e-10);
}

// ---------------------------------------------------------------------------
// General Gaussian-core vortex ring: any centre, any direction of travel.
//   omega = W(s) e_theta  (+ optional solenoidal centreline perturbation),
//   W(s)  = Gamma / (pi delta^2) exp(-s^2 / delta^2),  s = distance from the core centreline.
// The ring lies in the plane through `center` normal to `dir`; Gamma > 0 travels along +dir
// (Gamma < 0 is the same as reversing dir). The local frame (e1, e2, dir) is the identity for
// dir = +z, so the azimuthal angle -- and therefore the perturbation phases -- is measured from +x.
// 3D only (the 2D build only asks for comp = 2).
// ---------------------------------------------------------------------------
struct GaussianRing
{
    amrex::Real R         = 1.0;                // ring radius
    amrex::Real delta     = 0.2;                // core radius, exp(-s^2/delta^2) convention (sigma convention: delta = sqrt(2) sigma)
    amrex::Real Gamma     = 1.0;                // circulation; > 0 travels along +dir
    amrex::Real center[3] = {0.0, 0.0, 0.0};    // ring centre
    amrex::Real dir[3]    = {0.0, 0.0, 1.0};    // direction of travel (any nonzero length; normalised internally)
    amrex::Real cutoff    = 6.0;                // omega = 0 beyond cutoff*delta from the core (exp(-36) ~ 2e-16); <= 0: no cutoff

    // Optional centreline displacement  varsigma R sum_{n=1}^{nmodes} [A_n sin(n theta) + B_n cos(n theta)],
    // (A_n, B_n) = (cos phi_n, sin phi_n), phi_n random from `seed`, added as curl(a f W dir) so omega stays
    // divergence-free (see archerRingVorticity for the amplitude calibration). varsigma = 0 disables it.
    amrex::Real  varsigma = 0.0;
    int          nmodes   = 32;
    unsigned int seed     = 2008u;
};

// Local frame of a ring: (e1, e2) span the plane of the ring, d is the (unit) direction of travel.
struct RingFrame
{
    amrex::Real e1[3];
    amrex::Real e2[3];
    amrex::Real d[3];
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
RingFrame ringFrame (const GaussianRing& ring) noexcept
{
    // unit direction of travel
    amrex::Real d0 = ring.dir[0], d1 = ring.dir[1], d2 = ring.dir[2];
    const amrex::Real dn = std::sqrt(d0*d0 + d1*d1 + d2*d2);
    d0 /= dn; d1 /= dn; d2 /= dn;

    // Right-handed orthonormal frame (e1, e2, d), stable for every d: on d2 >= 0 it is the smallest
    // rotation taking +z to d (identity for d = +z); on d2 < 0 it is built about -z (d = -z gives
    // e1 = +x, e2 = -y, i.e. the half-turn about x).
    const amrex::Real sg = (d2 >= 0.0) ? amrex::Real(1.0) : amrex::Real(-1.0);
    const amrex::Real a  = amrex::Real(-1.0) / (sg + d2);
    const amrex::Real b  = d0 * d1 * a;

    RingFrame fr;
    fr.e1[0] = amrex::Real(1.0) + sg * d0 * d0 * a; fr.e1[1] = sg * b;                  fr.e1[2] = -sg * d0;
    fr.e2[0] = b;                                   fr.e2[1] = sg + d1 * d1 * a;        fr.e2[2] = -d1;
    fr.d[0]  = d0;                                  fr.d[1]  = d1;                      fr.d[2]  = d2;
    return fr;
}

// The centreline perturbation of a ring: f(theta) = sum_{n=1}^{nmodes} [A_n sin(n theta) + B_n cos(n theta)] and
// fp = df/dtheta, at the azimuth (c1, s1) = (cos theta, sin theta) of the ring frame; (A_n, B_n) = (cos phi_n, sin phi_n)
// with phi_n random from `seed`. The perturbation is a radial displacement of the centreline in the plane of the
// ring, r = R + varsigma R f(theta).
//
// (A_n, B_n) depend only on (seed, n). The GPU recomputes them at every call, which is cheap there. On a CPU they were
// ~70% of a call near a core (measured: 440 ns per initialVorticity call of the three seeded rings, 137 ns with the
// coefficients cached), so the host keeps them: a few slots per thread, keyed by seed, filled with the same std::cos
// and std::sin, hence identical values.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ringModePhase (const GaussianRing& ring, int n) noexcept
{
    constexpr amrex::Real twopi = 6.283185307179586;
    return twopi * archerHashUniform(ring.seed * 2654435761u + static_cast<unsigned int>(n));
}

#if !AMREX_DEVICE_COMPILE
struct RingModeCoefficients
{
    static constexpr int MAX_MODES = 64;
    unsigned int seed = 0;
    int          nmodes = 0;                                    // 0: empty slot
    amrex::Real  A[MAX_MODES];
    amrex::Real  B[MAX_MODES];
};

// this thread's coefficients of the ring's seed, computed on first use; nullptr if nmodes exceeds the table
inline const RingModeCoefficients* ringModeCoefficients (const GaussianRing& ring) noexcept
{
    if (ring.nmodes > RingModeCoefficients::MAX_MODES) { return nullptr; }
    constexpr unsigned int NSLOT = 8;                           // seeds in use at once (three rings: 3)
    thread_local RingModeCoefficients slot[NSLOT];
    RingModeCoefficients& e = slot[ring.seed % NSLOT];
    if (e.seed != ring.seed || e.nmodes < ring.nmodes)
    {
        for (int n = 1; n <= ring.nmodes; ++n)
        {
            const amrex::Real phi = ringModePhase(ring, n);
            e.A[n-1] = std::cos(phi);
            e.B[n-1] = std::sin(phi);
        }
        e.seed = ring.seed;
        e.nmodes = ring.nmodes;
    }
    return &e;
}
#endif

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void ringModeSum (const GaussianRing& ring, amrex::Real c1, amrex::Real s1, amrex::Real& f, amrex::Real& fp) noexcept
{
#if !AMREX_DEVICE_COMPILE
    const RingModeCoefficients* coef = ringModeCoefficients(ring);
#endif
    amrex::Real cn = 1.0, sn = 0.0;
    f = 0.0; fp = 0.0;
    for (int n = 1; n <= ring.nmodes; ++n)
    {
        const amrex::Real cnew = cn*c1 - sn*s1;                 // cos(n theta), sin(n theta) by recurrence
        sn = sn*c1 + cn*s1;
        cn = cnew;
#if AMREX_DEVICE_COMPILE
        const amrex::Real phi = ringModePhase(ring, n);
        const amrex::Real An = std::cos(phi), Bn = std::sin(phi);
#else
        amrex::Real An, Bn;
        if (coef) { An = coef->A[n-1]; Bn = coef->B[n-1]; }
        else      { const amrex::Real phi = ringModePhase(ring, n); An = std::cos(phi); Bn = std::sin(phi); }
#endif
        f  += An * sn + Bn * cn;                                // A_n sin(n theta) + B_n cos(n theta)
        fp += n * (An * cn - Bn * sn);                          // d f / d theta
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ringVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z,
                           const GaussianRing& ring) noexcept
{
    const RingFrame fr = ringFrame(ring);

    // local coordinates: (X, Y) in the plane of the ring, Z along the direction of travel
    const amrex::Real px = x - ring.center[0], py = y - ring.center[1], pz = z - ring.center[2];
    const amrex::Real X = px*fr.e1[0] + py*fr.e1[1] + pz*fr.e1[2];
    const amrex::Real Y = px*fr.e2[0] + py*fr.e2[1] + pz*fr.e2[2];
    const amrex::Real Z = px*fr.d[0]  + py*fr.d[1]  + pz*fr.d[2];

    const amrex::Real r = std::sqrt(X*X + Y*Y);
    if (r == 0.0) { return 0.0; }                               // axis: omega ~ exp(-R^2/delta^2)
    const amrex::Real s2 = (r - ring.R)*(r - ring.R) + Z*Z;
    if (ring.cutoff > 0.0 && s2 > ring.cutoff * ring.cutoff * ring.delta * ring.delta) { return 0.0; }

    const amrex::Real W  = ring.Gamma / (amrex::Math::pi<amrex::Real>() * ring.delta * ring.delta)
                         * std::exp(-s2 / (ring.delta * ring.delta));
    const amrex::Real c1 = X / r, s1 = Y / r;                   // cos(theta), sin(theta) in the ring frame

    // local components; the local "3" component is zero (both parts lie in planes normal to dir)
    amrex::Real w1 = -W * s1;
    amrex::Real w2 =  W * c1;

    if (ring.varsigma != 0.0)
    {
        const amrex::Real g = -2.0 * (r - ring.R) / (ring.delta * ring.delta);    // (dW/dr) / W
        amrex::Real f, fp;
        ringModeSum(ring, c1, s1, f, fp);
        // Near-axis taper: psi = amp f W T(r). Untapered, the fp/r term is singular on the ring's own axis
        // (theta is undefined there but W ~ exp(-R^2/delta^2) is not exactly zero), which blows up at grid
        // points that sit on an off-centre or tilted axis up to round-off. T = 3q^2 - 2q^3 (q = r/rt) ~ r^2
        // removes the singularity; T = 1, T' = 0 for r >= rt, so the core is exactly the untapered form and
        // omega stays exactly divergence-free (psi is C^1).
        const amrex::Real rt = 0.1 * ring.R;
        amrex::Real T = 1.0, Tp = 0.0;
        if (r < rt) { const amrex::Real q = r / rt; T = q*q*(3.0 - 2.0*q); Tp = 6.0*q*(1.0 - q) / rt; }
        const amrex::Real amp = ring.varsigma * ring.R;
        // curl(psi e3) in the ring frame = (d psi/dY, -d psi/dX, 0)
        w1 += amp * W * (fp * X * T / (r*r) + f * (g*T + Tp) * s1);
        w2 += amp * W * (fp * Y * T / (r*r) - f * (g*T + Tp) * c1);
    }

    return w1 * fr.e1[comp] + w2 * fr.e2[comp];                // back to global (x, y, z) components
}

// Radial displacement varsigma R f(theta) of the ring's centreline at the azimuth of the point (x, y, z): the
// perturbed core sits at r = R + ringRadialDisplacement. Zero for an unperturbed ring (and on the axis). This is the
// first-order shift of the vorticity above: omega_theta = W(r - amp f) to first order, so it marks where the core is.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ringRadialDisplacement (amrex::Real x, amrex::Real y, amrex::Real z, const GaussianRing& ring) noexcept
{
    if (ring.varsigma == 0.0) { return 0.0; }

    const RingFrame fr = ringFrame(ring);
    const amrex::Real px = x - ring.center[0], py = y - ring.center[1], pz = z - ring.center[2];
    const amrex::Real X = px*fr.e1[0] + py*fr.e1[1] + pz*fr.e1[2];
    const amrex::Real Y = px*fr.e2[0] + py*fr.e2[1] + pz*fr.e2[2];
    const amrex::Real r = std::sqrt(X*X + Y*Y);
    if (r == 0.0) { return 0.0; }

    amrex::Real f, fp;
    ringModeSum(ring, X / r, Y / r, f, fp);
    return ring.varsigma * ring.R * f;
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

// Thin viscous vortex ring, Gaussian core (Liska & Colonius 2016, Eq. 53), at the origin, travelling in +z.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vortexRingVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    GaussianRing ring;                                          // R = 1, delta = 0.2, Gamma = 1
    return ringVorticity(comp, x, y, z, ring);
}

// Archer et al. (2008) case B3: the ring above with a small random centreline perturbation.
// archer_varsigma is the amplitude, in this solenoidal form (calibration in archerRingVorticity); other cases
// quote theirs as a multiple of it.
constexpr amrex::Real archer_varsigma = 5.3e-5;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real archerRingVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    GaussianRing ring;                                          // R = 1, delta = 0.2, Gamma = 1
    // Archer et al. use varsigma = 2e-4 in their (non-solenoidal, then projected) form. The solenoidal form also
    // carries the full tilt of the displaced vorticity, which puts 3.4-4.2x more velocity amplitude into the
    // unstable band n = 9-11 for the same displacement; 5.3e-5 = 2e-4 / 3.8 matches their amplitude at n = 10
    // (within 12% for n = 9-11), so their timeline (still linear at t = 47.5) carries over.
    ring.varsigma = archer_varsigma;
    ring.nmodes   = 32;                                         // modes n = 1..32 (thin core)
    ring.seed     = 2008u;                                      // realisation of the random phases
    return ringVorticity(comp, x, y, z, ring);
}

// Head-on collision of two coaxial Gaussian-core rings, axis along z.
// Lower ring (z = -z0) travels in +z; upper ring (z = +z0) travels in -z.
// The field is antisymmetric about z = 0: total impulse I = 0, and u_z = 0 on the mid-plane.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real collidingRingsVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    constexpr amrex::Real z0 = 1.25;                            // half the initial centre separation

    GaussianRing ring;
    ring.R     = 1.0;
    ring.delta = 0.14142135623730950;                           // sqrt(2) * 0.1, i.e. sigma = 0.1
    ring.Gamma = 1.0;

    ring.center[2] = -z0; ring.dir[2] =  1.0;
    amrex::Real w = ringVorticity(comp, x, y, z, ring);
    ring.center[2] =  z0; ring.dir[2] = -1.0;
    return w + ringVorticity(comp, x, y, z, ring);
}

// Collision with shear-free walls R0 behind each ring, represented by first-order image rings.
// The image series is truncated, so the walls are only approximately shear-free
// (u_z ~ 0.0075 on the axis at each wall at t = 0, ~2.5% of a ring's self-speed).
namespace collision_params
{
    constexpr amrex::Real R = 1.0, delta = 0.1, Gamma = 1.0;
    constexpr amrex::Real z0 = 1.25;                            // rings at +-z0
    constexpr amrex::Real zw = z0 + 1.0;                        // stress-free walls R0 behind each ring
    constexpr amrex::Real zi = 2.0*zw - z0;                     // image rings
}
// #define RING_DIAG_ZLO (-collision_params::zw)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real collidingRingsWithWallImageVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    using namespace collision_params;
    const amrex::Real zc[4]   = {-z0,  z0, -zi,  zi};           // physical rings, then their images
    const amrex::Real dirz[4] = {1.0, -1.0, -1.0, 1.0};         // direction of travel along z

    GaussianRing ring;
    ring.R = R; ring.delta = delta; ring.Gamma = Gamma;
    amrex::Real w = 0.0;
    for (int k = 0; k < 4; ++k)
    {
        ring.center[2] = zc[k]; ring.dir[2] = dirz[k];
        w += ringVorticity(comp, x, y, z, ring);
    }
    return w;
}

// Head-on collision of two thin rings, Yu, Dorschner & Colonius (Yu 2021, Sec. 2.7, Eq. 2.69): R = 1,
// delta/R = 0.2, Gamma = 1 (Re = Gamma/nu = 7500 comes from invRe), axis along z. Ring 0 sits at z = -half_gap and
// travels in +z, ring 1 at z = +half_gap travels in -z. Each carries an independent centreline perturbation on modes
// n = 1..32 (Shariff, Verzicco & Orlandi 1994): 3e-4 of the diameter 2R, i.e. 6e-4 R, 3x Archer's displacement, in
// the same non-solenoidal-then-projected form; hence 3 archer_varsigma here (calibration in archerRingVorticity).
// yuCollisionRing(k, half_gap) is the single source of the geometry.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
GaussianRing yuCollisionRing (int k, amrex::Real half_gap) noexcept
{
    const amrex::Real side = (k == 0) ? amrex::Real(-1.0) : amrex::Real(1.0);   // ring 0 below the mid-plane

    GaussianRing ring;                                          // R = 1, delta = 0.2, Gamma = 1
    ring.center[2] = side * half_gap;
    ring.dir[2]    = -side;                                     // both travel towards z = 0
    ring.varsigma  = 3.0 * archer_varsigma;
    ring.nmodes    = 32;
    ring.seed      = 2021u + static_cast<unsigned int>(k);      // independent phases per ring
    return ring;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real yuCollisionPairVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real half_gap) noexcept
{
    return ringVorticity(comp, x, y, z, yuCollisionRing(0, half_gap))
         + ringVorticity(comp, x, y, z, yuCollisionRing(1, half_gap));
}

// Yu's case: centre-to-centre distance R + delta = 1.2.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real yuCollisionVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    constexpr amrex::Real half_gap = 0.6;
    return yuCollisionPairVorticity(comp, x, y, z, half_gap);
}

// The same pair started 32 R apart, to time the Poisson solvers on a sparse layout. With delta/dx = 16,
// max_grid_size = 16, n_buffer_box = 2 and support_threshold = 1e-4, the snug domain fills about 10% of its
// bounding box. The rings close at about 0.5 Gamma/R, so they stay two isolated rings for the first ~10^4 steps.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real yuCollisionFarVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    constexpr amrex::Real half_gap = 16.0;
    return yuCollisionPairVorticity(comp, x, y, z, half_gap);
}

// Three identical Gaussian-core rings centred on the vertices of an equilateral triangle.
// The triangle lies in the plane z = z0 with its centroid on the z axis and one vertex on +y, so the
// configuration is symmetric under 120-degree rotations about z. With tilt = 0 all three rings lie in
// the plane of the triangle and travel in +z; tilt > 0 inclines each ring's direction of travel toward
// the centroid (tilt < 0: away from it). At tilt = pi/2 the axes lie in the plane of the triangle and
// point at the centroid, the rings stand perpendicular to it, and the three collide at the centre.
// Closest approach of neighbouring cores (centre to centre): side - 2R at tilt = 0, side - R at
// tilt = pi/2. Each ring carries Archer's centreline perturbation (all modes n = 1..nmodes at one amplitude,
// independent random phases per ring), seed_gain times Archer's amplitude, to trip the instability during the
// approach and collision.
// threeRingTriangleRing(k) is the single source of the geometry: InitialSDF.H marks the same cores.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
GaussianRing threeRingTriangleRing (int k) noexcept
{
    constexpr amrex::Real R        = 1.0;   // ring radius
    constexpr amrex::Real delta    = 0.25;  // core radius
    constexpr amrex::Real Gamma    = 1.0;   // circulation of each ring
    constexpr amrex::Real side     = 1.88;  // triangle side = centre-to-centre distance
    constexpr amrex::Real z0       = 0.0;   // plane of the triangle
    constexpr amrex::Real tilt     = 1.5707963267948966;   // pi/2 towards the centroid [rad]
    constexpr amrex::Real seed_gain = 100.0; // perturbation amplitude as a multiple of Archer's (0 = unperturbed)
    constexpr amrex::Real varsigma = seed_gain * archer_varsigma;   // per-ring centreline perturbation; seeds differ per ring

    constexpr amrex::Real rho = side * 0.57735026918962576;     // circumradius, side / sqrt(3)
    constexpr amrex::Real h   = 0.86602540378443865;            // sqrt(3) / 2
    const amrex::Real ux[3] = {0.0, -h,   h  };                 // unit vectors centroid -> vertex k
    const amrex::Real uy[3] = {1.0, -0.5, -0.5};                // (90, 210, 330 degrees)
    const amrex::Real st = std::sin(tilt), ct = std::cos(tilt);

    GaussianRing ring;
    ring.R = R; ring.delta = delta; ring.Gamma = Gamma;
    ring.center[0] = rho * ux[k]; ring.center[1] = rho * uy[k]; ring.center[2] = z0;
    ring.dir[0]    = -st * ux[k]; ring.dir[1]    = -st * uy[k]; ring.dir[2]    = ct;
    ring.varsigma  = varsigma;
    ring.nmodes    = 16;                                        // modes n = 1..32, as in archerRingVorticity
    ring.seed      = 2008u + static_cast<unsigned int>(k);      // ring 0 has Archer's realisation of the phases
    return ring;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real threeRingTriangleVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    amrex::Real w = 0.0;
    for (int k = 0; k < 3; ++k) { w += ringVorticity(comp, x, y, z, threeRingTriangleRing(k)); }
    return w;
}

#if AMREX_SPACEDIM == 2
// Radially symmetric decaying vortex (Shukla & Giri 2014, Sec. 5.3.1), omega = omega_z(r).
// Analytic decay: omega(r,t) = omega_0 (r0^2/s^2)^2 (1 - r^2/s^2) exp(-r^2/s^2), s^2 = r0^2 + 4 nu t.
// 2D only: in 3D this is an infinite vortex column, not a compact field.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real decayingVortexVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    constexpr amrex::Real r0      = 0.1;
    constexpr amrex::Real omega_0 = 4.663287963194248 / r0; // 2 sqrt(2e) / r0
    constexpr amrex::Real xc = 0.0, yc = 0.0;               // vortex centre

    amrex::ignore_unused(z);
    if (comp != 2) { return 0.0; }

    const amrex::Real s = ((x - xc)*(x - xc) + (y - yc)*(y - yc)) / (r0*r0);
    return omega_0 * (1.0 - s) * std::exp(-s);
}
#endif

// ---------------------------------------------------------------------------
// The circular cylinder of the 2D immersed-body cases below: diameter 1, centred at the origin.
// ImmersedBodies.H places the body from it. The body is felt only through the projection
// (BodyProjection.H): no flow through its surface, nothing else.
// ---------------------------------------------------------------------------
namespace cylinder_2d
{
    constexpr amrex::Real x      = 0.0;         // centre
    constexpr amrex::Real y      = 0.0;
    constexpr amrex::Real radius = 0.5;         // D = 1
}

// ---------------------------------------------------------------------------
// 2D vortex dipole meeting the cylinder: two Gaussian vortices of opposite sign, b above and below
// the x axis, travelling in +x at about Gamma / (4 pi b) (Gamma > 0 on top) towards it. No free
// stream: set Ux = 0 in FreestreamVelocity.H with this case.
// ---------------------------------------------------------------------------
namespace dipole_cylinder
{
    constexpr amrex::Real Gamma  = 1.0;                 // circulation of each vortex; Re = Gamma / nu comes from invRe
    constexpr amrex::Real b      = cylinder_2d::radius; // half-separation of the vortices: the cylinder's radius
    constexpr amrex::Real delta  = 0.1;                 // core radius, exp(-r^2/delta^2) convention (delta / b = 0.2)
    constexpr amrex::Real x0     = -1.5;                // initial dipole centre: 2b upstream of the cylinder's surface
    constexpr amrex::Real cutoff = 6.0;                 // omega = 0 beyond cutoff*delta from a core (exp(-36) ~ 2e-16)
}

// one Gaussian vortex, omega_z = Gamma / (pi delta^2) exp(-s^2 / delta^2), s = distance to (xc, yc)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real gaussianVortex2D (amrex::Real x, amrex::Real y, amrex::Real xc, amrex::Real yc,
                              amrex::Real Gamma, amrex::Real delta, amrex::Real cutoff) noexcept
{
    const amrex::Real s2 = (x - xc)*(x - xc) + (y - yc)*(y - yc);
    if (cutoff > 0.0 && s2 > cutoff * cutoff * delta * delta) { return 0.0; }
    return Gamma / (amrex::Math::pi<amrex::Real>() * delta * delta) * std::exp(-s2 / (delta * delta));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dipoleCylinderVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    using namespace dipole_cylinder;
    amrex::ignore_unused(z);
    if (comp != 2) { return 0.0; }

    return gaussianVortex2D(x, y, x0,  b,  Gamma, delta, cutoff)       // top: counter-clockwise
         + gaussianVortex2D(x, y, x0, -b, -Gamma, delta, cutoff);      // bottom: clockwise
}

// ---------------------------------------------------------------------------
// 2D flow past the cylinder: a uniform stream, U = 1 in +x (set Ux = 1 in FreestreamVelocity.H
// with this case), and no vorticity at t = 0. The first projection turns the stream into
// potential flow around the cylinder; whatever vorticity appears afterwards comes from the wall.
// Re = U D / nu = 1 / invRe.
// ---------------------------------------------------------------------------
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real cylinderFreestreamVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
    amrex::ignore_unused(comp, x, y, z);
    return 0.0;
}

// ---------------------------------------------------------------------------
// Initial vorticity omega_0(x, y, z). Every case follows the same contract:
//   comp    : physical direction of the component (0 = x, 1 = y, 2 = z)
//   x, y, z : physical coordinates (the 2D build passes z = 0 and only asks for comp = 2)
//   returns : component comp of omega_0 at (x, y, z)
// omega_0 must be divergence-free and effectively compactly supported.
// Ring cases are built from ringVorticity(); parameters live inside each case, edit them there.
// ---------------------------------------------------------------------------

// The active case, one per dimension. The pipeline only ever calls this function.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real initialVorticity (int comp, amrex::Real x, amrex::Real y, amrex::Real z) noexcept
{
#if AMREX_SPACEDIM == 2
    // return decayingVortexVorticity(comp, x, y, z);
    // return dipoleCylinderVorticity(comp, x, y, z);       // with Ux = 0 in FreestreamVelocity.H
    return cylinderFreestreamVorticity(comp, x, y, z);      // with Ux = 1 in FreestreamVelocity.H
#else
    // return vortexRingVorticity(comp, x, y, z);
    // return archerRingVorticity(comp, x, y, z);
    // return collidingRingsVorticity(comp, x, y, z);
    // return collidingRingsWithWallImageVorticity(comp, x, y, z);
    // return threeRingTriangleVorticity(comp, x, y, z);
    // return yuCollisionVorticity(comp, x, y, z);
    return yuCollisionFarVorticity(comp, x, y, z);
#endif
}

#endif