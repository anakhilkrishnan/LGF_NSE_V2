#ifndef LEVELSETSAMPLING_H_
#define LEVELSETSAMPLING_H_

#include <AMReX_Algorithm.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>

#include <InterfaceReinit.H>
#include <SharpInterfaceTypes.H>

// device kernels for reading an interface off its signed distance function psi: the value,
// gradient and Hessian of the interpolant of psi at a point, the closest point on its zero set,
// and the normal, tangents and curvature there. The interpolant is the tensor-product Lagrange
// interpolant of InterfaceReinit.H (degree P - 1 on P^d cells, re-centred on the cell holding
// the point). In 3D the interpolant and the closest point are InterfaceReinit.H's own
// (interpolatePsi, closestPoint: Saye's high-order closest point); in 2D they are the
// add-ons below, written step for step like the 3D ones.

inline constexpr int SHARP_N_HESSIAN = AMREX_SPACEDIM * (AMREX_SPACEDIM + 1) / 2;

// value, gradient and Hessian of the interpolant at a point; Hessian entries (xx, yy, xy) in 2D
// and (xx, yy, zz, xy, xz, yz) in 3D, as InterfaceReinit.H's InterpValue
struct LevelSetSample
{
    amrex::Real v = 0.0;
    amrex::Real g[AMREX_SPACEDIM] = {};
    amrex::Real h[SHARP_N_HESSIAN] = {};
};

// entry (a, b) of the Hessian held by a sample
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real hessianEntry(const LevelSetSample& f, int a, int b)
{
    if (a == b) { return f.h[a]; }
#if (AMREX_SPACEDIM == 2)
    return f.h[2];
#else
    const int lo = amrex::min(a, b), hi = amrex::max(a, b);
    return (lo == 0) ? f.h[2 + hi] : f.h[5];
#endif
}

// solve A z = b in place (b becomes z) by Gaussian elimination with partial pivoting; false when
// A is numerically singular. The 2D counterpart of InterfaceReinit.H's solve4
template <int N>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool solveDense(amrex::Real A[N][N], amrex::Real b[N])
{
    for (int c = 0; c < N; ++c)
    {
        int piv = c;
        amrex::Real best = amrex::Math::abs(A[c][c]);
        for (int r = c + 1; r < N; ++r)
        {
            if (amrex::Math::abs(A[r][c]) > best) { best = amrex::Math::abs(A[r][c]); piv = r; }
        }
        if (!(best > 1.0e-14)) { return false; }
        if (piv != c)
        {
            for (int q = 0; q < N; ++q) { const amrex::Real tmp = A[c][q]; A[c][q] = A[piv][q]; A[piv][q] = tmp; }
            const amrex::Real tmp = b[c]; b[c] = b[piv]; b[piv] = tmp;
        }
        for (int r = c + 1; r < N; ++r)
        {
            const amrex::Real fct = A[r][c] / A[c][c];
            for (int q = c; q < N; ++q) { A[r][q] -= fct * A[c][q]; }
            b[r] -= fct * b[c];
        }
    }
    for (int r = N - 1; r >= 0; --r)
    {
        amrex::Real s = b[r];
        for (int q = r + 1; q < N; ++q) { s -= A[r][q] * b[q]; }
        b[r] = s / A[r][r];
    }
    return true;
}

#if (AMREX_SPACEDIM == 2)

// the interpolant of psi at physical point y, from the P^2 cells around it; false when that
// stencil is not inside phi's box (valid + ghost cells). 2D add-on of interpolatePsi
template <int P>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool interpolatePsi2D(amrex::Array4<amrex::Real const> const& phi, const amrex::Real y[2],
                      amrex::GpuArray<amrex::Real, 2> const& problo,
                      amrex::GpuArray<amrex::Real, 2> const& invdx, LevelSetSample& f)
{
    constexpr int first = 1 - P / 2;
    int base[2];
    amrex::Real w[2][P], dw[2][P], d2w[2][P];
    for (int d = 0; d < 2; ++d)
    {
        const amrex::Real s = (y[d] - problo[d]) * invdx[d] - 0.5;
        const amrex::Real c = std::floor(s);
        base[d] = static_cast<int>(c) + first;
        lagrangeWeights<P>(s - c, w[d], dw[d], d2w[d]);
    }
    if (!phi.contains(base[0], base[1], 0) || !phi.contains(base[0] + P - 1, base[1] + P - 1, 0)) { return false; }

    // contract y, then x
    amrex::Real v = 0.0, gx = 0.0, gy = 0.0, hxx = 0.0, hyy = 0.0, hxy = 0.0;
    for (int a = 0; a < P; ++a)
    {
        amrex::Real s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int b = 0; b < P; ++b)
        {
            const amrex::Real val = phi(base[0] + a, base[1] + b, 0);
            s0 += w[1][b] * val;
            s1 += dw[1][b] * val;
            s2 += d2w[1][b] * val;
        }
        v   += w[0][a] * s0;
        gx  += dw[0][a] * s0;
        gy  += w[0][a] * s1;
        hxx += d2w[0][a] * s0;
        hyy += w[0][a] * s2;
        hxy += dw[0][a] * s1;
    }

    f.v = v;
    f.g[0] = gx * invdx[0];
    f.g[1] = gy * invdx[1];
    f.h[0] = hxx * invdx[0] * invdx[0];
    f.h[1] = hyy * invdx[1] * invdx[1];
    f.h[2] = hxy * invdx[0] * invdx[1];
    return true;
}

// closest point y on the zero set of the interpolant to x: projection along the gradient from x,
// then Newton on the Lagrangian of min |y - x|^2 subject to p(y) = 0, with the steps, limits and
// convergence test of InterfaceReinit.H's closestPoint. 2D add-on of closestPoint (from_x = true)
template <int P>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool closestPoint2D(amrex::Array4<amrex::Real const> const& phi, const amrex::Real x[2], amrex::Real y[2],
                    amrex::GpuArray<amrex::Real, 2> const& problo,
                    amrex::GpuArray<amrex::Real, 2> const& invdx, amrex::Real h, amrex::Real reach)
{
    constexpr amrex::Real tiny = 1.0e-24;
    const amrex::Real reach2 = reach * reach;
    auto dist2 = [&] () { return (x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]); };
    LevelSetSample f;

    y[0] = x[0];
    y[1] = x[1];
    for (int it = 0; it < REINIT_N_PROJ; ++it)
    {
        if (!interpolatePsi2D<P>(phi, y, problo, invdx, f)) { return false; }
        const amrex::Real gg = f.g[0] * f.g[0] + f.g[1] * f.g[1];
        if (!(gg > tiny)) { return false; }
        const amrex::Real st[2] = {-f.v * f.g[0] / gg, -f.v * f.g[1] / gg};
        const amrex::Real ns = std::sqrt(st[0] * st[0] + st[1] * st[1]);
        const amrex::Real sc = (ns > REINIT_STEP_PROJ * h) ? REINIT_STEP_PROJ * h / ns : 1.0;
        y[0] += sc * st[0];
        y[1] += sc * st[1];
        if (dist2() > reach2) { return false; }
    }

    if (!interpolatePsi2D<P>(phi, y, problo, invdx, f)) { return false; }
    amrex::Real gg = f.g[0] * f.g[0] + f.g[1] * f.g[1];
    if (!(gg > tiny)) { return false; }
    amrex::Real lam = ((x[0] - y[0]) * f.g[0] + (x[1] - y[1]) * f.g[1]) / gg;

    for (int it = 0; it < REINIT_N_NEWTON; ++it)
    {
        if (it > 0 && !interpolatePsi2D<P>(phi, y, problo, invdx, f)) { return false; }

        // [I + lam H, grad p; grad p^T, 0] [dy; dlam] = -[y - x + lam grad p; p]
        amrex::Real A[3][3] = {{1.0 + lam * f.h[0], lam * f.h[2],       f.g[0]},
                               {lam * f.h[2],       1.0 + lam * f.h[1], f.g[1]},
                               {f.g[0],             f.g[1],             0.0}};
        amrex::Real b[3] = {-(y[0] - x[0] + lam * f.g[0]), -(y[1] - x[1] + lam * f.g[1]), -f.v};
        if (!solveDense<3>(A, b)) { return false; }

        const amrex::Real ns = std::sqrt(b[0] * b[0] + b[1] * b[1]);
        const amrex::Real sc = (ns > REINIT_STEP_NEWTON * h) ? REINIT_STEP_NEWTON * h / ns : 1.0;
        y[0] += sc * b[0];
        y[1] += sc * b[1];
        lam += sc * b[2];
        if (dist2() > reach2) { return false; }
    }

    if (!interpolatePsi2D<P>(phi, y, problo, invdx, f)) { return false; }
    gg = f.g[0] * f.g[0] + f.g[1] * f.g[1];
    if (!(gg > tiny)) { return false; }

    const amrex::Real res_surface = amrex::Math::abs(f.v) / std::sqrt(gg);
    const amrex::Real ra[2] = {y[0] - x[0] + lam * f.g[0], y[1] - x[1] + lam * f.g[1]};
    const amrex::Real res_angle = std::sqrt(ra[0] * ra[0] + ra[1] * ra[1]);
    const amrex::Real dist = std::sqrt(dist2());

    return res_surface <= REINIT_TOL_SURFACE * h && res_angle <= REINIT_TOL_ANGLE * amrex::max(dist, h);
}

#endif

// the interpolant of psi at y, in either dimension
template <int P>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool sampleLevelSet(amrex::Array4<amrex::Real const> const& phi, const amrex::Real y[AMREX_SPACEDIM],
                    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& problo,
                    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& invdx, LevelSetSample& f)
{
#if (AMREX_SPACEDIM == 2)
    return interpolatePsi2D<P>(phi, y, problo, invdx, f);
#else
    InterpValue fv;
    if (!interpolatePsi<P>(phi, y, problo, invdx, fv)) { return false; }
    f.v = fv.v;
    for (int d = 0; d < 3; ++d) { f.g[d] = fv.g[d]; }
    for (int q = 0; q < 6; ++q) { f.h[q] = fv.h[q]; }
    return true;
#endif
}

// the closest point y on the zero set of the interpolant to x, in either dimension
template <int P>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool projectToLevelSet(amrex::Array4<amrex::Real const> const& phi, const amrex::Real x[AMREX_SPACEDIM],
                       amrex::Real y[AMREX_SPACEDIM], amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& problo,
                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& invdx, amrex::Real h, amrex::Real reach)
{
#if (AMREX_SPACEDIM == 2)
    return closestPoint2D<P>(phi, x, y, problo, invdx, h, reach);
#else
    return closestPoint<P>(phi, x, y, true, problo, invdx, h, reach);
#endif
}

// an orthonormal tangent frame of a unit normal: in 2D the normal turned a quarter anticlockwise,
// in 3D the frame of ringFrame() (InitialVorticity.H), stable for every direction
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void surfaceFrame(const amrex::Real n[AMREX_SPACEDIM], amrex::Real t[SHARP_N_TANGENT][AMREX_SPACEDIM])
{
#if (AMREX_SPACEDIM == 2)
    t[0][0] = -n[1];
    t[0][1] = n[0];
#else
    const amrex::Real sg = (n[2] >= 0.0) ? amrex::Real(1.0) : amrex::Real(-1.0);
    const amrex::Real a = amrex::Real(-1.0) / (sg + n[2]);
    const amrex::Real b = n[0] * n[1] * a;
    t[0][0] = amrex::Real(1.0) + sg * n[0] * n[0] * a; t[0][1] = sg * b;            t[0][2] = -sg * n[0];
    t[1][0] = b;                                       t[1][1] = sg + n[1] * n[1] * a; t[1][2] = -n[1];
#endif
}

// the unit normal (out of the hole) and tangents of the surface through a sample
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void surfaceNormal(const LevelSetSample& f, amrex::Real n[AMREX_SPACEDIM], amrex::Real t[SHARP_N_TANGENT][AMREX_SPACEDIM])
{
    amrex::Real gn = 0.0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { gn += f.g[d] * f.g[d]; }
    gn = std::sqrt(gn);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { n[d] = -f.g[d] / gn; }
    surfaceFrame(n, t);
}

// curvature of the surface through a sample: K = -P H P / |grad psi|, P = I - n n^T. Returns
// kappa = tr K (the sum of the principal curvatures, div n) and e_dir^T K e_dir
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void surfaceCurvature(const LevelSetSample& f, const amrex::Real n[AMREX_SPACEDIM], int dir,
                      amrex::Real& kappa, amrex::Real& kappa_dir)
{
    amrex::Real gn = 0.0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { gn += f.g[d] * f.g[d]; }
    gn = std::sqrt(gn);

    // tr(P H P) = tr H - n^T H n, and (P e_dir)^T H (P e_dir) with P e_dir = e_dir - n_dir n
    amrex::Real trace_h = 0.0, nhn = 0.0, ehe = 0.0;
    amrex::Real pe[AMREX_SPACEDIM];
    for (int a = 0; a < AMREX_SPACEDIM; ++a) { pe[a] = ((a == dir) ? 1.0 : 0.0) - n[dir] * n[a]; }
    for (int a = 0; a < AMREX_SPACEDIM; ++a)
    {
        trace_h += f.h[a];
        for (int b = 0; b < AMREX_SPACEDIM; ++b)
        {
            const amrex::Real hab = hessianEntry(f, a, b);
            nhn += n[a] * hab * n[b];
            ehe += pe[a] * hab * pe[b];
        }
    }
    kappa = -(trace_h - nhn) / gn;
    kappa_dir = -ehe / gn;
}

// root in (0, 1) of the interpolant restricted to the grid line through the nodes first ... first
// + P - 1 (first = 1 - P/2) around an arm from node 0 to node 1, given their values q[]. On the
// line the tensor-product interpolant is exactly this 1D interpolant. Safeguarded Newton: a step
// leaving the bracket is replaced by bisection
template <int P>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real armRoot(const amrex::Real q[P])
{
    auto evaluate = [&] (amrex::Real t, amrex::Real& p, amrex::Real& dp)
    {
        amrex::Real w[P], dw[P], d2w[P];
        lagrangeWeights<P>(t, w, dw, d2w);
        p = 0.0;
        dp = 0.0;
        for (int m = 0; m < P; ++m) { p += w[m] * q[m]; dp += dw[m] * q[m]; }
    };

    constexpr int node0 = P / 2 - 1;   // index of node 0 in q
    amrex::Real lo = 0.0, hi = 1.0;
    const bool is_positive_lo = q[node0] > 0.0;
    amrex::Real t = q[node0] / (q[node0] - q[node0 + 1]);   // linear estimate
    t = amrex::Clamp(t, amrex::Real(1.0e-12), amrex::Real(1.0 - 1.0e-12));

    for (int it = 0; it < 60; ++it)
    {
        amrex::Real p, dp;
        evaluate(t, p, dp);
        if ((p > 0.0) == is_positive_lo) { lo = t; } else { hi = t; }
        if (amrex::Math::abs(p) <= 1.0e-15 * (amrex::Math::abs(q[node0]) + amrex::Math::abs(q[node0 + 1]))
            || hi - lo <= 1.0e-15) { break; }

        amrex::Real t_next = (dp != 0.0) ? t - p / dp : 0.5 * (lo + hi);
        if (!(t_next > lo && t_next < hi)) { t_next = 0.5 * (lo + hi); }
        t = t_next;
    }
    return t;
}

#endif
