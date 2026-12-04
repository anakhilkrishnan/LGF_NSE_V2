#ifndef JUMPCORRECTION_H_
#define JUMPCORRECTION_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

#include <SharpInterfaceTypes.H>

// what happens on one arm, the two things the sharp-interface solve does at a crossing:
//
// THE CORRECTION. phi continues into the hole as the harmonic function with the same trace, so
// across the interface [phi] = 0, [grad phi] = sigma n and
//
//   [d_dd phi] = n_d^2 ([f] - kappa sigma) + 2 n_d (grad_G sigma)_d + sigma K_dd,
//
// (K = -P (grad grad psi) P / |grad psi| the curvature tensor, kappa = tr K, grad_G the surface
// gradient). L_h at a node whose neighbour along the arm lies across the interface then sees, to
// second order, the source
//
//   s = -(chi / h^2) (delta sigma n_d + delta^2 [d_dd phi] / 2),   delta = (x_neighbour - x*)_d,
//
// with chi = +1 at the exterior end and -1 at the interior end: the hat-function moment of the
// jumps along the arm, applied as a source so the volume solve stays untouched.
//
// THE TRACE. The boundary condition reads phi from the exterior side only, through the
// polynomial along the arm through the exterior node e0 and the n - 1 beyond it (n = 3: the
// quadratic, value O(h^3) and slope O(h^2); n = 4: the cubic, one order better each), evaluated
// at x* and differentiated along +e_d. With the nodes at u_m = theta + m cells from x* (theta the
// distance from e0) and l_m their Lagrange basis in u,
//
//   value  sum_m l_m(0) phi_m,    slope  (step / h) sum_m l_m'(0) phi_m,
//
// step = +1 when the exterior lies at the high end of the arm (the nodes run e0 + m step e_d).
// For n = 3: l(0) = ((theta + 1)(theta + 2) / 2, -theta (theta + 2), theta (theta + 1) / 2).

inline constexpr int SHARP_MAX_TRACE_POINTS = 4;

// the exterior node of a crossing, the step along the arm away from the interface, and the
// weights of its trace on e0, e0 + step e_d, ..., e0 + (n_point - 1) step e_d
struct ArmTrace
{
    amrex::IntVect e0;
    int step = 1;
    int n_point = 3;
    amrex::Real value_weight[SHARP_MAX_TRACE_POINTS] = {};
    amrex::Real slope_weight[SHARP_MAX_TRACE_POINTS] = {};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ArmTrace armTrace(const CrossingPoint& cp, amrex::Real h, int n_point)
{
    ArmTrace tr;
    const amrex::IntVect e_dir = amrex::IntVect::TheDimensionVector(cp.dir);
    tr.step = cp.is_exterior_high ? 1 : -1;
    tr.e0 = cp.is_exterior_high ? cp.low_node + e_dir : cp.low_node;
    tr.n_point = n_point;

    // nodes at u_m = theta + m cells from x*, away from the interface; u grows along step e_dir,
    // so d/dx_dir = (step / h) d/du
    const amrex::Real theta = cp.is_exterior_high ? 1.0 - cp.arm_fraction : cp.arm_fraction;
    amrex::Real u[SHARP_MAX_TRACE_POINTS];
    for (int m = 0; m < n_point; ++m) { u[m] = theta + m; }
    for (int m = 0; m < n_point; ++m)
    {
        amrex::Real value = 1.0, slope = 0.0;
        for (int j = 0; j < n_point; ++j)
        {
            if (j == m) { continue; }
            amrex::Real term = 1.0 / (u[m] - u[j]);
            for (int l = 0; l < n_point; ++l)
            {
                if (l != m && l != j) { term *= (0.0 - u[l]) / (u[m] - u[l]); }
            }
            slope += term;
            value *= (0.0 - u[j]) / (u[m] - u[j]);
        }
        tr.value_weight[m] = value;
        tr.slope_weight[m] = tr.step / h * slope;
    }
    return tr;
}

// the corrections at the low and high ends of a crossing's arm, for sigma and its tangential
// slopes at the crossing and the jump [f] of the source there
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void armCorrection(const CrossingPoint& cp, amrex::Real h, amrex::Real sigma,
                   const amrex::Real sigma_slope[SHARP_N_TANGENT], amrex::Real f_jump,
                   amrex::Real& s_low, amrex::Real& s_high)
{
    const int d = cp.dir;
    const amrex::Real n_d = cp.normal[d];

    amrex::Real surface_gradient_d = 0.0;
    for (int t = 0; t < SHARP_N_TANGENT; ++t) { surface_gradient_d += sigma_slope[t] * cp.tangent[t][d]; }

    const amrex::Real jump_slope = sigma * n_d;
    const amrex::Real jump_curvature = n_d * n_d * (f_jump - cp.curvature * sigma)
                                     + 2.0 * n_d * surface_gradient_d + sigma * cp.curvature_arm;

    // the low end's neighbour is the high node and the reverse; chi = +1 at the exterior end
    const amrex::Real delta_low = h * (1.0 - cp.arm_fraction);
    const amrex::Real delta_high = -h * cp.arm_fraction;
    const amrex::Real chi_low = cp.is_exterior_high ? -1.0 : 1.0;
    const amrex::Real inv_h2 = 1.0 / (h * h);

    s_low = -chi_low * inv_h2 * (delta_low * jump_slope + 0.5 * delta_low * delta_low * jump_curvature);
    s_high = chi_low * inv_h2 * (delta_high * jump_slope + 0.5 * delta_high * delta_high * jump_curvature);
}

#endif
