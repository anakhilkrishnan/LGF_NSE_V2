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
// THE TRACE. The boundary condition reads phi from the exterior side only, through the quadratic
// along the arm through the exterior node e0 and the two beyond it: value at x* and slope along
// +e_d. theta (in cells) is the distance from e0 to x*:
//
//   value  l = ((theta + 1)(theta + 2) / 2,  -theta (theta + 2),  theta (theta + 1) / 2)
//   slope  -(step / h) ((2 theta + 3) / 2,  -(2 theta + 2),  (2 theta + 1) / 2)
//
// step = +1 when the exterior lies at the high end of the arm (the nodes run e0 + m step e_d).

// the exterior node of a crossing, the step along the arm away from the interface, and the
// weights of its trace on e0, e0 + step e_d and e0 + 2 step e_d
struct ArmTrace
{
    amrex::IntVect e0;
    int step = 1;
    amrex::Real value_weight[3] = {};
    amrex::Real slope_weight[3] = {};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ArmTrace armTrace(const CrossingPoint& cp, amrex::Real h)
{
    ArmTrace tr;
    const amrex::IntVect e_dir = amrex::IntVect::TheDimensionVector(cp.dir);
    tr.step = cp.is_exterior_high ? 1 : -1;
    tr.e0 = cp.is_exterior_high ? cp.low_node + e_dir : cp.low_node;

    const amrex::Real theta = cp.is_exterior_high ? 1.0 - cp.arm_fraction : cp.arm_fraction;
    tr.value_weight[0] = 0.5 * (theta + 1.0) * (theta + 2.0);
    tr.value_weight[1] = -theta * (theta + 2.0);
    tr.value_weight[2] = 0.5 * theta * (theta + 1.0);

    const amrex::Real scale = -tr.step / h;
    tr.slope_weight[0] = scale * (theta + 1.5);
    tr.slope_weight[1] = scale * (-2.0 * theta - 2.0);
    tr.slope_weight[2] = scale * (theta + 0.5);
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
