#ifndef BODYPROJECTION_H_
#define BODYPROJECTION_H_

#include <AMReX_Array.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <memory>

#include <SolverConfig.H>
#include <InterfaceGeometry.H>
#include <SharpInterfaceConfig.H>
#include <SharpInterfacePoisson.H>
#include <VolumeSolver.H>

/**
 * THE PROJECTION WITH STATIC IMMERSED BODIES
 *
 * Every IF-HERK stage projects r^i through L_C dhat = D r^i, u^i = H^i (r^i - G dhat)
 * (ProjectionWorkspace.cpp). With immersed bodies (immersed_body = true, the active case in
 * ImmersedBodies.H) this class solves that equation as the exterior problem of the sharp-interface
 * solve (LGF_sharp_int): L dhat = D r outside the bodies, free space far away, and on every body
 * surface the Neumann condition named by immersed_body_bc:
 *
 *   no_penetration   d dhat/dn = n . (r + u_inf)    u = r - G dhat has no normal component on the
 *                                                   surface. Nothing else: the tangential velocity
 *                                                   and the wall shear are left to the prediction,
 *                                                   so this is not a free-slip wall either
 *   zero_gradient    d dhat/dn = 0                  the predicted flow through the surface is kept,
 *                                                   so the body is all but transparent
 *
 * n . r is read where the grid lines cross the surface, from the exterior side: r averaged to cell
 * centres, each component traced one-sided like phi in a Dirichlet row, then dotted with n.
 *
 * INSIDE A BODY. The source D r is dropped on the cells whose centre lies inside a body, and dhat
 * continues harmonically there (the sharp solve's default); the step in the source at the surface
 * enters the jump corrections. u = r - G dhat is still applied on every face, inside too, so the
 * interior velocity is not projected (D u = D r in there) and is not flow: nothing reads it on the
 * wall, but H^i diffuses it across the surface and the velocity refresh sees its vorticity.
 *
 * THE FACES ACROSS A SURFACE. On a face whose arm crosses a surface, the MAC difference of the
 * continued dhat mixes the slopes of both sides; it is corrected by the arm's exterior jump
 * correction (correctGradient()), so that D u = 0 on every exterior cell, next to a surface too.
 * With interface.gradient_correction = face (the default) only the crossing face is corrected, and
 * the corrected gradient has a curl: every projection writes a grid-scale sawtooth of vorticity
 * on the nodes beside the surface, of size sigma / h. With = cell the correction is the gradient
 * of one shift per interior node, which has no curl; D u then misses zero on the exterior cells
 * beside a node that ends two arms. Body_Projection_Vorticity.md has the derivation and the tests.
 *
 * WHY THE NEUMANN ROWS ARE VELOCITY ROWS. IF-HERK projects at every stage and carries G dhat of
 * the earlier stages in its registers w^{i,i}, so the projection must be one: P^2 = P, a second
 * pass taking nothing off. That holds only if the rows of the sharp solve measure d dhat/dn
 * exactly as the wall data measures n . u, so they do (SharpInterfacePoisson::
 * setNeumannVelocityRows()): n . trace(average(corrected G dhat)). With the plain rows (the slope
 * of the trace along the arm) the two agree to O(h) only, and the registers amplified the
 * difference about 2.5 times a step, whatever dt: the 2D test blew up in a dozen steps.
 *
 * WHAT HOLDS ON THE WALL. The rows are tested against the markers (Galerkin): the condition holds
 * for every smooth pattern along the surface, but there are about twice as many crossings as
 * markers, and patterns on the scale of the crossings are not seen. H^i diffuses the velocity
 * across the surface (the fictitious interior's too), and that feeds such a pattern of flow
 * through the wall at a rate ~ invRe; with invRe = 0 it stays at the initial 1e-4. In the 2D
 * test at h = 0.02 its rms is 0.009 at t = 1.6 (its smooth part at most 0.005, against an rms of
 * 0.05 to 0.08 with zero_gradient); its max follows the tangential velocity on the wall, up to
 * 0.57 as the dipole passes the cylinder. Refining does not shrink it (rms 0.021 and 0.023 at
 * t = 2.4 for h = 0.02 and 0.01).
 *
 * WHAT IS LEFT ON THE WALL NODES. The body is felt as a source sheet: the normal velocity jumps
 * across the surface, the tangential velocity does not, and the sheet carries no vorticity. With
 * fluid on both sides and no tangential condition, potential flow is an exact solution, and this
 * model makes no vorticity at the wall at all; with gradient_correction = cell the uniform stream
 * past the cylinder keeps |omega| at round-off while time stepping. The vorticity seen at the wall
 * with = face (the default) is the correction's curl, written at every projection and again at
 * every refresh: in the 2D tests each sign's circulation grew from 1.0 to 1.7 in the dipole case
 * and the uniform stream grew a wake, and neither refined away, because the sawtooth's
 * circulation does not shrink with h. A wall that makes vorticity needs a tangential condition,
 * the body in the momentum equation (a surface force, or jump corrections in the viscous and
 * convective terms): the next step, not this one.
 *
 * WHAT IT DOES NOT DO, by design, for this first test:
 *   - the velocity prediction knows nothing of the bodies: no no-slip, so no vorticity is made
 *     at the wall (above);
 *   - H^i acts across the surfaces, so the wall condition holds at the end of a step (H^s = I)
 *     and only approximately at the stages in between.
 *
 * The same solve puts the bodies back into a velocity refreshed from the vorticity (Biot-Savart
 * knows nothing of them): u -= G phi, with phi harmonic outside the bodies and d phi/dn =
 * n . (u + u_inf). Under zero_gradient that correction is zero, so projectVelocity() does nothing.
 * The refresh keeps the vorticity and drops the potential flow (a source sheet has none), so this
 * solve rebuilds the potential flow in full each time: with gradient_correction = face it writes
 * the sawtooth again on top of the copy the vorticity already holds. body_refresh_check
 * (main.cpp) measures that.
 *
 * The bodies are static, so the markers (sorted by their seed node) do not depend on the layout:
 * GMRES warm-starts from the last sigma, across regrids too.
 */

enum class BodyWallCondition { no_penetration, zero_gradient };

// the flow through the body surfaces, n . (u + u_inf) over every crossing
struct WallFlow
{
    amrex::Real max = 0.0;   // largest |n . (u + u_inf)|
    amrex::Real rms = 0.0;   // root mean square over the crossings
};

class BodyProjection
{
    private:

        BodyWallCondition wall_condition;
        SharpInterfaceConfig sharp_config;
        int n_lookup;

        amrex::Geometry geom;
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;

        // psi of the bodies (one component each), the geometry and the solves built on them, all
        // rebuilt on the layout by build()
        amrex::MultiFab body_psi;
        std::unique_ptr<InterfaceGeometry> geometry;
        std::unique_ptr<LGFVolumeSolver> volume_solver;
        std::unique_ptr<SharpInterfacePoisson> poisson;

        // scratch on the layout
        amrex::MultiFab source;               // the right-hand side handed to the sharp solve
        amrex::MultiFab correction;           // phi of a velocity projection
        amrex::MultiFab cell_velocity;        // u averaged to cell centres, AMREX_SPACEDIM components
        amrex::MultiFab velocity_component;   // one component of it, for the traces
        amrex::MultiFab fluid_mask;           // 1 on cells outside every body, else 0
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> gradient;   // G phi on the faces

        // one value per crossing of the geometry
        amrex::Gpu::DeviceVector<amrex::Real> velocity_trace;         // one component of u at the surface
        amrex::Gpu::DeviceVector<amrex::Real> wall_normal_velocity;   // n . (u + u_inf) at the surface

        // sigma of the last solve, GMRES's first guess after a rebuild
        amrex::Vector<amrex::Real> last_density;
        bool has_solved = false;
        int last_iterations = 0;

        // psi, the geometry, the solves and the scratch, on the current layout
        void build();

    public:

        BodyProjection(const amrex::Geometry& geom_in, const amrex::BoxArray& ba_in,
                       const amrex::DistributionMapping& dm_in, const SolverConfig& config);

        // onto the new layout of the snug domain
        void regridOnto(const amrex::Geometry& new_geom, const amrex::BoxArray& new_ba, const amrex::DistributionMapping& new_dm);

        // dhat of a stage: L dhat = div_r on supp_ba (the sources the free-space solve would take)
        // outside the bodies, with the wall condition read off r. dhat is cell centred on the layout
        void solveStage(const amrex::MultiFab& div_r, const amrex::BoxArray& supp_ba,
                        const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& r,
                        const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf, amrex::MultiFab& dhat);

        // u -= G phi on the valid faces, so that u + u_inf has no normal component on the bodies
        // (no_penetration; nothing under zero_gradient). also_corrected, when given, has G phi taken
        // off too: the refresh error, so that it keeps measuring the refresh alone
        void projectVelocity(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                             const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf,
                             amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>* also_corrected = nullptr);

        // the faces of grad (G of the last solve's answer) whose arm crosses a surface, corrected by
        // the arm's exterior jump correction: D grad is then the source on every exterior cell
        void correctGradient(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& grad);

        // the flow through the surfaces, read like the wall data of no_penetration
        WallFlow measureWallFlow(const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                                 const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf);

        // getter functions
        BodyWallCondition wallCondition() const { return wall_condition; }
        int lastIterations() const { return last_iterations; }
        // 1 on the cells outside every body, else 0: where D u = 0 holds (inside, u is not the flow's)
        const amrex::MultiFab& fluidMask() const { return fluid_mask; }

        // THE PIECES. Public because CUDA does not allow device lambdas in private member functions

        void fillLevelSet();          // body_psi on valid and ghost cells

        // source = in on the boxes of supp_ba, zero elsewhere
        void restrictToSupport(const amrex::MultiFab& in, const amrex::BoxArray& supp_ba);

        // the wall condition of the sharp solve, from the velocity vel (no_penetration)
        void setWallData(const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                         const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf);

        // n . (vel + u_inf) at every crossing, into wall_normal_velocity
        void computeWallNormalVelocity(const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& vel,
                                       const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& uinf);

        // G phi into gradient, on the valid faces
        void computeGradient(const amrex::MultiFab& phi);
};

#endif
