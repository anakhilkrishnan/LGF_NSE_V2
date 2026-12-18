#ifndef SHARPINTERFACEPOISSON_H_
#define SHARPINTERFACEPOISSON_H_

#include <AMReX_Array.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <InterfaceGeometry.H>
#include <InterfaceVector.H>
#include <SharpInterfaceTypes.H>
#include <VolumeSolver.H>

/**
 * POISSON PROBLEMS WITH SHARP INTERFACES
 *
 *     lap phi = f outside the holes,   phi = g (Dirichlet) or dphi/dn = h (Neumann) on each,
 *
 * with whatever far field the volume solver imposes (free space for the LGF), on the layout of
 * an InterfaceGeometry. Inside a hole phi continues as the harmonic function with the same trace,
 * so the continued phi solves
 *
 *     L_h phi = f~ + s,   s = R_h sigma + C_f,
 *
 * on the whole lattice: f~ is f outside and zero in the holes, and s, nonzero only at the ends
 * of the arms that cross an interface, carries the single-layer density sigma = [dphi/dn] and the
 * jump of f (JumpCorrection.H). The unknowns are sigma at the markers; the conditions are read at
 * the crossings, one-sided from the exterior:
 *
 *     Dirichlet  E phi = g                         (E: the quadratic along the arm at x*)
 *     Neumann    sgn(n_d) (D phi - sum_t t_d D_t E phi) = |n_d| h
 *                                                  (D: its slope along the arm, D_t: the surface
 *                                                   slope of the trace from neighbouring crossings)
 *
 * and are tested with the marker fit Q (Galerkin), Q^T rows = Q^T data, which is square. The
 * sign weighting makes the Neumann rows of one sign on every arm, which keeps Q^T A definite;
 * each interface's Galerkin rows are then scaled by the reciprocal of their mean diagonal entry
 * (computeRowScale(), SharpInterfaceConfig.H), so that Dirichlet and Neumann interfaces in one
 * system do not straddle zero.
 *
 * THE SOLVE (solve())
 *
 *   1. volume solve of f~ + C_f, and the rows it leaves unmet: b = data - rows(phi_0);
 *   2. GMRES (amrex::GMRES, on the replicated InterfaceVector) for Q^T A sigma = Q^T b, where
 *      A sigma = rows(volume solve of R_h Q sigma): one homogeneous volume solve per iteration;
 *   3. volume solve of f~ + C_f + R_h Q sigma: the answer.
 *
 * In 2D free space the answer carries a free constant c (VolumeSolver::hasFreeConstant()). With a
 * Dirichlet interface c joins the unknowns, closed by the charge row h^2 sum (f~ + s) = Q, the
 * total charge (setFarField()); with Neumann interfaces only, c is given and simply added.
 *
 * The volume solver is anything behind VolumeSolver.H: the LGF for free space, or a bounded
 * solve with known box data to check the interface code on its own.
 */
class SharpInterfacePoisson
{
    private:

        const InterfaceGeometry& geometry;
        VolumeSolver& volume_solver;

        amrex::Vector<BoundaryType> boundary_types;
        amrex::Gpu::DeviceVector<int> d_boundary_types;
        bool has_neumann = false;
        bool is_constant_unknown = false;
        bool is_boundary_data_set = false;
        bool is_warm_start = false;
        bool is_neumann_velocity = false;
        amrex::Real far_field_charge = 0.0;
        amrex::Real far_field_constant = 0.0;

        // per crossing, replicated on every rank; slopes hold SHARP_N_TANGENT blocks of n_crossing
        amrex::Gpu::DeviceVector<amrex::Real> boundary_data;     // g, or |n_d| h on Neumann crossings
        amrex::Gpu::DeviceVector<amrex::Real> f_jump;            // [f] = E f~
        amrex::Gpu::DeviceVector<amrex::Real> sigma_crossing;
        amrex::Gpu::DeviceVector<amrex::Real> sigma_slope;
        amrex::Gpu::DeviceVector<amrex::Real> trace_value;
        amrex::Gpu::DeviceVector<amrex::Real> trace_slope;
        amrex::Gpu::DeviceVector<amrex::Real> trace_surface_slope;
        amrex::Gpu::DeviceVector<amrex::Real> row_value;

        // work space on the layout
        amrex::MultiFab f_tilde;            // SHARP_TRACE_GHOST ghost cells
        amrex::MultiFab volume_source;      // one ghost cell
        amrex::MultiFab volume_field;       // SHARP_TRACE_GHOST ghost cells
        amrex::BoxArray source_ba;          // boxes holding f~ or a correction, for the current solve

        // work space of the velocity rows (setNeumannVelocityRows())
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> face_gradient;
        amrex::MultiFab cell_gradient;                            // AMREX_SPACEDIM components
        amrex::MultiFab gradient_component;                       // one of them
        amrex::Gpu::DeviceVector<amrex::Real> component_trace;    // per crossing
        amrex::Gpu::DeviceVector<amrex::Real> normal_gradient;    // per crossing
        amrex::Gpu::DeviceVector<amrex::Real> arm_correction;     // per crossing, at the exterior end

        // interface.gradient_correction = cell: each interior node's shift to its ghost value
        // (component 0) and the number of arms it ends (component 1); one ghost cell
        amrex::MultiFab ghost_shift;
        bool is_cell_correction = false;

        // GMRES's row scale of each marker's Galerkin row (computeRowScale()), on the device
        amrex::Gpu::DeviceVector<amrex::Real> row_scale;
        amrex::Vector<amrex::Real> interface_row_scale;
        bool is_row_scale_set = false;

        // the last solve
        InterfaceVector unknowns;
        amrex::Vector<amrex::Real> normal_derivative;   // dphi/dn on the exterior side, per crossing
        amrex::Real free_constant = 0.0;
        int n_iteration = 0;
        int gmres_status = -1;
        amrex::Real initial_residual = 0.0;
        amrex::Real final_residual = 0.0;

    public:

        // boundary_types_in: one per interface (component of psi)
        SharpInterfacePoisson(const InterfaceGeometry& geometry_in, VolumeSolver& volume_solver_in,
                              const amrex::Vector<BoundaryType>& boundary_types_in);

        // g or h at every crossing from data(x, interface_id), a device-callable function of the
        // position (AMREX_SPACEDIM coordinates) and the interface
        template <typename F>
        void setBoundaryData(F const& data);

        // g or h at every crossing given directly, nCrossing() values on the device in the order of
        // the geometry's crossings: for data read off a field (a velocity's normal component)
        void setBoundaryDataAtCrossings(const amrex::Gpu::DeviceVector<amrex::Real>& value);

        // warm start, off by default: GMRES starts from the last solve's sigma (or the one given to
        // setInitialDensity()) and stops at gmres_tol relative to the right-hand side instead of to
        // its own first residual. For a sequence of solves on one geometry whose sigma changes little
        // from one to the next, like the stages of a time step
        void setWarmStart(bool is_on) { is_warm_start = is_on; }
        void setInitialDensity(const amrex::Vector<amrex::Real>& sigma_marker);

        // Neumann rows that read n . grad phi as a staggered-grid projection reads its velocity, off
        // by default: the face gradient of phi with the faces across an interface corrected
        // (correctFaceGradient()), averaged to cell centres, each component traced from the
        // exterior, dotted with n. A projection that measures its wall velocity the same way
        // (BodyProjection.H) is then exactly idempotent. The plain rows (the trace's slope along the
        // arm) agree with that to O(h) only, and a time integrator that re-projects at every stage
        // turns the difference into a crossing-scale mode that grows
        void setNeumannVelocityRows(bool is_on);

        // the 2D far field: the total charge Q when c is unknown (a Dirichlet interface), the
        // constant c when it is not (Neumann interfaces only); ignored without a free constant
        void setFarField(amrex::Real charge, amrex::Real constant);

        // phi from the source f (cell centred on the layout; its values in the holes are never
        // read). phi is cell centred on the layout; its valid cells, and its ghost cells up to
        // SHARP_TRACE_GHOST, are filled. Inside the holes phi holds the harmonic continuation
        void solve(const amrex::MultiFab& source, amrex::MultiFab& phi);

        // getter functions
        int nUnknown() const { return geometry.nMarker() + (is_constant_unknown ? 1 : 0); }
        bool isConstantUnknown() const { return is_constant_unknown; }
        amrex::Real freeConstant() const { return free_constant; }
        int nIteration() const { return n_iteration; }
        int gmresStatus() const { return gmres_status; }
        amrex::Real initialResidual() const { return initial_residual; }
        amrex::Real finalResidual() const { return final_residual; }
        const InterfaceGeometry& getGeometry() const { return geometry; }

        // sigma at the markers, from the last solve, on the host
        amrex::Vector<amrex::Real> densityAtMarkers() const;

        // dphi/dn on the exterior side at every crossing, from the last solve, on the host: the
        // surface flux (or wall shear, in a flow). Read off the trace like a Neumann row,
        // (D phi - sum_t t_d D_t E phi) / n_d, so it is most accurate on the arms closest to the
        // normal; NaN where n_d = 0
        const amrex::Vector<amrex::Real>& normalDerivativeAtCrossings() const { return normal_derivative; }

        // THE PIECES. Public for GMRES's operator and because CUDA does not allow device lambdas
        // in private member functions; each is collective over the ranks

        // y = A x: rows of the volume solve of R_h Q sigma (+ c), tested with Q^T; the charge row
        // last when c is unknown. applyOperator() is what GMRES solves with, the Galerkin rows
        // scaled by the row scale; applyGalerkinOperator() leaves them unscaled
        void applyOperator(const InterfaceVector& x, InterfaceVector& y);
        void applyGalerkinOperator(const InterfaceVector& x, InterfaceVector& y);

        // each interface's row scale, 1 / (its mean diagonal entry of the Galerkin operator) over
        // up to row_scale_probes markers spread along it; one homogeneous volume solve per probe
        void computeRowScale();

        // the Galerkin entries of y (the first nMarker()) times the row scale
        void scaleRows(InterfaceVector& y) const;

        // getter: the row scale of each interface (after the first solve)
        const amrex::Vector<amrex::Real>& interfaceRowScale() const { return interface_row_scale; }

        // out = R_h Q sigma_marker (none when null) + (f~ + C_f when is_with_source), summed over
        // boxes, ghost cells filled
        void buildVolumeSource(const amrex::Real* sigma_marker, bool is_with_source, amrex::MultiFab& out);

        // E u (and D u, when slope is given) at every crossing, on every rank
        void extractTraces(const amrex::MultiFab& u, amrex::Gpu::DeviceVector<amrex::Real>& value,
                           amrex::Gpu::DeviceVector<amrex::Real>* slope);

        // the boundary-condition rows of the traces in trace_value and trace_slope, into row_value;
        // constant (a device pointer, or null) is added to the Dirichlet rows
        void assembleRows(const amrex::Real* constant);

        // dphi/dn on the exterior side at every crossing of the field u, into normal_derivative
        void computeNormalDerivative(const amrex::MultiFab& u);

        // grad holds G phi on the faces, for the phi of the last buildVolumeSource() (sigma when
        // is_with_density, [f] when is_with_source; after solve(): its answer, both true). Each face
        // whose arm crosses an interface loses h times the arm's correction at its exterior end
        // (gains it when the exterior node is the arm's high end): L_h phi there holds h^2 times
        // that correction from the arm, so D of the corrected gradient is f on every exterior node,
        // next to an interface too, as if there were none. Faces shared by two boxes are corrected
        // in both. That is interface.gradient_correction = face; with = cell the same shifts sit on
        // the interior nodes, one per node (the mean over the arms it ends), and their gradient is
        // added on every face, so that the correction has no curl (SharpInterfaceConfig.H)
        void correctFaceGradient(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& grad, bool is_with_density, bool is_with_source);

        // the cell form of the correction, from the arm corrections correctFaceGradient() has just
        // computed: grad += G (ghost shift), the shift -h^2 s_ext of each arm on its interior node,
        // averaged over the arms that end there. grad must be on the geometry's layout
        void addGhostShiftGradient(amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& grad);

        // the Neumann rows as velocity rows (setNeumannVelocityRows()) of phi, into row_value
        void assembleVelocityRows(const amrex::MultiFab& phi, bool is_with_density, bool is_with_source);
};

// the operator amrex::GMRES works with: SharpInterfacePoisson's, unpreconditioned
class InterfaceDensityOperator : public InterfaceVectorOperations
{
    private:

        SharpInterfacePoisson& poisson;

    public:

        explicit InterfaceDensityOperator(SharpInterfacePoisson& poisson_in) : poisson(poisson_in) {}

        void apply(InterfaceVector& ax, const InterfaceVector& x) { poisson.applyOperator(x, ax); }
        void precond(InterfaceVector& lhs, const InterfaceVector& rhs) { assign(lhs, rhs); }
        InterfaceVector makeVecRHS() const { return InterfaceVector(poisson.nUnknown()); }
        InterfaceVector makeVecLHS() const { return InterfaceVector(poisson.nUnknown()); }
};

template <typename F>
void SharpInterfacePoisson::setBoundaryData(F const& data)
{
    const CrossingPoint* crossings = geometry.deviceCrossings();
    const int* types = d_boundary_types.dataPtr();
    amrex::Real* out = boundary_data.dataPtr();
    constexpr int neumann = static_cast<int>(BoundaryType::neumann);

    amrex::ParallelFor(geometry.nCrossing(), [=] AMREX_GPU_DEVICE (int a) noexcept
    {
        const CrossingPoint& cp = crossings[a];
        const amrex::Real value = data(cp.position, cp.interface_id);
        out[a] = (types[cp.interface_id] == neumann) ? amrex::Math::abs(cp.normal[cp.dir]) * value : value;
    });
    amrex::Gpu::streamSynchronize();

    is_boundary_data_set = true;
}

#endif
