#ifndef SHARPINTERFACETYPES_H_
#define SHARPINTERFACETYPES_H_

#include <AMReX_REAL.H>
#include <AMReX_IntVect.H>
#include <AMReX_GpuQualifiers.H>

// types shared by the sharp-interface Poisson solve (see SharpInterfacePoisson.H for the method)
//
// SIGN CONVENTION, as in NSE_run/InitialSDF.H: psi > 0 inside an interface (the hole), psi < 0 outside,
// |psi| = distance. The normal n points out of the hole, n = -grad psi / |grad psi|, and every
// jump [q] is exterior minus interior.

// the condition an interface carries; one per interface (component of psi)
enum class BoundaryType : int { dirichlet = 0, neumann = 1 };

inline constexpr int SHARP_N_TANGENT = AMREX_SPACEDIM - 1;   // tangent directions of a surface

// one point where a grid line between two neighbouring nodes crosses an interface. The arm runs
// from low_node to low_node + e_dir; one end is in the hole, the other outside every interface
struct CrossingPoint
{
    amrex::IntVect low_node;
    int dir = 0;                    // grid direction of the arm
    int interface_id = 0;           // component of psi
    int is_exterior_high = 0;       // 1: low_node is in the hole and low_node + e_dir outside; 0: the reverse
    int owner_box = -1;             // index in the BoxArray of the box holding low_node
    amrex::Real arm_fraction = 0.0; // (x* - x_low)_dir / h, in (0, 1)
    amrex::Real position[AMREX_SPACEDIM] = {};
    amrex::Real normal[AMREX_SPACEDIM] = {};
    amrex::Real tangent[SHARP_N_TANGENT][AMREX_SPACEDIM] = {};
    amrex::Real curvature = 0.0;     // div n, the sum of the principal curvatures
    amrex::Real curvature_arm = 0.0; // e_dir^T K e_dir, the curvature tensor along the arm
};

// a point on an interface carrying one unknown of the surface source strength sigma
struct MarkerPoint
{
    amrex::Real position[AMREX_SPACEDIM] = {};
    amrex::Real normal[AMREX_SPACEDIM] = {};
    amrex::Real tangent[SHARP_N_TANGENT][AMREX_SPACEDIM] = {};
    int interface_id = 0;
};

// a candidate marker: the closest point on an interface of a node next to it
struct MarkerCandidate
{
    amrex::Long node_key = 0;   // linear index of the node in the domain, for a deterministic order
    MarkerPoint point;
};

#endif
