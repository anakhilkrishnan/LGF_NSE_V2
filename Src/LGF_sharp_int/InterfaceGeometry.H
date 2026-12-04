#ifndef INTERFACEGEOMETRY_H_
#define INTERFACEGEOMETRY_H_

#include <AMReX_Array.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <utility>

#include <SharpInterfaceConfig.H>
#include <SharpInterfaceTypes.H>
#include <SparseRows.H>

// ghost cells the traces read: the exterior nodes of a crossing reach up to four nodes past the
// low end of the arm (interface.trace_points = 4)
inline constexpr int SHARP_TRACE_GHOST = 4;
// cells between an interface and the edge of the layout, below which corrections or traces
// would fall outside it
inline constexpr int SHARP_LAYOUT_MARGIN = 4;

/**
 * THE INTERFACES AS THE LATTICE SEES THEM
 *
 * Built once from psi (one component per interface, cell centred, psi > 0 in the hole, with
 * SharpInterfaceConfig::psiGhost() filled ghost cells) on the layout of the solve. The nodes of
 * the lattice are the cell centres; the interpolant of psi is LevelSetSampling.H's.
 *
 *   crossings  every arm (pair of neighbouring nodes) on which a component of psi changes sign,
 *              with the crossing point x* (root of the interpolant along the arm), the normal,
 *              tangents and curvature there. The jump corrections and the boundary conditions
 *              live here (SharpInterfacePoisson.H).
 *   markers    points on the interfaces, at least marker_spacing cells apart, carrying the
 *              unknowns of sigma: the closest points of the nodes within band_width cells of an
 *              interface, thinned greedily in a fixed order (Poisson-disk sampling). Neighbouring
 *              markers end up between one and two marker_spacing apart.
 *   fits       local quadratic least-squares fits in the tangent coordinates of a crossing:
 *                markerToCrossing()        sigma at the markers -> sigma at the crossings (Q)
 *                markerToCrossingSlope(t)  ... -> its derivative along tangent t at the crossings
 *                crossingSlope(t)          a trace at the crossings -> its derivative along t
 *              and crossingToMarker() = Q^T, the test functions of the Galerkin system.
 *
 * Every rank holds every crossing and marker (they live on a surface, far fewer than the nodes),
 * in an order all ranks agree on: crossings by owner box, interface, direction and node; markers
 * by interface and the node they were seeded from. A rank works on the crossings its own boxes
 * own (crossingRange()), and the results are summed over the ranks.
 *
 * WHY THE COUNTS MATTER
 *
 *   A source L_h w with w supported in the hole is invisible outside it (G * L_h w = w), and such
 *   sources span as many dimensions as there are interior irregular nodes. The jump corrections
 *   start to reach them once the unknowns outnumber the EXTERIOR irregular nodes, which is why
 *   one unknown per crossing fails and markers do not. The constructor aborts when the markers
 *   are not fewer than the exterior irregular nodes.
 *
 * WHAT IT REFUSES
 *
 *   an interface within SHARP_LAYOUT_MARGIN cells of the edge of the layout, two interfaces (or
 *   two sides of one) closer than interface.trace_points cells along a grid line, and an
 *   interface with too few markers for a quadratic fit. Each aborts with the reason.
 */
class InterfaceGeometry
{
    private:

        amrex::Geometry geom;
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        SharpInterfaceConfig config;
        int n_interface = 0;
        amrex::Real h = 0.0;

        // crossings, sorted; box b owns [box_crossing_start[b], box_crossing_start[b + 1])
        amrex::Vector<CrossingPoint> h_crossings;
        amrex::Gpu::DeviceVector<CrossingPoint> d_crossings;
        amrex::Vector<int> box_crossing_start;

        amrex::Vector<MarkerPoint> h_markers;
        amrex::Gpu::DeviceVector<MarkerPoint> d_markers;
        int n_candidate = 0;            // band nodes whose closest point was found
        int n_candidate_failed = 0;     // band nodes whose closest point was not

        SparseRows marker_to_crossing;
        amrex::Vector<SparseRows> marker_to_crossing_slope;
        SparseRows crossing_to_marker;
        amrex::Vector<SparseRows> crossing_slope;

        // 1 in some hole, 0 outside every interface; SHARP_TRACE_GHOST ghost cells
        amrex::MultiFab hole_mask;

        // boxes of the layout holding an end of some arm: where the corrections live
        amrex::BoxArray correction_ba;
        amrex::Long n_exterior_irregular = 0;
        amrex::Long n_interior_irregular = 0;

    public:

        InterfaceGeometry(const amrex::Geometry& geom_in, const amrex::BoxArray& ba_in,
                          const amrex::DistributionMapping& dm_in, const amrex::MultiFab& psi,
                          const SharpInterfaceConfig& config_in);

        // the steps of the constructor, in order. Public only because CUDA does not allow device
        // lambdas in private member functions
        void checkLayoutMargin(const amrex::MultiFab& psi) const;
        void buildCrossings(const amrex::MultiFab& psi);
        void buildMarkers(const amrex::MultiFab& psi);
        void buildHoleMask(const amrex::MultiFab& psi);
        void checkExteriorNodes() const;
        void countIrregularNodes();
        void buildFits();

        // getter functions
        int nInterface() const { return n_interface; }
        int nCrossing() const { return static_cast<int>(h_crossings.size()); }
        int nMarker() const { return static_cast<int>(h_markers.size()); }
        amrex::Real cellSize() const { return h; }
        const SharpInterfaceConfig& getConfig() const { return config; }
        const amrex::Geometry& getGeom() const { return geom; }
        const amrex::BoxArray& getBoxArray() const { return ba; }
        const amrex::DistributionMapping& getDistributionMap() const { return dm; }
        const amrex::Vector<CrossingPoint>& hostCrossings() const { return h_crossings; }
        const CrossingPoint* deviceCrossings() const { return d_crossings.dataPtr(); }
        const amrex::Vector<MarkerPoint>& hostMarkers() const { return h_markers; }
        const MarkerPoint* deviceMarkers() const { return d_markers.dataPtr(); }
        const SparseRows& markerToCrossing() const { return marker_to_crossing; }
        const SparseRows& markerToCrossingSlope(int t) const { return marker_to_crossing_slope[t]; }
        const SparseRows& crossingToMarker() const { return crossing_to_marker; }
        const SparseRows& crossingSlope(int t) const { return crossing_slope[t]; }
        const amrex::MultiFab& holeMask() const { return hole_mask; }
        const amrex::BoxArray& correctionBoxArray() const { return correction_ba; }
        amrex::Long nExteriorIrregular() const { return n_exterior_irregular; }
        amrex::Long nInteriorIrregular() const { return n_interior_irregular; }

        // crossings owned by box box_index of the layout: [first, last)
        std::pair<int, int> crossingRange(int box_index) const
        {
            return {box_crossing_start[box_index], box_crossing_start[box_index + 1]};
        }

        // least, mean and largest distance from a marker to its nearest neighbour, in cells
        amrex::Array<amrex::Real, 3> markerSpacing() const;

        // one paragraph on what was built
        void printSummary() const;
};

#endif
