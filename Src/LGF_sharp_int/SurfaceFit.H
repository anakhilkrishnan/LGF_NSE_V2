#ifndef SURFACEFIT_H_
#define SURFACEFIT_H_

#include <AMReX_Array.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <SharpInterfaceTypes.H>

// host tools for points on a surface: finding neighbours, and fitting a quadratic through them in
// the tangent plane of a point. Used once per geometry, so written for clarity over speed

// points sorted into a uniform grid of bins of a given width, by group (the interface a point
// lies on); a query looks only at the bins a ball touches
class PointBins
{
    private:

        amrex::Real bin_width = 1.0;
        amrex::Vector<amrex::Array<amrex::Real, AMREX_SPACEDIM>> positions;
        amrex::Vector<int> groups;
        amrex::Vector<int> group_size;
        std::unordered_map<std::uint64_t, std::vector<int>> bins;

        amrex::Array<long, AMREX_SPACEDIM> binOf(const amrex::Real* x) const;
        static std::uint64_t binKey(const amrex::Array<long, AMREX_SPACEDIM>& b, int group);

    public:

        explicit PointBins(amrex::Real bin_width_in) : bin_width(bin_width_in) {}

        // adds a point; points are numbered in the order they are added
        int insert(const amrex::Real* x, int group);

        int size() const { return static_cast<int>(positions.size()); }
        int groupSize(int group) const { return (group < static_cast<int>(group_size.size())) ? group_size[group] : 0; }
        const amrex::Real* position(int index) const { return positions[index].data(); }

        // points of the group within radius of x, nearest first
        amrex::Vector<int> within(const amrex::Real* x, int group, amrex::Real radius) const;

        // the n_point points of the group nearest to x (all of them if the group has fewer),
        // nearest first; ties broken by index, so the answer does not depend on the bins
        amrex::Vector<int> nearest(const amrex::Real* x, int group, int n_point) const;
};

// number of terms of a quadratic in the d - 1 tangent coordinates
inline constexpr int SURFACE_FIT_N_BASIS = (AMREX_SPACEDIM == 2) ? 3 : 6;

// weights of the local quadratic least-squares fit through the points src (positions), in the
// tangent coordinates s_t = (x - x0) . tangent[t] of the point x0: value[k] gives the fitted value
// at x0 and slope[t][k] its derivative along tangent[t], as sums over the src points. h scales the
// coordinates so the normal equations stay well conditioned. Point k is weighted by
// 1 / (|x_k - x0| / h + weight_floor)^weight_power: a power around 4 keeps the fit close to
// interpolating its nearest points, so that it does not average away variations on the scale of
// the point spacing (see SharpInterfaceConfig.H). The floor (in cells) caps the weight of a point
// next to x0; it must be about a cell wherever two src points can nearly coincide, or the fit
// differentiates between them. False when the points do not determine a quadratic (too few, or
// all on a line)
bool surfaceFitWeights(const amrex::Real* x0, const amrex::Real tangent[SHARP_N_TANGENT][AMREX_SPACEDIM],
                       const amrex::Vector<const amrex::Real*>& src, amrex::Real h, amrex::Real weight_power,
                       amrex::Real weight_floor, amrex::Vector<amrex::Real>& value,
                       amrex::Array<amrex::Vector<amrex::Real>, SHARP_N_TANGENT>& slope);

#endif
