#include <AMReX_Algorithm.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cmath>
#include <utility>

#include <LevelSetSampling.H>
#include <SurfaceFit.H>

amrex::Array<long, AMREX_SPACEDIM> PointBins::binOf(const amrex::Real* x) const
{
    amrex::Array<long, AMREX_SPACEDIM> b{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { b[d] = static_cast<long>(std::floor(x[d] / bin_width)); }
    return b;
}

std::uint64_t PointBins::binKey(const amrex::Array<long, AMREX_SPACEDIM>& b, int group)
{
    // distinct bins may share a key; queries filter by distance and group, so that only costs time
    std::uint64_t key = static_cast<std::uint64_t>(group) * 0x9E3779B97F4A7C15ULL;
    constexpr std::uint64_t mix[3] = {0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD6E8FEB86659FD93ULL};
    for (int d = 0; d < AMREX_SPACEDIM; ++d)
    {
        key ^= static_cast<std::uint64_t>(b[d]) * mix[d];
        key = (key << 7) | (key >> 57);
    }
    return key;
}

int PointBins::insert(const amrex::Real* x, int group)
{
    const int index = size();
    amrex::Array<amrex::Real, AMREX_SPACEDIM> p{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { p[d] = x[d]; }
    positions.push_back(p);
    groups.push_back(group);
    if (group >= static_cast<int>(group_size.size())) { group_size.resize(group + 1, 0); }
    ++group_size[group];
    bins[binKey(binOf(x), group)].push_back(index);
    return index;
}

amrex::Vector<int> PointBins::within(const amrex::Real* x, int group, amrex::Real radius) const
{
    const long reach = static_cast<long>(std::ceil(radius / bin_width));
    const amrex::Array<long, AMREX_SPACEDIM> centre = binOf(x);

    amrex::Vector<std::pair<amrex::Real, int>> found;
    amrex::Array<long, AMREX_SPACEDIM> b{};
    auto visit = [&] ()
    {
        const auto it = bins.find(binKey(b, group));
        if (it == bins.end()) { return; }
        for (int index : it->second)
        {
            if (groups[index] != group) { continue; }
            amrex::Real r2 = 0.0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { r2 += (positions[index][d] - x[d]) * (positions[index][d] - x[d]); }
            if (r2 <= radius * radius) { found.emplace_back(r2, index); }
        }
    };

#if (AMREX_SPACEDIM == 2)
    for (b[0] = centre[0] - reach; b[0] <= centre[0] + reach; ++b[0])
        for (b[1] = centre[1] - reach; b[1] <= centre[1] + reach; ++b[1]) { visit(); }
#else
    for (b[0] = centre[0] - reach; b[0] <= centre[0] + reach; ++b[0])
        for (b[1] = centre[1] - reach; b[1] <= centre[1] + reach; ++b[1])
            for (b[2] = centre[2] - reach; b[2] <= centre[2] + reach; ++b[2]) { visit(); }
#endif

    // keys may collide, so a point can be seen twice
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());

    amrex::Vector<int> indices;
    indices.reserve(found.size());
    for (const auto& item : found) { indices.push_back(item.second); }
    return indices;
}

amrex::Vector<int> PointBins::nearest(const amrex::Real* x, int group, int n_point) const
{
    const int n_wanted = amrex::min(n_point, groupSize(group));
    if (n_wanted <= 0) { return {}; }

    // every point within the radius is found, so once n_wanted are, they are the nearest
    amrex::Real radius = bin_width;
    amrex::Vector<int> found = within(x, group, radius);
    while (static_cast<int>(found.size()) < n_wanted)
    {
        radius *= 2.0;
        found = within(x, group, radius);
    }
    found.resize(n_wanted);
    return found;
}

namespace
{
    // the terms of the quadratic at tangent coordinates s (already divided by h)
    void quadraticBasis(const amrex::Real s[SHARP_N_TANGENT], amrex::Real phi[SURFACE_FIT_N_BASIS])
    {
#if (AMREX_SPACEDIM == 2)
        phi[0] = 1.0;
        phi[1] = s[0];
        phi[2] = s[0] * s[0];
#else
        phi[0] = 1.0;
        phi[1] = s[0];
        phi[2] = s[1];
        phi[3] = s[0] * s[0];
        phi[4] = s[0] * s[1];
        phi[5] = s[1] * s[1];
#endif
    }
}

bool surfaceFitWeights(const amrex::Real* x0, const amrex::Real tangent[SHARP_N_TANGENT][AMREX_SPACEDIM],
                       const amrex::Vector<const amrex::Real*>& src, amrex::Real h, amrex::Real weight_power,
                       amrex::Real weight_floor, amrex::Vector<amrex::Real>& value,
                       amrex::Array<amrex::Vector<amrex::Real>, SHARP_N_TANGENT>& slope)
{
    constexpr int nb = SURFACE_FIT_N_BASIS;
    const int n_src = static_cast<int>(src.size());
    if (n_src < nb) { return false; }

    // V[k][j] = term j at point k, W = diag(w_k); the fit's coefficients are (V^T W V)^{-1} V^T W
    // times the values, and its value and slopes at x0 are coefficients 0 and 1 ... d - 1
    amrex::Vector<amrex::Real> V(n_src * nb);
    amrex::Vector<amrex::Real> w(n_src);
    amrex::Real normal_matrix[nb][nb] = {};
    for (int k = 0; k < n_src; ++k)
    {
        amrex::Real r2 = 0.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { r2 += (src[k][d] - x0[d]) * (src[k][d] - x0[d]); }
        w[k] = std::pow(std::sqrt(r2) / h + weight_floor, -weight_power);

        amrex::Real s[SHARP_N_TANGENT];
        for (int t = 0; t < SHARP_N_TANGENT; ++t)
        {
            s[t] = 0.0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { s[t] += (src[k][d] - x0[d]) * tangent[t][d]; }
            s[t] /= h;
        }
        quadraticBasis(s, &V[k * nb]);
        for (int a = 0; a < nb; ++a)
        {
            for (int b = 0; b < nb; ++b) { normal_matrix[a][b] += w[k] * V[k * nb + a] * V[k * nb + b]; }
        }
    }

    // row r of (V^T W V)^{-1} V^T W is z_r^T V^T W with (V^T W V) z_r = e_r, (V^T W V) being symmetric
    value.assign(n_src, 0.0);
    for (int t = 0; t < SHARP_N_TANGENT; ++t) { slope[t].assign(n_src, 0.0); }
    for (int r = 0; r < 1 + SHARP_N_TANGENT; ++r)
    {
        amrex::Real A[nb][nb];
        amrex::Real z[nb];
        for (int a = 0; a < nb; ++a)
        {
            for (int b = 0; b < nb; ++b) { A[a][b] = normal_matrix[a][b]; }
            z[a] = (a == r) ? 1.0 : 0.0;
        }
        if (!solveDense<nb>(A, z)) { return false; }

        amrex::Vector<amrex::Real>& weights = (r == 0) ? value : slope[r - 1];
        const amrex::Real scale = (r == 0) ? 1.0 : 1.0 / h;
        for (int k = 0; k < n_src; ++k)
        {
            amrex::Real sum = 0.0;
            for (int j = 0; j < nb; ++j) { sum += z[j] * V[k * nb + j]; }
            weights[k] = scale * w[k] * sum;
        }
    }
    return true;
}
