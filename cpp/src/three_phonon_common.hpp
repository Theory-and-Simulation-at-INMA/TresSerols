// Pieces shared by the three-phonon weights in three and two dimensions
// (three_phonon.cpp, three_phonon_2d.cpp): the cubic through four equally
// spaced samples, the test of whether any energy reaches a patch, the
// radial panels of the cells at a cone, and the weights the threads
// collect and their merge.
#pragma once

#include "tres_serols/grid.hpp"
#include "tres_serols/three_phonon.hpp"

#include <Eigen/Core>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

namespace tres_serols::three_phonon
{

// The power-basis coefficients of the cubic through the values at 0, 1/3,
// 2/3 and 1: c = M f.
inline Eigen::Matrix4d samples_to_power()
{
    Eigen::Matrix4d V;
    for (int i = 0; i < 4; ++i)
        for (int p = 0; p < 4; ++p)
            V(i, p) = std::pow(i / 3.0, p);
    return V.inverse();
}

// Whether any of the sorted energies lies in [lo, hi].
inline bool any_in(const std::vector<double>& sorted, double lo,
                   double hi)
{
    const auto it = std::lower_bound(sorted.begin(), sorted.end(), lo);
    return it != sorted.end() && *it <= hi;
}

// The ends of the radial panels of the cells at a cone, in the distance
// from the apex: 0, then 2^-n, 2^(1-n), ..., 1 for n = cone_panels.
inline std::vector<double> panel_edges(int cone_panels)
{
    std::vector<double> edges(cone_panels + 2);
    edges[0] = 0.0;
    for (int i = 1; i <= cone_panels + 1; ++i)
        edges[i] = std::ldexp(1.0, i - 1 - cone_panels);
    return edges;
}

// One weight as a thread produces it: the energy's index w, the second and
// third modes' bands, the node it belongs to, and the cube (in two
// dimensions, the square) with a cone it comes from (-1 for the others),
// which fixes the order in which the weights are summed.
struct Entry
{
    Index w, second, third, node, source;
    double value;
};

// The threads' entries appended to entries, the threads' lists freed.
inline void gather(std::vector<std::vector<Entry>>& per_thread,
                   std::vector<Entry>& entries)
{
    for (std::vector<Entry>& v : per_thread) {
        entries.insert(entries.end(), v.begin(), v.end());
        std::vector<Entry>().swap(v);
    }
}

// The weights: the entries of each energy, pair of bands and node summed,
// in an order that does not depend on the threads.
inline ThreePhononWeights merge(
    std::vector<Entry>& entries,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    long long n_cells, long long n_integrated, double model_residual)
{
    std::sort(
        entries.begin(), entries.end(),
        [](const Entry& a, const Entry& b) {
            return std::tie(a.w, a.second, a.third, a.node, a.source) <
                   std::tie(b.w, b.second, b.third, b.node, b.source);
        });
    ThreePhononWeights out;
    out.energies = energies;
    out.start.assign(1, 0);
    out.n_cone_cells = n_cells;
    out.n_cone_cells_integrated = n_integrated;
    out.model_residual = model_residual;
    std::size_t p = 0;
    for (Index w = 0; w < energies.size(); ++w) {
        while (p < entries.size() && entries[p].w == w) {
            const Entry& first = entries[p];
            double sum = 0.0;
            for (; p < entries.size() && entries[p].w == w &&
                   entries[p].second == first.second &&
                   entries[p].third == first.third &&
                   entries[p].node == first.node;
                 ++p)
                sum += entries[p].value;
            out.second.push_back(first.second);
            out.third.push_back(first.third);
            out.node.push_back(first.node);
            out.value.push_back(sum);
        }
        out.start.push_back(static_cast<Index>(out.value.size()));
    }
    return out;
}

} // namespace tres_serols::three_phonon
