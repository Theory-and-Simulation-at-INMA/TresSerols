#include "block_patches.hpp"

#include "band_patches.hpp"
#include "threads.hpp"
#include "tres_serols/bands.hpp"

#include <algorithm>
#include <cmath>
#include <limits>


namespace tres_serols::blocks
{

namespace
{

double median(std::vector<double> v)
{
    if (v.empty())
        return std::numeric_limits<double>::quiet_NaN();
    const std::size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    const double hi = v[mid];
    if (v.size() % 2)
        return hi;
    return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + mid));
}

} // namespace

GaugeCheck gauge_check(const std::vector<double>& edges,
                       const GridShape& s)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int a = 0; a < 3; ++a)
        if (s[a] < 3)
            return {nan, nan};
    std::vector<double> across, inside;
    const Index n = s.n_nodes();
    for (int axis = 0; axis < 3; ++axis)
        for (Index p = 0; p < n; ++p) {
            const Index pos = s.unflat(p)[axis];
            const double e = edges[axis * n + p];
            if (pos == s[axis] - 1)
                across.push_back(e);
            else if (pos == 0 || pos == s[axis] - 2)
                inside.push_back(e);
        }
    return {median(across), median(inside)};
}

PairPatches pair_patches(const BlockInput& in,
                         const StridedView<const double, 5>& gradients,
                         Index b0, const std::uint8_t* mask,
                         const GradientOptions& options,
                         int num_threads)
{
    const BlockSource<2> block(in, b0);
    const GridShape& s = block.shape();
    const Index n = s.n_nodes();

    // S = W_i + W_j and its gradient, patched like a single band
    std::vector<double> S(n), gS(3 * n);
    for (Index p = 0; p < n; ++p) {
        const auto [i, j, k] = s.unflat(p);
        S[p] = in.W(b0, i, j, k) + in.W(b0 + 1, i, j, k);
        for (int a = 0; a < 3; ++a)
            gS[3 * p + a] = gradients(b0, i, j, k, a) +
                            gradients(b0 + 1, i, j, k, a);
    }
    const BandGrid S_grid(StridedView<const double, 4>::row_major(
                              S.data(), {1, s[0], s[1], s[2]}),
                          StridedView<const double, 5>::row_major(
                              gS.data(), {1, s[0], s[1], s[2], 3}));
    const BandPatches S_patches(S_grid, num_threads);

    PairPatches out;
    out.S.resize(n);
    out.v.assign(n, {});
    for (auto& a : out.v)
        for (auto& c : a)
            c.fill(0.0);
    const std::vector<double> edges = edge_overlaps(block, num_threads);
    out.gauge = gauge_check(edges, s);
    out.overlap = stencil_overlap(block, edges, num_threads);

    // plain variables: clang cannot capture structured bindings in OpenMP
    // regions
    const std::array<int, 2> window = patch_window(options);
    const int lo = window[0], hi = window[1];
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(num_threads))
    for (Index p = 0; p < n; ++p) {
        out.S[p] = S_patches.patch(0, p);
        if (mask && !mask[p]) {
            out.overlap[p] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        const WindowData<2> w =
            window_data(block, s.unflat(p), lo, hi, options);
        if (!w.corners_usable())
            out.overlap[p] = 0.0;
        out.v[p] = window_patches(w, s);
    }
    return out;
}

Block3Patches block3_patches(
    const BlockInput& in, Index b0,
    const std::vector<std::array<Index, 3>>& cubes,
    const GradientOptions& options, int num_threads)
{
    const BlockSource<3> block(in, b0);
    const GridShape& s = block.shape();
    const std::vector<double> edges = edge_overlaps(block, num_threads);
    const std::vector<double> all =
        stencil_overlap(block, edges, num_threads);
    Block3Patches out;
    out.gauge = gauge_check(edges, s);
    out.coeffs.resize(cubes.size());
    out.overlap.resize(cubes.size());
    // plain variables: clang cannot capture structured bindings in OpenMP
    // regions
    const std::array<int, 2> window = patch_window(options);
    const int lo = window[0], hi = window[1];
    const Index m = static_cast<Index>(cubes.size());
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(num_threads))
    for (Index c = 0; c < m; ++c) {
        const auto& cube = cubes[c];
        const WindowData<3> w =
            window_data(block, cube, lo, hi, options);
        out.overlap[c] = w.corners_usable()
                             ? all[s.flat(cube[0], cube[1], cube[2])]
                             : 0.0;
        out.coeffs[c] = window_patches(w, s);
    }
    return out;
}

} // namespace tres_serols::blocks
