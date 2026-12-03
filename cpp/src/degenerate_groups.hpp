// The bands' degenerate groups at the grid nodes, for the optional
// averaging of the single-band node weights over each group
// (PhononOptions::average_degenerate). At a node where bands coincide,
// their eigenvectors are any orthonormal basis of the degenerate subspace,
// so sum_n w_n |e_n><e_n| over the group depends on the eigensolver's
// choice unless the w_n agree; with every w_n replaced by the group's
// mean, the sum is the mean times the projector onto the subspace, the
// same in every basis. A group is a run of consecutive bands whose W
// differ from the previous one's by at most the tolerance times the
// largest |W| on the grid.
#pragma once

#include "tres_serols/bands.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tres_serols::detail
{

class DegenerateGroups
{
public:
    // value(m, b): band b's W at node m (bands ascending at each node; a
    // band out of order only ends a group)
    template<class Value>
    DegenerateGroups(Index n_nodes, Index n_bands, double tolerance,
                     Value&& value)
        : n_bands_(n_bands),
          first_(n_nodes * n_bands),
          size_(n_nodes * n_bands, 1)
    {
        double largest = 0.0;
        for (Index m = 0; m < n_nodes; ++m)
            for (Index b = 0; b < n_bands; ++b)
                largest = std::max(largest, std::abs(value(m, b)));
        const double gap = tolerance * largest;
        for (Index m = 0; m < n_nodes; ++m) {
            Index b0 = 0;
            for (Index b = 1; b <= n_bands; ++b) {
                if (b < n_bands &&
                    std::abs(value(m, b) - value(m, b - 1)) <= gap)
                    continue;
                // the group b0 .. b - 1
                for (Index g = b0; g < b; ++g) {
                    first_[m * n_bands + g] = std::int32_t(b0);
                    size_[m * n_bands + g] = std::int32_t(b - b0);
                }
                any_ = any_ || b - b0 > 1;
                b0 = b;
            }
        }
    }

    // whether any node has a group of two bands or more
    bool any() const
    {
        return any_;
    }
    // the first band of band b's group at node m, and the group's size
    Index first(Index m, Index b) const
    {
        return first_[m * n_bands_ + b];
    }
    Index size(Index m, Index b) const
    {
        return size_[m * n_bands_ + b];
    }

    // dst[b] += the mean of src over band b's group at node m, for the
    // n_bands entries of node m at a stride (both arrays alike: entry b at
    // b * stride, `len` consecutive values each)
    template<class T>
    void add_means(Index m, const T* src, T* dst, Index stride,
                   Index len) const
    {
        for (Index b = 0; b < n_bands_; ++b) {
            const Index g0 = first(m, b), d = size(m, b);
            T* out = dst + b * stride;
            if (d == 1) {
                const T* in = src + b * stride;
                for (Index w = 0; w < len; ++w)
                    out[w] += in[w];
                continue;
            }
            const double inv = 1.0 / double(d);
            for (Index w = 0; w < len; ++w) {
                T sum = 0.0;
                for (Index g = g0; g < g0 + d; ++g)
                    sum += src[g * stride + w];
                out[w] += inv * sum;
            }
        }
    }

private:
    Index n_bands_;
    std::vector<std::int32_t> first_, size_;
    bool any_ = false;
};

} // namespace tres_serols::detail
