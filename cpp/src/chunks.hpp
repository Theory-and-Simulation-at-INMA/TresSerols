// Reproducible parallel sums. A parallel loop whose items add into
// common results runs over chunks of the items instead: contiguous
// ranges whose number depends on the problem's size only, never on the
// threads. Each chunk adds its items, in order, into an accumulator of
// its own, and the accumulators are added in chunk order after the
// loop. The chunks are still scheduled dynamically, but every sum is
// formed in the same order whatever the number of threads and their
// timing, so the results are the same bit for bit.
#pragma once

#include "tres_serols/grid.hpp"

#include <algorithm>
#include <cstddef>

namespace tres_serols
{

// The chunks of n_groups groups of n_per_group items each (item i of
// group g being g n_per_group + i: a band and a cube, say). Every group
// is split into the same number of contiguous chunks, so that a chunk's
// items share their group and its accumulator, of accumulator_bytes,
// holds only that group's results. There are about TARGET chunks in
// all, enough to balance the threads' load; fewer if a group has fewer
// items, or if the accumulators would take more than BUDGET bytes
// together.
class Chunks
{
public:
    static constexpr Index TARGET = 1024;
    static constexpr std::size_t BUDGET = std::size_t(128) << 20;

    Chunks(Index n_groups, Index n_per_group,
           std::size_t accumulator_bytes)
        : n_groups_(n_groups), n_per_group_(n_per_group)
    {
        const Index groups = std::max<Index>(n_groups, 1);
        const std::size_t bytes =
            std::max<std::size_t>(accumulator_bytes, 1) *
            static_cast<std::size_t>(groups);
        Index k = (TARGET + groups - 1) / groups;
        k = std::min(k, static_cast<Index>(BUDGET / bytes));
        k = std::min(k, n_per_group);
        per_group_ = std::max<Index>(k, 1);
    }

    // The number of chunks; chunk c belongs to group(c), and its items
    // are [begin(c), end(c)) within that group.
    Index size() const
    {
        return n_groups_ * per_group_;
    }
    Index group(Index c) const
    {
        return c / per_group_;
    }
    Index begin(Index c) const
    {
        return n_per_group_ * (c % per_group_) / per_group_;
    }
    Index end(Index c) const
    {
        return n_per_group_ * (c % per_group_ + 1) / per_group_;
    }

private:
    Index n_groups_, n_per_group_, per_group_;
};

} // namespace tres_serols
