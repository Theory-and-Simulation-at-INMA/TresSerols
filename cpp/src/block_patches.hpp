// Tricubic patches of effective blocks for the cubes of the grid: the
// touching pairs' (S and the Pauli vector v) and the acoustic block's (its
// nine real components). Each cube's block is in its own frame, closest to
// the block's eigenvectors at the cube's first corner.
#pragma once

#include "blocks.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace tres_serols::blocks
{

// Statistics of the adjacent-node overlaps that reveal a non-periodic
// eigenvector gauge: the median overlap across the cell edge (node N-1 ->
// 0) and next to it (N-2 -> N-1 and 0 -> 1); NaN when a size is below 3.
struct GaugeCheck
{
    double median_across_edge;
    double median_inside;
};
GaugeCheck gauge_check(const std::vector<double>& edges,
                       const GridShape& shape);

struct PairPatches
{
    std::vector<hermite::Coefficients> S; // per cube
    std::vector<std::array<hermite::Coefficients, 3>>
        v; // per cube (zero where not built)
    // per cube: the stencil overlap, 0 where the frame is too poorly
    // determined (MIN_FRAME_OVERLAP); NaN where not built
    std::vector<double> overlap;
    GaugeCheck gauge;
};

// The pair of bands b0, b0 + 1: S = W_b0 + W_b0+1 from the bands and their
// gradients (all cubes), v in the cubes selected by `mask` (row-major
// (Na, Nb, Nc), nullptr = all).
PairPatches pair_patches(const BlockInput& in,
                         const StridedView<const double, 5>& gradients,
                         Index b0, const std::uint8_t* mask,
                         const GradientOptions& options,
                         int num_threads = 0);

struct Block3Patches
{
    std::vector<std::array<hermite::Coefficients, 9>>
        coeffs;                  // per listed cube
    std::vector<double> overlap; // per listed cube, as PairPatches'
    GaugeCheck gauge;
};

// The acoustic block (bands b0 .. b0 + 2) in the listed cubes.
Block3Patches block3_patches(
    const BlockInput& in, Index b0,
    const std::vector<std::array<Index, 3>>& cubes,
    const GradientOptions& options, int num_threads = 0);

} // namespace tres_serols::blocks
