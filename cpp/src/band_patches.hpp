// Tricubic Hermite patches of single bands, built on demand per (band, cube)
// from the node values, the gradients and mixed partial derivatives
// estimated by periodic central differences of the gradients (as a real
// calculation provides values and first derivatives only).
#pragma once

#include "hermite.hpp"
#include "tres_serols/bands.hpp"

#include <vector>

namespace tres_serols
{

class BandPatches
{
public:
    // Computes the mixed partials of every band (4 per node); `bands` must
    // outlive this object.
    explicit BandPatches(const BandGrid& bands, int num_threads = 0);

    // Power-basis coefficients of `band` in cube `cube` (flat row-major
    // index), in cube-local coordinates [0, 1]^3.
    hermite::Coefficients patch(Index band, Index cube) const;

private:
    // Mixed partials d2/dudv, d2/dvdw, d2/dwdu, d3/dudvdw of a band at a node.
    const double* mixed(Index band, Index node) const
    {
        return mixed_.data() + 4 * (band * shape_.n_nodes() + node);
    }

    const BandGrid& bands_;
    GridShape shape_;
    std::vector<double> mixed_;
};

} // namespace tres_serols
