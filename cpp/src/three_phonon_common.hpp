// Pieces shared by the three-phonon weights in three and two dimensions
// (three_phonon.cpp, three_phonon_2d.cpp): the cubic through four equally
// spaced samples, the test of whether any energy reaches a patch, and the
// weights the threads collect.
#pragma once

#include "tres_serols/grid.hpp"

#include <Eigen/Core>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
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

// One weight as a thread produces it: the energy's index w, the second and
// third modes' bands, the node it belongs to, and the cone cell it comes
// from (-1 for the cells without a cone), which fixes the order in which
// the weights are summed.
struct Entry
{
    Index w, second, third, node, source;
    double value;
};

} // namespace tres_serols::three_phonon
