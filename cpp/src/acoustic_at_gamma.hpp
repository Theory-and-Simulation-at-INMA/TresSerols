// The acoustic bands' values at the Gamma node, which the phonon paths
// take as 0 whatever the input holds there, reported as frequencies:
// omega = sqrt(|W|), negative where W < 0, in the units of the input's
// omega. The run's summary lists them; above WARNING of the largest |W|
// on the grid they are a warning too. Above 1e-6 of it a band is not
// taken as acoustic: in three dimensions, where the acoustic bands are
// the three lowest, that is an error, raised by the paths themselves
// (Gamma is then likely not the node taken as such); in one and two, where
// they are the bands within that tolerance of 0, the band is integrated
// like any other.
#pragma once

#include "tres_serols/grid.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace tres_serols::acoustic_at_gamma
{

constexpr double WARNING = 1e-9;

// The node at Gamma along one axis of n nodes (offset + i/n an integer),
// or -1.
inline Index gamma_node(Index n, double offset)
{
    const double x = -offset * double(n);
    const double i = std::round(x);
    if (std::abs(x - i) > 1e-9 * double(n))
        return -1;
    return ((Index(i) % n) + n) % n;
}

inline double omega(double W)
{
    return W < 0.0 ? -std::sqrt(-W) : std::sqrt(W);
}

// The input's frequencies of `bands` at Gamma, W their values there.
inline std::string note(const std::vector<Index>& bands,
                        const std::vector<double>& W)
{
    std::vector<double> omegas(W.size());
    std::transform(W.begin(), W.end(), omegas.begin(), omega);
    return fmt::format("the acoustic bands {} at Gamma, set to 0, had "
                       "omega = {::.3g} in the input",
                       bands, omegas);
}

// A warning when the largest |W| exceeds WARNING * w_max, w_max the
// largest |W| on the grid.
inline std::optional<std::string> warning(const std::vector<double>& W,
                                          double w_max)
{
    double largest = 0.0;
    for (double w : W)
        largest = std::max(largest, std::abs(w));
    if (!(largest > WARNING * w_max))
        return std::nullopt;
    return fmt::format(
        "the acoustic bands at Gamma are not ~0 in the input (|omega| "
        "up to {:.3g}, {:.2g} of the largest frequency on the grid): "
        "they are set to 0; check the acoustic sum rule of the force "
        "constants",
        omega(largest), std::sqrt(largest / w_max));
}

} // namespace tres_serols::acoustic_at_gamma
