// The flexural bands of the one- and two-dimensional phonon paths:
// PhononOptions::flexural_bands (named) or n_flexural (chosen), checked,
// and resolved into a set of bands.
#pragma once

#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <vector>

namespace tres_serols::flexural
{

// The bands exist, one way of naming them, and the acoustic model at Gamma
// is on.
inline void check_options(const PhononOptions& options, Index n_bands)
{
    for (Index b : options.flexural_bands)
        if (b < 0 || b >= n_bands)
            throw InvalidInput(fmt::format(
                "flexural band {} out of range (there are {} bands)", b,
                n_bands));
    if (options.n_flexural < 0)
        throw InvalidInput("n_flexural must be >= 0");
    if (options.n_flexural > 0 && !options.flexural_bands.empty())
        throw InvalidInput(
            "give flexural_bands or n_flexural, not both");
    if ((!options.flexural_bands.empty() || options.n_flexural > 0) &&
        !options.gamma_acoustic_radius)
        throw InvalidInput("flexural bands need gamma_acoustic_radius "
                           "(the bands' model at Gamma)");
    // (not about the flexural bands, but checked with them in one and two
    // dimensions)
    if (!(options.degenerate_tolerance >= 0.0) ||
        !std::isfinite(options.degenerate_tolerance))
        throw InvalidInput(
            "degenerate_tolerance must be finite and >= 0");
}

// The flexural bands: the named ones (each one of the acoustic ones, W = 0
// at Gamma), or the n_flexural acoustic bands with the largest `order` (x
// grad W / W next to Gamma, one per acoustic band: 2 for q^2, 4 for q^4);
// the models' summary marks them.
inline std::set<Index> resolve(const PhononOptions& options,
                               const std::vector<Index>& acoustic,
                               const std::vector<double>& order)
{
    for (Index b : options.flexural_bands)
        if (std::find(acoustic.begin(), acoustic.end(), b) ==
            acoustic.end())
            throw InvalidInput(fmt::format(
                "flexural band {} is not acoustic (W != 0 at Gamma)",
                b));
    if (options.n_flexural == 0)
        return options.flexural_bands;
    if (std::size_t(options.n_flexural) > acoustic.size())
        throw InvalidInput(fmt::format(
            "n_flexural = {}, but there are {} acoustic bands",
            options.n_flexural, acoustic.size()));
    std::vector<std::size_t> idx(acoustic.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](std::size_t a, std::size_t b) {
                         return order[a] > order[b];
                     });
    std::set<Index> out;
    for (int k = 0; k < options.n_flexural; ++k)
        out.insert(acoustic[idx[k]]);
    return out;
}

} // namespace tres_serols::flexural
