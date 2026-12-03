// What the two-dimensional phonon paths (phonons_2d.cpp) decide before
// integrating, shared with the three-phonon weights of layers
// (three_phonon_2d.cpp): the grid they work on (with a mirror, its bands
// sorted within the sectors) and the acoustic treatment at Gamma.
#pragma once

#include "acoustic_2d.hpp"
#include "acoustic_at_gamma.hpp"
#include "pairs_2d.hpp"
#include "polar_gamma.hpp"
#include "sectors_2d.hpp"
#include "tres_serols/phonons_2d.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tres_serols::phonons2d
{

using acoustic_at_gamma::gamma_node;

// A per-band acoustic model's W at x (offsets from Gamma over u_max).
double model_value(const AcousticModel2D& mo, double x1, double x2);

// A per-band acoustic model's N (area below W), g and PV int d^2u / (W -
// model) over its window, in reduced coordinates (the paths' own
// integrals of the model; for tests).
std::array<double, 3> model_window_integrals(const AcousticModel2D& mo,
                                             double W, bool want_re_g);

struct Plan2D
{
    Index g0 = -1, g1 = -1;
    // the acoustic bands' joint model, or their per-band models
    std::optional<acoustic2d::Model> joint;
    std::vector<AcousticModel2D> models;
    // per model: whether the projected paths anchor its numerators at
    // Gamma's node (add_model; its band alone at W = 0 in its sector)
    std::vector<std::uint8_t> anchored;
    std::vector<std::uint8_t>
        mask; // (n_bands, Na, Nb): squares to integrate
    // the touching pairs' squares, through the pairs' blocks
    pairs2d::Plan pairs;
    std::vector<std::string> warnings;
    // what the input held where it was overridden (the acoustic bands
    // at Gamma)
    std::vector<std::string> notes;
    // with options.nonanalytic_at_gamma, the bands treated (every band
    // but the acoustic ones) and their models over the squares within
    // polar::HybridModel<2>::BOX steps of Gamma
    std::vector<Index> treated;
    std::vector<polar::HybridModel<2>> polar;
    // the pairs touching in that box, through their blocks' polar fits
    // (each keeps its entry in pairs.squares, for its channel)
    std::vector<polar::PairModelOf<polar::HybridModel<2>>> polar_pairs;
};

// The acoustic treatment at Gamma (options.gamma_acoustic_radius,
// flexural_bands or n_flexural): the joint model of the acoustic bands, or
// per-band models, and the squares left to the per-band patches.
Plan2D plan_gamma(const PhononGrid2D& grid,
                  const PhononOptions& options, bool projected);

// The grid the paths work on: the input checked, and with a mirror its
// bands sorted within the mirror's sectors.
struct Working
{
    std::unique_ptr<sectors2d::Sorted> sorted;
    const PhononGrid2D* grid = nullptr;
};

Working working(const PhononGrid2D& input);

} // namespace tres_serols::phonons2d
