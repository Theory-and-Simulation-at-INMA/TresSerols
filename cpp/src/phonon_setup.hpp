// What the phonon drivers share before integrating: the input checks,
// the Gamma treatment's checks (the acoustic bands vanish at Gamma and
// are isolated from the others around it), the detection of touching
// bands and the per-cube plan, and the blocks' patches (phonons.cpp).
// Used by the scalar integrals (phonon_dos, phonon_greens) and the
// projected ones (phonon_pdos, phonon_greens_matrix).
#pragma once

#include "block_patches.hpp"
#include "blocks.hpp"
#include "gamma.hpp"
#include "polar_gamma.hpp"
#include "tres_serols/phonons.hpp"

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tres_serols::detail
{

class ZeroedAtGamma; // the bands with the acoustic ones 0 at Gamma

struct PhononSetup
{
    // the diagnosis, the plan and the warnings (the
    // channels and the statistics are the integration's)
    PhononRun run;
    std::shared_ptr<const ZeroedAtGamma> zeroed;
    const BandGrid* bands = nullptr; // zeroed, or the grid's own
    blocks::GradientOptions gradient_options;
    // the bands (as zeroed), eigenvectors and velocities, if given
    std::optional<blocks::BlockInput> block_in;
    // the Gamma treatment
    std::optional<std::array<Index, 3>> gamma_node;
    std::optional<gamma::IsolationReport> isolation;
    std::optional<gamma::Model> model;
    std::vector<std::array<Index, 3>> acoustic_list; // beyond the box
    blocks::Block3Patches acoustic;                  // per listed cube
    // the pairs kept (their cubes: run.plan.pair_cubes)
    std::map<BandPair, blocks::PairPatches> pair_patches;
    // PhononOptions::nonanalytic_at_gamma: the Gamma node and the bands
    // treated (their cubes within polar::HybridModel<3>::BOX steps of it go to
    // their models)
    std::optional<std::array<Index, 3>> polar_node;
    std::vector<Index> polar_bands;
    // the pairs touching in that box, through their blocks' polar fits
    std::vector<polar::PairModelOf<polar::HybridModel<3>>> polar_pairs;
};

PhononSetup phonon_setup(const PhononGrid& grid,
                         const PhononOptions& options);

// Adds a warning once.
void add_warning(PhononRun& run, std::string warning);

} // namespace tres_serols::detail
