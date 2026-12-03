// The per-band integration shared by the DOS and Green's-function paths (band_dos,
// band_greens) and by the phonon driver.
#pragma once

#include "tres_serols/bands.hpp"
#include "tres_serols/errors.hpp"

#include <array>
#include <complex>
#include <functional>
#include <vector>

namespace tres_serols
{

namespace detail
{
class ProgressTracker;
}

// The checks of the options that every band path makes.
inline void check_spectra_options(const SpectraOptions& options)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    if (!(options.volume_prefactor > 0.0) ||
        !(options.degeneracy > 0.0))
        throw InvalidInput(
            "volume_prefactor and degeneracy must be positive");
}

// N, g and (with want_re_g) Re G per band, scaled by the options; re_g is
// zero without want_re_g (the DOS path). On the DOS path, the cubes whose
// band no energy reaches (PatchRange in quadrature.hpp) skip the leaf
// decomposition, which changes no result; range_filter = false turns that
// off (for tests).
struct BandIntegrals
{
    BandArray N, dos, re_g;
};
BandIntegrals band_integrals(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask,
    bool want_re_g, bool range_filter = true);

// Per-node weights for integrals weighted by a quantity f interpolated
// trilinearly from its values at the grid nodes: row band * n_nodes +
// node (node = shape.flat(i, j, k)), column w,
//   sum_node delta(row, w) f_band(node) = int f_band delta(E_w - E_band),
//   sum_node pv(row, w) f_band(node)    = PV int f_band / (E_w - E_band),
// scaled like band_integrals. Summed over the nodes they are its dos and
// re_g. pv is empty without want_re_g (the DOS path), where the cubes that
// no energy reaches are skipped as in band_integrals.
struct BandNodeWeights
{
    Eigen::MatrixXd delta, pv;
};
BandNodeWeights band_node_weights(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask,
    bool want_re_g, bool range_filter = true);

// The same with the phase of a supercell Green's function, one result per
// lattice vector R (integers, in units of the lattice vectors): complex
// weights such that
//   sum_node w(row, w) e^{2 pi i q_node.R} f_band(node)
//     = int e^{2 pi i q.R} f_band (delta(E_w - E_band) or PV 1/(E_w -
//       E_band)),
// with q_node the node's reduced coordinates (i/Na, j/Nb, k/Nc) (a grid
// offset adds the constant phase e^{2 pi i offset.R}). R = 0 gives
// band_node_weights.
struct BandNodePhaseWeights
{
    Eigen::MatrixXcd delta, pv;
};
// The cubes in color classes that share no node, so that the cubes of a
// class can add to their nodes in parallel (without locks, in a fixed
// order).
std::vector<std::vector<Index>> color_classes(const GridShape& shape);

std::vector<BandNodePhaseWeights> band_node_phase_weights(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const std::vector<std::array<int, 3>>& lattice_vectors,
    const SpectraOptions& options, const BandCubeMask* mask,
    bool want_re_g, detail::ProgressTracker* progress = nullptr);

// The same cube by cube, for callers that keep only part of the nodes: the
// cubes of `subset` (flat indices; every cube when null) whose band the
// mask allows, each (band, cube) handed to add with its corner weights
// pv and delta, [(r 8 + c) n_e + w] as cube_scan_phase_corners' (not yet
// scaled by the cube's volume). The calls run in parallel, a color class
// at a time: calls running together touch no common node.
using BandCubeSink = std::function<void(
    Index band, Index cube, const std::vector<std::complex<double>>& pv,
    const std::vector<std::complex<double>>& delta)>;
class BandPatches;
void band_cube_phase_corners(
    const BandGrid& bands, const BandPatches& patches,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const std::vector<std::array<int, 3>>& lattice_vectors,
    const SpectraOptions& options, const BandCubeMask* mask,
    const std::vector<Index>* subset, bool want_re_g,
    detail::ProgressTracker* progress, const BandCubeSink& add);

} // namespace tres_serols
