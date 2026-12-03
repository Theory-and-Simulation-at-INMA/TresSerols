/// @file
/// Phonon spectra with the joint treatment of touching bands: the per-band
/// engine (bands.hpp) everywhere, except
/// - where two adjacent bands touch on an extended set (a line or surface of
///   degeneracy): the pair goes through its effective 2×2 block in those
///   cubes (degeneracy.hpp);
/// - optionally, around \f$\Gamma\f$: the three acoustic bands go through
///   their effective 3×3 block, a polynomial model fitted to the nodes
///   within two steps of \f$\Gamma\f$ plus tricubic patches of the block
///   further out.
///
/// The article derives both treatments.
///
/// Contacts are found numerically from the bands (degeneracy.hpp).
///
/// Results are per channel: a band on its own (in the cubes where it was
/// integrated alone), a pair (in its block's cubes) or the acoustic bands (in
/// the \f$\Gamma\f$ treatment's cubes). The channels add up to the total.
#pragma once

#include "tres_serols/bands.hpp"
#include "tres_serols/degeneracy.hpp"

#include <Eigen/Core>

#include <array>
#include <complex>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tres_serols
{

/// The phonon bands on the periodic grid (non-owning views).
/// - `bands`: \f$W = \omega^2\f$ (n_bands, Na, Nb, Nc) and its
///   reduced-coordinate gradients, sorted by value at each node
/// - `eigenvectors` (Na, Nb, Nc, n, n): columns in the order of the bands,
///   in a gauge periodic in reduced coordinates (see gauge.hpp); needed for
///   the pair treatment and the \f$\Gamma\f$ treatment
/// - `velocities` (Na, Nb, Nc, 3, n, n):
///   \f$U^\dagger (\partial D/\partial u_a) U\f$ in the same basis and gauge
///   (only the blocks' own elements are read); makes the blocks' gradients
///   exact instead of finite differences, and is needed for the
///   \f$\Gamma\f$ treatment
/// - `offset`: reduced coordinates of node (0, 0, 0)
struct PhononGrid
{
    BandGrid bands;
    std::optional<StridedView<const std::complex<double>, 5>>
        eigenvectors;
    std::optional<StridedView<const std::complex<double>, 6>>
        velocities;
    std::array<double, 3> offset{0.0, 0.0, 0.0};
};

/// The progress of a projected path (phonon_pdos, phonon_greens_matrix,
/// phonon_delta_weights, in one, two or three dimensions), reported through
/// PhononOptions::progress.
struct PhononProgress
{
    /// "setup"; then per chunk of energies, in three dimensions "Gamma
    /// model" (with the acoustic model at Gamma) and "cubes" (every
    /// channel's cubes, slab by slab, each node plane contracted once
    /// complete), in one and two "weights" and "contraction"; at the end
    /// "done"
    const char* stage = "";
    /// the chunk of energies (0-based) and their number
    Index chunk = 0, n_chunks = 0;
    /// the energies of the chunks finished, and of the call
    Index energies_done = 0, n_energies = 0;
    /// the fraction of the work done (an estimate), counted in cubes
    /// integrated in three dimensions, in energies in one and two
    double fraction = 0.0;
    /// seconds since the call started
    double elapsed = 0.0;
};

struct PhononOptions
{
    /// octant subdivision depth of the per-band cubes
    int max_depth = 6;
    /// octant subdivision depth of the pairs' cubes
    int pair_max_depth = 1;
    /// octant subdivision depth of the acoustic block's cubes
    int acoustic_max_depth = 2;
    /// contact detection: a node is flagged when its estimated distance
    /// to a contact is less than `alpha` cells (diagnose_degeneracies)
    double alpha = 1.0;
    /// contact detection: a cluster of flagged nodes spanning more than
    /// `max_point_span` nodes along an axis is an extended contact,
    /// otherwise a point contact
    Index max_point_span = 5;
    /// a cube needing two pairs that share a band keeps the one with the
    /// smaller gap at its corners, instead of integrating both per band
    /// (plan_channels)
    bool resolve_conflicts = true;
    /// a block's cube keeps its treatment only if the block's subspace turns
    /// by less than \f$\arccos(\texttt{min\_overlap})\f$ between adjacent
    /// nodes of the stencil
    double min_overlap = 0.5;
    double volume_prefactor = 1.0;
    int num_threads = 0;
    /// finite-difference order for the blocks' gradients without velocities
    int fd_order = 4;
    /// restrict the pair treatment to these pairs (default: any)
    std::optional<std::set<BandPair>> allowed_pairs;
    /// the acoustic treatment at \f$\Gamma\f$: tricubic patches of the block
    /// from the grid data up to this many cubes from \f$\Gamma\f$ (values
    /// \f$< 2\f$: the model's box of 64 cubes only); unset: no \f$\Gamma\f$
    /// treatment
    std::optional<int> gamma_acoustic_radius;
    /// bands non-analytic at \f$\Gamma\f$, whose limit there depends on
    /// the direction (the non-analytic correction of polar crystals; in
    /// two dimensions their slope too). Over the cells within two steps
    /// of \f$\Gamma\f$ (64 cubes, 16 squares, 4 segments), every band but
    /// the acoustic ones (zero at \f$\Gamma\f$) is taken as its
    /// direction-dependent part, from a fit in polar coordinates to the
    /// nodes within three steps, plus patches of the remainder; two
    /// adjacent bands go jointly through their 2x2 block where that fits
    /// them better. A band smooth at \f$\Gamma\f$ loses nothing; more
    /// than two bands degenerate there stay with the patches, with a
    /// warning. Needs \f$\Gamma\f$ as a node and at least 7 nodes along
    /// each axis
    bool nonanalytic_at_gamma = false;
    /// one and two dimensions only: the flexural acoustic bands (\f$W \sim
    /// q^4\f$ at \f$\Gamma\f$), whose model at \f$\Gamma\f$ has no
    /// \f$q^2\f$ term
    std::set<Index> flexural_bands;
    /// one and two dimensions only, instead of `flexural_bands`: this many
    /// acoustic bands are flexural, those growing fastest next to
    /// \f$\Gamma\f$ (by \f$\mathbf x \cdot \nabla W / W\f$ at the nodes next
    /// to it: 2 for a branch like \f$q^2\f$, 4 for one like \f$q^4\f$); 1 for
    /// a layer, 2 for a nanowire or nanotube
    int n_flexural = 0;
    /// projected quantities (phonon_pdos, phonon_greens_matrix,
    /// phonon_delta_weights, in one, two or three dimensions): at a node
    /// where bands are degenerate, their eigenvectors are any basis of the
    /// degenerate subspace, and the bands integrated one by one give the
    /// node weights that depend on that basis; with this option each such
    /// weight is replaced by its mean over the band's degenerate group,
    /// which makes the results independent of the basis. Bands integrated
    /// jointly (pairs, the acoustic block, the model at \f$\Gamma\f$ in
    /// three dimensions) are independent of it already, and keep their
    /// weights. A group: consecutive bands whose \f$W\f$ differ by at most
    /// `degenerate_tolerance` times the largest \f$|W|\f$ on the grid.
    /// Ignored by the other paths.
    bool average_degenerate = true;
    double degenerate_tolerance = 1e-8;
    /// projected quantities (phonon_pdos, phonon_greens_matrix,
    /// phonon_delta_weights): the
    /// per-node weights are computed for as many energies at a time as fit
    /// in about this much memory
    double projected_memory_mb = 512.0;
    /// projected quantities (phonon_pdos, phonon_greens_matrix,
    /// phonon_delta_weights, in one, two or three dimensions): called at the start of
    /// each stage of each chunk of energies and, within a stage, at most
    /// every `progress_interval` seconds, always on the calling thread. An
    /// exception from it stops the computation and propagates.
    std::function<void(const PhononProgress&)> progress;
    double progress_interval = 10.0;
};

/// Integration statistics of a block channel.
struct BlockStats
{
    Index n_cubes = 0;
    long long n_leaves = 0;
    long long n_uncertified = 0;
    /// uncertified leaves' volume, as a fraction of the zone
    double uncertified_fraction = 0.0;
};

struct GammaStats
{
    /// the isolation check at the nodes within `radius` of \f$\Gamma\f$
    int radius = 0;
    /// NaN with exactly three bands
    double min_gap = 0.0;
    double min_overlap = 0.0;
    double min_frame_overlap = 0.0;
    /// the model's fit and its radial integration
    double fit_residual = 0.0;
    long long n_rays = 0;
    Index model_cubes = 0;
    /// the block's tricubic patches beyond the model's box
    BlockStats patches;
};

/// The bands integrated together: a band on its own, a pair of touching
/// bands, or the three acoustic bands at \f$\Gamma\f$. The totals are the
/// sums over the channels.
using Channel = std::vector<Index>;

/// What a run did: the channels, the diagnosis, the plan and statistics
/// (shared by every phonon path).
struct PhononRun
{
    /// sorted by (lowest band, size)
    std::vector<Channel> channels;
    DegeneracyReport report;
    ChannelPlan plan;
    std::map<BandPair, BlockStats> pair_stats;
    std::optional<GammaStats> gamma_stats;
    std::vector<std::string> warnings;
    /// what the input held where it was overridden (the acoustic bands
    /// at \f$\Gamma\f$, set to 0)
    std::vector<std::string> notes;

    Index n_bands() const;
    /// the diagnosis, the plan, any notes and any warnings
    std::string summary() const;
};

/// The DOS path, in the phonon frequency \f$\omega\f$ (\f$W = \omega^2\f$;
/// negative \f$\omega\f$ for imaginary modes, \f$W = -\omega^2\f$): per
/// channel (n_channels, n_omega),
/// \f[
///   N(\omega) = N_W(\omega^2), \qquad
///   g(\omega) = 2 \lvert\omega\rvert \, g_W(\omega^2).
/// \f]
struct PhononDos : PhononRun
{
    Eigen::VectorXd omega;
    BandArray N, dos;

    Eigen::VectorXd total_N() const
    {
        return N.colwise().sum();
    }
    Eigen::VectorXd total_dos() const
    {
        return dos.colwise().sum();
    }
};

/// The Green's-function path, in \f$W = \omega^2\f$: per channel
/// (n_channels, n_W), \f$\re G(W)\f$ and \f$\im G(W) = -\pi g_W(W)\f$.
struct PhononGreens : PhononRun
{
    Eigen::VectorXd W;
    BandArray re_g, im_g;

    Eigen::VectorXd total_re_g() const
    {
        return re_g.colwise().sum();
    }
    Eigen::VectorXd total_im_g() const
    {
        return im_g.colwise().sum();
    }
};

/// The velocity-weighted DOS, in \f$\omega\f$: per channel and component
/// (as BandVelocityDos: \f$(M_{00}, M_{11}, M_{22}, M_{12}, M_{02},
/// M_{01})\f$, each (n_channels, n_omega)), in reduced coordinates,
/// \f[
///   M_{ab}(\omega) = \sum_{\lambda} \int
///   \frac{\partial \omega_\lambda}{\partial u_a}
///   \frac{\partial \omega_\lambda}{\partial u_b} \,
///   \delta(\omega - \omega_\lambda(\mathbf u)) \, d^3u
///   = \frac{M^W_{ab}(\omega^2)}{2 \lvert\omega\rvert},
/// \f]
/// over the channel's modes, with \f$M^W\f$ the same integral of
/// \f$\nabla_{\mathbf u} W\f$ against \f$\delta(W - W_\lambda)\f$; and
/// \f$g(\omega)\f$ from the same quadrature points, as PhononDos'. The
/// velocity at each point is the gradient of the local model of the
/// channel: the band's patch, or the eigenvalue's of the pair's or the
/// acoustic block's (Hellmann-Feynman), or the \f$\Gamma\f$ model's. With
/// the direct lattice vectors as the rows of \f$A\f$ and \f$\mathbf k = 2
/// \pi \mathbf q\f$, the Cartesian tensor in \f$\nabla_{\mathbf k} \omega\f$
/// is \f$A^T M A / (2\pi)^2\f$. Zero at \f$\omega = 0\f$.
struct PhononVelocityDos : PhononRun
{
    Eigen::VectorXd omega;
    std::vector<BandArray> tensor;
    BandArray dos;

    /// component c summed over the channels
    Eigen::VectorXd total(std::size_t c) const
    {
        return tensor.at(c).colwise().sum();
    }
    Eigen::VectorXd total_dos() const
    {
        return dos.colwise().sum();
    }
};

/// The projected DOS path, in \f$\omega\f$: per mode \f$a\f$ (a row of the
/// eigenvectors: atom-major Cartesian components of the mass-weighted
/// displacements), (n_modes, n_omega),
/// \f[
///   g_a(\omega) = 2 \lvert\omega\rvert \int \sum_n
///   \lvert U_{an}(\mathbf{q}) \rvert^2 \,
///   \delta(\omega^2 - W_n(\mathbf{q})) \, d^3q,
/// \f]
/// with \f$\lvert U_{an} \rvert^2\f$ interpolated trilinearly between the
/// nodes (by blocks where bands are integrated jointly). The modes add up
/// to the total DOS.
struct PhononPdos : PhononRun
{
    Eigen::VectorXd omega;
    Eigen::MatrixXd pdos;
};

/// The projected Green's-function path, in \f$W = \omega^2\f$: the
/// Green's function \f$G = (W - D)^{-1}\f$ of the mass-weighted dynamical
/// matrix between
/// the modes of a supercell of \f$L_1 \times L_2 \times L_3\f$ unit cells,
/// per energy an \f$(n L_1 L_2 L_3)^2\f$ matrix (rows and columns: the cell
/// \f$(l_1, l_2, l_3)\f$ in C order, then the mode), \f$G = \Gamma^{PV} -
/// i \pi \Gamma^{\delta}\f$ with the two Hermitian matrices
/// \f[
///   \Gamma_{(c a), (c' b)} = \int e^{2 \pi i \mathbf{q} \cdot
///   (\mathbf{R}_c - \mathbf{R}_{c'})} \,
///   [U K(W - \Lambda) U^\dagger]_{ab}(\mathbf{q}) \, d^3q,
/// \f]
/// \f$K = \mathrm{PV}\, 1/x\f$ or \f$\delta(x)\f$, for a dynamical matrix in
/// the periodic gauge \f$D(\mathbf{q}) = \sum_\mathbf{R} D(0, \mathbf{R})
/// e^{2 \pi i \mathbf{q} \cdot \mathbf{R}}\f$. The phase is integrated
/// exactly, the eigenvector products trilinearly. The grid resolves
/// \f$\lvert R_i \rvert < N_i / 2\f$ only (beyond, \f$\mathbf{R}\f$ aliases
/// with \f$\mathbf{R} - \mathbf{N}\f$); a warning flags supercells reaching
/// past \f$N_i / 4\f$.
struct PhononGreensMatrix : PhononRun
{
    Eigen::VectorXd W;
    std::array<int, 3> supercell{1, 1, 1};
    /// per energy
    std::vector<Eigen::MatrixXcd> pv, delta;

    /// \f$G\f$ at energy index w
    Eigen::MatrixXcd greens(Index w) const;
};

/// The delta-function weights of the grid's modes, in \f$W = \omega^2\f$:
/// per energy \f$W\f$, Hermitian band-space matrices \f$\mathrm{Wt}_m\f$ at
/// the nodes \f$m\f$ (in the basis of the node's eigenvectors \f$U_m\f$:
/// a band's own entry, and the entries between the bands of a pair or of
/// the acoustic block where those are integrated jointly) such that
/// \f[
///   \int \mathrm{Tr}[A(\mathbf{q}) \, \delta(W - D(\mathbf{q}))] \, d^3q
///   = \sum_m \mathrm{Tr}[\mathrm{Wt}_m \, U_m^\dagger A_m U_m]
/// \f]
/// for any matrix \f$A\f$ interpolated trilinearly from its values
/// \f$A_m\f$ at the nodes: the quadrature weights of a delta function
/// with no smearing. They are nonzero only at the corners of the cubes
/// that the isosurface \f$W\f$ crosses, and stored sparsely: the entries
/// of energy w are start[w] .. start[w + 1] - 1, entry e being
/// \f$(\mathrm{Wt}_{\texttt{node}[e]})_{\texttt{row}[e], \texttt{col}[e]}
/// = \texttt{value}[e]\f$ (node: the row-major flat index of the node; both
/// (row, col) and (col, row) are listed). With them, the one-cell
/// \f$\Gamma^{PV}\f$ and \f$\Gamma^\delta\f$ (as phonon_greens_matrix for a
/// single cell), \f$\Gamma^\delta = \sum_m U_m \mathrm{Wt}_m
/// U_m^\dagger\f$.
struct PhononDeltaWeights : PhononGreensMatrix
{
    /// n_W + 1
    std::vector<Index> start;
    std::vector<Index> node, row, col;
    std::vector<std::complex<double>> value;
};

/// All six throw InvalidInput for inconsistent input or options, and
/// GammaIsolationError when the acoustic bands are not isolated from
/// the others near \f$\Gamma\f$; the projected ones need the
/// eigenvectors.
PhononDos phonon_dos(const PhononGrid& grid,
                     const Eigen::Ref<const Eigen::VectorXd>& omega,
                     const PhononOptions& options = {});
PhononGreens phonon_greens(const PhononGrid& grid,
                           const Eigen::Ref<const Eigen::VectorXd>& W,
                           const PhononOptions& options = {});
PhononVelocityDos phonon_velocity_dos(
    const PhononGrid& grid,
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const PhononOptions& options = {});
PhononPdos phonon_pdos(const PhononGrid& grid,
                       const Eigen::Ref<const Eigen::VectorXd>& omega,
                       const PhononOptions& options = {});
PhononGreensMatrix phonon_greens_matrix(
    const PhononGrid& grid, const Eigen::Ref<const Eigen::VectorXd>& W,
    const std::array<int, 3>& supercell,
    const PhononOptions& options = {});
PhononDeltaWeights phonon_delta_weights(
    const PhononGrid& grid, const Eigen::Ref<const Eigen::VectorXd>& W,
    const PhononOptions& options = {});

} // namespace tres_serols

// The one- and two-dimensional overloads (PhononGrid1D, PhononGrid2D)
#include "tres_serols/phonons_1d.hpp"
#include "tres_serols/phonons_2d.hpp"
