/// @file
/// The delta-function weights of three-phonon processes, with no smearing.
///
/// For an incoming phonon at the grid node \f$\mathbf q\f$ and a sign
/// \f$s = \pm 1\f$, energy conservation in the processes with a second
/// phonon of band \f$j\f$ at \f$\mathbf q'\f$ and a third of band \f$k\f$
/// at \f$\mathbf q'' = \mathbf q + s \mathbf q'\f$ reads
/// \f$\omega = E_{jk}(\mathbf q')\f$, with the composite band
/// \f[
///   E_{jk}(\mathbf q') = \omega_k(\mathbf q + s \mathbf q')
///                        - s\, \omega_j(\mathbf q')
/// \f]
/// (\f$s = +1\f$: absorption, \f$\omega + \omega_j = \omega_k\f$;
/// \f$s = -1\f$: emission, \f$\omega = \omega_j + \omega_k\f$). Since
/// \f$\mathbf q\f$ is a node, so is \f$\mathbf q + s \mathbf q'\f$ for every
/// node \f$\mathbf q'\f$, and the composite bands are known at the nodes
/// with their gradients.
///
/// The composite bands are integrated band by band (bands.hpp), except
/// where an acoustic branch goes to zero: at \f$\mathbf q' = 0\f$ for an
/// acoustic \f$j\f$, and at \f$\mathbf q + s \mathbf q' = 0\f$ for an
/// acoustic \f$k\f$. There the composite band has a cone, \f$\omega \approx
/// c(\hat{\mathbf k}) |\mathbf k|\f$, at a node. In the 8 cubes around it,
/// each cube is split into three pyramids with their apex at the cone
/// (cubes with two cones first into octants), in whose coordinates
/// \f$(\rho, s, t)\f$ the cone is smooth; their cells (log-spaced radial
/// panels) are interpolated tricubically from the acoustic branches of the
/// polynomial model of the acoustic block around \f$\Gamma\f$ (as in
/// phonon_dos, fitted to the nodes within two steps of \f$\Gamma\f$) and the other
/// branch's tricubic patch, and integrated by the same certified quadrature.
#pragma once

#include "tres_serols/phonons.hpp"
#include "tres_serols/phonons_2d.hpp"

#include <Eigen/Core>

#include <array>
#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace tres_serols
{

struct ThreePhononOptions
{
    /// octant subdivision depth of the certified quadrature
    int max_depth = 6;
    /// radial panels of the pyramids around a cone, [0, 2^-n], [2^-n,
    /// 2^-(n-1)], ..., [1/2, 1] in units of the pyramid's height
    int cone_panels = 10;
    /// multiplies every weight
    double volume_prefactor = 1.0;
    /// OpenMP threads; 0 means OpenMP's default
    int num_threads = 0;
    /// two dimensions only: the number of flexural acoustic bands, whose
    /// model has no terms of degree 2 (as PhononOptions::n_flexural; a
    /// layer's ZA band, 1)
    int n_flexural = 0;
    /// two dimensions only, three_phonon_weights: the acoustic model's
    /// window, in steps on each side of \f$\Gamma\f$ (the integrator takes
    /// it from the shape of its acoustic velocity blocks)
    int gamma_acoustic_radius = 2;
    /// as PhononOptions::nonanalytic_at_gamma: within two steps of each
    /// node where a band outside the acoustic block has \f$\Gamma\f$ as
    /// its argument (\f$\mathbf q' = \Gamma\f$ for the second band, the
    /// node mapped to \f$\Gamma\f$ for the third), a composite band takes
    /// that band's direction-dependent part, fitted to its frequencies,
    /// and the remainder goes through the patches as elsewhere; not where
    /// that region meets an acoustic cone (with acoustic_block) or the
    /// other such region
    bool nonanalytic_at_gamma = false;
    /// three dimensions only: whether the cubes around the cones take the
    /// acoustic branches from the model of the acoustic block, which needs
    /// that block isolated from the other bands within two steps of
    /// \f$\Gamma\f$. If false, every cube goes through the per-band
    /// patches: the block is neither checked nor fitted (a soft optical
    /// mode may cross it), and the patches smooth the cones over, which
    /// changes the weights of those cubes only. The acoustic velocities
    /// must still have the right shape, but their values are not used
    bool acoustic_block = true;
};

/// The weights of the processes of one incoming node and sign: for each
/// energy \f$\omega\f$ (the incoming phonon's frequency), the nonnegative
/// \f$w_{jkm}(\omega)\f$ such that
/// \f[
///   \int f_{jk}(\mathbf q') \, \delta(\omega - E_{jk}(\mathbf q')) \,
///   d^3q' = \sum_m w_{jkm}(\omega) \, f_{jk}(\mathbf q'_m)
/// \f]
/// for any \f$f_{jk}\f$ interpolated trilinearly from its values at the
/// nodes \f$\mathbf q'_m\f$ (the zone has volume 1, times
/// volume_prefactor). Stored sparsely: the entries of energy w are start[w]
/// .. start[w + 1] - 1, sorted by second, third and node, entry e being
/// \f$w_{\texttt{second}[e], \texttt{third}[e], \texttt{node}[e]}\f$ (bands
/// 0-based; node: the row-major flat index of \f$\mathbf q'\f$; the third
/// phonon is at node \f$\mathbf q + s \mathbf q'\f$). The result does not
/// depend on the number of threads.
struct ThreePhononWeights
{
    Eigen::VectorXd energies;
    /// n_energies + 1
    std::vector<Index> start;
    std::vector<Index> second, third, node;
    std::vector<double> value;
    /// cells around the cones: built, and integrated (some energy within
    /// their range)
    long long n_cone_cells = 0, n_cone_cells_integrated = 0;
    /// relative RMS misfit of the acoustic block's model at its nodes
    double model_residual = 0.0;
};

/// The grid prepared once for any number of incoming nodes and signs: the
/// frequencies, their tricubic patches and the model of the acoustic block
/// around \f$\Gamma\f$. Built from
/// - `grid`: \f$W = \omega^2\f$, its gradients and the eigenvectors (the
///   velocity matrices are not read), on a grid through \f$\Gamma\f$;
/// - `acoustic_velocities` (5, 5, 5, 3, 3, 3): the acoustic block (bands
///   0, 1, 2) of \f$U^\dagger (\partial D/\partial u_a) U\f$, in the basis of
///   the eigenvectors in `grid`, at the nodes within two steps of
///   \f$\Gamma\f$: element (i, j, k, a, m, n) at the node
///   \f$\Gamma\f$ + (i - 2, j - 2, k - 2), reduced axis a.
///
/// Only those nodes' velocity matrices are needed, and the eigenvectors only
/// while constructing: the integrator keeps its own copies of what it uses.
/// Throws as three_phonon_weights.
class ThreePhononIntegrator
{
public:
    ThreePhononIntegrator(
        const PhononGrid& grid,
        StridedView<const std::complex<double>, 6> acoustic_velocities,
        const ThreePhononOptions& options = {});
    ~ThreePhononIntegrator();
    ThreePhononIntegrator(ThreePhononIntegrator&&) noexcept;
    ThreePhononIntegrator& operator=(ThreePhononIntegrator&&) noexcept;

    /// The weights of the processes of the incoming node q (grid indices)
    /// with sign +1 or -1, at the given frequencies.
    ThreePhononWeights weights(
        const std::array<Index, 3>& q, int sign,
        const Eigen::Ref<const Eigen::VectorXd>& energies) const;

    /// Relative RMS misfit of the acoustic block's model at its nodes.
    double model_residual() const;
    /// Problems with the input or the fit, as PhononRun::warnings.
    const std::vector<std::string>& warnings() const;
    /// What the input held where it was overridden (as
    /// PhononRun::notes).
    const std::vector<std::string>& notes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// The acoustic velocity blocks at the nodes within two steps of
/// \f$\Gamma\f$, in the layout of ThreePhononIntegrator, from the full
/// velocity matrices of `grid`: (5 * 5 * 5 * 27) row-major.
std::vector<std::complex<double>> acoustic_velocity_box(
    const PhononGrid& grid);

/// The weights of the processes of the incoming node q (grid indices) with
/// sign +1 or -1, at the given frequencies, for a single query (a
/// ThreePhononIntegrator built and used once). `grid` holds the phonons as for
/// phonon_dos: \f$W = \omega^2\f$ and its gradients, the eigenvectors and
/// the velocity matrices (both needed, for the acoustic block's model), on
/// a grid through \f$\Gamma\f$ (offset). Throws InvalidInput for imaginary
/// frequencies (W < 0 beyond rounding) and GammaIsolationError when the
/// acoustic bands are not separated from the others around \f$\Gamma\f$.
ThreePhononWeights three_phonon_weights(
    const PhononGrid& grid, const std::array<Index, 3>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const ThreePhononOptions& options = {});

/// The same in two dimensions (a layer: PhononGrid2D, \f$d^2q'\f$, node
/// \f$i N_b + j\f$, bilinear interpolation between the nodes). Around a
/// cone, each square is split into two triangles with their apex at the
/// cone, in coordinates \f$(\rho, t)\f$ (squares with two cones first into
/// quadrants), whose cells are interpolated bicubically. The acoustic
/// branches there come from the two-dimensional model at \f$\Gamma\f$ (as
/// for phonon_dos: the block of the acoustic bands of one sector, per-band
/// models for the others, `n_flexural` of them flexural, with no terms of
/// degree 2), fitted within the window of `acoustic_velocities`: (2r + 1,
/// 2r + 1, 2, 3, 3), element (i, j, a, m, n) the block of the three
/// lowest bands of \f$U^\dagger (\partial D/\partial u_a) U\f$ at the node
/// \f$\Gamma\f$ + (i - r, j - r), in the basis of the grid's eigenvectors
/// (r >= 1: gamma_acoustic_radius). With `grid.mirror`, the composite
/// bands are built from the bands sorted within the mirror's sectors
/// (PhononGrid2D), whose crossings (in graphene, ZO with TA and LA) are
/// then no kinks; the weights are still reported in the grid's band
/// numbering, node by node.
class ThreePhononIntegrator2D
{
public:
    ThreePhononIntegrator2D(
        const PhononGrid2D& grid,
        StridedView<const std::complex<double>, 5> acoustic_velocities,
        const ThreePhononOptions& options = {});
    ~ThreePhononIntegrator2D();
    ThreePhononIntegrator2D(ThreePhononIntegrator2D&&) noexcept;
    ThreePhononIntegrator2D& operator=(
        ThreePhononIntegrator2D&&) noexcept;

    ThreePhononWeights weights(
        const std::array<Index, 2>& q, int sign,
        const Eigen::Ref<const Eigen::VectorXd>& energies) const;

    /// Relative RMS misfit of the acoustic models at their nodes (the
    /// largest).
    double model_residual() const;
    /// What the acoustic models found (as PhononRun2D::warnings).
    const std::vector<std::string>& warnings() const;
    /// What the input held where it was overridden (as
    /// PhononRun2D::notes).
    const std::vector<std::string>& notes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// The acoustic velocity blocks within `radius` steps of \f$\Gamma\f$, in
/// the layout of ThreePhononIntegrator2D, from the full velocity matrices
/// of `grid`: ((2 radius + 1)^2 * 2 * 9) row-major.
std::vector<std::complex<double>> acoustic_velocity_box(
    const PhononGrid2D& grid, int radius);

ThreePhononWeights three_phonon_weights(
    const PhononGrid2D& grid, const std::array<Index, 2>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const ThreePhononOptions& options = {});

} // namespace tres_serols
