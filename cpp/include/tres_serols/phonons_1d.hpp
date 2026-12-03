/// @file
/// Phonons in one dimension (a nanowire, a nanotube, a chain, or a line at
/// fixed transverse wave vector through a crystal): the one-dimensional
/// per-band engine (bands_1d.hpp) applied to \f$W = \omega^2\f$, with the
/// acoustic branches near \f$\Gamma\f$ treated by a model.
///
/// Why a model: every branch \f$W_n(q)\f$ is analytic and even in one
/// dimension, but the flexural branches go like \f$q^4\f$, which no cubic
/// segment from \f$\Gamma\f$ can follow (the Hermite cubic through \f$W =
/// W' = 0\f$ at \f$\Gamma\f$ and \f$(qh)^4\f$ at the next node is \f$2x^3 -
/// x^2\f$, negative over half the segment: spurious imaginary modes). So
/// within `gamma_acoustic_radius` segments of \f$\Gamma\f$ each acoustic
/// branch (one with \f$W = 0\f$ at \f$\Gamma\f$: four in a nanowire or
/// nanotube, three on a line through a crystal) is the even polynomial
/// \f$W(u) = \sum_{k=1}^{4} a_k u^{2k}\f$ that matches the data at the
/// window's edge (value and derivative, so it joins the segments beyond)
/// and the nodes inside (exactly with a window of one or two segments;
/// by least squares with more), integrated exactly from
/// its roots. Four terms are needed: with three, the \f$u^2\f$ term of a
/// flexural branch absorbs the higher orders and dominates at small
/// \f$u\f$. Even with four, the fit leaves a flexural branch a small
/// \f$a_1\f$; `flexural_bands` sets it to zero for the bands it names.
///
/// Diagnostics: a negative \f$a_1\f$ or negative \f$W\f$ near \f$\Gamma\f$
/// means imaginary acoustic frequencies, the signature of force constants
/// that break rotational invariance (the Born-Huang sum rules and Huang
/// invariances); the run warns, since only correcting the force constants
/// can fix it.
#pragma once

#include "tres_serols/bands_1d.hpp"
#include "tres_serols/phonons.hpp"

#include <array>
#include <complex>
#include <optional>
#include <string>
#include <vector>

namespace tres_serols
{

/// The phonon bands on a periodic one-dimensional grid: \f$W = \omega^2\f$
/// (sorted by value at each node) and \f$dW/du\f$ as `bands`, plus
/// optionally the eigenvectors (N, n, n) at the nodes (for the projected
/// paths), and the reduced position of node 0 (to locate \f$\Gamma\f$).
/// (No velocity matrices: in one dimension the bands are integrated one
/// by one, with no blocks.)
struct PhononGrid1D
{
    BandGrid1D bands;
    std::optional<StridedView<const std::complex<double>, 3>>
        eigenvectors;
    double offset = 0.0;
};

/// The model of one acoustic branch near \f$\Gamma\f$: \f$W(u) = a_1 u^2 +
/// a_2 u^4 + a_3 u^6 + a_4 u^8\f$ for \f$|u| \le u_\text{max}\f$ (u
/// reduced).
struct AcousticModel1D
{
    Index band = 0;
    std::array<double, 4> a{0.0, 0.0, 0.0, 0.0};
    double u_max = 0.0;
    /// marked flexural (in `flexural_bands`): \f$a_1 = 0\f$
    bool flexural = false;
    /// root-mean-square misfit at the nodes inside the window, relative
    /// to W at its edge (zero with one segment, and with two unless
    /// flexural: the model then goes through every node)
    double misfit = 0.0;
};

/// What a one-dimensional run did: per band, one channel; the acoustic
/// models; notes and warnings.
struct PhononRun1D
{
    /// {0}, {1}, ...
    std::vector<Channel> channels;
    std::vector<AcousticModel1D> acoustic;
    std::vector<std::string> warnings;
    /// what the input held where it was overridden (the acoustic bands
    /// at \f$\Gamma\f$, 0 in their models)
    std::vector<std::string> notes;
    std::string summary() const;
};

/// The DOS path in one dimension, in \f$\omega\f$, per band (as PhononDos).
struct PhononDos1D : PhononRun1D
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

/// The velocity-weighted DOS in one dimension, per band (as
/// PhononVelocityDos): \f$\int (\partial\omega/\partial u)^2
/// \delta(\omega - \omega_b) du\f$, one component (n_bands, n_omega), and g
/// from the same points.
struct PhononVelocityDos1D : PhononRun1D
{
    Eigen::VectorXd omega;
    std::vector<BandArray> tensor;
    BandArray dos;

    Eigen::VectorXd total(std::size_t c) const
    {
        return tensor.at(c).colwise().sum();
    }
    Eigen::VectorXd total_dos() const
    {
        return dos.colwise().sum();
    }
};

/// The Green's-function path in one dimension, in \f$W\f$, per band (as
/// PhononGreens).
struct PhononGreens1D : PhononRun1D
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

/// The projected DOS in one dimension, (n_modes, n_omega), as PhononPdos:
/// \f$\lvert U_{an} \rvert^2\f$ interpolated linearly between the nodes,
/// per band.
struct PhononPdos1D : PhononRun1D
{
    Eigen::VectorXd omega;
    Eigen::MatrixXd pdos;
};

/// The Green's function between the modes of a supercell of
/// `supercell` cells in one dimension, as PhononGreensMatrix: the phase
/// \f$e^{2 \pi i q (R_c - R_{c'})}\f$ integrated exactly, the eigenvector
/// products linearly, per band.
struct PhononGreensMatrix1D : PhononRun1D
{
    Eigen::VectorXd W;
    int supercell = 1;
    /// per energy
    std::vector<Eigen::MatrixXcd> pv, delta;

    /// \f$G\f$ at energy index w
    Eigen::MatrixXcd greens(Index w) const;
};

/// The delta-function weights of the grid's modes in one dimension, as
/// PhononDeltaWeights (per band: diagonal entries only; `node` is the
/// node's index).
struct PhononDeltaWeights1D : PhononGreensMatrix1D
{
    /// n_W + 1
    std::vector<Index> start;
    std::vector<Index> node, row, col;
    std::vector<std::complex<double>> value;
};

/// The options that apply in one dimension: `volume_prefactor`,
/// `num_threads` and `gamma_acoustic_radius` (the model's window, in
/// segments on each side of \f$\Gamma\f$, at least 1; unset: no model, but
/// a warning when the segments next to \f$\Gamma\f$ go negative) and
/// `flexural_bands` or `n_flexural` (acoustic bands whose model has \f$a_1 = 0\f$; needs
/// `gamma_acoustic_radius`). The others are ignored. Throw InvalidInput for
/// inconsistent input.
PhononDos1D phonon_dos(const PhononGrid1D& grid,
                       const Eigen::Ref<const Eigen::VectorXd>& omega,
                       const PhononOptions& options = {});
PhononGreens1D phonon_greens(const PhononGrid1D& grid,
                             const Eigen::Ref<const Eigen::VectorXd>& W,
                             const PhononOptions& options = {});
PhononVelocityDos1D phonon_velocity_dos(
    const PhononGrid1D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const PhononOptions& options = {});

/// The projected paths in one dimension; they need the eigenvectors, and
/// take the same options plus `projected_memory_mb`,
/// `average_degenerate`, `degenerate_tolerance`, `progress` and
/// `progress_interval`. The eigenvector
/// products are interpolated linearly between the nodes, except that the
/// acoustic bands' value at \f$\Gamma\f$ (where they are degenerate, so
/// that the node's eigenvectors are arbitrary within their subspace) is
/// extrapolated from the nodes \f$\pm 1\f$ and \f$\pm 2\f$ (the limit of
/// an even function: \f$(4 \bar f_1 - \bar f_2) / 3\f$, \f$\bar f_k\f$ the
/// mean of the nodes \f$\pm k\f$).
PhononPdos1D phonon_pdos(const PhononGrid1D& grid,
                         const Eigen::Ref<const Eigen::VectorXd>& omega,
                         const PhononOptions& options = {});
PhononGreensMatrix1D phonon_greens_matrix(
    const PhononGrid1D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& W, int supercell,
    const PhononOptions& options = {});
PhononDeltaWeights1D phonon_delta_weights(
    const PhononGrid1D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& W,
    const PhononOptions& options = {});

} // namespace tres_serols
