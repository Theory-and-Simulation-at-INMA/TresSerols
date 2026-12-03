/// @file
/// Phonons in two dimensions (a monolayer, a slab, or a plane at fixed
/// transverse wave vector through a crystal): the two-dimensional per-band
/// engine (bands_2d.hpp) applied to \f$W = \omega^2\f$, with the acoustic
/// branches near \f$\Gamma\f$ treated by a model.
///
/// Why a model: the flexural (ZA) branch of a layer goes like \f$q^4\f$,
/// which no bicubic patch from \f$\Gamma\f$ can follow (along any line
/// through \f$\Gamma\f$ the Hermite cubic through \f$W = W' = 0\f$ and
/// \f$(qh)^4\f$ at the next node is \f$2x^3 - x^2\f$, negative over half
/// the square: spurious imaginary modes). So within `gamma_acoustic_radius`
/// squares of \f$\Gamma\f$ each acoustic branch (one with \f$W = 0\f$ at
/// \f$\Gamma\f$) is an even polynomial in the reduced coordinates,
/// \f$W(\mathbf u) = \sum_{d = 2, 4, 6, 8} \sum_{p + q = d} c_{pq}\,
/// x_1^p x_2^q\f$ with \f$x_a = u_a / u_{\max, a}\f$ (degrees 2 and 4 only
/// with a radius of 1), fitted by least squares to the values and
/// gradients at the nodes of the window. It captures the \f$q^4\f$ of a
/// flexural branch and the \f$q^2\f$ of the in-plane ones at leading order
/// in any direction, as long as their angular dependence is polynomial (a
/// misfit warns otherwise). The fit leaves a flexural branch a small
/// \f$q^2\f$ term, which shrinks fast with the grid but dominates at the
/// lowest frequencies (too few states there); `flexural_bands` drops the
/// terms of degree 2 from the bands it names. Along each ray from \f$\Gamma\f$ the model is a
/// polynomial of degree at most 4 in \f$s = r^2\f$, integrated exactly from
/// its roots; across the rays, Gauss-Legendre, split at the window's
/// corners and where the isocontour meets its sides.
///
/// Touching pairs: where two adjacent bands meet (a Dirac cone, the generic
/// contact in two dimensions, or a line), each has a conical kink that a
/// bicubic patch cannot follow. With the eigenvectors, the squares next to
/// the contact go through the pair's 2 x 2 block \f$H = S/2 + \mathbf v
/// \cdot \boldsymbol\sigma / 2\f$, whose components are smooth there,
/// interpolated bicubically in a frame aligned with the pair's subspace;
/// \f$\det(W - H)\f$ along a line is a polynomial of degree 6, integrated
/// exactly from its roots, on leaves where it is certified monotone along
/// the lines. The pair is a channel of its own over those squares.
///
/// Diagnostics: negative \f$W\f$ near \f$\Gamma\f$ (in the data, or in a
/// model) means imaginary acoustic frequencies, the
/// signature of force constants that break rotational invariance (the
/// Born-Huang sum rules and Huang invariances); the run warns, since only
/// correcting the force constants can fix it.
#pragma once

#include "tres_serols/bands_2d.hpp"
#include "tres_serols/phonons.hpp"

#include <array>
#include <complex>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tres_serols
{

/// The phonon bands on a periodic two-dimensional grid: \f$W = \omega^2\f$
/// (sorted by value at each node) and its gradients as `bands`, plus
/// optionally the eigenvectors (Na, Nb, n, n) and \f$U^\dagger (\partial
/// D/\partial u_a) U\f$ (Na, Nb, 2, n, n) at the nodes (for the projected
/// paths), and the reduced coordinates of node (0, 0) (to locate
/// \f$\Gamma\f$).
///
/// A layer with a horizontal mirror \f$\sigma_h\f$ (graphene, h-BN, an MoS2
/// monolayer, any slab symmetric about its mid-plane) has a dynamical
/// matrix that commutes with \f$\sigma_h\f$ at every in-plane
/// \f$\mathbf q\f$: its bands fall into an even and an odd sector, which
/// cross each other exactly, along lines (in graphene, ZO crosses TA and LA).
/// Sorted by energy across sectors, the bands have kinks along those lines.
/// `mirror` (n, n), the representation of \f$\sigma_h\f$ on the modes (for a
/// layer normal to z: the permutation of the atoms the mirror swaps, times
/// diag(1, 1, -1) per atom; see tres_serols.layer_mirror in Python), makes
/// the paths sort the bands within each sector instead (needs the
/// eigenvectors, and best the velocity matrices): at each node the
/// eigenvectors of degenerate bands are rotated to definite parity (and the
/// velocity matrices with them), and the bands renumbered, the even sector
/// first. `sectors` describes such a grid: the bands where each sector after
/// the first starts, the bands sorted within each sector; the paths fill it
/// from `mirror`, or take it as given for a grid sorted by sector already.
/// Pairs, and the acoustic bands' block, never cross a sector.
struct PhononGrid2D
{
    BandGrid2D bands;
    std::optional<StridedView<const std::complex<double>, 4>>
        eigenvectors;
    std::optional<StridedView<const std::complex<double>, 5>>
        velocities;
    std::array<double, 2> offset{0.0, 0.0};
    std::optional<StridedView<const double, 2>> mirror;
    std::vector<Index> sectors;
};

/// The model of one acoustic branch near \f$\Gamma\f$: \f$W = \sum_k
/// c_k\, x_1^{p_k} x_2^{d_k - p_k}\f$ with \f$x_a = (u_a - u_{\Gamma,a}) /
/// u_{\max,a}\f$ on \f$|x_a| \le 1\f$, the terms ordered by degree \f$d =
/// 2, 4, \ldots\f$ and, within a degree, by decreasing \f$p\f$.
struct AcousticModel2D
{
    Index band = 0;
    /// the highest degree, 4 or 8
    int degree = 0;
    std::vector<double> c;
    std::array<double, 2> u_max{0.0, 0.0};
    /// marked flexural (in `flexural_bands`): no terms of degree 2
    bool flexural = false;
    /// root-mean-square misfit at the window's nodes, relative to the
    /// largest |W| on its edge
    double misfit = 0.0;
};

/// The joint model of the acoustic bands near \f$\Gamma\f$: with the
/// eigenvectors, their effective dynamical matrix \f$H(\mathbf x)\f$ (in a
/// frame aligned with the acoustic subspace at \f$\Gamma\f$) as a matrix
/// polynomial; without them, the coefficients of \f$\det(W - H)\f$ (the
/// symmetric functions of the acoustic eigenvalues) as polynomials. Either
/// follows anisotropic branches, whose eigenvalues are not polynomial one
/// by one; along each ray \f$\det(W - H)\f$ is a polynomial, integrated
/// exactly from its roots.
struct AcousticJoint2D
{
    std::vector<Index> bands;
    bool block = false;
    std::array<double, 2> u_max{0.0, 0.0};
    /// the degree of det(W - H) along a ray
    int degree = 0;
    /// the relative RMS misfit at the window's nodes
    double misfit = 0.0;
};

/// What a two-dimensional run did: the channels, as in three dimensions
/// (each band where it is integrated alone, the acoustic bands in their
/// joint model's window at \f$\Gamma\f$, each touching pair in its block's
/// squares; sorted by (lowest band, size), partial, adding up to the
/// totals); the acoustic models (joint, or per band); the touching pairs'
/// squares; notes and warnings.
struct PhononRun2D
{
    /// {0}, {0, 1}, {0, 1, 2}, {1}, ...
    std::vector<Channel> channels;
    std::optional<AcousticJoint2D> joint;
    std::vector<AcousticModel2D> acoustic;
    /// the number of squares integrated through each pair's block
    std::map<BandPair, Index> pair_squares;
    /// with sectors (see PhononGrid2D): where each sector after the first
    /// starts, in the numbering of the channels (with `mirror`: the even
    /// sector's bands first, each sector sorted by energy)
    std::vector<Index> sectors;
    /// what the input held where it was overridden (the acoustic bands
    /// at \f$\Gamma\f$, 0 in their models), and what the pairs' plan
    /// found and left per band
    std::vector<std::string> notes;
    std::vector<std::string> warnings;
    std::string summary() const;
};

/// The DOS path in two dimensions, in \f$\omega\f$, per channel (as
/// PhononDos).
struct PhononDos2D : PhononRun2D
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

/// The velocity-weighted DOS in two dimensions, per channel (as
/// PhononVelocityDos): the components (00, 11, 01) of the tensor in
/// reduced coordinates, each (n_channels, n_omega), and g from the same
/// points.
struct PhononVelocityDos2D : PhononRun2D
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

/// The Green's-function path in two dimensions, in \f$W\f$, per channel (as
/// PhononGreens).
struct PhononGreens2D : PhononRun2D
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

/// The projected DOS in two dimensions, (n_modes, n_omega), as
/// PhononPdos: \f$\lvert U_{an} \rvert^2\f$ interpolated bilinearly
/// between the nodes, per band.
struct PhononPdos2D : PhononRun2D
{
    Eigen::VectorXd omega;
    Eigen::MatrixXd pdos;
};

/// The Green's function between the modes of a supercell of
/// \f$L_1 \times L_2\f$ cells in two dimensions, as PhononGreensMatrix: the
/// phase \f$e^{2 \pi i \mathbf q \cdot (\mathbf R_c - \mathbf R_{c'})}\f$
/// integrated exactly, the eigenvector products bilinearly, per band.
struct PhononGreensMatrix2D : PhononRun2D
{
    Eigen::VectorXd W;
    std::array<int, 2> supercell{1, 1};
    /// per energy
    std::vector<Eigen::MatrixXcd> pv, delta;

    /// \f$G\f$ at energy index w
    Eigen::MatrixXcd greens(Index w) const;
};

/// The delta-function weights of the grid's modes in two dimensions, as
/// PhononDeltaWeights (diagonal entries per band; off-diagonal ones within
/// the acoustic block and the touching pairs; `node` is the node's
/// row-major index i Nb + j).
struct PhononDeltaWeights2D : PhononGreensMatrix2D
{
    /// n_W + 1
    std::vector<Index> start;
    std::vector<Index> node, row, col;
    std::vector<std::complex<double>> value;
};

/// The options that apply in two dimensions: `max_depth`,
/// `volume_prefactor`, `num_threads` and `gamma_acoustic_radius` (the
/// model's window, in squares on each side of \f$\Gamma\f$, at least 1;
/// unset: no model, but a warning when the patches next to \f$\Gamma\f$ go
/// negative), `flexural_bands` or `n_flexural` (acoustic bands whose model
/// has no terms of degree 2; needs `gamma_acoustic_radius`), and for the
/// touching pairs `alpha` (the squares with a corner within `alpha` cells of
/// a contact, by the Newton estimate), `min_overlap`, `fd_order` and
/// `allowed_pairs`. The others are ignored. Throw InvalidInput for
/// inconsistent input.
PhononDos2D phonon_dos(const PhononGrid2D& grid,
                       const Eigen::Ref<const Eigen::VectorXd>& omega,
                       const PhononOptions& options = {});
PhononGreens2D phonon_greens(const PhononGrid2D& grid,
                             const Eigen::Ref<const Eigen::VectorXd>& W,
                             const PhononOptions& options = {});
PhononVelocityDos2D phonon_velocity_dos(
    const PhononGrid2D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const PhononOptions& options = {});

/// The projected paths in two dimensions; they need the eigenvectors, and
/// take the same options plus `projected_memory_mb`,
/// `average_degenerate`, `degenerate_tolerance`, `progress` and
/// `progress_interval`. Within the acoustic
/// model's window the eigenvector products are interpolated along the
/// rays from \f$\Gamma\f$, from the window's square rings of nodes
/// (linearly between rings, constant inside the first): their limit at
/// \f$\Gamma\f$ depends on the direction, as that of the in-plane
/// acoustic modes does, and the eigenvectors at \f$\Gamma\f$ itself
/// (arbitrary within the degenerate acoustic subspace) are not used.
/// Without the model, the acoustic bands' squares next to \f$\Gamma\f$
/// use them.
PhononPdos2D phonon_pdos(const PhononGrid2D& grid,
                         const Eigen::Ref<const Eigen::VectorXd>& omega,
                         const PhononOptions& options = {});
PhononGreensMatrix2D phonon_greens_matrix(
    const PhononGrid2D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& W,
    const std::array<int, 2>& supercell,
    const PhononOptions& options = {});
PhononDeltaWeights2D phonon_delta_weights(
    const PhononGrid2D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& W,
    const PhononOptions& options = {});

} // namespace tres_serols
