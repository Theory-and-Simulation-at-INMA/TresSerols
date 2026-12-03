/// @file
/// Band-by-band integration of any band structure (phonons, electrons, ...):
/// each band is interpolated on its own, by one tricubic Hermite patch per
/// grid cube, from its values and reduced-coordinate gradients at the nodes,
/// and the cumulative count \f$N(E)\f$, the density of states \f$g(E)\f$ and
/// the Green's function \f$G(E) = \re G(E) - i\pi g(E)\f$ are integrated from
/// the patches:
/// \f[
///   N(E) = \int \theta(E - E_n(\mathbf k))\, d^3k, \quad
///   g(E) = \frac{dN}{dE}, \quad
///   \re G(E) = \PV \int \frac{d^3k}{E - E_n(\mathbf k)}.
/// \f]
///
/// Bands are taken as given at every node, i.e. sorted by value (a crossing
/// of two bands then shows up as a kink in each, which the patches smooth
/// over; see the phonon layer for the joint treatment of touching bands).
#pragma once

#include "tres_serols/grid.hpp"
#include "tres_serols/strided_view.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <vector>

namespace tres_serols
{

/// The bands on the periodic grid: non-owning views of the caller's arrays.
/// - `values` (n_bands, Na, Nb, Nc): \f$E_n\f$ at each node
/// - `gradients` (n_bands, Na, Nb, Nc, 3): \f$\partial E_n/\partial u_a\f$,
///   derivatives with respect to the reduced coordinates \f$u_a\f$ (for
///   Cartesian \f$\mathbf k\f$, \f$\partial E/\partial u_a =
///   \nabla_{\mathbf k} E \cdot \mathbf b_a\f$ with \f$\mathbf b_a\f$ the
///   reciprocal vectors)
///
/// Nodes are the fundamental domain \f$u = i/N_a, \dots\f$ (no periodic
/// image).
class BandGrid
{
public:
    /// Throws InvalidInput for inconsistent shapes, grid sizes < 2 or
    /// non-finite values.
    BandGrid(StridedView<const double, 4> values,
             StridedView<const double, 5> gradients);

    const GridShape& shape() const
    {
        return shape_;
    }
    Index n_bands() const
    {
        return values_.shape(0);
    }
    double value(Index band, Index i, Index j, Index k) const
    {
        return values_(band, i, j, k);
    }
    double gradient(Index band, Index i, Index j, Index k,
                    int axis) const
    {
        return gradients_(band, i, j, k, axis);
    }
    const StridedView<const double, 4>& values() const
    {
        return values_;
    }
    const StridedView<const double, 5>& gradients() const
    {
        return gradients_;
    }

private:
    StridedView<const double, 4> values_;
    StridedView<const double, 5> gradients_;
    GridShape shape_;
};

struct SpectraOptions
{
    /// Octant subdivision depth for cubes where no axis can be certified
    /// monotone (only next to critical points of a band).
    int max_depth = 6;
    /// Multiplies every result: the default 1 counts one state per band over
    /// the zone (the zone has volume 1 in reduced coordinates).
    double volume_prefactor = 1.0;
    /// States per band and wave vector (e.g. 2 for spin-degenerate
    /// electrons); multiplies every result, like volume_prefactor.
    double degeneracy = 1.0;
    /// OpenMP threads; 0 means OpenMP's default.
    int num_threads = 0;
};

/// Which (band, cube) pairs to integrate: row-major (n_bands, Na, Nb, Nc),
/// nonzero = integrate. Used by the phonon layer, which integrates some bands
/// jointly with others in some cubes.
using BandCubeMask = StridedView<const std::uint8_t, 4>;

/// (n_bands, n_energies)
using BandArray = Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic,
                               Eigen::RowMajor>;

// Two calculations, each costing only what it returns (the
// Green's-function path's Re G needs every complex root along each line;
// the DOS path only the crossings, and nothing at energies a region's
// bands do not reach).

/// The DOS path, per band, in the units set by the options.
struct BandDos
{
    Eigen::VectorXd energies;
    /// \f$N(E)\f$, the cumulative count below each energy
    BandArray N;
    /// \f$g(E) = dN/dE\f$
    BandArray dos;

    Eigen::VectorXd total_N() const
    {
        return N.colwise().sum();
    }
    Eigen::VectorXd total_dos() const
    {
        return dos.colwise().sum();
    }
};

/// The Green's-function path, per band: \f$G(E) = \re G(E) + i \im G(E)\f$.
struct BandGreens
{
    Eigen::VectorXd energies;
    /// \f$\re G_n(E) = \PV \int d^3k / (E - E_n(\mathbf k))\f$
    BandArray re_g;
    /// \f$\im G_n(E) = -\pi g_n(E)\f$
    BandArray im_g;

    Eigen::VectorXd total_re_g() const
    {
        return re_g.colwise().sum();
    }
    Eigen::VectorXd total_im_g() const
    {
        return im_g.colwise().sum();
    }
};

/// The delta-function weights of the bands at the nodes: for each energy
/// \f$E\f$, the nonnegative \f$w_{nm}(E)\f$ such that
/// \f[
///   \int f_n(\mathbf k) \, \delta(E - E_n(\mathbf k)) \, d^3k
///   = \sum_m w_{nm}(E) \, f_n(\mathbf k_m)
/// \f]
/// for any quantity \f$f_n\f$ interpolated trilinearly from its values at
/// the nodes \f$m\f$: the quadrature weights of a delta function with no
/// smearing, in the units set by the options. They are nonzero only at the
/// corners of the cubes that the isosurface \f$E_n = E\f$ crosses and are
/// stored sparsely: the entries of energy w are start[w] .. start[w + 1] -
/// 1, sorted by band and node, entry e being
/// \f$w_{\texttt{band}[e], \texttt{node}[e]} = \texttt{value}[e]\f$ (node:
/// the row-major flat index of the node). Summed over the nodes they are
/// the band's \f$g(E)\f$ from band_dos. The result does not depend on the
/// number of threads.
struct BandDeltaWeights
{
    Eigen::VectorXd energies;
    /// n_energies + 1
    std::vector<Index> start;
    std::vector<Index> band, node;
    std::vector<double> value;
};

/// The velocity-weighted density of states: per band, the tensor
/// \f[
///   M_{ab}(E) = \int \frac{\partial E_n}{\partial u_a}
///     \frac{\partial E_n}{\partial u_b} \, \delta(E - E_n(\mathbf u))
///     \, d^d u
/// \f]
/// in reduced coordinates, with the gradient of each band's own patch at the
/// quadrature points of the delta function (those of band_dos' \f$g\f$), so
/// that its error follows the patch gradient's. With \f$A\f$ the direct
/// lattice vectors as rows and \f$\mathbf k = 2\pi \mathbf q\f$, the
/// Cartesian tensor is \f$\int \nabla_{\mathbf k} E_n \otimes
/// \nabla_{\mathbf k} E_n \, \delta(E - E_n) = A^T M A / (2\pi)^2\f$
/// (\f$\nabla_{\mathbf k} E = A^T \, \partial E/\partial \mathbf u / 2\pi\f$,
/// since \f$\partial E/\partial u_a = 2\pi\, \mathbf b_a \cdot
/// \nabla_{\mathbf k} E\f$ with \f$\mathbf a_a \cdot \mathbf b_b =
/// \delta_{ab}\f$); the transport distribution of an isotropic crystal is a third
/// of its trace. Units as set by the options, like band_dos.
struct BandVelocityDos
{
    Eigen::VectorXd energies;
    /// The independent components, each (n_bands, n_energies): in three
    /// dimensions \f$(M_{00}, M_{11}, M_{22}, M_{12}, M_{02}, M_{01})\f$, in
    /// two \f$(M_{00}, M_{11}, M_{01})\f$, in one \f$M_{00}\f$.
    std::vector<BandArray> tensor;
    /// \f$g(E)\f$ from the same quadrature points (their weights summed):
    /// band_dos' \f$g\f$ up to rounding.
    BandArray dos;

    /// The sum over bands of component c.
    Eigen::VectorXd total(std::size_t c) const
    {
        return tensor.at(c).colwise().sum();
    }
    Eigen::VectorXd total_dos() const
    {
        return dos.colwise().sum();
    }
};

/// Integrate every band over every cube (or the selected (band, cube) pairs).
BandDos band_dos(const BandGrid& bands,
                 const Eigen::Ref<const Eigen::VectorXd>& energies,
                 const SpectraOptions& options = {},
                 const BandCubeMask* mask = nullptr);
BandGreens band_greens(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandCubeMask* mask = nullptr);
BandDeltaWeights band_delta_weights(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandCubeMask* mask = nullptr);
/// The velocity-weighted DOS (BandVelocityDos), on the DOS path's
/// quadrature points.
BandVelocityDos band_velocity_dos(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandCubeMask* mask = nullptr);

} // namespace tres_serols

// The one- and two-dimensional overloads (BandGrid1D, BandGrid2D)
#include "tres_serols/bands_1d.hpp"
#include "tres_serols/bands_2d.hpp"
