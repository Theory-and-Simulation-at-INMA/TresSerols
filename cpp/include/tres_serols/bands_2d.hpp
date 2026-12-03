/// @file
/// Band-by-band integration in two dimensions: each band is interpolated by
/// one bicubic Hermite patch per grid square, from its values, gradients and
/// (by periodic central differences of the gradients) mixed second
/// derivatives at the square's corners, and \f$N(E)\f$, \f$g(E)\f$ and
/// \f$\re G(E)\f$ are integrated over each patch: the three-dimensional
/// algorithm one transverse level down. Each square is split into leaves on
/// which the band is certified monotone along an axis (Bernstein bounds of
/// its derivative); along that axis every line is integrated exactly, from
/// the roots of the cubic, and across it by Gauss-Legendre, split where the
/// isocontour meets the leaf's faces. The zone is \f$[0, 1)^2\f$ in reduced
/// coordinates: one state per band and unit cell by default.
#pragma once

#include "tres_serols/bands.hpp"

namespace tres_serols
{

/// The bands on a periodic Na x Nb grid, nodes \f$(i/N_a, j/N_b)\f$:
/// non-owning views of the caller's arrays.
/// - `values` (n_bands, Na, Nb): \f$E_n\f$ at each node
/// - `gradients` (n_bands, Na, Nb, 2): \f$\partial E_n/\partial u_a\f$,
///   derivatives with respect to the reduced coordinates
class BandGrid2D
{
public:
    /// Throws InvalidInput for inconsistent shapes, grid sizes < 2 or
    /// non-finite values.
    BandGrid2D(StridedView<const double, 3> values,
               StridedView<const double, 4> gradients);

    Index n_bands() const
    {
        return values_.shape(0);
    }
    Index n_a() const
    {
        return values_.shape(1);
    }
    Index n_b() const
    {
        return values_.shape(2);
    }
    double value(Index band, Index i, Index j) const
    {
        return values_(band, i, j);
    }
    double gradient(Index band, Index i, Index j, int axis) const
    {
        return gradients_(band, i, j, axis);
    }
    const StridedView<const double, 3>& values() const
    {
        return values_;
    }
    const StridedView<const double, 4>& gradients() const
    {
        return gradients_;
    }

private:
    StridedView<const double, 3> values_;
    StridedView<const double, 4> gradients_;
};

/// Which (band, square) pairs to integrate: row-major (n_bands, Na, Nb),
/// square (i, j) having node (i, j) as its lowest corner; nonzero =
/// integrate.
using BandSquareMask = StridedView<const std::uint8_t, 3>;

/// The DOS and Green's-function paths in two dimensions
/// (SpectraOptions::max_depth: the quadtree depth for squares with no
/// certified axis).
BandDos band_dos(const BandGrid2D& bands,
                 const Eigen::Ref<const Eigen::VectorXd>& energies,
                 const SpectraOptions& options = {},
                 const BandSquareMask* mask = nullptr);
BandGreens band_greens(
    const BandGrid2D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandSquareMask* mask = nullptr);

/// The delta-function weights in two dimensions, as in three
/// (BandDeltaWeights): for any \f$f_n\f$ interpolated bilinearly from the
/// nodes, \f$\int f_n \delta(E - E_n) d^2k = \sum_m w_{nm}(E) f_n(\mathbf
/// k_m)\f$, node \f$m = i N_b + j\f$. Summed over the nodes they are the
/// band's \f$g(E)\f$ from band_dos.
BandDeltaWeights band_delta_weights(
    const BandGrid2D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandSquareMask* mask = nullptr);

/// The velocity-weighted DOS in two dimensions (BandVelocityDos):
/// components \f$(M_{00}, M_{11}, M_{01})\f$, \f$d^2u\f$.
BandVelocityDos band_velocity_dos(
    const BandGrid2D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandSquareMask* mask = nullptr);

} // namespace tres_serols
