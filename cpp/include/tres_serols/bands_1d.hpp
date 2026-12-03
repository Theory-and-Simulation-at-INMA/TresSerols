/// @file
/// Band-by-band integration in one dimension: each band is interpolated by
/// one cubic Hermite segment per pair of neighboring nodes, from its values
/// and derivatives there, and \f$N(E)\f$, \f$g(E)\f$ and \f$\re G(E)\f$ are
/// integrated over each segment in closed form, from the roots of the cubic
/// (the formulation of almaBTE's one-dimensional Green's functions). The
/// zone is \f$u \in [0, 1)\f$ in the reduced coordinate along the period, so
/// the default normalization counts one state per band and unit cell, as in
/// three dimensions.
#pragma once

#include "tres_serols/bands.hpp"

namespace tres_serols
{

/// The bands on a periodic one-dimensional grid of N nodes \f$u = i/N\f$:
/// non-owning views of the caller's arrays.
/// - `values` (n_bands, N): \f$E_n\f$ at each node
/// - `gradients` (n_bands, N): \f$\partial E_n/\partial u\f$, the
///   derivative with respect to the reduced coordinate (for a wave number
///   \f$k\f$ along a reciprocal vector \f$\mathbf b\f$, \f$\partial E/\partial
///   u = \nabla_{\mathbf k} E \cdot \mathbf b\f$)
class BandGrid1D
{
public:
    /// Throws InvalidInput for inconsistent shapes, N < 2 or non-finite
    /// values.
    BandGrid1D(StridedView<const double, 2> values,
               StridedView<const double, 2> gradients);

    Index n_bands() const
    {
        return values_.shape(0);
    }
    Index n_nodes() const
    {
        return values_.shape(1);
    }
    double value(Index band, Index i) const
    {
        return values_(band, i);
    }
    double gradient(Index band, Index i) const
    {
        return gradients_(band, i);
    }
    const StridedView<const double, 2>& values() const
    {
        return values_;
    }
    const StridedView<const double, 2>& gradients() const
    {
        return gradients_;
    }

private:
    StridedView<const double, 2> values_;
    StridedView<const double, 2> gradients_;
};

/// Which (band, segment) pairs to integrate: row-major (n_bands, N), segment
/// i joining nodes i and i + 1 (mod N); nonzero = integrate.
using BandSegmentMask = StridedView<const std::uint8_t, 2>;

/// The DOS and Green's-function paths in one dimension
/// (SpectraOptions::max_depth is not used: every segment is integrated
/// exactly).
BandDos band_dos(const BandGrid1D& bands,
                 const Eigen::Ref<const Eigen::VectorXd>& energies,
                 const SpectraOptions& options = {},
                 const BandSegmentMask* mask = nullptr);
BandGreens band_greens(
    const BandGrid1D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandSegmentMask* mask = nullptr);

/// The velocity-weighted DOS in one dimension (BandVelocityDos): the single
/// component \f$M_{00}(E) = \int (\partial E_n/\partial u)^2
/// \delta(E - E_n) du\f$, exact for the cubic segments.
BandVelocityDos band_velocity_dos(
    const BandGrid1D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options = {},
    const BandSegmentMask* mask = nullptr);

} // namespace tres_serols
