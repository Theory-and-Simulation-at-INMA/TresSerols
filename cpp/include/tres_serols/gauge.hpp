/// @file
/// Conversion of eigenvectors and velocity matrices to the gauge that is
/// periodic in reduced coordinates (the eigenvectors at \f$\mathbf q\f$ and
/// \f$\mathbf q + \mathbf G\f$ span the same subspace), which the block
/// treatments need because a cube's stencil wraps around the cell. Codes
/// whose dynamical matrix carries atomic-position phases (e.g. phonopy) give
/// \f$e(\mathbf q + \mathbf G) = \diag(e^{-2\pi i\, \mathbf G \cdot \mathbf
/// r_\alpha})\, e(\mathbf q)\f$.
///
/// Rows of the eigenvectors are ordered atom by atom, `dof_per_atom`
/// components each; columns are the eigenvectors. Both functions work in
/// place on arrays of q-points.
#pragma once

#include "tres_serols/strided_view.hpp"

#include <complex>

namespace tres_serols
{

/// `eigenvectors` (nq, n, n) \f$\leftarrow \diag(e^{2\pi i\, \mathbf q \cdot
/// \mathbf r_\alpha})\f$ `eigenvectors`, for the q-points `qpoints` (nq, 3)
/// and reduced atomic positions `positions` (n_atoms, 3).
void remove_position_phases(
    StridedView<std::complex<double>, 3> eigenvectors,
    StridedView<const double, 2> qpoints,
    StridedView<const double, 2> positions, int dof_per_atom = 3);

/// `velocities` (nq, 3, n, n), \f$U^\dagger (\partial D/\partial u_a) U\f$ in
/// the phase convention, to the periodic gauge:
/// \f[
///   V'_{mn} = V_{mn} + 2\pi i\, (W_n - W_m)\, (U^\dagger R_a U)_{mn},
///   \qquad R_a = \diag(r_{\alpha a}).
/// \f]
/// `W` (nq, n) are the eigenvalues and \f$U\f$ (nq, n, n) the eigenvectors
/// used for \f$V\f$ (either gauge).
void velocity_matrices_to_periodic_gauge(
    StridedView<std::complex<double>, 4> velocities,
    StridedView<const double, 2> W,
    StridedView<const std::complex<double>, 3> eigenvectors,
    StridedView<const double, 2> positions, int dof_per_atom = 3);

} // namespace tres_serols
