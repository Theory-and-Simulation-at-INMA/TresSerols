/// @file
/// Subperiodic systems and sections of a three-dimensional zone, for the
/// one- and two-dimensional grids. A layer, a wire or a tube has its atoms
/// in three dimensions but a reciprocal lattice of one or two vectors
/// \f$\mathbf b_a\f$ (rows of `b`, (d, 3)); a section of a crystal's zone (a
/// line or a plane at fixed transverse wave vector) has the integer
/// combinations \f$\mathbf G_a\f$ of the crystal's reciprocal vectors that
/// make it periodic. Either way the grids take derivatives with respect to
/// the reduced coordinates \f$u_a\f$ of \f$\mathbf q = \mathbf q_0 + \sum_a
/// u_a \mathbf b_a\f$, while codes give Cartesian group velocities
/// \f$\partial\omega/\partial\mathbf q\f$ and velocity matrices
/// \f$U^\dagger (\partial D/\partial\mathbf q) U\f$; these helpers convert
/// them, and lay out the nodes of a section.
///
/// Units: `b` must be in the units of the wave vector the derivatives are
/// taken with respect to. Phonopy's group velocities (THz Å) are
/// derivatives with respect to \f$\mathbf q\f$ in 1/Å without the factor
/// \f$2\pi\f$: `b` is then the rows of \f$(A^{-1})^T\f$, A the cell's
/// lattice vectors as rows.
#pragma once

#include "tres_serols/grid.hpp"

#include <Eigen/Core>

#include <array>
#include <vector>

namespace tres_serols
{

using CartesianRows =
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

/// \f$\partial W/\partial u_a = 2 \lvert\omega\rvert\, \mathbf v \cdot
/// \mathbf b_a\f$ for \f$W = \omega \lvert\omega\rvert\f$ (negative
/// \f$\omega\f$ for imaginary modes), from the frequencies `omega` (n) and
/// the Cartesian group velocities `v` (n, 3): (n, d). Throws InvalidInput
/// for inconsistent shapes, d outside 1 ... 3 or non-finite input.
Eigen::MatrixXd reduced_gradients(
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const Eigen::Ref<const CartesianRows>& v,
    const Eigen::Ref<const CartesianRows>& b);

/// \f$U^\dagger (\partial D/\partial u_a) U = \sum_c b_{ac}\, U^\dagger
/// (\partial D/\partial q_c) U\f$ at one point, from the three Cartesian
/// matrices: d matrices.
std::vector<Eigen::MatrixXcd> reduced_velocity_matrices(
    const std::array<Eigen::MatrixXcd, 3>& cartesian,
    const Eigen::Ref<const CartesianRows>& b);

/// The nodes of a section of the zone, in the crystal's reduced
/// coordinates: \f$\mathbf q_0 + \sum_a (i_a / n_a) \mathbf G_a\f$ for the
/// integer vectors `G` (d of them, linearly independent: the section's
/// period) and the grid `shape` (d sizes), row-major in (i_1, ..., i_d)
/// as the grids' nodes: (n_1 ... n_d, 3). Node 0 is \f$\mathbf q_0\f$, so
/// \f$\Gamma\f$ is a node (offset 0) when \f$\mathbf q_0 = 0\f$. Throws
/// InvalidInput if the `G` are not linearly independent or the sizes do
/// not match d.
CartesianRows zone_section(const std::array<double, 3>& q0,
                           const std::vector<std::array<int, 3>>& G,
                           const std::vector<Index>& shape);

/// The section's reciprocal vectors in Cartesian coordinates, \f$\mathbf
/// G_a = \sum_i G_{ai} \mathbf B_i\f$ (B: the crystal's reciprocal vectors
/// as rows): the `b` of reduced_gradients for the section.
CartesianRows section_vectors(
    const std::vector<std::array<int, 3>>& G,
    const Eigen::Ref<const Eigen::Matrix3d>& B);

} // namespace tres_serols
