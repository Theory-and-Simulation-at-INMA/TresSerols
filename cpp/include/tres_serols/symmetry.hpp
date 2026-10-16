/// @file
/// Crystal symmetry for degeneracy detection (docs/symmetry.md), from
/// spglib's C API.
///
/// Space-group operations \f$\{R \mid \mathbf t\}\f$, \f$R\f$ an integer
/// matrix on fractional direct coordinates:
/// \f$\mathbf x' = R\mathbf x + \mathbf t\f$. Eigenvectors have
/// \f$n = n_\text{dof}\, n_\text{atoms}\f$ components (`dof_per_atom` per
/// atom), atom by atom in the cell's order, Cartesian within an atom.
///
/// Conventions:
/// - q-points in reduced coordinates; under \f$\{R \mid \mathbf t\}\f$ a
///   Bloch wave with \f$\mathbf q\f$ goes to one with
///   \f$\mathbf q' = R^{-T}\mathbf q\f$ (\f$\mathbf q\f$ as a row vector:
///   \f$\mathbf q' = \mathbf q R^{-1}\f$);
/// - eigenvectors in the periodic gauge
///   (\f$e(\mathbf q + \mathbf G) = e(\mathbf q)\f$);
/// - the representation of \f$\{R \mid \mathbf t\}\f$ at \f$\mathbf q\f$ is a
///   block permutation: block \f$(\sigma(a), a)\f$ is
///   \f$e^{-2\pi i\, \mathbf q' \cdot \mathbf L_a} R_\text{cart}\f$, with
///   \f$R\mathbf r_a + \mathbf t = \mathbf r_{\sigma(a)} + \mathbf L_a\f$ and
///   \f$R_\text{cart} = A^T R A^{-T}\f$ (\f$A\f$: lattice vectors as rows).
#pragma once

#include "tres_serols/degeneracy.hpp"
#include "tres_serols/grid.hpp"
#include "tres_serols/strided_view.hpp"

#include <Eigen/Core>

#include <complex>
#include <map>
#include <string>
#include <vector>

namespace tres_serols
{

using Matrix3i = Eigen::Matrix<int, 3, 3>;

/// The space group of a crystal, from spglib: the operations
/// \f$\{R \mid \mathbf t\}\f$, the atom permutation and lattice shifts of
/// each, and their representation on eigenvectors.
class CrystalSymmetry
{
public:
    /// lattice: vectors as rows; positions (n_atoms, 3) fractional; numbers
    /// the species. Throws InvalidInput if spglib cannot find the symmetry or
    /// an operation does not map the atoms onto themselves.
    static CrystalSymmetry from_cell(const Eigen::Matrix3d& lattice,
                                     const Eigen::MatrixX3d& positions,
                                     const std::vector<int>& numbers,
                                     double symprec = 1e-5);

    int n_ops() const
    {
        return static_cast<int>(rotations_.size());
    }
    Index n_atoms() const
    {
        return positions_.rows();
    }
    const Eigen::Matrix3d& lattice() const
    {
        return lattice_;
    }
    const Eigen::MatrixX3d& positions() const
    {
        return positions_;
    }
    const std::vector<int>& numbers() const
    {
        return numbers_;
    }
    const std::vector<Matrix3i>& rotations() const
    {
        return rotations_;
    }
    const std::vector<Eigen::Vector3d>& translations() const
    {
        return translations_;
    }
    /// \f$\sigma\f$: operation `op` sends atom \f$a\f$ to atom
    /// `permutation(op, a)`
    Index permutation(int op, Index atom) const
    {
        return permutation_[op][atom];
    }
    /// \f$\mathbf L_a\f$ with
    /// \f$R\mathbf r_a + \mathbf t = \mathbf r_{\sigma(a)} + \mathbf L_a\f$
    const Eigen::Vector3i& lattice_shift(int op, Index atom) const
    {
        return lattice_shifts_[op][atom];
    }
    const std::vector<Eigen::Matrix3d>& rotations_cart() const
    {
        return rotations_cart_;
    }
    const std::string& international() const
    {
        return international_;
    }
    int number() const
    {
        return number_;
    }
    /// the identity operation's index (-1 if absent)
    int identity() const;

    /// \f$\mathbf q' = R^{-T}\mathbf q\f$ (\f$\mathbf q\f$ reduced, as a row
    /// vector: \f$\mathbf q R^{-1}\f$)
    Eigen::RowVector3d rotate_q(const Eigen::RowVector3d& q,
                                int op) const;
    /// \f$R^{-1}\f$ (integer: \f$R\f$ is unimodular)
    const Matrix3i& inverse_rotation(int op) const
    {
        return inverse_[op];
    }
    /// the \f$n \times n\f$ representation of operation `op` at
    /// \f$\mathbf q\f$, \f$n = n_\text{dof}\, n_\text{atoms}\f$
    Eigen::MatrixXcd representation(const Eigen::RowVector3d& q, int op,
                                    int dof_per_atom = 3) const;

private:
    Eigen::Matrix3d lattice_;
    Eigen::MatrixX3d positions_;
    std::vector<int> numbers_;
    std::vector<Matrix3i> rotations_, inverse_;
    std::vector<Eigen::Vector3d> translations_;
    std::vector<std::vector<Index>> permutation_;
    std::vector<std::vector<Eigen::Vector3i>> lattice_shifts_;
    std::vector<Eigen::Matrix3d> rotations_cart_;
    std::string international_;
    int number_ = 0;
};

/// Little co-groups of the nodes \f$\mathbf q = (i/N_a, j/N_b, k/N_c)\f$ of
/// the \f$\Gamma\f$-centred grid: `unitary[node * n_ops + op]` iff
/// \f$R^{-T}\mathbf q \equiv \mathbf q \pmod 1\f$, `antiunitary` iff
/// \f$R^{-T}\mathbf q \equiv -\mathbf q \pmod 1\f$.
struct LittleGroups
{
    std::vector<std::uint8_t> unitary, antiunitary;
};
LittleGroups little_groups_on_grid(const CrystalSymmetry& sym,
                                   const GridShape& shape);

/// An orthonormal (Frobenius) basis of the Hermitian \f$X\f$ with
/// \f$M X = X M\f$ for the unitary \f$M\f$ and \f$M_B X^* = X M_B\f$ for the
/// antiunitary \f$M_B K\f$; one element (the identity) iff the operators act
/// irreducibly.
std::vector<Eigen::MatrixXcd> hermitian_commutant(
    const std::vector<Eigen::MatrixXcd>& unitary,
    const std::vector<Eigen::MatrixXcd>& antiunitary,
    double tol = 1e-8);

/// Invariant subspaces (orthonormal column blocks) under the operators, as
/// the eigenspaces of a generic element of the commutant.
std::vector<Eigen::MatrixXcd> invariant_decomposition(
    const std::vector<Eigen::MatrixXcd>& unitary,
    const std::vector<Eigen::MatrixXcd>& antiunitary, double tol = 1e-8,
    unsigned seed = 0);

/// Runs of numerically equal sorted eigenvalues (tolerance
/// \f$\texttt{rtol} \max\lvert W\rvert\f$, or `atol` if positive).
std::vector<std::vector<Index>> degenerate_sets(
    const std::vector<double>& W, double rtol = 1e-7,
    double atol = -1.0);

/// \f$\max \lvert W(R^{-T}\mathbf q) - W(\mathbf q)\rvert / \max\lvert
/// W\rvert\f$ over nodes and operations for bands (n_bands, Na, Nb, Nc) on a
/// \f$\Gamma\f$-centred grid; infinity if an operation does not map the grid
/// onto itself.
double check_grid_symmetry(const CrystalSymmetry& sym,
                           const StridedView<const double, 4>& W);

/// Symmetry-enforced degeneracies on a \f$\Gamma\f$-centred grid.
struct SymmetryContacts
{
    /// segments with a doublet
    std::map<BandPair, GridMask> pair_cubes;
    /// three or more bands meet nearby
    GridMask triple_cubes;
    /// degenerate sets by dimension
    std::map<int, Index> node_sets;
    Index n_pair_segments = 0;
    Index n_crossing_segments = 0;
    /// degenerate sets symmetry does not explain
    Index accidental_nodes = 0;

    std::string summary(const CrystalSymmetry& sym) const;
};
SymmetryContacts symmetry_contacts(
    const CrystalSymmetry& sym, const StridedView<const double, 4>& W,
    const StridedView<const std::complex<double>, 5>& U,
    int dof_per_atom = 3, double rtol = 1e-7);

/// Periodic dilation of a cube mask by `width` cubes (Chebyshev).
GridMask dilate_cubes(const GridMask& mask, const GridShape& shape,
                      int width);

/// Per-cube plan from symmetry-enforced contacts, with accidental extended
/// contacts from `report` (optional) away from the symmetric ones.
ChannelPlan plan_channels_from_symmetry(
    const SymmetryContacts& contacts, const GridShape& shape,
    Index n_bands, const DegeneracyReport* report = nullptr,
    int dilate = 0, const std::set<BandPair>* allowed = nullptr);

} // namespace tres_serols
