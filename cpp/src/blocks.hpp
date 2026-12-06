// Effective blocks of a group of M bands (M = 2: a touching pair; M = 3: the
// acoustic bands), from grid data only: the frame of the group's subspace
// closest to a reference, the block H = F^H D F in it, its gradients, and
// tricubic patches of the block's real components per cube (the
// article derives both, for touching pairs and the acoustic bands).
//
// A block is a contiguous range of bands b0 .. b0 + M - 1 (pairs are always
// adjacent bands, the acoustic block is 0 .. 2), read in place from the
// all-band arrays.
#pragma once

#include "hermite.hpp"
#include "tres_serols/grid.hpp"
#include "tres_serols/strided_view.hpp"

#include <Eigen/Core>

#include <array>
#include <complex>
#include <optional>
#include <vector>

namespace tres_serols::blocks
{

// All-band grid data the blocks are read from (non-owning).
//   W            (n_bands, Na, Nb, Nc)       eigenvalues (sorted)
//   eigenvectors (Na, Nb, Nc, n, n)          columns, periodic gauge
//   velocities   (Na, Nb, Nc, 3, n', n')     U^H dD/du_a U; n' = n, or the
//                block's own M with the block at offset 0
struct BlockInput
{
    StridedView<const double, 4> W;
    StridedView<const std::complex<double>, 5> eigenvectors;
    std::optional<StridedView<const std::complex<double>, 6>>
        velocities;
};

template<int M>
using Vectors = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, M>;
template<int M> using Small = Eigen::Matrix<std::complex<double>, M, M>;
template<int M> using Values = Eigen::Matrix<double, M, 1>;

// The block of bands b0 .. b0 + M - 1 at the grid nodes.
template<int M> class BlockSource
{
public:
    BlockSource(const BlockInput& in, Index b0);

    const GridShape& shape() const
    {
        return shape_;
    }
    Index n_modes() const
    {
        return n_;
    }
    Index first_band() const
    {
        return b0_;
    }
    const BlockInput& input() const
    {
        return in_;
    }
    bool has_velocities() const
    {
        return in_.velocities.has_value();
    }

    // node indices are wrapped periodically
    Vectors<M> vectors(Index i, Index j, Index k) const;
    Values<M> values(Index i, Index j, Index k) const;
    Small<M> velocity(Index i, Index j, Index k, int axis) const;

private:
    const BlockInput& in_;
    Index b0_, n_, v0_;
    GridShape shape_;
};

// The orthonormal basis F = U Q of span(U) closest to T (Loewdin; Q the
// unitary polar factor of U^H T), and the block H = Q^H diag(lam) Q. F does
// not depend on how U splits degenerate bands. `overlap` is the smallest
// singular value of U^H T: as it goes to zero, Q is ever less determined
// (at zero, rounding picks it).
template<int M> struct Frame
{
    Vectors<M> F;
    Small<M> H, Q;
    double overlap = 0.0;
};

// Below this Frame::overlap, a node's frame is too poorly determined to be
// used (the acoustic treatment at Gamma requires the same of its box,
// gamma::check_isolation's min_frame_overlap).
inline constexpr double MIN_FRAME_OVERLAP = 0.1;
template<int M>
Frame<M> closest_frame(const Vectors<M>& U, const Values<M>& lam,
                       const Vectors<M>& T);

// Real components of a block: the Pauli vector v of a pair
// (H = S/2 + v.sigma/2: 2 Re H12, -2 Im H12, H11 - H22), or the nine of a
// Hermitian 3x3 (H11, H22, H33, Re H12, Im H12, Re H13, Im H13, Re H23,
// Im H23).
template<int M> constexpr int n_components()
{
    return M == 2 ? 3 : 9;
}
template<int M>
Eigen::Matrix<double, n_components<M>(), 1> components(
    const Small<M>& H);

// How the block's gradients are obtained.
struct GradientOptions
{
    // from the velocity matrices (the block's own sub-block plus the frame's
    // rotation from second-order differences of the frames at the window's
    // own nodes); otherwise central differences of the components
    bool from_velocities = true;
    int fd_order = 4; // 2 or 4, for the finite-difference path
};

// The window of nodes offsets lo .. hi (per axis) of a cube: at each node
// the block's components and their gradients d/du_a, in the frame closest
// to T (the block's eigenvectors at the cube's first corner unless given).
// avoid: a node of the window (its indices a, b, c from lo) whose data the
// differences must not read (Gamma, with a non-analytic correction): the
// nodes whose stencil along an axis reaches it take one-sided differences
// away from it along that axis.
// A node whose frame is too poorly determined (Frame::overlap below
// MIN_FRAME_OVERLAP: the block's subspace there is nearly orthogonal to
// part of T's) is not usable: no difference reads it, the nodes whose
// stencil would take another one (of lower order if need be), and a
// gradient no stencil reaches is missing. Where no node is unusable, the
// stencils are those above.
// (D = 2: the same on a two-dimensional grid, blocks_window.hpp.)
template<int M, int D = 3> struct WindowData
{
    static constexpr int C = n_components<M>();
    int lo = 0, width = 0;
    std::vector<Eigen::Matrix<double, C, 1>> value;
    std::array<std::vector<Eigen::Matrix<double, C, 1>>, D> gradient;
    std::vector<char> usable;                      // per node
    std::array<std::vector<char>, D> has_gradient; // per axis and node

    // whether the cube's corners (offsets 0 and 1) have their values and
    // gradients, which its patch needs
    bool corners_usable() const
    {
        for (int corner = 0; corner < (1 << D); ++corner) {
            std::array<int, D> idx;
            for (int d = 0; d < D; ++d)
                idx[d] = -lo + ((corner >> (D - 1 - d)) & 1);
            const Index p = at(idx);
            if (!usable[p])
                return false;
            for (int d = 0; d < D; ++d)
                if (!has_gradient[d][p])
                    return false;
        }
        return true;
    }

    Index at(int a, int b, int c) const
    {
        return (static_cast<Index>(a) * width + b) * width + c;
    }
    Index at(const std::array<int, D>& idx) const
    {
        Index p = 0;
        for (int d = 0; d < D; ++d)
            p = p * width + idx[d];
        return p;
    }
};
template<int M>
WindowData<M> window_data(const BlockSource<M>& block,
                          const std::array<Index, 3>& cube, int lo,
                          int hi, const GradientOptions& options,
                          const Vectors<M>* reference = nullptr,
                          const std::array<int, 3>* avoid = nullptr);

// Tricubic patches of the C components of the cube whose first corner is at
// window offset 0 (mixed partials: second-order central differences of the
// gradients, as in the per-band path).
template<int M>
std::array<hermite::Coefficients, n_components<M>()> window_patches(
    const WindowData<M>& w, const GridShape& shape);

// The window of offsets a cube's block patch reads.
std::array<int, 2> patch_window(const GradientOptions& options);

// Guard against systematic errors in the velocity matrices (units,
// Cartesian instead of reduced coordinates, band order): their block's trace
// must be the sum of the block's band gradients (to `tol` relative to the
// largest gradient) at all but `max_bad_fraction` of the nodes where the
// block is isolated from the other bands (a few mismatches are expected
// next to near-degeneracies with outside bands). Throws InvalidInput.
template<int M>
void check_block_velocities(
    const BlockSource<M>& block,
    const StridedView<const double, 5>& gradients, double tol = 1e-6,
    double max_bad_fraction = 0.01);

// For each node and axis, the smallest singular value of U(m)^H U(m + e_a)
// of the block's eigenvectors: (3, Na, Nb, Nc) row-major. num_threads: as
// SpectraOptions' (0: all).
template<int M>
std::vector<double> edge_overlaps(const BlockSource<M>& block,
                                  int num_threads = 0);

// For each cube (row-major), the smallest adjacent-node overlap over the
// edges of its inner 4x4x4 stencil (nodes -1 .. 2), or 0 where a band of
// the block is numerically degenerate with another band at a node of that
// stencil.
template<int M>
std::vector<double> stencil_overlap(const BlockSource<M>& block,
                                    const std::vector<double>& edges,
                                    int num_threads = 0);

} // namespace tres_serols::blocks
