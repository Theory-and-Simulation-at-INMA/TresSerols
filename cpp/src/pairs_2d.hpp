// Touching pairs of bands in two dimensions (phonons_2d.cpp). Where two
// adjacent bands meet, each has a conical kink (at a point, a Dirac cone,
// the generic case in two dimensions; or along a line) that a per-band
// bicubic patch cannot follow. In the squares next to a contact the pair
// goes through its effective 2 x 2 block instead,
//   H = S/2 + v.sigma/2,
// in a frame aligned with the pair's subspace at the square's first corner
// (the Loewdin frame of blocks.hpp): S and the three components of v are
// smooth there, and are interpolated bicubically from their values and
// gradients (from the velocity matrices, or by finite differences); the
// pair's bands are S/2 +- |v|/2. Along a line, det(W - H) = (W - S/2)^2 -
// |v|^2/4 is a polynomial of degree 6, whose roots give N, g and Re G of the
// pair exactly; the projected quantities follow from adj(W - H).
//
// Unlike in three dimensions, point contacts get the pair treatment too: in
// two dimensions they are the generic degeneracy, and the squares around a
// cone are not a negligible part of the zone.
#pragma once

#include "lowdim_projected.hpp"
#include "patch_2d.hpp"
#include "phase_line.hpp"
#include "tres_serols/phonons_2d.hpp"

#include <Eigen/Core>

#include <array>
#include <complex>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace tres_serols::pairs2d
{

using Cx = std::complex<double>;

// The squares through each pair's block, by the pair's lower band, and
// what the plan found.
struct Plan
{
    std::map<Index, std::vector<std::uint8_t>> squares; // (Na, Nb) each
    std::vector<std::string> notes;
};

// Per adjacent pair (b, b + 1): the nodes within `alpha` cells of a
// contact (the Newton estimate g / |grad g|, g = W_(b+1) - W_b), and the
// squares with such a corner, where both bands are integrated (`active`:
// the per-band mask, (n_bands, Na, Nb)). A square that two pairs sharing a
// band need, one whose stencil the pair is not isolated in (another band
// within a numerical tolerance), or one where the pair's subspace turns too
// far from the first corner's for an aligned frame (overlap below
// `min_overlap`), stays per band. `allowed` restricts the pairs. Without
// the eigenvectors there is no pair treatment, and the plan only notes the
// contacts.
Plan plan(const PhononGrid2D& grid,
          const std::vector<std::uint8_t>& active, double alpha,
          double min_overlap,
          const std::optional<std::set<BandPair>>& allowed);

// The block's bicubic patches on square (i, j) of pair (b, b + 1): S and v
// in the frame aligned with the first corner, and the corners' frame
// rotations Q (F = U_pair Q, H = Q^H diag(W) Q), corner (a, c) at index 2 a
// + c.
struct Patch
{
    patch_2d::Coeffs S, v[3];
    std::array<Eigen::Matrix2cd, 4> Q;
};
Patch square_patch(const PhononGrid2D& grid, Index b, Index i, Index j,
                   int fd_order);

// The pair's N (area below W, counted over both bands), g and PV int Tr (W
// - H)^-1 over the square, in square-local units.
struct Sums
{
    double n = 0.0, g = 0.0, re = 0.0;
    // with the velocities: int (dW/dx_a)(dW/dx_b) delta(W - W_s) over both
    // sheets, (00, 11, 01), in the square's coordinates
    double t[3] = {0.0, 0.0, 0.0};
};
Sums square_integrals(const Patch& p, double W, bool want_re_g);
// N, g and the velocity tensor t of the square (at the points of g, the
// sheet's gradient (grad S + sum_j v_j grad v_j / (2W - S)) / 2)
Sums square_velocity(const Patch& p, double W);

// The projected weights of square (i, j) of pair b at energy e: per corner
// node, the 2 x 2 band-space matrix (in the node's eigenvectors), into the
// diagonal weights and the pair slots of nw.
void add_square_weights(const Patch& p, Index b, Index i, Index j,
                        double W,
                        const std::vector<std::array<int, 2>>& Rs,
                        const std::array<Index, 2>& shape,
                        const std::array<double, 2>& offset,
                        bool want_re_g, lowdim::NodeWeights& nw,
                        Index e);

} // namespace tres_serols::pairs2d
