// Symmetry sectors in two dimensions (phonons_2d.cpp; see PhononGrid2D):
// with a horizontal mirror, the bands sorted within its even and odd
// sectors instead of across them.
#pragma once

#include "tres_serols/phonons_2d.hpp"

#include <complex>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tres_serols::sectors2d
{

// The first band of b's sector, and one past its last.
inline Index begin(const std::vector<Index>& sectors, Index b)
{
    Index out = 0;
    for (Index s : sectors)
        if (s <= b)
            out = s;
    return out;
}

inline Index end(const std::vector<Index>& sectors, Index n_bands,
                 Index b)
{
    for (Index s : sectors)
        if (s > b)
            return s;
    return n_bands;
}

inline bool same(const std::vector<Index>& sectors, Index a, Index b)
{
    return begin(sectors, a) == begin(sectors, b);
}

// A grid sorted by the mirror's sectors, owning its arrays.
struct Sorted
{
    std::vector<double> W, dW;
    std::vector<std::complex<double>> U, V;
    // the input's band at node (i, j) of each sorted band k: order[(i Nb +
    // j) n + k] (within a set of degenerate bands, one of them)
    std::vector<Index> order;
    std::vector<std::string> warnings;
    std::optional<PhononGrid2D> grid; // views of the arrays above
};

// The grid's bands sorted within the even and odd sectors of grid.mirror
// (which needs the eigenvectors): at each node, the eigenvectors of each
// set of degenerate bands rotated to definite parity (with the velocity
// matrices; the gradients then from their diagonals), the even bands first.
// Throws InvalidInput if the mirror is not an orthogonal involution of the
// modes or does not commute with the dynamical matrix at the nodes.
std::unique_ptr<Sorted> by_mirror(const PhononGrid2D& grid);

// Checks grid.sectors: increasing, inside (0, n_bands), and the bands sorted
// within each sector at every node.
void check(const PhononGrid2D& grid);

} // namespace tres_serols::sectors2d
