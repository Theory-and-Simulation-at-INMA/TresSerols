/// @file
/// The periodic grid over the Brillouin zone in reduced coordinates:
/// \f$N_a \times N_b \times N_c\f$ nodes at
/// \f$\mathbf u = (i/N_a, j/N_b, k/N_c)\f$ (plus a constant offset), and as
/// many cubes, cube \f$(i, j, k)\f$ spanning nodes \f$i, i+1\f$;
/// \f$j, j+1\f$; \f$k, k+1\f$ (indices taken modulo the grid size).
#pragma once

#include <array>
#include <cstddef>

namespace tres_serols
{

using Index = std::ptrdiff_t;

class GridShape
{
public:
    /// Throws InvalidInput unless every size is \f$\ge 2\f$.
    GridShape(Index na, Index nb, Index nc);

    Index operator[](int axis) const
    {
        return n_[axis];
    }
    const std::array<Index, 3>& sizes() const
    {
        return n_;
    }
    Index n_nodes() const
    {
        return n_[0] * n_[1] * n_[2];
    }
    Index n_cubes() const
    {
        return n_nodes();
    }

    /// The cube's side along each axis, \f$1/N_a\f$.
    double spacing(int axis) const
    {
        return 1.0 / static_cast<double>(n_[axis]);
    }
    /// One cube's volume, \f$1/(N_a N_b N_c)\f$; the zone has volume 1.
    double cube_volume() const
    {
        return 1.0 / static_cast<double>(n_nodes());
    }

    /// Row-major flat index of node (i, j, k), each taken modulo its size.
    Index flat(Index i, Index j, Index k) const
    {
        return (wrap(i, 0) * n_[1] + wrap(j, 1)) * n_[2] + wrap(k, 2);
    }
    Index wrap(Index i, int axis) const
    {
        const Index n = n_[axis];
        const Index r = i % n;
        return r < 0 ? r + n : r;
    }
    /// (i, j, k) of a flat index.
    std::array<Index, 3> unflat(Index flat) const
    {
        return {flat / (n_[1] * n_[2]), (flat / n_[2]) % n_[1],
                flat % n_[2]};
    }

    bool operator==(const GridShape& other) const
    {
        return n_ == other.n_;
    }

private:
    std::array<Index, 3> n_;
};

} // namespace tres_serols
