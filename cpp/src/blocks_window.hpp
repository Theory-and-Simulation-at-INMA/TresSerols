// The window behind blocks::window_data, for a grid of any dimension D
// (2 or 3): a block's components and their gradients at the nodes of a
// window, in the frame closest to a reference, read through an accessor
//
//   grid.vectors(o), grid.values(o)   the block's eigenvectors and values
//   grid.velocity(o, axis)            its velocity matrix along the axis
//   grid.spacing(axis)                the step along the axis
//
// at offsets o (std::array<int, D>) from the window's origin node.
#pragma once

#include "blocks.hpp"

#include <array>
#include <cstdlib>
#include <vector>

namespace tres_serols::blocks
{

template<int M, int D, class Grid>
WindowData<M, D> window_of(const Grid& grid, int lo, int hi,
                           const GradientOptions& options,
                           const Vectors<M>& T,
                           const std::array<int, D>* avoid = nullptr)
{
    using Comp = Eigen::Matrix<double, n_components<M>(), 1>;
    const bool exact = options.from_velocities;
    WindowData<M, D> w;
    w.lo = lo;
    w.width = hi - lo + 1;
    const int nw = w.width;
    std::size_t n_nodes = 1;
    for (int d = 0; d < D; ++d)
        n_nodes *= static_cast<std::size_t>(nw);
    // node p's window indices (row-major, the first axis slowest)
    auto unflat = [&](std::size_t p) {
        std::array<int, D> idx;
        for (int d = D - 1; d >= 0; --d) {
            idx[d] = static_cast<int>(p % nw);
            p /= nw;
        }
        return idx;
    };
    auto offset = [&](const std::array<int, D>& idx) {
        std::array<int, D> o;
        for (int d = 0; d < D; ++d)
            o[d] = lo + idx[d];
        return o;
    };
    // the entry s steps along `axis` from idx, wrapped inside the window
    // (the wrapped entries are never read where it matters)
    auto shifted = [&](const auto& f, std::array<int, D> idx, int axis,
                       int s) {
        idx[axis] = ((idx[axis] + s) % nw + nw) % nw;
        return f[w.at(idx)];
    };

    w.value.resize(n_nodes);
    std::vector<Vectors<M>> F(exact ? n_nodes : 0);
    std::vector<Small<M>> H(n_nodes), Q(exact ? n_nodes : 0);
    for (std::size_t p = 0; p < n_nodes; ++p) {
        const std::array<int, D> o = offset(unflat(p));
        const Frame<M> f =
            closest_frame<M>(grid.vectors(o), grid.values(o), T);
        H[p] = f.H;
        w.value[p] = components<M>(f.H);
        if (exact) {
            F[p] = f.F;
            Q[p] = f.Q;
        }
    }

    for (int axis = 0; axis < D; ++axis) {
        const double h = grid.spacing(axis);
        auto& g = w.gradient[axis];
        g.resize(n_nodes);
        for (std::size_t p = 0; p < n_nodes; ++p) {
            const std::array<int, D> idx = unflat(p);
            const int pos = idx[axis];
            // the avoided node's offset along the axis, when it lies on
            // this node's line
            int to_avoid = 0;
            if (avoid) {
                bool line = true;
                for (int o = 0; o < D; ++o)
                    if (o != axis && idx[o] != (*avoid)[o])
                        line = false;
                if (line)
                    to_avoid = (*avoid)[axis] - pos;
            }
            const int reach =
                exact ? 1 : (options.fd_order == 2 ? 1 : 2);
            const bool one_sided =
                to_avoid != 0 && std::abs(to_avoid) <= reach;
            if (!exact) {
                auto r = [&](int s) {
                    return shifted(w.value, idx, axis, s);
                };
                if (one_sided) {
                    const int s = to_avoid > 0 ? -1 : 1;
                    g[p] =
                        Comp(s * (-3.0 * r(0) + 4.0 * r(s) - r(2 * s)) /
                             (2.0 * h));
                }
                else
                    g[p] = options.fd_order == 2
                               ? Comp((r(1) - r(-1)) / (2.0 * h))
                               : Comp((-r(2) + 8.0 * r(1) -
                                       8.0 * r(-1) + r(-2)) /
                                      (12.0 * h));
                continue;
            }
            // dF/du: second order, the window's own nodes only
            auto node = [&](int s) { return shifted(F, idx, axis, s); };
            Vectors<M> dF;
            if (one_sided)
                dF = to_avoid > 0
                         ? Vectors<M>((3.0 * node(0) - 4.0 * node(-1) +
                                       node(-2)) /
                                      (2.0 * h))
                         : Vectors<M>((-3.0 * node(0) + 4.0 * node(1) -
                                       node(2)) /
                                      (2.0 * h));
            else if (pos == 0)
                dF = (-3.0 * node(0) + 4.0 * node(1) - node(2)) /
                     (2.0 * h);
            else if (pos == nw - 1)
                dF = (3.0 * node(0) - 4.0 * node(-1) + node(-2)) /
                     (2.0 * h);
            else
                dF = (node(1) - node(-1)) / (2.0 * h);
            Small<M> A = F[p].adjoint() * dF;
            A = (0.5 * (A - A.adjoint())).eval(); // anti-Hermitian part
            const Small<M> dH = Q[p].adjoint() *
                                    grid.velocity(offset(idx), axis) *
                                    Q[p] +
                                H[p] * A - A * H[p];
            g[p] = components<M>(dH);
        }
    }
    return w;
}

} // namespace tres_serols::blocks
