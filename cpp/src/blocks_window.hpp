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

#include <algorithm>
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
    w.usable.resize(n_nodes);
    std::vector<Vectors<M>> F(exact ? n_nodes : 0);
    std::vector<Small<M>> H(n_nodes), Q(exact ? n_nodes : 0);
    for (std::size_t p = 0; p < n_nodes; ++p) {
        const std::array<int, D> o = offset(unflat(p));
        const Frame<M> f =
            closest_frame<M>(grid.vectors(o), grid.values(o), T);
        H[p] = f.H;
        w.value[p] = components<M>(f.H);
        w.usable[p] = f.overlap >= MIN_FRAME_OVERLAP;
        if (exact) {
            F[p] = f.F;
            Q[p] = f.Q;
        }
    }

    // the stencils taken when the usual one would read an unusable node,
    // in order of preference: weights at offsets -2 .. 2 along the axis
    // (second order: central, forward, backward; then first order)
    static constexpr double FALLBACK[5][5] = {
        {0.0, -0.5, 0.0, 0.5, 0.0},
        {0.0, 0.0, -1.5, 2.0, -0.5},
        {0.5, -2.0, 1.5, 0.0, 0.0},
        {0.0, 0.0, -1.0, 1.0, 0.0},
        {0.0, -1.0, 1.0, 0.0, 0.0}};

    for (int axis = 0; axis < D; ++axis) {
        const double h = grid.spacing(axis);
        auto& g = w.gradient[axis];
        auto& has = w.has_gradient[axis];
        g.assign(n_nodes,
                 Eigen::Matrix<double, n_components<M>(), 1>::Zero());
        has.assign(n_nodes, 0);
        for (std::size_t p = 0; p < n_nodes; ++p) {
            if (!w.usable[p])
                continue;
            const std::array<int, D> idx = unflat(p);
            const int pos = idx[axis];
            // whether the node s steps along the axis may be read (wrapped
            // inside the window as `shifted` does, or not at all)
            auto readable = [&](int s, bool wrap) {
                int i = pos + s;
                if (wrap)
                    i = ((i % nw) + nw) % nw;
                else if (i < 0 || i >= nw)
                    return false;
                std::array<int, D> j = idx;
                j[axis] = i;
                return w.usable[w.at(j)] != 0;
            };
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
            // the usual stencil's other nodes
            int reads[4] = {0, 0, 0, 0};
            if (one_sided) {
                const int s = to_avoid > 0 ? -1 : 1;
                reads[0] = s;
                reads[1] = 2 * s;
            }
            else if (exact && pos == 0) {
                reads[0] = 1;
                reads[1] = 2;
            }
            else if (exact && pos == nw - 1) {
                reads[0] = -1;
                reads[1] = -2;
            }
            else {
                reads[0] = -1;
                reads[1] = 1;
                if (!exact && options.fd_order != 2) {
                    reads[2] = -2;
                    reads[3] = 2;
                }
            }
            bool usual = true;
            for (const int s : reads)
                if (s != 0 && !readable(s, true))
                    usual = false;
            // otherwise the first fallback that reads usable nodes inside
            // the window, short of the avoided node
            const double* fallback = nullptr;
            if (!usual)
                for (const auto& st : FALLBACK) {
                    bool ok = true;
                    for (int s = -2; s <= 2; ++s)
                        if (s != 0 && st[s + 2] != 0.0 &&
                            (!readable(s, false) ||
                             (s * to_avoid > 0 &&
                              std::abs(s) >= std::abs(to_avoid))))
                            ok = false;
                    if (ok) {
                        fallback = st;
                        break;
                    }
                }
            if (!usual && !fallback)
                continue;
            has[p] = 1;
            if (!exact) {
                auto r = [&](int s) {
                    return shifted(w.value, idx, axis, s);
                };
                if (fallback) {
                    g[p].setZero();
                    for (int s = -2; s <= 2; ++s)
                        if (fallback[s + 2] != 0.0)
                            g[p] += fallback[s + 2] * r(s) / h;
                }
                else if (one_sided) {
                    const int s = to_avoid > 0 ? -1 : 1;
                    g[p] = s * (-3.0 * r(0) + 4.0 * r(s) - r(2 * s)) /
                           (2.0 * h);
                }
                else
                    g[p] = options.fd_order == 2
                               ? ((r(1) - r(-1)) / (2.0 * h)).eval()
                               : ((-r(2) + 8.0 * r(1) - 8.0 * r(-1) +
                                   r(-2)) /
                                  (12.0 * h))
                                     .eval();
                continue;
            }
            // dF/du: second order, the window's own nodes only
            auto node = [&](int s) { return shifted(F, idx, axis, s); };
            Vectors<M> dF;
            if (fallback) {
                dF = Vectors<M>::Zero(F[p].rows(), M);
                for (int s = -2; s <= 2; ++s)
                    if (fallback[s + 2] != 0.0)
                        dF += fallback[s + 2] * node(s) / h;
            }
            else if (one_sided)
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
