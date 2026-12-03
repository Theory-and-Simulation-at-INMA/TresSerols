#include "blocks.hpp"

#include "threads.hpp"
#include "tres_serols/errors.hpp"

#include <Eigen/SVD>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <limits>


namespace tres_serols::blocks
{

// ---------------------------------------------------------------------
// BlockSource

template<int M>
BlockSource<M>::BlockSource(const BlockInput& in, Index b0)
    : in_(in),
      b0_(b0),
      n_(0),
      v0_(0),
      shape_(in.W.shape(1), in.W.shape(2), in.W.shape(3))
{
    // eigenvectors (Na, Nb, Nc, n, columns): all bands' columns, or at least
    // those up to the block's
    const auto& e = in.eigenvectors;
    n_ = e.shape(3);
    if (e.shape(0) != shape_[0] || e.shape(1) != shape_[1] ||
        e.shape(2) != shape_[2])
        throw InvalidInput(
            "the eigenvectors must have shape (Na, Nb, Nc, n, n)");
    if (b0 < 0 || b0 + M > e.shape(4) || b0 + M > in.W.shape(0))
        throw InvalidInput("block bands out of range");
    if (in.velocities) {
        const auto& v = *in.velocities;
        const Index m = v.shape(4);
        if (v.shape(0) != shape_[0] || v.shape(1) != shape_[1] ||
            v.shape(2) != shape_[2] || v.shape(3) != 3 ||
            v.shape(5) != m || (m != e.shape(4) && m != M))
            throw InvalidInput(
                "the velocity matrices must have shape "
                "(Na, Nb, Nc, 3, n, n) or the block's (.., M, M)");
        v0_ = (m == M) ? 0 : b0;
    }
}

template<int M>
Vectors<M> BlockSource<M>::vectors(Index i, Index j, Index k) const
{
    i = shape_.wrap(i, 0);
    j = shape_.wrap(j, 1);
    k = shape_.wrap(k, 2);
    Vectors<M> U(n_, M);
    for (Index r = 0; r < n_; ++r)
        for (int c = 0; c < M; ++c)
            U(r, c) = in_.eigenvectors(i, j, k, r, b0_ + c);
    return U;
}

template<int M>
Values<M> BlockSource<M>::values(Index i, Index j, Index k) const
{
    i = shape_.wrap(i, 0);
    j = shape_.wrap(j, 1);
    k = shape_.wrap(k, 2);
    Values<M> lam;
    for (int c = 0; c < M; ++c)
        lam(c) = in_.W(b0_ + c, i, j, k);
    return lam;
}

template<int M>
Small<M> BlockSource<M>::velocity(Index i, Index j, Index k,
                                  int axis) const
{
    i = shape_.wrap(i, 0);
    j = shape_.wrap(j, 1);
    k = shape_.wrap(k, 2);
    Small<M> V;
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < M; ++c)
            V(r, c) =
                (*in_.velocities)(i, j, k, axis, v0_ + r, v0_ + c);
    return V;
}

// ---------------------------------------------------------------------
// frames and components

template<int M>
Frame<M> closest_frame(const Vectors<M>& U, const Values<M>& lam,
                       const Vectors<M>& T)
{
    const Small<M> overlap = U.adjoint() * T;
    const Eigen::JacobiSVD<Small<M>> svd(
        overlap, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Frame<M> f;
    f.Q = svd.matrixU() * svd.matrixV().adjoint();
    f.F = U * f.Q;
    f.H = f.Q.adjoint() *
          lam.template cast<std::complex<double>>().asDiagonal() * f.Q;
    return f;
}

template<int M>
Eigen::Matrix<double, n_components<M>(), 1> components(
    const Small<M>& H)
{
    Eigen::Matrix<double, n_components<M>(), 1> c;
    if constexpr (M == 2) {
        c << 2.0 * H(0, 1).real(), -2.0 * H(0, 1).imag(),
            (H(0, 0) - H(1, 1)).real();
    }
    else {
        c << H(0, 0).real(), H(1, 1).real(), H(2, 2).real(),
            H(0, 1).real(), H(0, 1).imag(), H(0, 2).real(),
            H(0, 2).imag(), H(1, 2).real(), H(1, 2).imag();
    }
    return c;
}

// ---------------------------------------------------------------------
// window data

std::array<int, 2> patch_window(const GradientOptions& options)
{
    if (options.from_velocities)
        return {-1, 2};
    if (options.fd_order == 2)
        return {-2, 3};
    if (options.fd_order == 4)
        return {-3, 4};
    throw InvalidInput("fd_order must be 2 or 4");
}

namespace
{

// Index along a window axis, wrapped inside the window (as numpy.roll does;
// the wrapped entries are never read where it matters).
inline int wrap_in(int a, int width)
{
    return ((a % width) + width) % width;
}

template<int M, typename T>
T shifted(const std::vector<T>& f, const WindowData<M>& w, int a, int b,
          int c, int axis, int s)
{
    int idx[3] = {a, b, c};
    idx[axis] = wrap_in(idx[axis] + s, w.width);
    return f[w.at(idx[0], idx[1], idx[2])];
}

} // namespace

template<int M>
WindowData<M> window_data(const BlockSource<M>& block,
                          const std::array<Index, 3>& cube, int lo,
                          int hi, const GradientOptions& options,
                          const Vectors<M>* reference)
{
    using Comp = Eigen::Matrix<double, n_components<M>(), 1>;
    const bool exact = options.from_velocities;
    if (exact && !block.has_velocities())
        throw InvalidInput(
            "gradients from velocity matrices need velocity matrices");
    WindowData<M> w;
    w.lo = lo;
    w.width = hi - lo + 1;
    const int nw = w.width;
    const std::size_t n_nodes = static_cast<std::size_t>(nw) * nw * nw;
    const Vectors<M> T = reference
                             ? *reference
                             : block.vectors(cube[0], cube[1], cube[2]);

    w.value.resize(n_nodes);
    std::vector<Vectors<M>> F(exact ? n_nodes : 0);
    std::vector<Small<M>> H(n_nodes), Q(exact ? n_nodes : 0);
    for (int a = 0; a < nw; ++a)
        for (int b = 0; b < nw; ++b)
            for (int c = 0; c < nw; ++c) {
                const Index i = cube[0] + lo + a, j = cube[1] + lo + b,
                            k = cube[2] + lo + c;
                const Frame<M> f = closest_frame<M>(
                    block.vectors(i, j, k), block.values(i, j, k), T);
                const Index p = w.at(a, b, c);
                H[p] = f.H;
                w.value[p] = components<M>(f.H);
                if (exact) {
                    F[p] = f.F;
                    Q[p] = f.Q;
                }
            }

    const GridShape& shape = block.shape();
    for (int axis = 0; axis < 3; ++axis) {
        const double h = shape.spacing(axis);
        auto& g = w.gradient[axis];
        g.resize(n_nodes);
        for (int a = 0; a < nw; ++a)
            for (int b = 0; b < nw; ++b)
                for (int c = 0; c < nw; ++c) {
                    const Index p = w.at(a, b, c);
                    if (!exact) {
                        auto r = [&](int s) {
                            return shifted<M>(w.value, w, a, b, c, axis,
                                              s);
                        };
                        g[p] = options.fd_order == 2
                                   ? Comp((r(1) - r(-1)) / (2.0 * h))
                                   : Comp((-r(2) + 8.0 * r(1) -
                                           8.0 * r(-1) + r(-2)) /
                                          (12.0 * h));
                        continue;
                    }
                    // dF/du: second order, the window's own nodes only
                    const int pos = axis == 0 ? a : (axis == 1 ? b : c);
                    auto node = [&](int s) {
                        return shifted<M>(F, w, a, b, c, axis, s);
                    };
                    Vectors<M> dF;
                    if (pos == 0)
                        dF =
                            (-3.0 * node(0) + 4.0 * node(1) - node(2)) /
                            (2.0 * h);
                    else if (pos == nw - 1)
                        dF = (3.0 * node(0) - 4.0 * node(-1) +
                              node(-2)) /
                             (2.0 * h);
                    else
                        dF = (node(1) - node(-1)) / (2.0 * h);
                    Small<M> A = F[p].adjoint() * dF;
                    A = (0.5 * (A - A.adjoint()))
                            .eval(); // anti-Hermitian part
                    const Index i = cube[0] + lo + a,
                                j = cube[1] + lo + b,
                                k = cube[2] + lo + c;
                    const Small<M> dH =
                        Q[p].adjoint() * block.velocity(i, j, k, axis) *
                            Q[p] +
                        H[p] * A - A * H[p];
                    g[p] = components<M>(dH);
                }
    }
    return w;
}

template<int M>
std::array<hermite::Coefficients, n_components<M>()> window_patches(
    const WindowData<M>& w, const GridShape& shape)
{
    constexpr int C = n_components<M>();
    using Comp = Eigen::Matrix<double, n_components<M>(), 1>;
    const double h[3] = {shape.spacing(0), shape.spacing(1),
                         shape.spacing(2)};
    const int o0 = -w.lo;
    // second-order central difference of g along `axis` at a window node
    auto d2 = [&](const std::vector<Comp>& g, int a, int b, int c,
                  int axis) {
        return Comp((shifted<M>(g, w, a, b, c, axis, 1) -
                     shifted<M>(g, w, a, b, c, axis, -1)) /
                    (2.0 * h[axis]));
    };
    const auto& gx = w.gradient[0];
    const auto& gy = w.gradient[1];
    const auto& gz = w.gradient[2];
    auto gxy = [&](int a, int b, int c) {
        return Comp(0.5 * (d2(gx, a, b, c, 1) + d2(gy, a, b, c, 0)));
    };
    std::array<hermite::CornerData, C> data;
    int row = 0;
    for (const auto& corner : hermite::CORNERS) {
        const int a = o0 + corner[0], b = o0 + corner[1],
                  c = o0 + corner[2];
        const Index p = w.at(a, b, c);
        const Comp vyz =
            0.5 * (d2(gy, a, b, c, 2) + d2(gz, a, b, c, 1));
        const Comp vzx =
            0.5 * (d2(gz, a, b, c, 0) + d2(gx, a, b, c, 2));
        const Comp vxyz = (gxy(a, b, wrap_in(c + 1, w.width)) -
                           gxy(a, b, wrap_in(c - 1, w.width))) /
                          (2.0 * h[2]);
        const Comp vxy = gxy(a, b, c);
        for (int k = 0; k < C; ++k) {
            data[k][row + 0] = w.value[p](k);
            data[k][row + 1] = gx[p](k) * h[0];
            data[k][row + 2] = gy[p](k) * h[1];
            data[k][row + 3] = gz[p](k) * h[2];
            data[k][row + 4] = vxy(k) * (h[0] * h[1]);
            data[k][row + 5] = vyz(k) * (h[1] * h[2]);
            data[k][row + 6] = vzx(k) * (h[2] * h[0]);
            data[k][row + 7] = vxyz(k) * (h[0] * h[1] * h[2]);
        }
        row += 8;
    }
    std::array<hermite::Coefficients, C> out;
    for (int k = 0; k < C; ++k)
        out[k] = hermite::coefficients(data[k]);
    return out;
}

// ---------------------------------------------------------------------
// stencil guard

template<int M>
std::vector<double> edge_overlaps(const BlockSource<M>& block,
                                  int num_threads)
{
    const GridShape& s = block.shape();
    const Index n = s.n_nodes();
    std::vector<double> out(3 * n);
#pragma omp parallel for schedule(static)                              \
    num_threads(thread_count(num_threads))
    for (Index p = 0; p < n; ++p) {
        const auto [i, j, k] = s.unflat(p);
        const Vectors<M> U = block.vectors(i, j, k);
        for (int axis = 0; axis < 3; ++axis) {
            const Vectors<M> U2 = block.vectors(
                i + (axis == 0), j + (axis == 1), k + (axis == 2));
            const Small<M> overlap = U.adjoint() * U2;
            out[axis * n + p] =
                Eigen::JacobiSVD<Small<M>>(overlap).singularValues()(M -
                                                                     1);
        }
    }
    return out;
}

template<int M>
std::vector<double> stencil_overlap(const BlockSource<M>& block,
                                    const std::vector<double>& edges,
                                    int num_threads)
{
    const GridShape& s = block.shape();
    const Index n = s.n_nodes();
    const auto& W = block.input().W;
    const Index n_bands = W.shape(0), b0 = block.first_band();

    // smallest gap between the block and the other bands at each node, and
    // the scale of the numerical-degeneracy tolerance
    std::vector<double> gap(n, std::numeric_limits<double>::infinity());
    double scale = std::numeric_limits<double>::min();
    for (Index b = 0; b < n_bands; ++b)
        for (Index p = 0; p < n; ++p) {
            const auto [i, j, k] = s.unflat(p);
            scale = std::max(scale, std::abs(W(b, i, j, k)));
        }
    const bool has_rest = n_bands > M;
    if (has_rest) {
#pragma omp parallel for schedule(static)                              \
    num_threads(thread_count(num_threads))
        for (Index p = 0; p < n; ++p) {
            const auto [i, j, k] = s.unflat(p);
            double g = std::numeric_limits<double>::infinity();
            for (Index b = b0; b < b0 + M; ++b)
                for (Index r = 0; r < n_bands; ++r)
                    if (r < b0 || r >= b0 + M)
                        g = std::min(
                            g, std::abs(W(b, i, j, k) - W(r, i, j, k)));
            gap[p] = g;
        }
    }
    const double tol = 1e-8 * scale;

    std::vector<double> out(n);
#pragma omp parallel for schedule(static)                              \
    num_threads(thread_count(num_threads))
    for (Index p = 0; p < n; ++p) {
        const auto [i, j, k] = s.unflat(p);
        double worst = std::numeric_limits<double>::infinity();
        for (int axis = 0; axis < 3; ++axis) {
            // edges along `axis` starting at offsets -1 .. 1 along it and
            // -1 .. 2 across: the edges of the inner 4x4x4 stencil
            int lo[3] = {-1, -1, -1}, hi[3] = {2, 2, 2};
            hi[axis] = 1;
            for (int a = lo[0]; a <= hi[0]; ++a)
                for (int b = lo[1]; b <= hi[1]; ++b)
                    for (int c = lo[2]; c <= hi[2]; ++c)
                        worst = std::min(
                            worst, edges[axis * n +
                                         s.flat(i + a, j + b, k + c)]);
        }
        if (has_rest) {
            double g = std::numeric_limits<double>::infinity();
            for (int a = -1; a <= 2; ++a)
                for (int b = -1; b <= 2; ++b)
                    for (int c = -1; c <= 2; ++c)
                        g = std::min(g,
                                     gap[s.flat(i + a, j + b, k + c)]);
            if (!(g > tol))
                worst = 0.0;
        }
        out[p] = worst;
    }
    return out;
}

template<int M>
void check_block_velocities(
    const BlockSource<M>& block,
    const StridedView<const double, 5>& gradients, double tol,
    double max_bad_fraction)
{
    if (!block.has_velocities())
        return;
    const GridShape& s = block.shape();
    const auto& W = block.input().W;
    const Index n_bands = W.shape(0), b0 = block.first_band();
    double w_scale = std::numeric_limits<double>::min(),
           g_scale = std::numeric_limits<double>::min();
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto [i, j, k] = s.unflat(p);
        for (Index b = 0; b < n_bands; ++b)
            w_scale = std::max(w_scale, std::abs(W(b, i, j, k)));
        for (Index b = b0; b < b0 + M; ++b)
            for (int a = 0; a < 3; ++a)
                g_scale = std::max(g_scale,
                                   std::abs(gradients(b, i, j, k, a)));
    }
    Index n_isolated = 0, n_bad = 0;
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto [i, j, k] = s.unflat(p);
        double gap = std::numeric_limits<double>::infinity();
        for (Index b = b0; b < b0 + M; ++b)
            for (Index r = 0; r < n_bands; ++r)
                if (r < b0 || r >= b0 + M)
                    gap = std::min(
                        gap, std::abs(W(b, i, j, k) - W(r, i, j, k)));
        if (!(gap > 1e-8 * w_scale))
            continue;
        ++n_isolated;
        double mismatch = 0.0;
        for (int a = 0; a < 3; ++a) {
            double sum = 0.0;
            for (Index b = b0; b < b0 + M; ++b)
                sum += gradients(b, i, j, k, a);
            mismatch = std::max(
                mismatch,
                std::abs(block.velocity(i, j, k, a).trace().real() -
                         sum));
        }
        if (mismatch > tol * g_scale)
            ++n_bad;
    }
    const double bad =
        n_isolated ? double(n_bad) / double(n_isolated) : 0.0;
    if (bad > max_bad_fraction)
        throw InvalidInput(fmt::format(
            "the velocity matrices do not match the gradients (Tr V_a "
            "!= "
            "sum_n dW_n/du_a over bands {}..{} at {:.1f}% of the "
            "nodes): "
            "check units, reduced coordinates and band order",
            b0, b0 + M - 1, 100.0 * bad));
}

// ---------------------------------------------------------------------
// explicit instantiations: pairs and the acoustic block

#define TRES_SEROLS_BLOCKS(M)                                          \
    template class BlockSource<M>;                                     \
    template Frame<M> closest_frame<M>(                                \
        const Vectors<M>&, const Values<M>&, const Vectors<M>&);       \
    template Eigen::Matrix<double, n_components<M>(), 1>               \
    components<M>(const Small<M>&);                                    \
    template WindowData<M> window_data<M>(                             \
        const BlockSource<M>&, const std::array<Index, 3>&, int, int,  \
        const GradientOptions&, const Vectors<M>*);                    \
    template std::array<hermite::Coefficients, n_components<M>()>      \
    window_patches<M>(const WindowData<M>&, const GridShape&);         \
    template std::vector<double> edge_overlaps<M>(                     \
        const BlockSource<M>&, int);                                   \
    template std::vector<double> stencil_overlap<M>(                   \
        const BlockSource<M>&, const std::vector<double>&, int);       \
    template void check_block_velocities<M>(                           \
        const BlockSource<M>&, const StridedView<const double, 5>&,    \
        double, double);

TRES_SEROLS_BLOCKS(2)
TRES_SEROLS_BLOCKS(3)
#undef TRES_SEROLS_BLOCKS

} // namespace tres_serols::blocks
