#include "sectors_2d.hpp"

#include "tres_serols/errors.hpp"

#include <Eigen/Dense>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tres_serols::sectors2d
{

namespace
{

using Cx = std::complex<double>;

double scale_of(const BandGrid2D& bands)
{
    double s = std::numeric_limits<double>::min();
    for (Index b = 0; b < bands.n_bands(); ++b)
        for (Index i = 0; i < bands.n_a(); ++i)
            for (Index j = 0; j < bands.n_b(); ++j)
                s = std::max(s, std::abs(bands.value(b, i, j)));
    return s;
}

} // namespace

std::unique_ptr<Sorted> by_mirror(const PhononGrid2D& grid)
{
    const BandGrid2D& bands = grid.bands;
    const Index n = bands.n_bands(), na = bands.n_a(), nb = bands.n_b();
    if (!grid.eigenvectors)
        throw InvalidInput(
            "the mirror's sectors need the eigenvectors");
    if (!grid.sectors.empty())
        throw InvalidInput("give either the mirror or the sectors");
    const auto& m = *grid.mirror;
    if (m.shape(0) != n || m.shape(1) != n)
        throw InvalidInput(
            fmt::format("the mirror must have shape ({0}, {0})", n));
    Eigen::MatrixXd M(n, n);
    for (Index a = 0; a < n; ++a)
        for (Index b = 0; b < n; ++b)
            M(a, b) = m(a, b);
    if (!M.allFinite() ||
        (M * M.transpose() - Eigen::MatrixXd::Identity(n, n)).norm() >
            1e-8 * n ||
        (M * M - Eigen::MatrixXd::Identity(n, n)).norm() > 1e-8 * n)
        throw InvalidInput(
            "the mirror must be an orthogonal involution "
            "(M M^T = M^2 = 1)");
    const double trace = M.trace();
    const Index n_even = Index(std::lround(0.5 * (double(n) + trace)));
    if (n_even <= 0 || n_even >= n)
        throw InvalidInput(
            "the mirror leaves no odd (or no even) modes: "
            "no sectors to separate");
    const Eigen::MatrixXcd Mc = M.cast<Cx>();
    const double tol = 1e-8 * scale_of(bands);

    auto out = std::make_unique<Sorted>();
    out->W.resize(n * na * nb);
    out->dW.resize(2 * n * na * nb);
    out->U.resize(n * n * na * nb);
    out->order.resize(n * na * nb);
    const bool have_v = bool(grid.velocities);
    if (have_v)
        out->V.resize(2 * n * n * na * nb);
    // the nodes where degenerate bands were mixed without the velocity
    // matrices: their input gradients belong to arbitrary mixtures
    std::vector<std::uint8_t> mixed(na * nb, 0);
    for (Index i = 0; i < na; ++i)
        for (Index j = 0; j < nb; ++j) {
            Eigen::MatrixXcd U(n, n);
            for (Index a = 0; a < n; ++a)
                for (Index b = 0; b < n; ++b)
                    U(a, b) = (*grid.eigenvectors)(i, j, a, b);
            // degenerate bands rotated to definite parity
            Eigen::MatrixXcd R = Eigen::MatrixXcd::Identity(n, n);
            bool rotated = false;
            for (Index b0 = 0; b0 < n;) {
                Index b1 = b0 + 1;
                while (b1 < n &&
                       bands.value(b1, i, j) - bands.value(b0, i, j) <=
                           tol)
                    ++b1;
                if (b1 - b0 > 1) {
                    const Eigen::MatrixXcd Ug =
                        U.middleCols(b0, b1 - b0);
                    Eigen::MatrixXcd P = Ug.adjoint() * Mc * Ug;
                    P = 0.5 * (P + P.adjoint()).eval();
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(
                        P);
                    R.block(b0, b0, b1 - b0, b1 - b0) =
                        es.eigenvectors();
                    rotated = true;
                }
                b0 = b1;
            }
            if (rotated)
                U = (U * R).eval();
            std::vector<double> parity(n);
            for (Index b = 0; b < n; ++b) {
                parity[b] =
                    (U.col(b).adjoint() * Mc * U.col(b)).value().real();
                if (std::abs(std::abs(parity[b]) - 1.0) > 1e-6)
                    throw InvalidInput(
                        fmt::format("the mirror does not commute with "
                                    "the dynamical "
                                    "matrix: band {} at node ({}, {}) "
                                    "has parity {:.3g}",
                                    b, i, j, parity[b]));
            }
            // the even bands, then the odd ones, each in energy order
            std::vector<Index> order;
            for (int sign : {1, -1})
                for (Index b = 0; b < n; ++b)
                    if ((parity[b] > 0) == (sign > 0))
                        order.push_back(b);
            const Index here =
                Index(std::count_if(parity.begin(), parity.end(),
                                    [](double p) { return p > 0; }));
            if (here != n_even)
                throw InvalidInput(
                    fmt::format("{} even bands at node ({}, {}), {} "
                                "expected from the "
                                "mirror's trace",
                                here, i, j, n_even));
            std::array<Eigen::MatrixXcd, 2> V;
            if (have_v)
                for (int c = 0; c < 2; ++c) {
                    V[c].resize(n, n);
                    for (Index a = 0; a < n; ++a)
                        for (Index b = 0; b < n; ++b)
                            V[c](a, b) =
                                (*grid.velocities)(i, j, c, a, b);
                    if (rotated)
                        V[c] = (R.adjoint() * V[c] * R).eval();
                }
            if (rotated && !have_v)
                mixed[i * nb + j] = 1;
            for (Index k = 0; k < n; ++k) {
                const Index b = order[k];
                out->order[(i * nb + j) * n + k] = b;
                out->W[(k * na + i) * nb + j] = bands.value(b, i, j);
                for (int c = 0; c < 2; ++c)
                    out->dW[((k * na + i) * nb + j) * 2 + c] =
                        have_v ? V[c](b, b).real()
                               : bands.gradient(b, i, j, c);
                for (Index a = 0; a < n; ++a)
                    out->U[((i * nb + j) * n + a) * n + k] = U(a, b);
                if (have_v)
                    for (int c = 0; c < 2; ++c)
                        for (Index l = 0; l < n; ++l)
                            out->V[(((i * nb + j) * 2 + c) * n + k) *
                                       n +
                                   l] = V[c](b, order[l]);
            }
        }
    // there, the gradients by fourth-order differences of the bands sorted
    // by sector, which are smooth (the values themselves are exact)
    auto wrap = [](Index k, Index m) { return ((k % m) + m) % m; };
    for (Index i = 0; i < na; ++i)
        for (Index j = 0; j < nb; ++j) {
            if (!mixed[i * nb + j])
                continue;
            for (Index k = 0; k < n; ++k) {
                auto w = [&](Index di, Index dj) {
                    return out->W[(k * na + wrap(i + di, na)) * nb +
                                  wrap(j + dj, nb)];
                };
                out->dW[((k * na + i) * nb + j) * 2] =
                    double(na) *
                    (8.0 * (w(1, 0) - w(-1, 0)) -
                     (w(2, 0) - w(-2, 0))) /
                    12.0;
                out->dW[((k * na + i) * nb + j) * 2 + 1] =
                    double(nb) *
                    (8.0 * (w(0, 1) - w(0, -1)) -
                     (w(0, 2) - w(0, -2))) /
                    12.0;
            }
        }
    if (std::count(mixed.begin(), mixed.end(), 1) > 0)
        out->warnings.push_back(
            fmt::format("{} nodes where bands of the two sectors are "
                        "degenerate: their "
                        "gradients by finite differences (give the "
                        "velocity matrices "
                        "for exact ones)",
                        std::count(mixed.begin(), mixed.end(), 1)));
    out->grid.emplace(
        PhononGrid2D{BandGrid2D(StridedView<const double, 3>::row_major(
                                    out->W.data(), {n, na, nb}),
                                StridedView<const double, 4>::row_major(
                                    out->dW.data(), {n, na, nb, 2})),
                     StridedView<const Cx, 4>::row_major(
                         out->U.data(), {na, nb, n, n}),
                     std::nullopt,
                     grid.offset,
                     std::nullopt,
                     {n_even}});
    if (have_v)
        out->grid->velocities = StridedView<const Cx, 5>::row_major(
            out->V.data(), {na, nb, 2, n, n});
    return out;
}

void check(const PhononGrid2D& grid)
{
    const BandGrid2D& bands = grid.bands;
    const Index n = bands.n_bands();
    Index last = 0;
    for (Index s : grid.sectors) {
        if (s <= last || s >= n)
            throw InvalidInput(fmt::format(
                "sectors must be increasing band indices in (0, {})",
                n));
        last = s;
    }
    const double tol = 1e-8 * scale_of(bands);
    for (Index b = 0; b + 1 < n; ++b) {
        if (!same(grid.sectors, b, b + 1))
            continue;
        for (Index i = 0; i < bands.n_a(); ++i)
            for (Index j = 0; j < bands.n_b(); ++j)
                if (bands.value(b + 1, i, j) <
                    bands.value(b, i, j) - tol)
                    throw InvalidInput(fmt::format(
                        "band {} is below band {} at node ({}, {}): "
                        "the "
                        "bands must be sorted within each sector",
                        b + 1, b, i, j));
    }
}

} // namespace tres_serols::sectors2d
