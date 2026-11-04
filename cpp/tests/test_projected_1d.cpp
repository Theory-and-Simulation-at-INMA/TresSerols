// Projected quantities in one dimension: a diatomic chain (masses 1 and 2,
// spring 1), D(u) = [[2, -(1 + e^{-2 pi i u}) / sqrt 2], [c.c., 1]], an
// acoustic band in [0, 1] and an optical one in [2, 3]. The projected
// DOS adds up to the DOS, the trace of Gamma is the bands' G, and the
// supercell's Gamma^PV (in the gap, below and above the bands) and
// Gamma^delta (in the optical band) agree with the integrals of the exact
// D(u).
#include "progress_log.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/tres_serols.h"

#include <Eigen/Dense>
#include <fmt/core.h>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <string>
#include <utility>
#include <vector>

using namespace tres_serols;
using Cx = std::complex<double>;

namespace
{

Eigen::Matrix2cd D(double u)
{
    const Cx c =
        -(1.0 + std::polar(1.0, -2.0 * M_PI * u)) / std::sqrt(2.0);
    Eigen::Matrix2cd d;
    d << 2.0, c, std::conj(c), 1.0;
    return d;
}

Eigen::Matrix2cd dD(double u)
{
    const Cx c = Cx(0.0, 2.0 * M_PI) *
                 std::polar(1.0, -2.0 * M_PI * u) / std::sqrt(2.0);
    Eigen::Matrix2cd d;
    d << 0.0, c, std::conj(c), 0.0;
    return d;
}

struct Chain
{
    Index n;
    std::vector<double> W, dW; // (2, n)
    std::vector<Cx> U;         // (n, 2, 2)
    explicit Chain(Index n_) : n(n_), W(2 * n_), dW(2 * n_), U(4 * n_)
    {
        for (Index i = 0; i < n; ++i) {
            const double u = double(i) / double(n);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd> es(D(u));
            const Eigen::Matrix2cd V = es.eigenvectors();
            const Eigen::Matrix2cd G = V.adjoint() * dD(u) * V;
            for (int b = 0; b < 2; ++b) {
                W[b * n + i] = es.eigenvalues()[b];
                dW[b * n + i] = G(b, b).real();
                for (int a = 0; a < 2; ++a)
                    U[(i * 2 + a) * 2 + b] = V(a, b);
            }
        }
    }
    PhononGrid1D grid() const
    {
        return {
            BandGrid1D(StridedView<const double, 2>::row_major(W.data(),
                                                               {2, n}),
                       StridedView<const double, 2>::row_major(
                           dW.data(), {2, n})),
            StridedView<const Cx, 3>::row_major(U.data(), {n, 2, 2}),
            std::nullopt, 0.0};
    }
};

// int e^{2 pi i u R} (E - D(u))^-1 du, by the midpoint rule (E outside
// the bands: smooth and periodic, so spectrally accurate)
Eigen::Matrix2cd pv_reference(double E, int R)
{
    const int m = 4000;
    Eigen::Matrix2cd s = Eigen::Matrix2cd::Zero();
    for (int k = 0; k < m; ++k) {
        const double u = (k + 0.5) / m;
        s += std::polar(1.0, 2.0 * M_PI * u * R) *
             (E * Eigen::Matrix2cd::Identity() - D(u)).inverse();
    }
    return s / double(m);
}

// sum over the optical band's crossings of e^{2 pi i u R} U U^H / |W'|
Eigen::Matrix2cd delta_reference(double E, int R)
{
    auto top = [](double u) {
        return Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd>(D(u))
            .eigenvalues()[1];
    };
    // the optical band decreases from 3 at u = 0 to 2 at u = 1/2
    double lo = 0.0, hi = 0.5;
    for (int k = 0; k < 200; ++k) {
        const double mid = 0.5 * (lo + hi);
        (top(mid) > E ? lo : hi) = mid;
    }
    Eigen::Matrix2cd s = Eigen::Matrix2cd::Zero();
    for (double u : {0.5 * (lo + hi), 1.0 - 0.5 * (lo + hi)}) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2cd> es(D(u));
        const Eigen::Vector2cd v = es.eigenvectors().col(1);
        const double d = (v.adjoint() * dD(u) * v)(0, 0).real();
        s += std::polar(1.0, 2.0 * M_PI * u * R) * v * v.adjoint() /
             std::abs(d);
    }
    return s;
}

} // namespace

TEST(Projected1D, SumRules)
{
    const Chain chain(24);
    Eigen::VectorXd omega(4);
    omega << 0.3, 0.9, 1.5, 1.6;
    const PhononPdos1D p = phonon_pdos(chain.grid(), omega);
    const PhononDos1D d = phonon_dos(chain.grid(), omega);
    ASSERT_EQ(p.pdos.rows(), 2);
    for (Index w = 0; w < omega.size(); ++w)
        EXPECT_NEAR(p.pdos.col(w).sum(), d.dos.col(w).sum(),
                    1e-10 * d.dos.col(w).sum())
            << omega[w];
    Eigen::VectorXd W(4);
    W << -0.5, 0.5, 1.5, 2.5;
    const PhononGreens1D g = phonon_greens(chain.grid(), W);
    const PhononDeltaWeights1D dw =
        phonon_delta_weights(chain.grid(), W);
    for (Index w = 0; w < W.size(); ++w) {
        EXPECT_NEAR(dw.gamma_pv[w].trace().real(), g.re_g.col(w).sum(),
                    1e-9 * (1.0 + std::abs(g.re_g.col(w).sum())));
        EXPECT_NEAR(-M_PI * dw.gamma_delta[w].trace().real(),
                    g.im_g.col(w).sum(),
                    1e-9 * (1.0 + std::abs(g.im_g.col(w).sum())));
        EXPECT_LT(std::abs(dw.gamma_delta[w].trace().imag()), 1e-12);
        // the weights reproduce Gamma^delta
        Eigen::Matrix2cd G = Eigen::Matrix2cd::Zero();
        for (Index e = dw.start[w]; e < dw.start[w + 1]; ++e) {
            const Index m = dw.node[e];
            Eigen::Vector2cd v;
            for (int a = 0; a < 2; ++a)
                v[a] = chain.U[(m * 2 + a) * 2 + dw.row[e]];
            G += dw.value[e] * v * v.adjoint();
        }
        EXPECT_LT((G - dw.gamma_delta[w]).norm(),
                  1e-12 * (1.0 + G.norm()));
    }
}

TEST(Projected1D, SupercellAgainstTheExactDynamicalMatrix)
{
    Eigen::VectorXd W(4);
    W << -0.5, 1.5, 3.5, 2.4;
    for (Index n : {32, 64}) {
        const Chain chain(n);
        const PhononGreensMatrix1D gm =
            phonon_greens_matrix(chain.grid(), W, 3);
        ASSERT_EQ(gm.gamma_pv[0].rows(), 6);
        double err_pv = 0.0, err_delta = 0.0;
        for (Index w = 0; w < W.size(); ++w) {
            // Hermitian, and block (c, c') = Gamma(c - c')
            EXPECT_LT(
                (gm.gamma_pv[w] - gm.gamma_pv[w].adjoint()).norm(),
                1e-12);
            for (int c = 0; c < 3; ++c)
                for (int c2 = 0; c2 < 3; ++c2) {
                    const int R = c - c2;
                    const Eigen::Matrix2cd pv =
                        gm.gamma_pv[w].block(2 * c, 2 * c2, 2, 2);
                    const Eigen::Matrix2cd de =
                        gm.gamma_delta[w].block(2 * c, 2 * c2, 2, 2);
                    if (w < 3)
                        err_pv = std::max(
                            err_pv,
                            (pv - pv_reference(W[w], R)).norm());
                    else
                        err_delta = std::max(
                            err_delta,
                            (de - delta_reference(W[w], R)).norm() /
                                delta_reference(W[w], 0).norm());
                }
        }
        fmt::print("{} nodes: Gamma^PV off the bands within {:.2e}, "
                   "Gamma^delta in the optical band within {:.2e} "
                   "(relative)\n",
                   n, err_pv, err_delta);
        // second order: the eigenvector products interpolated linearly
        EXPECT_LT(err_pv, n == 32 ? 5e-3 : 1.3e-3);
        EXPECT_LT(err_delta, n == 32 ? 3e-3 : 8e-4);
    }
}

// Two acoustic branches degenerate at Gamma, W_b = k_b s (s = 2 - 2 cos
// 2 pi u, k = 1, 3), whose eigenvectors turn with u: the columns of the
// rotation by phi(u) = pi/4 + 0.3 s. At Gamma D = 0, so the solver's
// eigenvectors there are arbitrary (the identity, 45 degrees off).
struct Rotating
{
    Index n;
    std::vector<double> W, dW;
    std::vector<Cx> U;
    static double phi(double u)
    {
        return M_PI / 4.0 +
               0.3 * (2.0 - 2.0 * std::cos(2.0 * M_PI * u));
    }
    explicit Rotating(Index n_)
        : n(n_), W(2 * n_), dW(2 * n_), U(4 * n_)
    {
        for (Index i = 0; i < n; ++i) {
            const double u = double(i) / double(n), t = 2.0 * M_PI * u;
            const double s = 2.0 - 2.0 * std::cos(t),
                         ds = 4.0 * M_PI * std::sin(t);
            const double c = std::cos(phi(u)), sn = std::sin(phi(u));
            const double k[2] = {1.0, 3.0};
            for (int b = 0; b < 2; ++b) {
                W[b * n + i] = k[b] * s;
                dW[b * n + i] = k[b] * ds;
            }
            // columns (c, sn) and (-sn, c), except at Gamma
            const bool gamma = i == 0;
            U[(i * 2 + 0) * 2 + 0] = gamma ? 1.0 : c;
            U[(i * 2 + 1) * 2 + 0] = gamma ? 0.0 : sn;
            U[(i * 2 + 0) * 2 + 1] = gamma ? 0.0 : -sn;
            U[(i * 2 + 1) * 2 + 1] = gamma ? 1.0 : c;
        }
    }
    PhononGrid1D grid() const
    {
        return {
            BandGrid1D(StridedView<const double, 2>::row_major(W.data(),
                                                               {2, n}),
                       StridedView<const double, 2>::row_major(
                           dW.data(), {2, n})),
            StridedView<const Cx, 3>::row_major(U.data(), {n, 2, 2}),
            std::nullopt, 0.0};
    }
};

TEST(Projected1D, DegenerateAcousticBandsAtGamma)
{
    const Rotating rot(24);
    Eigen::VectorXd omega(2);
    omega << 0.05, 0.3;
    for (bool model : {false, true}) {
        PhononOptions o;
        if (model)
            o.gamma_acoustic_radius = 2;
        const PhononPdos1D p = phonon_pdos(rot.grid(), omega, o);
        const PhononDos1D d = phonon_dos(rot.grid(), omega, o);
        double worst = 0.0;
        for (Index w = 0; w < omega.size(); ++w) {
            EXPECT_NEAR(p.pdos.col(w).sum(), d.dos.col(w).sum(),
                        1e-10 * d.dos.col(w).sum());
            // exact: per band, the crossing at s = W / k on both sides
            double want[2] = {0.0, 0.0};
            const double Wq = omega[w] * omega[w];
            for (int b = 0; b < 2; ++b) {
                const double k = b ? 3.0 : 1.0, s = Wq / k;
                const double u =
                    std::acos(1.0 - s / 2.0) / (2.0 * M_PI);
                const double dW =
                    k * 4.0 * M_PI * std::sin(2.0 * M_PI * u);
                const double c = std::cos(Rotating::phi(u)),
                             sn = std::sin(Rotating::phi(u));
                const double share[2] = {b ? sn * sn : c * c,
                                         b ? c * c : sn * sn};
                for (int a = 0; a < 2; ++a)
                    want[a] += 2.0 * omega[w] * 2.0 * share[a] / dW;
            }
            for (int a = 0; a < 2; ++a)
                worst = std::max(
                    worst, std::abs(p.pdos(a, w) / want[a] - 1.0));
        }
        fmt::print(
            "degenerate acoustic bands at Gamma ({}): pdos within "
            "{:.2e}\n",
            model ? "with the model" : "plain", worst);
        EXPECT_LT(worst, 5e-3);
    }
}

TEST(Projected1D, CInterface)
{
    const Chain chain(16);
    const Index n = chain.n;
    const tsrls_phonon_grid_1d grid{
        {2, n, chain.W.data(), {n, 1}, chain.dW.data(), {n, 1}},
        reinterpret_cast<const double*>(chain.U.data()),
        {4, 2, 1},
        nullptr,
        {},
        0.0};
    Eigen::VectorXd W(2);
    W << 0.5, 2.5;
    tsrls_phonon_result* r = nullptr;
    // pdos
    ASSERT_EQ(tsrls_phonon_pdos_1d(&grid, W.data(), 2, nullptr, &r),
              TSRLS_OK)
        << tsrls_last_error();
    std::vector<double> pdos(4);
    ASSERT_EQ(tsrls_phonon_result_pdos(r, pdos.data()), TSRLS_OK);
    const PhononPdos1D p = phonon_pdos(chain.grid(), W);
    for (int a = 0; a < 2; ++a)
        for (int w = 0; w < 2; ++w)
            EXPECT_DOUBLE_EQ(pdos[a * 2 + w], p.pdos(a, w));
    tsrls_phonon_result_free(r);
    // the supercell's matrices
    ASSERT_EQ(tsrls_phonon_greens_matrix_1d(&grid, W.data(), 2, 2,
                                            nullptr, &r),
              TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_phonon_result_matrix_dim(r), 4);
    std::vector<double> pv(2 * 2 * 16), de(2 * 2 * 16);
    ASSERT_EQ(
        tsrls_phonon_result_greens_matrix(r, pv.data(), de.data()),
        TSRLS_OK);
    const PhononGreensMatrix1D gm =
        phonon_greens_matrix(chain.grid(), W, 2);
    for (int w = 0; w < 2; ++w)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                const std::size_t k = 2 * ((w * 4 + i) * 4 + j);
                EXPECT_DOUBLE_EQ(pv[k], gm.gamma_pv[w](i, j).real());
                EXPECT_DOUBLE_EQ(de[k + 1],
                                 gm.gamma_delta[w](i, j).imag());
            }
    tsrls_phonon_result_free(r);
    // the delta weights
    ASSERT_EQ(
        tsrls_phonon_delta_weights_1d(&grid, W.data(), 2, nullptr, &r),
        TSRLS_OK)
        << tsrls_last_error();
    const PhononDeltaWeights1D dw =
        phonon_delta_weights(chain.grid(), W);
    const int64_t ne = tsrls_phonon_result_n_delta_weights(r);
    ASSERT_EQ(ne, int64_t(dw.value.size()));
    std::vector<int64_t> start(3), node(ne), row(ne), col(ne);
    std::vector<double> value(2 * ne);
    ASSERT_EQ(tsrls_phonon_result_delta_weights(
                  r, start.data(), node.data(), row.data(), col.data(),
                  value.data()),
              TSRLS_OK);
    EXPECT_EQ(start[2], ne);
    for (int64_t e = 0; e < ne; ++e) {
        EXPECT_EQ(node[e], dw.node[e]);
        EXPECT_DOUBLE_EQ(value[2 * e], dw.value[e].real());
    }
    EXPECT_EQ(tsrls_phonon_result_pdos(r, pdos.data()),
              TSRLS_INVALID_INPUT);
    tsrls_phonon_result_free(r);
}

TEST(Projected1D, Errors)
{
    const Chain chain(16);
    PhononGrid1D grid = chain.grid();
    grid.eigenvectors.reset();
    Eigen::VectorXd W(1);
    W << 1.5;
    EXPECT_THROW(phonon_pdos(grid, W), InvalidInput);
    EXPECT_THROW(phonon_greens_matrix(chain.grid(), W, 0),
                 InvalidInput);
    const PhononGreensMatrix1D gm =
        phonon_greens_matrix(chain.grid(), W, 6);
    EXPECT_FALSE(gm.warnings.empty()); // beyond N / 4
}

TEST(Projected1D, Progress)
{
    // the stages of every chunk in order, the fraction never decreasing,
    // the results unchanged (up to rounding); an exception from the
    // callback stops the computation
    const Chain chain(16);
    Eigen::VectorXd W(3);
    W << 0.5, 1.5, 2.5;
    PhononOptions o;
    o.projected_memory_mb = 1e-3; // one energy per chunk
    const auto want = phonon_greens_matrix(chain.grid(), W, 2, o);
    test_fixtures::ProgressLog log;
    o.progress = log.callback();
    o.progress_interval = 0.0;
    const auto got = phonon_greens_matrix(chain.grid(), W, 2, o);
    for (Index w = 0; w < W.size(); ++w)
        for (const auto& [a, b] :
             {std::pair(&got.gamma_pv[w], &want.gamma_pv[w]),
              std::pair(&got.gamma_delta[w], &want.gamma_delta[w])})
            EXPECT_LE((*a - *b).cwiseAbs().maxCoeff(),
                      1e-12 * b->cwiseAbs().maxCoeff());
    EXPECT_EQ(log.stages, test_fixtures::ProgressLog::low_dim(3));
    EXPECT_TRUE(log.monotone);
    EXPECT_EQ(log.last, 1.0);
    struct Stop
    {
    };
    // (one energy per chunk: at the latest, at the start of the second
    // chunk's weights, whichever threads got the first)
    o.projected_memory_mb = 1e-4;
    o.progress = [](const PhononProgress& p) {
        if (std::string(p.stage) == "weights" && p.fraction > 0.0)
            throw Stop{};
    };
    EXPECT_THROW(phonon_pdos(chain.grid(), W, o), Stop);
}
