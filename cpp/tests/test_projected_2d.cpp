// Projected quantities in two dimensions: the in-plane modes of a square
// lattice (unit mass) with springs kx, ky to the nearest neighbors along
// x, y and k2 to the diagonal ones,
//   D_xx = 2 kx (1 - cos qx) + 2 k2 (1 - cos qx cos qy),
//   D_yy = 2 ky (1 - cos qy) + 2 k2 (1 - cos qx cos qy),
//   D_xy = 2 k2 sin qx sin qy,                    (qx, qy) = 2 pi (u1, u2):
// two acoustic bands, degenerate at Gamma, with polarizations that depend
// on the direction of q. With kx = ky = 2 k2 the lattice is elastically
// isotropic at long wavelengths (C11 - C12 = 2 C66), like graphene's or
// MoS2's in-plane modes. The projected DOS adds up to the DOS and the
// trace of Gamma is the bands' G; the supercell's Gamma^PV off the bands
// agrees with the integrals of the exact D; and the low-frequency projected
// DOS (where the polarizations' limit at Gamma matters) agrees with an
// exact ray-by-ray integration with the acoustic model. With ky = 2 kx
// (strongly anisotropic) the per-band model cannot follow the branches'
// angular dependence; the joint models of the acoustic bands can, and are
// checked against a ray-by-ray integration of the exact bands.
#include "acoustic_2d.hpp"
#include "progress_log.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/core.h>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <string>
#include <utility>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

constexpr double KX = 1.0, K2 = 0.5;
// the y spring: KX (isotropic at long wavelengths) unless a test changes it
// for its duration (SpringKY)
double KY = 1.0;
struct SpringKY
{
    explicit SpringKY(double ky)
    {
        KY = ky;
    }
    ~SpringKY()
    {
        KY = 1.0;
    }
};

Eigen::Matrix2d D(double u1, double u2)
{
    const double x = 2.0 * pi * u1, y = 2.0 * pi * u2;
    const double c = 1.0 - std::cos(x) * std::cos(y);
    Eigen::Matrix2d d;
    d << 2.0 * KX * (1.0 - std::cos(x)) + 2.0 * K2 * c,
        2.0 * K2 * std::sin(x) * std::sin(y),
        2.0 * K2 * std::sin(x) * std::sin(y),
        2.0 * KY * (1.0 - std::cos(y)) + 2.0 * K2 * c;
    return d;
}

// dD/du_a
Eigen::Matrix2d dD(double u1, double u2, int a)
{
    const double x = 2.0 * pi * u1, y = 2.0 * pi * u2, t = 2.0 * pi;
    Eigen::Matrix2d d;
    if (a == 0) {
        const double dc = std::sin(x) * std::cos(y);
        d << t * (2.0 * KX * std::sin(x) + 2.0 * K2 * dc),
            t * 2.0 * K2 * std::cos(x) * std::sin(y),
            t * 2.0 * K2 * std::cos(x) * std::sin(y), t * 2.0 * K2 * dc;
    }
    else {
        const double dc = std::cos(x) * std::sin(y);
        d << t * 2.0 * K2 * dc,
            t * 2.0 * K2 * std::sin(x) * std::cos(y),
            t * 2.0 * K2 * std::sin(x) * std::cos(y),
            t * (2.0 * KY * std::sin(y) + 2.0 * K2 * dc);
    }
    return d;
}

struct Lattice
{
    Index n;
    std::vector<double> W, dW;           // (2, n, n), (2, n, n, 2)
    std::vector<std::complex<double>> U; // (n, n, 2, 2)
    explicit Lattice(Index n_)
        : n(n_), W(2 * n_ * n_), dW(4 * n_ * n_), U(4 * n_ * n_)
    {
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                const double u1 = double(i) / double(n),
                             u2 = double(j) / double(n);
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(
                    D(u1, u2));
                const Eigen::Matrix2d V = es.eigenvectors();
                for (int b = 0; b < 2; ++b) {
                    const Index k = (b * n + i) * n + j;
                    W[k] = es.eigenvalues()[b];
                    for (int a = 0; a < 2; ++a)
                        dW[2 * k + a] =
                            V.col(b).dot(dD(u1, u2, a) * V.col(b));
                    for (int c = 0; c < 2; ++c)
                        U[((i * n + j) * 2 + c) * 2 + b] = V(c, b);
                }
            }
    }
    PhononGrid2D grid() const
    {
        return {BandGrid2D(StridedView<const double, 3>::row_major(
                               W.data(), {2, n, n}),
                           StridedView<const double, 4>::row_major(
                               dW.data(), {2, n, n, 2})),
                StridedView<const std::complex<double>, 4>::row_major(
                    U.data(), {n, n, 2, 2}),
                std::nullopt,
                {0.0, 0.0}};
    }
};

// int e^{2 pi i u.R} (E - D(u))^-1 d^2u by the midpoint rule (E off the
// bands: spectrally accurate)
Eigen::Matrix2cd pv_reference(double E, int R1, int R2)
{
    const int m = 400;
    Eigen::Matrix2cd s = Eigen::Matrix2cd::Zero();
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            const double u1 = (i + 0.5) / m, u2 = (j + 0.5) / m;
            s += std::polar(1.0, 2.0 * pi * (u1 * R1 + u2 * R2)) *
                 (E * Eigen::Matrix2d::Identity() - D(u1, u2))
                     .inverse()
                     .cast<std::complex<double>>();
        }
    return s / double(m * m);
}

// The projected DOS at small omega, ray by ray from Gamma: per direction,
// each band's crossing W_b = omega^2 (bisection), |e_ab|^2 rho / |dW/drho|
std::array<double, 2> pdos_reference(double omega)
{
    const int n_phi = 4096;
    std::array<double, 2> out{0.0, 0.0};
    const double W = omega * omega;
    for (int k = 0; k < n_phi; ++k) {
        const double phi = 2.0 * pi * (k + 0.5) / n_phi;
        const double c = std::cos(phi), s = std::sin(phi);
        for (int b = 0; b < 2; ++b) {
            auto band = [&](double rho) {
                return Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(
                           D(rho * c, rho * s))
                    .eigenvalues()[b];
            };
            double lo = 0.0, hi = 0.2;
            for (int it = 0; it < 100; ++it) {
                const double mid = 0.5 * (lo + hi);
                (band(mid) < W ? lo : hi) = mid;
            }
            const double rho = 0.5 * (lo + hi);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(
                D(rho * c, rho * s));
            const Eigen::Vector2d v = es.eigenvectors().col(b);
            const double dW = v.dot((c * dD(rho * c, rho * s, 0) +
                                     s * dD(rho * c, rho * s, 1)) *
                                    v);
            for (int a = 0; a < 2; ++a)
                out[a] += 2.0 * omega * v[a] * v[a] * rho /
                          std::abs(dW) * (2.0 * pi / n_phi);
        }
    }
    return out;
}

} // namespace

TEST(Projected2D, SumRules)
{
    const Lattice lat(16);
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    Eigen::VectorXd omega(3);
    omega << 0.2, 1.5, 2.5;
    const PhononPdos2D p = phonon_pdos(lat.grid(), omega, o);
    const PhononDos2D d = phonon_dos(lat.grid(), omega, o);
    ASSERT_EQ(p.pdos.rows(), 2);
    for (Index w = 0; w < omega.size(); ++w)
        EXPECT_NEAR(p.pdos.col(w).sum(), d.dos.col(w).sum(),
                    1e-9 * d.dos.col(w).sum())
            << omega[w];
    Eigen::VectorXd W(4);
    W << -1.0, 0.04, 2.25, 20.0;
    const PhononGreens2D g = phonon_greens(lat.grid(), W, o);
    const PhononDeltaWeights2D dw =
        phonon_delta_weights(lat.grid(), W, o);
    for (Index w = 0; w < W.size(); ++w) {
        EXPECT_NEAR(dw.pv[w].trace().real(), g.re_g.col(w).sum(),
                    1e-9 * (1.0 + std::abs(g.re_g.col(w).sum())))
            << W[w];
        EXPECT_NEAR(-pi * dw.delta[w].trace().real(),
                    g.im_g.col(w).sum(),
                    1e-9 * (1.0 + std::abs(g.im_g.col(w).sum())))
            << W[w];
        Eigen::Matrix2cd G = Eigen::Matrix2cd::Zero();
        for (Index e = dw.start[w]; e < dw.start[w + 1]; ++e) {
            Eigen::Vector2cd v;
            for (int a = 0; a < 2; ++a)
                v[a] = lat.U[(dw.node[e] * 2 + a) * 2 + dw.row[e]];
            G += dw.value[e] * v * v.adjoint();
        }
        EXPECT_LT((G - dw.delta[w]).norm(), 1e-12 * (1.0 + G.norm()));
    }
}

TEST(Projected2D, SupercellAgainstTheExactDynamicalMatrix)
{
    Eigen::VectorXd W(2);
    W << -1.0, 20.0; // below and above the bands (at most 6)
    double previous = 0.0;
    for (Index n : {12, 24}) {
        const Lattice lat(n);
        PhononOptions o;
        o.gamma_acoustic_radius = 2;
        const PhononGreensMatrix2D gm =
            phonon_greens_matrix(lat.grid(), W, {2, 2}, o);
        ASSERT_EQ(gm.pv[0].rows(), 8);
        double err = 0.0;
        for (Index w = 0; w < W.size(); ++w) {
            EXPECT_LT((gm.pv[w] - gm.pv[w].adjoint()).norm(), 1e-12);
            // cells in C order: (0, 0), (0, 1), (1, 0), (1, 1)
            for (int c = 0; c < 4; ++c) {
                const int R1 = c / 2, R2 = c % 2;
                const Eigen::Matrix2cd got =
                    gm.pv[w].block(2 * c, 0, 2, 2);
                err = std::max(
                    err, (got - pv_reference(W[w], R1, R2)).norm() /
                             pv_reference(W[w], 0, 0).norm());
            }
        }
        fmt::print("{} x {}: Gamma^PV off the bands within {:.2e} "
                   "(relative)\n",
                   n, n, err);
        EXPECT_LT(err, n == 12 ? 1e-2 : 3e-3);
        if (previous > 0.0)
            EXPECT_LT(err, 0.4 * previous); // second order
        previous = err;
    }
}

namespace
{

// The largest relative errors of the low-frequency projected DOS and of
// its total (the DOS) on 24 x 24 nodes, against the ray-by-ray reference.
std::array<double, 2> low_frequency_errors(bool model)
{
    const Lattice lat(24);
    Eigen::VectorXd omega(2);
    omega << 0.1, 0.3;
    PhononOptions o;
    if (model)
        o.gamma_acoustic_radius = 2;
    const PhononPdos2D p = phonon_pdos(lat.grid(), omega, o);
    std::array<double, 2> worst{0.0, 0.0};
    for (Index w = 0; w < omega.size(); ++w) {
        const auto want = pdos_reference(omega[w]);
        for (int a = 0; a < 2; ++a)
            worst[0] = std::max(worst[0],
                                std::abs(p.pdos(a, w) / want[a] - 1.0));
        worst[1] = std::max(
            worst[1],
            std::abs(p.pdos.col(w).sum() / (want[0] + want[1]) - 1.0));
    }
    return worst;
}

} // namespace

TEST(Projected2D, AcousticPolarizationsAtGamma)
{
    for (bool model : {false, true}) {
        const auto e = low_frequency_errors(model);
        fmt::print(
            "in-plane acoustic pdos at low frequency ({}): within "
            "{:.2e} (the DOS within {:.2e})\n",
            model ? "with the model" : "plain", e[0], e[1]);
        if (model) {
            EXPECT_LT(e[0], 5e-3);
            EXPECT_LT(e[1], 5e-3);
        }
    }
}

// The joint models of the acoustic bands (acoustic_2d.hpp) on the strongly
// anisotropic lattice: N and g of the two acoustic bands at low W against
// a ray-by-ray integration of the exact bands, and the velocity tensor
// (00, 11, 01) of int (dW/du_a)(dW/du_b) delta(W - W_b) likewise.
TEST(Acoustic2D, JointModelsOnTheAnisotropicLattice)
{
    const SpringKY anisotropic(2.0);
    const Lattice lat(24);
    const PhononGrid2D grid = lat.grid();
    for (double W : {0.01, 0.09}) {
        // reference: per direction and band, the crossing rho, N += rho^2/2
        // and g += rho / |dW/drho| (d^2u = rho drho dphi)
        double n_ref = 0.0, g_ref = 0.0, t_ref[3] = {0.0, 0.0, 0.0};
        const int n_phi = 4096;
        for (int k = 0; k < n_phi; ++k) {
            const double phi = 2.0 * pi * (k + 0.5) / n_phi;
            const double c = std::cos(phi), s = std::sin(phi);
            for (int b = 0; b < 2; ++b) {
                auto band = [&](double rho) {
                    return Eigen::SelfAdjointEigenSolver<
                               Eigen::Matrix2d>(D(rho * c, rho * s))
                        .eigenvalues()[b];
                };
                double lo = 0.0, hi = 0.25;
                for (int it = 0; it < 100; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    (band(mid) < W ? lo : hi) = mid;
                }
                const double rho = 0.5 * (lo + hi), h = 1e-6;
                const double dW =
                    (band(rho + h) - band(rho - h)) / (2 * h);
                n_ref += 0.5 * rho * rho * (2.0 * pi / n_phi);
                g_ref += rho / std::abs(dW) * (2.0 * pi / n_phi);
                // the band's gradient at the crossing
                auto at = [&](double x, double y) {
                    return Eigen::SelfAdjointEigenSolver<
                               Eigen::Matrix2d>(D(x, y))
                        .eigenvalues()[b];
                };
                const double x = rho * c, y = rho * s;
                const double gx = (at(x + h, y) - at(x - h, y)) /
                                  (2 * h),
                             gy = (at(x, y + h) - at(x, y - h)) /
                                  (2 * h);
                const double wgt =
                    rho / std::abs(dW) * (2.0 * pi / n_phi);
                t_ref[0] += wgt * gx * gx;
                t_ref[1] += wgt * gy * gy;
                t_ref[2] += wgt * gx * gy;
            }
        }
        for (bool block : {false, true}) {
            const acoustic2d::Model mo =
                block ? acoustic2d::fit_block(grid, {0, 1}, 0, 0, 2, {})
                      : acoustic2d::fit_invariants(grid.bands, {0, 1},
                                                   0, 0, 2, {});
            const acoustic2d::Sums s =
                acoustic2d::integrals(mo, W, true);
            fmt::print("W {}: {}: N {:.2e}, g {:.2e} (misfit {:.1e})\n",
                       W, block ? "block" : "invariants",
                       s.n / n_ref - 1.0, s.g / g_ref - 1.0, mo.misfit);
            EXPECT_LT(std::abs(s.n / n_ref - 1.0), 5e-3);
            EXPECT_LT(std::abs(s.g / g_ref - 1.0), 5e-3);
            // the velocities from the same points as the DOS path's g
            const acoustic2d::Sums v =
                acoustic2d::integrals(mo, W, false, true);
            const acoustic2d::Sums d =
                acoustic2d::integrals(mo, W, false);
            EXPECT_NEAR(v.g, d.g, 1e-12 * d.g);
            const double scale = std::max(t_ref[0], t_ref[1]);
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(v.t[k], t_ref[k], 5e-3 * scale)
                    << (block ? "block" : "invariants") << ", W " << W
                    << ", component " << k;
        }
    }
}

// Strongly anisotropic in-plane acoustic branches, whose eigenvalues are
// not polynomial one by one (and whose polarizations' limit at Gamma
// depends on the direction): the acoustic block follows them.
TEST(Projected2D, AnisotropicAcousticBranches)
{
    const SpringKY anisotropic(2.0);
    for (bool model : {false, true}) {
        const auto e = low_frequency_errors(model);
        fmt::print(
            "anisotropic in-plane acoustic pdos at low frequency "
            "({}): within {:.2e} (the DOS within {:.2e})\n",
            model ? "with the block" : "plain", e[0], e[1]);
        if (model) {
            EXPECT_LT(e[0], 1e-4);
            EXPECT_LT(e[1], 1e-4);
        }
    }
}

TEST(Projected2D, CInterface)
{
    const Lattice lat(8);
    const Index n = lat.n;
    const tsrls_phonon_grid_2d grid{
        {2,
         {n, n},
         lat.W.data(),
         {n * n, n, 1},
         lat.dW.data(),
         {2 * n * n, 2 * n, 2, 1}},
        reinterpret_cast<const double*>(lat.U.data()),
        {4 * n, 4, 2, 1},
        nullptr,
        {},
        {0.0, 0.0}};
    Eigen::VectorXd W(2);
    W << 0.5, 20.0;
    tsrls_phonon_options o;
    tsrls_phonon_options_default(&o);
    o.gamma_acoustic_radius = 1;
    PhononOptions po;
    po.gamma_acoustic_radius = 1;
    tsrls_phonon_result* r = nullptr;
    ASSERT_EQ(tsrls_phonon_pdos_2d(&grid, W.data(), 2, &o, &r),
              TSRLS_OK)
        << tsrls_last_error();
    std::vector<double> pdos(4);
    ASSERT_EQ(tsrls_phonon_result_pdos(r, pdos.data()), TSRLS_OK);
    const PhononPdos2D p = phonon_pdos(lat.grid(), W, po);
    for (int a = 0; a < 2; ++a)
        for (int w = 0; w < 2; ++w)
            EXPECT_DOUBLE_EQ(pdos[a * 2 + w], p.pdos(a, w));
    tsrls_phonon_result_free(r);
    const int supercell[2] = {2, 1};
    ASSERT_EQ(tsrls_phonon_greens_matrix_2d(&grid, W.data(), 2,
                                            supercell, &o, &r),
              TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_phonon_result_matrix_dim(r), 4);
    std::vector<double> pv(2 * 2 * 16);
    ASSERT_EQ(tsrls_phonon_result_greens_matrix(r, pv.data(), nullptr),
              TSRLS_OK);
    const PhononGreensMatrix2D gm =
        phonon_greens_matrix(lat.grid(), W, {2, 1}, po);
    for (int w = 0; w < 2; ++w)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                EXPECT_DOUBLE_EQ(pv[2 * ((w * 4 + i) * 4 + j)],
                                 gm.pv[w](i, j).real());
    tsrls_phonon_result_free(r);
    ASSERT_EQ(tsrls_phonon_delta_weights_2d(&grid, W.data(), 2, &o, &r),
              TSRLS_OK)
        << tsrls_last_error();
    const PhononDeltaWeights2D dw =
        phonon_delta_weights(lat.grid(), W, po);
    EXPECT_EQ(tsrls_phonon_result_n_delta_weights(r),
              int64_t(dw.value.size()));
    EXPECT_EQ(tsrls_phonon_result_matrix_dim(r), 2);
    tsrls_phonon_result_free(r);
}

TEST(Projected2D, Errors)
{
    const Lattice lat(12);
    PhononGrid2D grid = lat.grid();
    grid.eigenvectors.reset();
    Eigen::VectorXd W(1);
    W << 1.0;
    EXPECT_THROW(phonon_pdos(grid, W), InvalidInput);
    EXPECT_THROW(phonon_greens_matrix(lat.grid(), W, {1, 0}),
                 InvalidInput);
    const PhononGreensMatrix2D gm =
        phonon_greens_matrix(lat.grid(), W, {5, 1});
    EXPECT_FALSE(gm.warnings.empty()); // beyond N / 4
}

TEST(Projected2D, Progress)
{
    // the stages of every chunk in order, the fraction never decreasing,
    // the results unchanged (up to rounding); an exception from the
    // callback stops the computation
    const Lattice lat(12);
    Eigen::VectorXd W(3);
    W << 1.0, 3.0, 5.0;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    o.projected_memory_mb = 0.02; // one energy per chunk
    const auto want = phonon_greens_matrix(lat.grid(), W, {2, 2}, o);
    test_fixtures::ProgressLog log;
    o.progress = log.callback();
    o.progress_interval = 0.0;
    const auto got = phonon_greens_matrix(lat.grid(), W, {2, 2}, o);
    for (Index w = 0; w < W.size(); ++w)
        for (const auto& [a, b] :
             {std::pair(&got.pv[w], &want.pv[w]),
              std::pair(&got.delta[w], &want.delta[w])})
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
    EXPECT_THROW(phonon_pdos(lat.grid(), W, o), Stop);
}
