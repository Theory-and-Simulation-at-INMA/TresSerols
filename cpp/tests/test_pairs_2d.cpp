// Touching pairs in two dimensions: three bands of
//   D(u) = O diag(H(u), W3(u)) O^T,
//   H = W0 + (c/2) (s1 sigma_z + s2 sigma_x),   s_a = sin(2 pi u_a),
//   W3 = 8 + cos(2 pi u1) / 2,
// O a fixed rotation. Bands 0 and 1, W0 -+ (c/2) sqrt(s1^2 + s2^2), meet
// in Dirac cones at (0, 0), (0, 1/2), (1/2, 0) and (1/2, 1/2), where each
// band has a conical kink that a bicubic patch cannot follow; the pair's
// block H is smooth there. The pair's count N(W) is known in closed form
// along u2: the fraction of u2 with sin^2(2 pi u2) > a is 1 - (2/pi)
// asin(sqrt(a)) for 0 < a < 1.
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/core.h>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <string>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

constexpr double W0 = 4.0, C = 2.0;

Eigen::Matrix3d rotation()
{
    return (Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()))
        .toRotationMatrix();
}

// D and dD/du_a (a = 0, 1) at u, or D itself (a = -1)
Eigen::Matrix3d D(double u1, double u2, int a = -1)
{
    const double t = 2.0 * pi, x = t * u1, y = t * u2;
    Eigen::Matrix3d B = Eigen::Matrix3d::Zero();
    if (a < 0) {
        B(0, 0) = W0 + 0.5 * C * std::sin(x);
        B(1, 1) = W0 - 0.5 * C * std::sin(x);
        B(0, 1) = B(1, 0) = 0.5 * C * std::sin(y);
        B(2, 2) = 8.0 + 0.5 * std::cos(x);
    }
    else if (a == 0) {
        B(0, 0) = 0.5 * C * t * std::cos(x);
        B(1, 1) = -B(0, 0);
        B(2, 2) = -0.5 * t * std::sin(x);
    }
    else
        B(0, 1) = B(1, 0) = 0.5 * C * t * std::cos(y);
    const Eigen::Matrix3d O = rotation();
    return O * B * O.transpose();
}

struct Grid
{
    Index n;
    std::vector<double> W, dW; // (3, n, n), (3, n, n, 2)
    std::vector<std::complex<double>> U,
        V; // (n, n, 3, 3), (n, n, 2, 3, 3)
    explicit Grid(Index n_)
        : n(n_),
          W(3 * n_ * n_),
          dW(6 * n_ * n_),
          U(9 * n_ * n_),
          V(18 * n_ * n_)
    {
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                const double u1 = double(i) / double(n),
                             u2 = double(j) / double(n);
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(
                    D(u1, u2));
                const Eigen::Matrix3d E = es.eigenvectors();
                for (int a = 0; a < 2; ++a) {
                    const Eigen::Matrix3d M =
                        E.transpose() * D(u1, u2, a) * E;
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            V[(((i * n + j) * 2 + a) * 3 + r) * 3 + c] =
                                M(r, c);
                    for (int b = 0; b < 3; ++b)
                        dW[2 * ((b * n + i) * n + j) + a] = M(b, b);
                }
                for (int b = 0; b < 3; ++b) {
                    W[(b * n + i) * n + j] = es.eigenvalues()[b];
                    for (int c = 0; c < 3; ++c)
                        U[((i * n + j) * 3 + c) * 3 + b] = E(c, b);
                }
            }
    }
    PhononGrid2D grid(bool vectors, bool velocities) const
    {
        PhononGrid2D g{
            BandGrid2D(StridedView<const double, 3>::row_major(
                           W.data(), {3, n, n}),
                       StridedView<const double, 4>::row_major(
                           dW.data(), {3, n, n, 2})),
            std::nullopt,
            std::nullopt,
            {0.0, 0.0}};
        if (vectors)
            g.eigenvectors =
                StridedView<const std::complex<double>, 4>::row_major(
                    U.data(), {n, n, 3, 3});
        if (velocities)
            g.velocities =
                StridedView<const std::complex<double>, 5>::row_major(
                    V.data(), {n, n, 2, 3, 3});
        return g;
    }
};

// the area where sqrt(s1^2 + s2^2) > t
double outside(double t)
{
    const int m = 200000;
    double s = 0.0;
    for (int k = 0; k < m; ++k) {
        const double a =
            t * t - std::pow(std::sin(2.0 * pi * (k + 0.5) / m), 2);
        s +=
            a <= 0.0
                ? 1.0
                : (a >= 1.0 ? 0.0
                            : 1.0 - 2.0 / pi * std::asin(std::sqrt(a)));
    }
    return s / m;
}

// the pair's count below W (both bands, up to 2)
double pair_N(double W)
{
    const double t = 2.0 * std::abs(W - W0) / C;
    return W < W0 ? outside(t) : 2.0 - outside(t);
}

bool has(const std::vector<std::string>& lines, const std::string& text)
{
    for (const std::string& l : lines)
        if (l.find(text) != std::string::npos)
            return true;
    return false;
}

// the pair's total: the channels {0}, {0, 1} (its squares) and {1}
double pair_total(const BandArray& a, Index w)
{
    return a(0, w) + a(1, w) + a(2, w);
}

} // namespace

TEST(Pairs2D, DiracConesThroughThePairsBlock)
{
    Eigen::VectorXd W(7);
    W << 2.7, 3.2, 3.8, 3.99, 4.01, 4.5, 5.3;
    const Eigen::VectorXd omega = W.cwiseSqrt();
    PhononOptions o;
    for (Index n : {24, 25}) {
        const Grid grid(n);
        for (bool velocities : {true, false}) {
            const PhononDos2D d =
                phonon_dos(grid.grid(true, velocities), omega, o);
            ASSERT_EQ(d.channels.size(), 4u) << d.summary();
            EXPECT_EQ(d.channels[1], (Channel{0, 1}));
            ASSERT_EQ(d.pair_squares.count({0, 1}), 1u);
            EXPECT_GT(d.pair_squares.at({0, 1}), 0);
            EXPECT_TRUE(d.warnings.empty()) << d.summary();
            const PhononDos2D plain =
                phonon_dos(grid.grid(false, false), omega, o);
            ASSERT_EQ(plain.channels.size(), 3u);
            EXPECT_TRUE(has(plain.notes, "touch")) << plain.summary();
            double worst = 0.0, worst_plain = 0.0, worst_g = 0.0;
            for (Index w = 0; w < W.size(); ++w) {
                const double exact = pair_N(W[w]);
                worst = std::max(worst,
                                 std::abs(pair_total(d.N, w) - exact));
                worst_plain = std::max(
                    worst_plain,
                    std::abs(plain.N(0, w) + plain.N(1, w) - exact));
                // g(omega) = 2 omega dN/dW
                const double h = 1e-4,
                             g = 2.0 * omega[w] *
                                 (pair_N(W[w] + h) - pair_N(W[w] - h)) /
                                 (2.0 * h);
                worst_g = std::max(worst_g,
                                   std::abs(pair_total(d.dos, w) - g));
            }
            fmt::print(
                "{}^2 nodes ({}): largest error in the pair's N "
                "{:.2e} through the block, {:.2e} per band; in its "
                "DOS {:.2e}\n",
                n, velocities ? "velocity matrices" : "differences",
                worst, worst_plain, worst_g);
            EXPECT_LT(worst, 2e-4);
            EXPECT_LT(worst, 0.2 * worst_plain);
            EXPECT_LT(worst_g, 2e-2);
        }
    }
}

TEST(Pairs2D, GreensAndProjectedSumRules)
{
    const Grid grid(16);
    const PhononGrid2D g = grid.grid(true, true);
    PhononOptions o;
    Eigen::VectorXd W(4);
    W << 1.0, 3.3, 4.05, 6.0;
    const PhononGreens2D greens = phonon_greens(g, W, o);
    const PhononDos2D d = phonon_dos(g, W.cwiseSqrt(), o);
    const PhononPdos2D p = phonon_pdos(g, W.cwiseSqrt(), o);
    const PhononDeltaWeights2D dw = phonon_delta_weights(g, W, o);
    ASSERT_EQ(greens.channels.size(), 4u);
    ASSERT_EQ(p.channels.size(), 4u);
    for (Index w = 0; w < W.size(); ++w) {
        // Im G = -pi g_W, g(omega) = 2 omega g_W (to the per-band
        // engine's tolerance: its two paths subdivide differently)
        for (Index c = 0; c < 4; ++c)
            EXPECT_NEAR(-greens.im_g(c, w) / pi * 2.0 * std::sqrt(W[w]),
                        d.dos(c, w), 1e-5 * (1.0 + d.dos(c, w)));
        EXPECT_NEAR(p.pdos.col(w).sum(), d.dos.col(w).sum(),
                    1e-9 * (1.0 + d.dos.col(w).sum()))
            << W[w];
        EXPECT_NEAR(dw.pv[w].trace().real(), greens.re_g.col(w).sum(),
                    1e-9 * (1.0 + std::abs(greens.re_g.col(w).sum())))
            << W[w];
        EXPECT_NEAR(-pi * dw.delta[w].trace().real(),
                    greens.im_g.col(w).sum(),
                    1e-9 * (1.0 + std::abs(greens.im_g.col(w).sum())))
            << W[w];
        // the sparse weights rebuild Gamma_delta, the pairs' off-diagonal
        // entries included
        Eigen::Matrix3cd G = Eigen::Matrix3cd::Zero();
        bool off_diagonal = false;
        for (Index e = dw.start[w]; e < dw.start[w + 1]; ++e) {
            Eigen::Vector3cd vr, vc;
            for (int a = 0; a < 3; ++a) {
                vr[a] = grid.U[(dw.node[e] * 3 + a) * 3 + dw.row[e]];
                vc[a] = grid.U[(dw.node[e] * 3 + a) * 3 + dw.col[e]];
            }
            G += dw.value[e] * vr * vc.adjoint();
            off_diagonal = off_diagonal || dw.row[e] != dw.col[e];
        }
        EXPECT_LT((G - dw.delta[w]).norm(), 1e-12 * (1.0 + G.norm()));
        // (the pairs' squares, within a cell of the cones, meet the
        // isocontour only close to W0)
        if (std::abs(W[w] - W0) < 0.2)
            EXPECT_TRUE(off_diagonal) << W[w];
    }
}

TEST(Pairs2D, GreensMatrixAgainstTheExactDynamicalMatrix)
{
    // off the bands, Gamma^PV of a 2 x 1 supercell from the midpoint rule
    // on D itself
    const Grid grid(24);
    PhononOptions o;
    Eigen::VectorXd W(2);
    W << 1.0, 6.5;
    const PhononGreensMatrix2D gm =
        phonon_greens_matrix(grid.grid(true, true), W, {2, 1}, o);
    ASSERT_EQ(gm.pv[0].rows(), 6);
    for (Index w = 0; w < W.size(); ++w) {
        const int m = 300;
        // the blocks (c, 0) = int e^{2 pi i u1 c} (W - D)^-1
        Eigen::Matrix3cd same = Eigen::Matrix3cd::Zero(),
                         next = Eigen::Matrix3cd::Zero();
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                const double u1 = (i + 0.5) / m, u2 = (j + 0.5) / m;
                const Eigen::Matrix3cd inv =
                    (W[w] * Eigen::Matrix3d::Identity() - D(u1, u2))
                        .inverse()
                        .cast<std::complex<double>>();
                same += inv;
                next += std::polar(1.0, 2.0 * pi * u1) * inv;
            }
        same /= double(m * m);
        next /= double(m * m);
        // (the eigenvector products bilinear between the nodes: second
        // order)
        const Eigen::MatrixXcd& G = gm.pv[w];
        const double e0 = (G.block(0, 0, 3, 3) - same).norm() /
                          same.norm(),
                     e1 = (G.block(3, 0, 3, 3) - next).norm() /
                          same.norm();
        fmt::print(
            "W = {}: Gamma^PV of the 2 x 1 supercell within {:.2e}, "
            "{:.2e} (relative)\n",
            W[w], e0, e1);
        EXPECT_LT(e0, 3e-3) << W[w];
        EXPECT_LT(e1, 3e-3) << W[w];
        EXPECT_LT(gm.delta[w].norm(), 1e-12) << W[w];
    }
}

TEST(Pairs2D, OptionsRestrictThePairs)
{
    const Grid grid(16);
    Eigen::VectorXd omega(1);
    omega << 2.0;
    PhononOptions o;
    o.allowed_pairs = std::set<BandPair>{{1, 2}};
    const PhononDos2D d = phonon_dos(grid.grid(true, true), omega, o);
    EXPECT_EQ(d.channels.size(), 3u);
    EXPECT_TRUE(d.pair_squares.empty());
    o.allowed_pairs.reset();
    o.alpha = 0.0;
    EXPECT_EQ(
        phonon_dos(grid.grid(true, true), omega, o).channels.size(),
        3u);
    // the pair's subspace turns fast next to a cone: an overlap of 1 is
    // never met
    o.alpha = 1.0;
    o.min_overlap = 1.0;
    const PhononDos2D r = phonon_dos(grid.grid(true, true), omega, o);
    EXPECT_TRUE(r.pair_squares.empty());
    EXPECT_TRUE(has(r.notes, "subspace turning")) << r.summary();
}
