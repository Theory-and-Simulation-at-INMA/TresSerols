#include "gamma.hpp"
#include "gamma_quadrature.hpp"

#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

Index count(const GridMask& m)
{
    return static_cast<Index>(std::count(m.begin(), m.end(), 1));
}

} // namespace

TEST(Gamma, NodeIsFoundOrRejected)
{
    const GridShape s(10, 8, 6);
    EXPECT_EQ(gamma::gamma_node(s, {0.0, 0.0, 0.0}),
              (std::array<Index, 3>{0, 0, 0}));
    // node (i, j, k) at i/N + offset: Gamma at -N offset (mod N)
    EXPECT_EQ(gamma::gamma_node(s, {0.1, -0.25, 0.5}),
              (std::array<Index, 3>{9, 2, 3}));
    EXPECT_THROW(gamma::gamma_node(s, {0.037, 0.0, 0.0}), InvalidInput);
}

TEST(Gamma, RegionSizes)
{
    const GridShape s(10, 10, 10);
    // Gamma on a node: (2r + 2)^3 cubes; inside a cube: (2r + 1)^3
    EXPECT_EQ(count(gamma::gamma_region(s, {0, 0, 0}, 0)), 8);
    EXPECT_EQ(count(gamma::gamma_region(s, {0, 0, 0}, 1)), 64);
    EXPECT_EQ(count(gamma::gamma_region(s, {0, 0, 0}, 2)), 216);
    EXPECT_EQ(count(gamma::gamma_region(s, {0.037, 0.037, 0.037}, 0)),
              1);
    EXPECT_EQ(count(gamma::gamma_region(s, {0.037, 0.037, 0.037}, 1)),
              27);
    EXPECT_THROW(gamma::gamma_region(s, {0, 0, 0}, -1), InvalidInput);
}

TEST(Gamma, BoxHasTheModelsCubes)
{
    const GridShape s(8, 8, 6);
    const GridMask box = gamma::box_cubes(s, {0, 0, 0});
    EXPECT_EQ(count(box), 64);
    EXPECT_TRUE(box[s.flat(0, 0, 0)] && box[s.flat(-2, -2, -2)] &&
                box[s.flat(1, 1, 1)]);
    EXPECT_FALSE(box[s.flat(2, 0, 0)]);
    EXPECT_THROW(gamma::box_cubes(GridShape(8, 8, 4), {0, 0, 0}),
                 InvalidInput);
}

TEST(Gamma, BoxFitIsAnchoredAtGamma)
{
    // the projected numerators' fit over the model's box: its constant term
    // is Gamma's own value (an operator that annihilates the translations
    // then gets no constant), and it reproduces polynomials of its degree
    const auto nodes = gamma::box_nodes(gamma::BOX);
    const auto mons = gamma_moment_monomials(4);
    const Eigen::MatrixXd L = gamma::box_fit_operator(gamma::BOX, 4);
    ASSERT_EQ(L.rows(), Index(mons.size()));
    ASSERT_EQ(L.cols(), Index(nodes.size()));
    for (std::size_t m = 0; m < nodes.size(); ++m) {
        const bool origin =
            nodes[m][0] == 0 && nodes[m][1] == 0 && nodes[m][2] == 0;
        EXPECT_EQ(L(0, Index(m)), origin ? 1.0 : 0.0);
    }
    for (std::size_t b = 0; b < mons.size(); ++b) {
        Eigen::VectorXd f(nodes.size());
        for (std::size_t m = 0; m < nodes.size(); ++m) {
            double v = 1.0;
            for (int a = 0; a < 3; ++a)
                v *= std::pow(double(nodes[m][a]), mons[b][a]);
            f[Index(m)] = v;
        }
        const Eigen::VectorXd c = L * f;
        for (std::size_t k = 0; k < mons.size(); ++k)
            EXPECT_NEAR(c[Index(k)], k == b ? 1.0 : 0.0, 1e-10);
    }
    // a pure |x|^6, beyond the fit's degree, gets no constant
    Eigen::VectorXd r6(nodes.size());
    for (std::size_t m = 0; m < nodes.size(); ++m) {
        double r2 = 0.0;
        for (int a = 0; a < 3; ++a)
            r2 += double(nodes[m][a] * nodes[m][a]);
        r6[Index(m)] = r2 * r2 * r2;
    }
    EXPECT_EQ((L * r6)[0], 0.0);
}

TEST(GammaQuadrature, ClosedFaceContoursMatchEllipsoidCaps)
{
    // q = x^2 + y^2 + z^2 - (xy + xz + yz)/2. For 5/6 < w <
    // 15/16 the ellipsoid clips six disjoint face caps, without reaching
    // any edge of [-1,1]^3. An edge-only outer split misses these cuts.
    constexpr int n = 3;
    std::vector<double> coeffs(9 * n * n * n, 0.0);
    const double mu[3] = {1.0, 2.0, 4.0};
    auto at = [&](int b, int i, int j, int k) -> double& {
        return coeffs[((b * n + i) * n + j) * n + k];
    };
    for (int b = 0; b < 3; ++b) {
        at(b, 2, 0, 0) = at(b, 0, 2, 0) = at(b, 0, 0, 2) = mu[b];
        at(b, 1, 1, 0) = at(b, 1, 0, 1) = at(b, 0, 1, 1) = -0.5 * mu[b];
    }
    int signs[24];
    for (int k = 0; k < 8; ++k)
        for (int a = 0; a < 3; ++a)
            signs[3 * k + a] = (k & (1 << a)) ? 1 : -1;
    // Include a contour just born inside a face: no fixed outer-node
    // sampling can reliably detect such a narrow pocket.
    const double W[] = {0.7, 5.0 / 6.0 + 1e-5, 0.85, 0.9, 0.93};
    double volume[5], dos[5], reg[5];
    scan_gamma_cubes({coeffs.data(), 2}, signs, 8, W, 5, 24, 1, volume,
                     reg, dos, nullptr);
    for (int k = 0; k < 5; ++k) {
        double exact_n = 0.0, exact_g = 0.0;
        for (double m : mu) {
            const double w = W[k] / m;
            double v = 4.0 * pi * std::pow(w, 1.5) /
                       (3.0 * std::sqrt(25.0 / 32.0));
            double g = 2.0 * pi * std::sqrt(w) / std::sqrt(25.0 / 32.0);
            if (w > 5.0 / 6.0) {
                v -= 6.0 * pi / std::sqrt(15.0 / 16.0) *
                     (2.0 / 3.0 * std::pow(w, 1.5) /
                          std::sqrt(5.0 / 6.0) -
                      w + 5.0 / 18.0);
                g -= 6.0 * pi / std::sqrt(15.0 / 16.0) *
                     (std::sqrt(w / (5.0 / 6.0)) - 1.0);
            }
            exact_n += v;
            exact_g += g / m;
        }
        EXPECT_NEAR(volume[k], exact_n, 3e-6 * exact_n);
        EXPECT_NEAR(dos[k], exact_g, 3e-6 * exact_g);
    }
}

TEST(GammaQuadrature, ScansDoNotDependOnTheThreads)
{
    // the ellipsoids of ClosedFaceContoursMatchEllipsoidCaps, coupled: the
    // energies with breakpoints (integrated ray by ray at each energy) and
    // the plain ones (fixed rays over blocks of energies) give bitwise the
    // same results on any number of threads
    constexpr int n = 3;
    std::vector<double> coeffs(9 * n * n * n, 0.0);
    const double mu[3] = {1.0, 2.0, 4.0};
    auto at = [&](int b, int i, int j, int k) -> double& {
        return coeffs[((b * n + i) * n + j) * n + k];
    };
    for (int b = 0; b < 3; ++b) {
        at(b, 2, 0, 0) = at(b, 0, 2, 0) = at(b, 0, 0, 2) = mu[b];
        at(b, 1, 1, 0) = at(b, 1, 0, 1) = at(b, 0, 1, 1) = -0.5 * mu[b];
    }
    at(3, 1, 1, 0) = 0.2;
    at(6, 0, 1, 1) = -0.1;
    int signs[24];
    for (int k = 0; k < 8; ++k)
        for (int a = 0; a < 3; ++a)
            signs[3 * k + a] = (k & (1 << a)) ? 1 : -1;
    const double W[] = {0.0, 0.3, 0.85, 1.7, 9.0};
    constexpr int nw = 5;
    std::vector<double> ref;
    for (int threads : {1, 4}) {
        std::vector<double> out(12 * nw);
        double* p = out.data();
        scan_gamma_cubes({coeffs.data(), 2}, signs, 8, W, nw, 24,
                         threads, p, p + nw, p + 2 * nw, nullptr);
        scan_gamma_velocity({coeffs.data(), 2}, signs, 8, W, nw, 24,
                            threads, p + 3 * nw, p + 9 * nw);
        if (ref.empty())
            ref = out;
        for (std::size_t i = 0; i < out.size(); ++i)
            EXPECT_EQ(out[i], ref[i])
                << threads << " threads, output " << i;
    }
    EXPECT_GT(ref[2], 0.0); // in range: some volume
    // and the projected moments (a few lattice phases), delta and PV
    const std::vector<std::array<double, 3>> theta{
        {0.0, 0.0, 0.0}, {0.7, 0.0, 0.0}, {0.3, -0.5, 1.1}};
    std::vector<std::complex<double>> ref_pv, ref_delta;
    for (int threads : {1, 4}) {
        std::vector<std::complex<double>> pv, delta;
        scan_gamma_moments({coeffs.data(), 2}, signs, 8, W, nw, 24, 2,
                           theta, threads, pv, delta, nullptr, true);
        if (ref_pv.empty()) {
            ref_pv = pv;
            ref_delta = delta;
            continue;
        }
        ASSERT_EQ(pv.size(), ref_pv.size());
        bool same = true;
        for (std::size_t i = 0; i < pv.size(); ++i)
            same =
                same && pv[i] == ref_pv[i] && delta[i] == ref_delta[i];
        EXPECT_TRUE(same) << threads << " threads: moments";
    }
}

TEST(GammaQuadrature, VelocityOfSphericalSheets)
{
    // H = diag(mu1 |x|^2, mu2 |x|^2, q |x|^4) over [-1,1]^3, at energies
    // whose spheres stay inside: the sheet mu |x|^2 meets W on the sphere r
    // = sqrt(W / mu) with |grad W| = 2 mu r, the quartic one on r = (W /
    // q)^(1/4) with |grad W| = 4 q r^3, so int |grad W|^2 delta = 4 pi r^2
    // |grad W| and, by isotropy, each diagonal component is a third of it;
    // the off-diagonal ones vanish, and g is the DOS path's.
    constexpr int n = 5;
    std::vector<double> coeffs(9 * n * n * n, 0.0);
    auto at = [&](int b, int i, int j, int k) -> double& {
        return coeffs[((b * n + i) * n + j) * n + k];
    };
    const double mu1 = 2.0, mu2 = 3.0, q = 5.0;
    for (int b = 0; b < 2; ++b)
        at(b, 2, 0, 0) = at(b, 0, 2, 0) = at(b, 0, 0, 2) =
            b ? mu2 : mu1;
    at(2, 4, 0, 0) = at(2, 0, 4, 0) = at(2, 0, 0, 4) = q;
    at(2, 2, 2, 0) = at(2, 0, 2, 2) = at(2, 2, 0, 2) = 2.0 * q;
    int signs[24];
    for (int k = 0; k < 8; ++k)
        for (int a = 0; a < 3; ++a)
            signs[3 * k + a] = (k & (1 << a)) ? 1 : -1;
    const double W[] = {0.3, 0.9, 1.5};
    constexpr int nw = 3;
    double tensor[6 * nw], dos[nw], volume[nw], reg[nw], g[nw];
    scan_gamma_velocity({coeffs.data(), n - 1}, signs, 8, W, nw, 24, 1,
                        tensor, dos);
    scan_gamma_cubes({coeffs.data(), n - 1}, signs, 8, W, nw, 24, 1,
                     volume, reg, g, nullptr, false);
    for (int k = 0; k < nw; ++k) {
        double trace = 0.0;
        for (double mu : {mu1, mu2}) {
            const double r = std::sqrt(W[k] / mu);
            trace += 4.0 * pi * r * r * 2.0 * mu * r;
        }
        const double r = std::pow(W[k] / q, 0.25);
        trace += 4.0 * pi * r * r * 4.0 * q * r * r * r;
        for (int c = 0; c < 3; ++c)
            EXPECT_NEAR(tensor[c * nw + k], trace / 3.0, 1e-6 * trace)
                << "W " << W[k] << " component " << c;
        for (int c = 3; c < 6; ++c)
            EXPECT_NEAR(tensor[c * nw + k], 0.0, 1e-6 * trace);
        EXPECT_NEAR(dos[k], g[k], 1e-12 * g[k]);
    }
}
