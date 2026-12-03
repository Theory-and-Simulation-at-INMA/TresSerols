// Phonons in two dimensions: the acoustic model at Gamma. A three-band
// layer with s = 4 - 2 cos(2 pi u1) - 2 cos(2 pi u2) (~ (2 pi |u|)^2 at
// Gamma): a flexural branch W = a s^2 (~ q^4), an in-plane acoustic one W =
// 3 s (~ q^2) and an optical one. Bicubic patches cannot follow the
// flexural branch next to Gamma (they go negative), the model can; a
// negative q^2 term (broken rotational invariance) is diagnosed. The exact
// N of every branch is that of the square lattice, E = s - 4.
#include "phonons_2d_plan.hpp"
#include "line_tools.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

constexpr double A_FLEX = 0.3;

struct Layer
{
    Index n;
    std::vector<double> W, dW; // (3, n, n) and (3, n, n, 2) row-major
    // flexural W = a s^2 - eps s
    explicit Layer(Index n_, double eps = 0.0)
        : n(n_), W(3 * n_ * n_), dW(6 * n_ * n_)
    {
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                const double x = 2.0 * pi * double(i) / double(n),
                             y = 2.0 * pi * double(j) / double(n);
                const double s =
                    4.0 - 2.0 * std::cos(x) - 2.0 * std::cos(y);
                const double ds[2] = {4.0 * pi * std::sin(x),
                                      4.0 * pi * std::sin(y)};
                const double v[3] = {A_FLEX * s * s - eps * s, 3.0 * s,
                                     30.0 + std::cos(x)};
                const double f[3] = {2.0 * A_FLEX * s - eps, 3.0, 0.0};
                for (int b = 0; b < 3; ++b) {
                    const Index k = (b * n + i) * n + j;
                    W[k] = v[b];
                    for (int a = 0; a < 2; ++a)
                        dW[2 * k + a] = f[b] * ds[a];
                }
                dW[2 * ((2 * n + i) * n + j)] = -2.0 * pi * std::sin(x);
            }
    }
    PhononGrid2D grid(std::array<double, 2> offset = {0.0, 0.0}) const
    {
        return {BandGrid2D(StridedView<const double, 3>::row_major(
                               W.data(), {3, n, n}),
                           StridedView<const double, 4>::row_major(
                               dW.data(), {3, n, n, 2})),
                std::nullopt, std::nullopt, offset};
    }
};

// the fraction of the zone where s < s0 (midpoints in u, exact in v)
double N_below(double s0)
{
    const int n = 200000;
    double sum = 0.0;
    for (int k = 0; k < n; ++k) {
        const double c =
            (4.0 - s0 - 2.0 * std::cos(2.0 * pi * (k + 0.5) / n)) / 2.0;
        sum += c <= -1.0 ? 1.0 : c >= 1.0 ? 0.0 : std::acos(c) / pi;
    }
    return sum / n;
}

bool has_warning(const PhononRun2D& r, const std::string& text)
{
    for (const std::string& w : r.warnings)
        if (w.find(text) != std::string::npos)
            return true;
    return false;
}

} // namespace

TEST(Phonons2D, FlexuralBranchNeedsTheModel)
{
    const Layer layer(16);
    Eigen::VectorXd W(5);
    W << 1e-4, 1e-3, 1e-2, 0.1, 1.0;
    PhononOptions plain;
    const PhononGreens2D g0 = phonon_greens(layer.grid(), W, plain);
    EXPECT_TRUE(has_warning(g0, "go negative")) << g0.summary();
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const Eigen::VectorXd omega = W.cwiseSqrt();
    const PhononDos2D d = phonon_dos(layer.grid(), omega, o);
    const PhononDos2D d0 = phonon_dos(layer.grid(), omega, plain);
    EXPECT_TRUE(d.warnings.empty()) << d.summary();
    // the flexural band (growing like q^4) and the single in-plane one:
    // modeled one by one, a channel each
    EXPECT_FALSE(d.joint);
    ASSERT_EQ(d.acoustic.size(), 2u);
    ASSERT_EQ(d.channels.size(), 3u);
    double worst = 0.0, worst0 = 0.0, worst_la = 0.0;
    for (Index w = 0; w < W.size(); ++w) {
        const double exact = N_below(std::sqrt(W[w] / A_FLEX));
        worst = std::max(worst, std::abs(d.N(0, w) / exact - 1.0));
        worst0 = std::max(worst0, std::abs(d0.N(0, w) / exact - 1.0));
        const double exact_la = N_below(W[w] / 3.0);
        worst_la =
            std::max(worst_la, std::abs(d.N(1, w) / exact_la - 1.0));
    }
    fmt::print("largest relative error in N: flexural {:.2e} with the "
               "model, {:.2e} without; in-plane {:.2e}\n",
               worst, worst0, worst_la);
    EXPECT_LT(worst, 1e-3);
    EXPECT_GT(worst0, 0.1);
    EXPECT_LT(worst_la, 1e-3);
    // the Green's-function path: Im G = -pi g_W, g_W = g_omega / (2 omega)
    const PhononGreens2D g = phonon_greens(layer.grid(), W, o);
    for (Index w = 0; w < W.size(); ++w)
        EXPECT_NEAR(-g.im_g(0, w) / pi, d.dos(0, w) / (2.0 * omega[w]),
                    1e-4 * d.dos(0, w) / omega[w]);
    EXPECT_TRUE(std::isinf(
        phonon_greens(layer.grid(), Eigen::VectorXd::Zero(1), o)
            .re_g(0, 0)));
}

TEST(Phonons2D, BrokenRotationalInvarianceIsDiagnosed)
{
    const Layer layer(16, 0.05);
    Eigen::VectorXd omega(2);
    omega << 0.01, 0.1;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononDos2D d = phonon_dos(layer.grid(), omega, o);
    EXPECT_TRUE(has_warning(d, "rotational invariance")) << d.summary();
    EXPECT_TRUE(has_warning(d, "model goes negative")) << d.summary();
}

TEST(Phonons2D, FlexuralBandsHaveNoQ2Term)
{
    // on a coarse grid the fit leaves the flexural branch a small q^2
    // term, which dominates at the lowest frequencies
    const Layer layer(8);
    Eigen::VectorXd W(3);
    W << 1e-6, 1e-4, 1e-2;
    const Eigen::VectorXd omega = W.cwiseSqrt();
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononDos2D free = phonon_dos(layer.grid(), omega, o);
    o.flexural_bands = {0};
    const PhononDos2D d = phonon_dos(layer.grid(), omega, o);
    EXPECT_TRUE(d.warnings.empty()) << d.summary();
    ASSERT_EQ(d.acoustic.size(), 2u);
    EXPECT_TRUE(d.acoustic[0].flexural);
    EXPECT_FALSE(d.acoustic[1].flexural);
    for (int k = 0; k < 3; ++k)
        EXPECT_EQ(d.acoustic[0].c[k], 0.0);
    EXPECT_GT(free.acoustic[0].c[0], 0.0);
    EXPECT_NE(d.summary().find("acoustic band 0 (flexural)"),
              std::string::npos);
    double worst = 0.0, worst_free = 0.0;
    for (Index w = 0; w < W.size(); ++w) {
        const double exact = N_below(std::sqrt(W[w] / A_FLEX));
        worst = std::max(worst, std::abs(d.N(0, w) / exact - 1.0));
        worst_free =
            std::max(worst_free, std::abs(free.N(0, w) / exact - 1.0));
    }
    fmt::print("largest relative error in the flexural N on 8 x 8: "
               "{:.2e} (no q^2 term), {:.2e} (fitted)\n",
               worst, worst_free);
    EXPECT_LT(worst, 3e-3);
    EXPECT_GT(worst_free, 0.1);
    // the in-plane branch keeps its q^2 term
    EXPECT_NEAR(d.acoustic[1].c[0], free.acoustic[1].c[0], 1e-12);
}

TEST(Phonons2D, FlexuralBandsStillDiagnoseBrokenInvariance)
{
    // the model has no q^2 term, but the data's negative one still shows
    const Layer layer(16, 0.05);
    Eigen::VectorXd omega(1);
    omega << 0.1;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    o.flexural_bands = {0};
    const PhononDos2D d = phonon_dos(layer.grid(), omega, o);
    EXPECT_TRUE(has_warning(d, "model goes negative")) << d.summary();
}

TEST(Phonons2D, FlexuralBandsErrors)
{
    const Layer layer(12);
    Eigen::VectorXd omega(1);
    omega << 0.5;
    PhononOptions o;
    o.flexural_bands = {0};
    // no model
    EXPECT_THROW(phonon_dos(layer.grid(), omega, o), InvalidInput);
    o.gamma_acoustic_radius = 2;
    o.flexural_bands = {2}; // optical
    EXPECT_THROW(phonon_dos(layer.grid(), omega, o), InvalidInput);
    o.flexural_bands = {3}; // out of range
    EXPECT_THROW(phonon_dos(layer.grid(), omega, o), InvalidInput);
    // chosen: the band growing like q^4, as named
    o.flexural_bands.clear();
    o.n_flexural = 1;
    const PhononDos2D chosen = phonon_dos(layer.grid(), omega, o);
    ASSERT_EQ(chosen.acoustic.size(), 2u);
    EXPECT_TRUE(chosen.acoustic[0].flexural);
    EXPECT_FALSE(chosen.acoustic[1].flexural);
    o.n_flexural = 0;
    o.flexural_bands = {0};
    EXPECT_TRUE(
        (phonon_dos(layer.grid(), omega, o).N == chosen.N).all());
    o.n_flexural = 1; // both ways at once
    EXPECT_THROW(phonon_dos(layer.grid(), omega, o), InvalidInput);
    o.flexural_bands.clear();
    o.n_flexural = 3; // more than the acoustic bands
    EXPECT_THROW(phonon_dos(layer.grid(), omega, o), InvalidInput);
    o.n_flexural = 0;
    // through the C interface
    const tsrls_phonon_grid_2d grid{{3,
                                     {12, 12},
                                     layer.W.data(),
                                     {144, 12, 1},
                                     layer.dW.data(),
                                     {288, 24, 2, 1}},
                                    nullptr,
                                    {},
                                    nullptr,
                                    {},
                                    {0.0, 0.0}};
    tsrls_phonon_options co;
    tsrls_phonon_options_default(&co);
    co.gamma_acoustic_radius = 2;
    const int64_t flexural[] = {0};
    co.flexural_bands = flexural;
    co.n_flexural_bands = 1;
    tsrls_phonon_result* r = nullptr;
    ASSERT_EQ(tsrls_phonon_dos_2d(&grid, omega.data(), 1, &co, &r),
              TSRLS_OK)
        << tsrls_last_error();
    EXPECT_NE(std::string(tsrls_phonon_result_summary(r))
                  .find("acoustic band 0 (flexural)"),
              std::string::npos);
    EXPECT_EQ(tsrls_phonon_result_n_channels(r), 3);
    tsrls_phonon_result_free(r);
    co.n_flexural_bands = -1;
    EXPECT_EQ(tsrls_phonon_dos_2d(&grid, omega.data(), 1, &co, &r),
              TSRLS_INVALID_INPUT);
}

TEST(Phonons2D, GammaOffTheGridAndErrors)
{
    const Layer layer(12);
    Eigen::VectorXd omega(1);
    omega << 0.5;
    PhononOptions o;
    o.gamma_acoustic_radius = 1;
    const PhononDos2D d =
        phonon_dos(layer.grid({0.5 / 12, 0.0}), omega, o);
    EXPECT_TRUE(has_warning(d, "not a node")) << d.summary();
    EXPECT_TRUE(d.acoustic.empty());
    o.gamma_acoustic_radius = 6;
    EXPECT_THROW(phonon_dos(layer.grid(), omega, o), InvalidInput);
    o.gamma_acoustic_radius = 1;
    const PhononDos2D d1 = phonon_dos(layer.grid(), omega, o);
    ASSERT_EQ(d1.acoustic.size(), 2u);
    EXPECT_EQ(d1.acoustic[0].degree, 4);
    EXPECT_NE(d1.summary().find("acoustic band 0"), std::string::npos);
}

// The in-plane modes of an anisotropic square lattice (springs 1 and 2 to
// the nearest neighbors along x and y, 1/2 to the diagonal ones) as bands
// 0 and 1: neither is polynomial on its own, their characteristic
// polynomial's coefficients are, so (without eigenvectors) they are
// modeled jointly. With the optical band brought down to touch band 1, W
// = W1 + 2 (W1 - w0)^2 (w0: W1 at the node (1, 0)), one by one.
Eigen::Matrix2d anisotropic(double u1, double u2)
{
    const double x = 2.0 * pi * u1, y = 2.0 * pi * u2;
    const double c = 1.0 - std::cos(x) * std::cos(y);
    Eigen::Matrix2d d;
    d << 2.0 * (1.0 - std::cos(x)) + c, std::sin(x) * std::sin(y),
        std::sin(x) * std::sin(y), 4.0 * (1.0 - std::cos(y)) + c;
    return d;
}

TEST(Phonons2D, InPlaneAcousticBandsJointlyUnlessNotIsolated)
{
    Layer layer(24);
    const Index n = layer.n;
    const double h = 1e-6;
    std::vector<double> W1(n * n);
    std::vector<std::array<double, 2>> dW1(n * n);
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            const double u1 = double(i) / double(n),
                         u2 = double(j) / double(n);
            auto eig = [](double a, double b) {
                return Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(
                           anisotropic(a, b))
                    .eigenvalues();
            };
            const Eigen::Vector2d w = eig(u1, u2);
            const Eigen::Vector2d g1 =
                (eig(u1 + h, u2) - eig(u1 - h, u2)) / (2 * h);
            const Eigen::Vector2d g2 =
                (eig(u1, u2 + h) - eig(u1, u2 - h)) / (2 * h);
            for (int b = 0; b < 2; ++b) {
                const Index k = (b * n + i) * n + j;
                layer.W[k] = w[b];
                layer.dW[2 * k] = g1[b];
                layer.dW[2 * k + 1] = g2[b];
            }
            W1[i * n + j] = w[1];
            dW1[i * n + j] = {g1[1], g2[1]};
        }
    Eigen::VectorXd omega(2);
    omega << 0.1, 0.3;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononDos2D joint = phonon_dos(layer.grid(), omega, o);
    ASSERT_TRUE(joint.joint) << joint.summary();
    EXPECT_FALSE(joint.joint->block);
    // the channels: band 0, the acoustic bands within the window, band 1,
    // band 2
    ASSERT_EQ(joint.channels.size(), 4u);
    EXPECT_EQ(joint.channels[1], (Channel{0, 1}));
    // reference: per direction and band, the crossing rho; N = int rho^2/2
    for (Index w = 0; w < omega.size(); ++w) {
        double exact = 0.0;
        const int n_phi = 2048;
        for (int k = 0; k < n_phi; ++k) {
            const double phi = 2.0 * pi * (k + 0.5) / n_phi;
            for (int b = 0; b < 2; ++b) {
                double lo = 0.0, hi = 0.25;
                for (int it = 0; it < 80; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const double v =
                        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(
                            anisotropic(mid * std::cos(phi),
                                        mid * std::sin(phi)))
                            .eigenvalues()[b];
                    (v < omega[w] * omega[w] ? lo : hi) = mid;
                }
                exact += 0.5 * lo * lo * (2.0 * pi / n_phi);
            }
        }
        EXPECT_NEAR(joint.N(0, w) + joint.N(1, w) + joint.N(2, w),
                    exact, 1e-4 * exact);
    }
    const double w0 = W1[1 * n + 0];
    for (Index i = 0; i < n; ++i)
        for (Index j = 0; j < n; ++j) {
            const double v = W1[i * n + j];
            const Index k = (2 * n + i) * n + j;
            layer.W[k] = v + 2.0 * (v - w0) * (v - w0);
            for (int a = 0; a < 2; ++a)
                layer.dW[2 * k + a] =
                    (1.0 + 4.0 * (v - w0)) * dW1[i * n + j][a];
        }
    const PhononDos2D d = phonon_dos(layer.grid(), omega, o);
    EXPECT_FALSE(d.joint);
    EXPECT_EQ(d.channels.size(), 3u);
    EXPECT_TRUE(has_warning(d, "modeled one by one")) << d.summary();
    EXPECT_EQ(d.acoustic.size(), 2u);
}

namespace
{

// int over x1 in [-1, 1] of the measure of the x2 in [-1, 1] where F(x1,
// x2) = W, for F = a x1^2 - g x2^2 - k x1^4: with q(x1) = (a x1^2 - k x1^4
// - W) / g = x2^2, the roots +-sqrt(q) where 0 < q < 1 contribute 1 / (|g|
// sqrt(q)); graded Gauss toward the breakpoints where q = 0 or 1

double model_reference(double a, double g, double k, double W)
{
    std::vector<double> bp{0.0, 1.0};
    for (double level : {0.0, 1.0}) {
        // k y^2 - a y + (W + g level) = 0, y = x1^2
        const double d = a * a - 4.0 * k * (W + g * level);
        if (d < 0.0)
            continue;
        for (double sg : {-1.0, 1.0}) {
            const double y = (a + sg * std::sqrt(d)) / (2.0 * k);
            if (y > 0.0 && y < 1.0)
                bp.push_back(std::sqrt(y));
        }
    }
    std::sort(bp.begin(), bp.end());
    const line::GaussRule01& r = line::gauss_rule01(5);
    double s = 0.0;
    for (std::size_t i = 0; i + 1 < bp.size(); ++i) {
        const double p = bp[i], q = bp[i + 1], m = 0.5 * (p + q);
        for (int side = 0; side < 2; ++side)
            for (int lev = 0; lev < 60; ++lev) {
                // [m, end] cut geometrically toward `end`
                const double end = side ? q : p, h = m - end;
                const double u0 = std::ldexp(1.0, -lev),
                             u1 = lev == 59 ? 0.0
                                            : std::ldexp(1.0, -lev - 1);
                for (std::size_t j = 0; j < r.x.size(); ++j) {
                    const double u = u1 + (u0 - u1) * r.x[j];
                    const double x = end + h * u;
                    const double qq =
                        (a * x * x - k * x * x * x * x - W) / g;
                    if (qq > 0.0 && qq < 1.0)
                        s += std::abs(h) * (u0 - u1) * r.w[j] /
                             (std::abs(g) * std::sqrt(qq));
                }
            }
    }
    return 2.0 * s; // x1 < 0 by symmetry
}

} // namespace

TEST(AcousticModel2D, DeltaMeasureNearAnExteriorTurningPoint)
{
    // the per-band model's rays: along side 0's rays x = sigma (1, t), s =
    // sigma^2, F = a x1^2 + c x2^2 - kappa x1^4 is (a + c t^2) s - kappa
    // s^2, with its radial maximum at s* = (a + c t^2) / (2 kappa). With a
    // = 2 kappa (1 + eps) - c t_c^2 and W = F(1, t_c), the isocontour meets
    // the side at t_c, the rays from t_c to the corner cross it inside the
    // window (s* >= 1 + eps: monotone there) and those below t_c beyond it;
    // it turns (s = s*) ~ eps below t_c, where the rays' integrand 1 /
    // |dF/ds| has a square-root singularity just beyond the cut, toward
    // which the rays' rule is graded
    AcousticModel2D mo;
    mo.degree = 4;
    mo.u_max = {1.0, 1.0};
    // terms: x1^2, x1 x2, x2^2, x1^4, x1^3 x2, x1^2 x2^2, x1 x2^3, x2^4
    mo.c.assign(8, 0.0);
    {
        // a circle inside the window: g = pi / a exactly
        mo.c[0] = mo.c[2] = 2.0;
        const std::array<double, 3> r =
            phonons2d::model_window_integrals(mo, 0.5, false);
        EXPECT_NEAR(r[1], pi / 2.0, 1e-9 * pi);
    }
    constexpr double kappa = 1.0, c = 0.5, tc = 0.6;
    double worst = 0.0;
    for (double eps : {0.5, 0.2, 0.05, 1e-2, 1e-3, 1e-4, 1e-6}) {
        const double a = 2.0 * kappa * (1.0 + eps) - c * tc * tc;
        mo.c = {a, 0.0, c, -kappa, 0.0, 0.0, 0.0, 0.0};
        const double W = a + c * tc * tc - kappa;
        const double ref = model_reference(a, -c, kappa, W);
        const double g =
            phonons2d::model_window_integrals(mo, W, false)[1];
        const double err = std::abs(g / ref - 1.0);
        EXPECT_LT(err, 1e-6) << fmt::format("eps {:g}", eps);
        worst = std::max(worst, err);
    }
    fmt::print("largest relative error of the model's g: {:.2e}\n",
               worst);
}

TEST(AcousticJoint2D, DeltaMeasureNearAnExteriorTurningPoint)
{
    // AcousticModel2D's test through the joint model as a 1 x 1 block, H =
    // F: along a ray det(W - H) = W - F is a polynomial in sigma, and the
    // block's rule finds its turning points from it
    constexpr double kappa = 1.0, c = 0.5, tc = 0.6;
    acoustic2d::Model mo;
    mo.kind = acoustic2d::Model::Kind::block;
    mo.bands = {0};
    mo.u_max = {1.0, 1.0};
    mo.degree = 4;
    mo.h_terms = {{2, 0}, {0, 2}, {4, 0}};
    double worst = 0.0;
    for (double eps : {0.5, 0.2, 0.05, 1e-2, 1e-3, 1e-4, 1e-6}) {
        const double a = 2.0 * kappa * (1.0 + eps) - c * tc * tc;
        mo.h_coef.clear();
        for (double v : {a, c, -kappa})
            mo.h_coef.push_back(Eigen::MatrixXcd::Constant(1, 1, v));
        const double W = a + c * tc * tc - kappa;
        const double ref = model_reference(a, -c, kappa, W);
        const double g = acoustic2d::integrals(mo, W, false).g;
        const double err = std::abs(g / ref - 1.0);
        EXPECT_LT(err, 1e-6) << fmt::format("eps {:g}", eps);
        worst = std::max(worst, err);
    }
    fmt::print(
        "largest relative error of the joint model's g: {:.2e}\n",
        worst);
}

// The acoustic models are 0 at Gamma whatever the input holds there: a
// note says what it held, a warning whether that is more than rounding.
TEST(Phonons2D, NotesTheAcousticBandsAtGamma)
{
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const Eigen::VectorXd omega =
        Eigen::VectorXd::LinSpaced(5, 0.1, 5.0);
    const PhononDos2D clean = phonon_dos(Layer(16).grid(), omega, o);
    EXPECT_NE(
        clean.summary().find("the acoustic bands [0, 1] at Gamma, "
                             "set to 0, had omega = [0, 0]"),
        std::string::npos)
        << clean.summary();
    for (const double level : {1e-12, 1e-8}) {
        Layer layer(16);
        const double w_max =
            *std::max_element(layer.W.begin(), layer.W.end());
        layer.W[0] = -level * w_max; // sorted at Gamma
        layer.W[16 * 16] = level * w_max;
        const PhononDos2D r = phonon_dos(layer.grid(), omega, o);
        EXPECT_NE(r.summary().find(
                      fmt::format("{:.3g}", -std::sqrt(level * w_max))),
                  std::string::npos)
            << r.summary();
        bool warned = false;
        for (const std::string& w : r.warnings)
            warned = warned || w.find("not ~0") != std::string::npos;
        EXPECT_EQ(warned, level > 1e-9) << r.summary();
    }
}
