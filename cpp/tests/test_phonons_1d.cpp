// Phonons in one dimension: the acoustic model at Gamma. A three-band
// model with a flexural branch W = (1/2) x^2 (~ u^4 at Gamma), a linear
// acoustic one W = 3 x (~ u^2) and an optical one, x = 1 - cos(2 pi u):
// cubic segments cannot follow the flexural branch next to Gamma (they go
// negative), the model can; a negative u^2 term (broken rotational
// invariance) is diagnosed.
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

struct Wire
{
    int n;
    std::vector<double> W, dW; // (3, n) row-major
    // flexural W = (1/2) x^2 - eps x
    Wire(int n_, double eps = 0.0) : n(n_), W(3 * n_), dW(3 * n_)
    {
        for (int i = 0; i < n; ++i) {
            const double t = 2.0 * pi * i / n;
            const double x = 1.0 - std::cos(t),
                         dx = 2.0 * pi * std::sin(t);
            const double v[3] = {0.5 * x * x - eps * x, 3.0 * x,
                                 10.0 + std::cos(t)};
            const double d[3] = {(x - eps) * dx, 3.0 * dx,
                                 -2.0 * pi * std::sin(t)};
            for (int b = 0; b < 3; ++b) {
                W[b * n + i] = v[b];
                dW[b * n + i] = d[b];
            }
        }
    }
    PhononGrid1D grid(double offset = 0.0) const
    {
        return {BandGrid1D(StridedView<const double, 2>::row_major(
                               W.data(), {3, n}),
                           StridedView<const double, 2>::row_major(
                               dW.data(), {3, n})),
                std::nullopt, offset};
    }
};

// the flexural branch's exact N(E): x < sqrt(2 E)
double flexural_N(double E)
{
    const double x0 = std::sqrt(2.0 * E);
    return x0 >= 2.0 ? 1.0 : std::acos(1.0 - x0) / pi;
}

bool has_warning(const PhononRun1D& r, const std::string& text)
{
    for (const std::string& w : r.warnings)
        if (w.find(text) != std::string::npos)
            return true;
    return false;
}

} // namespace

TEST(Phonons1D, FlexuralBranchNeedsTheModel)
{
    const Wire wire(48);
    Eigen::VectorXd W(6);
    W << 1e-6, 1e-5, 1e-4, 1e-3, 0.05, 1.0;
    // without the model: warned, and N wrong at small W (the segments
    // next to Gamma dip below 0)
    PhononOptions plain;
    const PhononGreens1D g0 = phonon_greens(wire.grid(), W, plain);
    EXPECT_TRUE(has_warning(g0, "go negative")) << g0.summary();
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononGreens1D g = phonon_greens(wire.grid(), W, o);
    EXPECT_TRUE(g.warnings.empty()) << g.summary();
    ASSERT_EQ(g.acoustic.size(),
              2u); // the flexural and linear branches
    // the flexural model: W ~ 2 pi^4 u^4, no u^2 term
    EXPECT_LT(std::abs(g.acoustic[0].a[0]), 1e-3);
    EXPECT_NEAR(g.acoustic[0].a[1], 2.0 * std::pow(pi, 4), 2.0);
    PhononDos1D d = phonon_dos(wire.grid(), W.cwiseSqrt(), o);
    PhononDos1D d0 = phonon_dos(wire.grid(), W.cwiseSqrt(), plain);
    for (Index w = 0; w < W.size(); ++w) {
        const double exact = flexural_N(W[w]);
        EXPECT_NEAR(d.N(0, w), exact, 1e-3 * exact + 1e-9) << W[w];
        // Im G = -pi g_W, g(omega) = 2 omega g_W
        EXPECT_NEAR(-g.im_g(0, w) / pi * 2.0 * std::sqrt(W[w]),
                    d.dos(0, w), 1e-10 * (1.0 + d.dos(0, w)));
    }
    // the plain segments' N at the smallest W is far off
    EXPECT_GT(std::abs(d0.N(0, 0) - flexural_N(W[0])),
              0.2 * flexural_N(W[0]));
    // the full count, and the linear branch's N below the edge
    Eigen::VectorXd top(1);
    top << 12.0;
    const PhononDos1D full = phonon_dos(wire.grid(), top, o);
    for (Index b = 0; b < 3; ++b)
        EXPECT_NEAR(full.N(b, 0), 1.0, 1e-12);
    // the totals are the sums over the channels
    EXPECT_NEAR(full.total_N()(0), 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(d.total_dos()(0), d.dos.col(0).sum());
    EXPECT_DOUBLE_EQ(g.total_re_g()(0), g.re_g.col(0).sum());
    EXPECT_DOUBLE_EQ(g.total_im_g()(0), g.im_g.col(0).sum());
    EXPECT_EQ(wire.grid().bands.values().shape(0), 3);
}

TEST(Phonons1D, BrokenRotationalInvarianceIsDiagnosed)
{
    // W_flexural = x^2/2 - 0.05 x: negative near Gamma
    const Wire wire(48, 0.05);
    Eigen::VectorXd W(2);
    W << 1e-3, 1.0;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononGreens1D g = phonon_greens(wire.grid(), W, o);
    EXPECT_TRUE(has_warning(g, "rotational invariance")) << g.summary();
    EXPECT_TRUE(has_warning(g, "negative u^2 term")) << g.summary();
}

TEST(Phonons1D, FlexuralBandsHaveNoU2Term)
{
    // on a coarse grid the fit leaves the flexural branch a small u^2
    // term, which dominates at the lowest frequencies
    const Wire wire(12);
    Eigen::VectorXd W(3);
    W << 1e-8, 1e-6, 1e-4;
    const Eigen::VectorXd omega = W.cwiseSqrt();
    for (int radius : {1, 2, 3}) {
        PhononOptions o;
        o.gamma_acoustic_radius = radius;
        const PhononDos1D free = phonon_dos(wire.grid(), omega, o);
        o.flexural_bands = {0};
        const PhononDos1D d = phonon_dos(wire.grid(), omega, o);
        EXPECT_TRUE(d.warnings.empty()) << d.summary();
        ASSERT_EQ(d.acoustic.size(), 2u);
        EXPECT_TRUE(d.acoustic[0].flexural);
        EXPECT_EQ(d.acoustic[0].a[0], 0.0);
        EXPECT_FALSE(d.acoustic[1].flexural);
        EXPECT_NE(d.summary().find("acoustic band 0 (flexural)"),
                  std::string::npos);
        double worst = 0.0, worst_free = 0.0;
        for (Index w = 0; w < W.size(); ++w) {
            const double exact = flexural_N(W[w]);
            worst = std::max(worst, std::abs(d.N(0, w) / exact - 1.0));
            worst_free = std::max(worst_free,
                                  std::abs(free.N(0, w) / exact - 1.0));
        }
        fmt::print(
            "radius {}: largest relative error in the flexural N "
            "on 12 nodes: {:.2e} (no u^2 term), {:.2e} (fitted, "
            "a1 = {:.2e})\n",
            radius, worst, worst_free, free.acoustic[0].a[0]);
        EXPECT_LT(worst, 2e-3);
        EXPECT_GT(worst_free, 1e-2);
    }
}

TEST(Phonons1D, FlexuralBandsErrors)
{
    const Wire wire(16, 0.05);
    Eigen::VectorXd W(1);
    W << 1.0;
    PhononOptions o;
    o.flexural_bands = {0};
    EXPECT_THROW(phonon_greens(wire.grid(), W, o), InvalidInput);
    o.gamma_acoustic_radius = 2;
    // the data's negative u^2 term is still diagnosed
    const PhononGreens1D g = phonon_greens(wire.grid(), W, o);
    EXPECT_TRUE(has_warning(g, "negative u^2 term")) << g.summary();
    o.flexural_bands = {2};
    EXPECT_THROW(phonon_greens(wire.grid(), W, o), InvalidInput);
    o.flexural_bands = {-1};
    EXPECT_THROW(phonon_greens(wire.grid(), W, o), InvalidInput);
    // both ways at once, and more than the acoustic bands
    o.flexural_bands = {0};
    o.n_flexural = 1;
    EXPECT_THROW(phonon_greens(wire.grid(), W, o), InvalidInput);
    o.flexural_bands.clear();
    o.n_flexural = 3;
    EXPECT_THROW(phonon_greens(wire.grid(), W, o), InvalidInput);
}

TEST(Phonons1D, FlexuralBandsChosen)
{
    // the flexural branch grows like u^4, the other acoustic one like u^2
    const Wire wire(24);
    Eigen::VectorXd W(2);
    W << 1e-6, 1e-4;
    PhononOptions named, chosen;
    named.gamma_acoustic_radius = chosen.gamma_acoustic_radius = 2;
    named.flexural_bands = {0};
    chosen.n_flexural = 1;
    const PhononGreens1D a = phonon_greens(wire.grid(), W, named),
                         b = phonon_greens(wire.grid(), W, chosen);
    ASSERT_EQ(b.acoustic.size(), 2u);
    EXPECT_TRUE(b.acoustic[0].flexural);
    EXPECT_FALSE(b.acoustic[1].flexural);
    EXPECT_TRUE((a.re_g == b.re_g).all());
    EXPECT_TRUE((a.im_g == b.im_g).all());
}

TEST(Phonons1D, GammaOffTheGridAndErrors)
{
    const Wire wire(16);
    Eigen::VectorXd W(1);
    W << 1.0;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononGreens1D g = phonon_greens(wire.grid(0.5 / 16), W, o);
    EXPECT_TRUE(has_warning(g, "not a node")) << g.summary();
    EXPECT_TRUE(g.acoustic.empty());
    o.gamma_acoustic_radius = 8;
    EXPECT_THROW(phonon_greens(wire.grid(), W, o), InvalidInput);
}

TEST(Phonons1D, CInterface)
{
    const Wire wire(32);
    Eigen::VectorXd omega(3);
    omega << 0.01, 0.5, 2.0;
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const PhononDos1D want = phonon_dos(wire.grid(), omega, o);

    tsrls_phonon_grid_1d g{};
    g.bands.n_bands = 3;
    g.bands.n_nodes = 32;
    g.bands.values = wire.W.data();
    g.bands.values_strides[0] = 32;
    g.bands.values_strides[1] = 1;
    g.bands.gradients = wire.dW.data();
    g.bands.gradients_strides[0] = 32;
    g.bands.gradients_strides[1] = 1;
    tsrls_phonon_options opts;
    tsrls_phonon_options_default(&opts);
    opts.gamma_acoustic_radius = 2;
    tsrls_phonon_result* res = nullptr;
    ASSERT_EQ(tsrls_phonon_dos_1d(&g, omega.data(), 3, &opts, &res),
              TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_phonon_result_n_channels(res), 3);
    int64_t bands[3];
    EXPECT_EQ(tsrls_phonon_result_channel(res, 2, bands), 1);
    EXPECT_EQ(bands[0], 2);
    std::vector<double> N(9), dos(9);
    ASSERT_EQ(tsrls_phonon_result_dos(res, N.data(), dos.data()),
              TSRLS_OK);
    for (int b = 0; b < 3; ++b)
        for (int w = 0; w < 3; ++w) {
            EXPECT_EQ(N[b * 3 + w], want.N(b, w));
            EXPECT_EQ(dos[b * 3 + w], want.dos(b, w));
        }
    EXPECT_NE(std::string(tsrls_phonon_result_summary(res))
                  .find("acoustic band 0"),
              std::string::npos);
    EXPECT_EQ(tsrls_phonon_result_greens(res, N.data(), dos.data()),
              TSRLS_INVALID_INPUT);
    tsrls_phonon_result_free(res);
}

// The acoustic models are 0 at Gamma whatever the input holds there: a
// note says what it held, a warning whether that is more than rounding.
TEST(Phonons1D, NotesTheAcousticBandsAtGamma)
{
    PhononOptions o;
    o.gamma_acoustic_radius = 2;
    const Eigen::VectorXd omega =
        Eigen::VectorXd::LinSpaced(5, 0.1, 3.0);
    const PhononDos1D clean = phonon_dos(Wire(48).grid(), omega, o);
    ASSERT_EQ(clean.notes.size(), 1u);
    EXPECT_NE(
        clean.summary().find("the acoustic bands [0, 1] at Gamma, "
                             "set to 0, had omega = [0, 0]"),
        std::string::npos)
        << clean.summary();
    EXPECT_TRUE(clean.warnings.empty()) << clean.summary();
    for (const double level : {1e-12, 1e-8}) {
        Wire wire(48);
        const double w_max = 11.0;  // band 2 at Gamma
        wire.W[0] = -level * w_max; // sorted at Gamma
        wire.W[48] = level * w_max;
        const PhononDos1D r = phonon_dos(wire.grid(), omega, o);
        ASSERT_EQ(r.notes.size(), 1u);
        EXPECT_NE(r.notes[0].find(
                      fmt::format("{:.3g}", -std::sqrt(level * w_max))),
                  std::string::npos)
            << r.notes[0];
        EXPECT_EQ(has_warning(r, "not ~0"), level > 1e-9)
            << r.summary();
    }
}
