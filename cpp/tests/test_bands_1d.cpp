// The one-dimensional per-band engine: single segments with known
// integrals (including exactly quadratic and flat ones), and the
// nearest-neighbor chain E(u) = 2 - 2 cos(2 pi u), whose N, g and Re G are
// known in closed form.
#include "segment_1d.hpp"
#include "tres_serols/bands.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

// values and derivatives of the chain on N nodes, row-major (1, N)
struct Chain
{
    std::vector<double> E, dE;
    explicit Chain(int n) : E(n), dE(n)
    {
        for (int i = 0; i < n; ++i) {
            const double t = 2.0 * pi * i / n;
            E[i] = 2.0 - 2.0 * std::cos(t);
            dE[i] = 4.0 * pi * std::sin(t);
        }
    }
    BandGrid1D grid() const
    {
        const Index n = Index(E.size());
        return BandGrid1D(
            StridedView<const double, 2>::row_major(E.data(), {1, n}),
            StridedView<const double, 2>::row_major(dE.data(), {1, n}));
    }
};

double exact_N(double e)
{
    return e <= 0.0   ? 0.0
           : e >= 4.0 ? 1.0
                      : std::acos(1.0 - e / 2.0) / pi;
}
double exact_g(double e)
{
    return (e <= 0.0 || e >= 4.0)
               ? 0.0
               : 1.0 / (pi * std::sqrt(e * (4.0 - e)));
}
// PV int_0^1 du / (e - 2 + 2 cos 2 pi u): 0 inside the band
double exact_re_g(double e)
{
    if (e > 0.0 && e < 4.0)
        return 0.0;
    const double s = e - 2.0;
    return (s > 0.0 ? 1.0 : -1.0) / std::sqrt(s * s - 4.0);
}

} // namespace

TEST(Segment1D, KnownIntegrals)
{
    // A(x) = x^2 (exactly quadratic: the cubic term is zero) at W = 1/4:
    // below on [0, 1/2), one crossing with A' = 1, and PV int_0^1 dx /
    // (1/4 - x^2) = ln 3
    const double A[4] = {0.0, 0.0, 1.0, 0.0};
    cubic_line::FarLine far(A, 0.0, 1.0);
    double n, g, re;
    segment_1d::integrals(A, 0.25, true, far, n, g, re);
    EXPECT_NEAR(n, 0.5, 1e-12);
    EXPECT_NEAR(g, 1.0, 1e-12);
    EXPECT_NEAR(re, std::log(3.0), 1e-10);
    // a non-monotone cubic with three crossings: A(x) = (x - 0.2)(x -
    // 0.5)(x - 0.9) at W = 0, below on [0, 0.2) and (0.5, 0.9)
    const double B[4] = {-0.09, 0.73, -1.6, 1.0};
    cubic_line::FarLine far_b(B, 0.0, 1.0);
    segment_1d::integrals(B, 0.0, true, far_b, n, g, re);
    EXPECT_NEAR(n, 0.2 + 0.4, 1e-10);
    const double g_exact =
        1.0 / (0.3 * 0.7) + 1.0 / (0.3 * 0.4) + 1.0 / (0.7 * 0.4);
    EXPECT_NEAR(g, g_exact, 1e-8 * g_exact);
    // a flat segment: N a step, no crossing, Re G = 1 / (W - c)
    const double F[4] = {1.5, 0.0, 0.0, 0.0};
    cubic_line::FarLine far_f(F, 0.0, 1.0);
    segment_1d::integrals(F, 2.0, true, far_f, n, g, re);
    EXPECT_EQ(n, 1.0);
    EXPECT_EQ(g, 0.0);
    EXPECT_NEAR(re, 2.0, 1e-14);
}

TEST(Bands1D, ChainConvergesToExact)
{
    // the only error is the interpolation's: O(h^4) in N and outside the
    // band, O(h^3) in g and in Re G inside it (both feel the interpolant's
    // slope at the crossings), i.e. about 16 and 8 times smaller each time
    // the grid doubles, away from the band edges (where g and Re G
    // diverge and the coarse grids are not yet asymptotic). The errors'
    // leading terms oscillate with the crossings' positions within their
    // segments, so they are measured by their root mean square over many
    // energies.
    Eigen::VectorXd e(200);
    for (int w = 0; w < 200; ++w)
        e[w] = w < 150 ? 0.5 + 3.0 * w / 149.0
                       : (w % 2 ? -1.5 : 4.5) + (w - 150) / 100.0;
    double previous[3] = {0.0, 0.0, 0.0};
    for (int n : {32, 64, 128}) {
        const Chain chain(n);
        const BandGrid1D grid = chain.grid();
        const BandDos d = band_dos(grid, e);
        const BandGreens g = band_greens(grid, e);
        double err[3] = {0.0, 0.0, 0.0};
        for (Index w = 0; w < e.size(); ++w) {
            const double dn = d.N(0, w) - exact_N(e[w]),
                         dg = d.dos(0, w) - exact_g(e[w]),
                         dr = g.re_g(0, w) - exact_re_g(e[w]);
            err[0] += dn * dn / e.size();
            err[1] += dg * dg / e.size();
            err[2] += dr * dr / e.size();
            // the two paths: Im G = -pi g
            EXPECT_NEAR(g.im_g(0, w), -pi * d.dos(0, w),
                        1e-12 * (1.0 + d.dos(0, w)));
        }
        for (double& x : err)
            x = std::sqrt(x);
        const double order[3] = {12.0, 6.0, 6.0};
        if (n > 32)
            for (int k = 0; k < 3; ++k)
                EXPECT_GT(previous[k] / err[k], order[k])
                    << n << " " << k;
        std::copy(err, err + 3, previous);
        if (n == 128) {
            EXPECT_LT(err[0], 1e-8);
            EXPECT_LT(err[1], 3e-7);
            EXPECT_LT(err[2], 5e-7);
        }
    }
}

TEST(Bands1D, VelocityDosConvergesToExact)
{
    // int (dE/du)^2 delta(E - E(u)) du = 2 |dE/du| at the two crossings,
    // 4 pi sqrt(E (4 - E)); its error is the interpolant's slope's, O(h^3)
    // (root mean square over energies, as in ChainConvergesToExact), and g
    // comes from the same points as band_dos'
    Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(150, 0.5, 3.5);
    double previous = 0.0;
    for (int n : {32, 64, 128}) {
        const Chain chain(n);
        const BandVelocityDos v = band_velocity_dos(chain.grid(), e);
        const BandDos d = band_dos(chain.grid(), e);
        ASSERT_EQ(v.tensor.size(), 1u);
        EXPECT_LT((v.dos - d.dos).abs().maxCoeff(),
                  1e-12 * d.dos.abs().maxCoeff());
        double err = 0.0;
        for (Index w = 0; w < e.size(); ++w) {
            const double exact =
                4.0 * pi * std::sqrt(e[w] * (4.0 - e[w]));
            err +=
                std::pow(v.tensor[0](0, w) / exact - 1.0, 2) / e.size();
        }
        err = std::sqrt(err);
        if (n > 32)
            EXPECT_GT(previous / err, 6.0) << n;
        previous = err;
    }
    EXPECT_LT(previous, 1e-6);
}

TEST(Bands1D, OptionsMaskAndErrors)
{
    const Chain chain(16);
    const BandGrid1D grid = chain.grid();
    Eigen::VectorXd e(2);
    e << 1.0, 6.0;
    SpectraOptions o;
    o.degeneracy = 2.0;
    const BandDos d = band_dos(grid, e, o);
    EXPECT_NEAR(d.N(0, 1), 2.0, 1e-14);
    // half the segments: half the states (the band is symmetric)
    std::vector<std::uint8_t> m(16, 0);
    for (int i = 0; i < 8; ++i)
        m[i] = 1;
    const BandSegmentMask mask =
        BandSegmentMask::row_major(m.data(), {1, 16});
    const BandDos half = band_dos(grid, e, {}, &mask);
    EXPECT_NEAR(half.N(0, 1), 0.5, 1e-14);
    std::vector<std::uint8_t> bad(15, 1);
    const BandSegmentMask wrong =
        BandSegmentMask::row_major(bad.data(), {1, 15});
    EXPECT_THROW(band_dos(grid, e, {}, &wrong), InvalidInput);
    std::vector<double> one(1, 0.0);
    EXPECT_THROW(BandGrid1D(StridedView<const double, 2>::row_major(
                                one.data(), {1, 1}),
                            StridedView<const double, 2>::row_major(
                                one.data(), {1, 1})),
                 InvalidInput);
}

TEST(Bands1D, CInterface)
{
    // the chain's two copies, band-major: element (band, node) at
    // band * N + node (as a Fortran (N, 2) array of (node, band))
    const int n = 24;
    const Chain chain(n);
    std::vector<double> E(2 * n), dE(2 * n);
    for (int b = 0; b < 2; ++b)
        for (int i = 0; i < n; ++i) {
            E[b * n + i] = chain.E[i] + b;
            dE[b * n + i] = chain.dE[i];
        }
    tsrls_band_grid_1d g{};
    g.n_bands = 2;
    g.n_nodes = n;
    g.values = E.data();
    g.values_strides[0] = n;
    g.values_strides[1] = 1;
    g.gradients = dE.data();
    g.gradients_strides[0] = n;
    g.gradients_strides[1] = 1;
    Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(7, -0.5, 5.5);
    std::vector<double> N(2 * 7), dos(2 * 7), re(2 * 7), im(2 * 7);
    ASSERT_EQ(tsrls_band_dos_1d(&g, e.data(), 7, nullptr, nullptr,
                                N.data(), dos.data()),
              TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_band_greens_1d(&g, e.data(), 7, nullptr, nullptr,
                                   re.data(), im.data()),
              TSRLS_OK);
    const BandGrid1D cpp(
        StridedView<const double, 2>::row_major(E.data(), {2, n}),
        StridedView<const double, 2>::row_major(dE.data(), {2, n}));
    const BandDos d = band_dos(cpp, e);
    const BandGreens gr = band_greens(cpp, e);
    for (int b = 0; b < 2; ++b)
        for (int w = 0; w < 7; ++w) {
            EXPECT_EQ(N[b * 7 + w], d.N(b, w));
            EXPECT_EQ(dos[b * 7 + w], d.dos(b, w));
            EXPECT_EQ(re[b * 7 + w], gr.re_g(b, w));
            EXPECT_EQ(im[b * 7 + w], gr.im_g(b, w));
        }
    EXPECT_EQ(tsrls_band_dos_1d(&g, e.data(), -1, nullptr, nullptr,
                                N.data(), dos.data()),
              TSRLS_INVALID_INPUT);

    // the velocity-weighted DOS: one component, (band, 1, energy)
    std::vector<double> t(2 * 7), vg(2 * 7);
    ASSERT_EQ(tsrls_band_velocity_dos_1d(&g, e.data(), 7, nullptr,
                                         nullptr, t.data(), vg.data()),
              TSRLS_OK);
    const BandVelocityDos v = band_velocity_dos(cpp, e);
    for (int b = 0; b < 2; ++b)
        for (int w = 0; w < 7; ++w) {
            EXPECT_EQ(t[b * 7 + w], v.tensor[0](b, w));
            EXPECT_EQ(vg[b * 7 + w], v.dos(b, w));
        }
}
