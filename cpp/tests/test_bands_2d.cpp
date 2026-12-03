// The two-dimensional per-band engine: the nearest-neighbor square lattice
// E(u, v) = -2 (cos 2 pi u + cos 2 pi v), whose g and Re G are complete
// elliptic integrals and whose N is a one-dimensional integral; patches
// that reproduce a bicubic exactly; options, mask and errors.
#include "pairs_2d.hpp"
#include "patch_2d.hpp"
#include "tres_serols/bands.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

// values (1, n, n) and gradients (1, n, n, 2) of the square lattice
struct Square
{
    std::vector<double> E, dE;
    Index n;
    explicit Square(Index n_) : E(n_ * n_), dE(2 * n_ * n_), n(n_)
    {
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                const double x = 2.0 * pi * double(i) / double(n),
                             y = 2.0 * pi * double(j) / double(n);
                E[i * n + j] = -2.0 * (std::cos(x) + std::cos(y));
                dE[2 * (i * n + j)] = 4.0 * pi * std::sin(x);
                dE[2 * (i * n + j) + 1] = 4.0 * pi * std::sin(y);
            }
    }
    BandGrid2D grid() const
    {
        return BandGrid2D(StridedView<const double, 3>::row_major(
                              E.data(), {1, n, n}),
                          StridedView<const double, 4>::row_major(
                              dE.data(), {1, n, n, 2}));
    }
};

double exact_g(double e)
{
    if (std::abs(e) >= 4.0)
        return 0.0;
    return std::comp_ellint_1(std::sqrt(1.0 - e * e / 16.0)) /
           (2.0 * pi * pi);
}
double exact_re_g(double e)
{
    const double s = e > 0.0 ? 1.0 : -1.0;
    if (std::abs(e) < 4.0)
        return s * std::comp_ellint_1(std::abs(e) / 4.0) / (2.0 * pi);
    return 2.0 / (pi * e) * std::comp_ellint_1(4.0 / e);
}
// the fraction of v below e at each u, averaged over u (midpoints)
double exact_N(double e)
{
    const int n = 200000;
    double s = 0.0;
    for (int k = 0; k < n; ++k) {
        const double c =
            -(e + 2.0 * std::cos(2.0 * pi * (k + 0.5) / n)) / 2.0;
        s += c <= -1.0 ? 1.0 : c >= 1.0 ? 0.0 : std::acos(c) / pi;
    }
    return s / n;
}

struct Errors
{
    double N = 0.0, g = 0.0, re = 0.0;
};

// RMS errors over energies away from the band edges and from the van
// Hove singularity at 0
Errors rms_errors(Index n)
{
    const Square sq(n);
    std::vector<double> es;
    for (double e = -3.9; e < 3.95; e += 0.1)
        if (std::abs(e) > 0.15)
            es.push_back(e);
    Eigen::VectorXd energies =
        Eigen::Map<Eigen::VectorXd>(es.data(), Index(es.size()));
    const BandGreens gr = band_greens(sq.grid(), energies);
    const BandDos d = band_dos(sq.grid(), energies);
    Errors out;
    for (Index w = 0; w < energies.size(); ++w) {
        const double e = energies[w];
        out.N += std::pow(d.N(0, w) - exact_N(e), 2);
        out.g += std::pow(d.dos(0, w) - exact_g(e), 2);
        out.re += std::pow(gr.re_g(0, w) - exact_re_g(e), 2);
        // the Green's-function path refines its transverse rule, the DOS
        // path does not: the same g to within the quadrature error
        EXPECT_NEAR(gr.im_g(0, w), -pi * d.dos(0, w), 1e-5);
    }
    const double m = double(energies.size());
    out.N = std::sqrt(out.N / m);
    out.g = std::sqrt(out.g / m);
    out.re = std::sqrt(out.re / m);
    return out;
}

} // namespace

TEST(Patch2D, HermiteReproducesABicubic)
{
    // p(x, y) = 1 + 2x - y + x y + 3 x^3 y^2 - y^3: the patch from its
    // corner data is p itself, and its restriction to a sub-rectangle
    // agrees with p there
    auto p = [](double x, double y) {
        return 1 + 2 * x - y + x * y + 3 * x * x * x * y * y -
               y * y * y;
    };
    auto px = [](double x, double y) {
        return 2 + y + 9 * x * x * y * y;
    };
    auto py = [](double x, double y) {
        return -1 + x + 6 * x * x * x * y - 3 * y * y;
    };
    auto pxy = [](double x, double y) { return 1 + 18 * x * x * y; };
    double f[2][2], fx[2][2], fy[2][2], fxy[2][2];
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            f[a][b] = p(a, b);
            fx[a][b] = px(a, b);
            fy[a][b] = py(a, b);
            fxy[a][b] = pxy(a, b);
        }
    const patch_2d::Coefficients c = patch_2d::hermite(f, fx, fy, fxy);
    const patch_2d::Coefficients r =
        patch_2d::restrict_2d(c, 0.25, 0.5, 0.1, 0.3);
    for (double s : {0.0, 0.3, 1.0})
        for (double t : {0.0, 0.7, 1.0}) {
            double v = 0.0;
            for (int i = 3; i >= 0; --i) {
                double row = 0.0;
                for (int j = 3; j >= 0; --j)
                    row = row * t + r[i][j];
                v = v * s + row;
            }
            EXPECT_NEAR(v, p(0.25 + 0.5 * s, 0.1 + 0.3 * t), 1e-12);
        }
    const auto range = patch_2d::range(c);
    EXPECT_LE(range[0], p(0, 1) + 1e-12);
    EXPECT_GE(range[1], p(1, 1) - 1e-12);
}

TEST(Bands2D, SquareLatticeConvergesToExact)
{
    const Errors e8 = rms_errors(8), e16 = rms_errors(16),
                 e32 = rms_errors(32);
    fmt::print("RMS errors at 8, 16, 32 nodes per axis\n");
    fmt::print("N    {:.3e} {:.3e} {:.3e}\n", e8.N, e16.N, e32.N);
    fmt::print("g    {:.3e} {:.3e} {:.3e}\n", e8.g, e16.g, e32.g);
    fmt::print("ReG  {:.3e} {:.3e} {:.3e}\n", e8.re, e16.re, e32.re);
    EXPECT_LT(e32.N, 1e-5);
    EXPECT_LT(e32.g, 1e-4);
    EXPECT_LT(e32.re, 1e-4);
    EXPECT_GT(e16.N / e32.N, 6.0);
    EXPECT_GT(e16.g / e32.g, 4.0);
    EXPECT_GT(e16.re / e32.re, 4.0);
}

TEST(Bands2D, SumRulesAndSymmetry)
{
    const Square sq(12);
    Eigen::VectorXd energies(5);
    energies << -5.0, -1.3, 0.0, 1.3, 5.0;
    const BandDos d = band_dos(sq.grid(), energies);
    EXPECT_NEAR(d.N(0, 0), 0.0, 1e-14);
    EXPECT_NEAR(d.N(0, 4), 1.0, 1e-12);
    EXPECT_NEAR(d.N(0, 2), 0.5, 1e-6);
    EXPECT_NEAR(d.N(0, 1) + d.N(0, 3), 1.0, 1e-6);
    EXPECT_NEAR(d.dos(0, 1), d.dos(0, 3), 1e-6);
    // outside the band the integrand is smooth and the error is that of
    // the interpolation (~2e-5 at 12 x 12 nodes); Re G is odd in E
    const BandGreens gr = band_greens(sq.grid(), energies);
    EXPECT_NEAR(gr.re_g(0, 4), exact_re_g(5.0), 5e-5);
    EXPECT_NEAR(gr.re_g(0, 0), -gr.re_g(0, 4), 1e-9);
    EXPECT_NEAR(gr.re_g(0, 1), -gr.re_g(0, 3), 1e-6);
}

TEST(Bands2D, CInterface)
{
    // the lattice's two copies in Fortran order, values (Na, Nb, 2) and
    // gradients (2, Na, Nb, 2): strides (band, i, j) = (Na Nb, 1, Na) and
    // (band, i, j, axis) = (2 Na Nb, 2, 2 Na, 1)
    const Index n = 10;
    const Square sq(n);
    std::vector<double> E(2 * n * n), dE(4 * n * n);
    for (Index b = 0; b < 2; ++b)
        for (Index i = 0; i < n; ++i)
            for (Index j = 0; j < n; ++j) {
                E[b * n * n + j * n + i] = sq.E[i * n + j] + double(b);
                for (int a = 0; a < 2; ++a)
                    dE[2 * (b * n * n + j * n + i) + a] =
                        sq.dE[2 * (i * n + j) + a];
            }
    tsrls_band_grid_2d g{};
    g.n_bands = 2;
    g.shape[0] = g.shape[1] = n;
    g.values = E.data();
    g.values_strides[0] = n * n;
    g.values_strides[1] = 1;
    g.values_strides[2] = n;
    g.gradients = dE.data();
    g.gradients_strides[0] = 2 * n * n;
    g.gradients_strides[1] = 2;
    g.gradients_strides[2] = 2 * n;
    g.gradients_strides[3] = 1;
    Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(7, -4.5, 5.5);
    std::vector<double> N(2 * 7), dos(2 * 7), re(2 * 7), im(2 * 7);
    ASSERT_EQ(tsrls_band_dos_2d(&g, e.data(), 7, nullptr, nullptr,
                                N.data(), dos.data()),
              TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_band_greens_2d(&g, e.data(), 7, nullptr, nullptr,
                                   re.data(), im.data()),
              TSRLS_OK);
    const BandDos d = band_dos(sq.grid(), e);
    const BandGreens gr = band_greens(sq.grid(), e);
    Eigen::VectorXd e1 =
        e.array() - 1.0; // the second copy, shifted by 1
    const BandDos d1 = band_dos(sq.grid(), e1);
    const BandGreens gr1 = band_greens(sq.grid(), e1);
    for (int w = 0; w < 7; ++w) {
        EXPECT_NEAR(N[w], d.N(0, w), 1e-12);
        EXPECT_NEAR(dos[w], d.dos(0, w), 1e-12);
        EXPECT_NEAR(re[w], gr.re_g(0, w), 1e-12);
        EXPECT_NEAR(im[w], gr.im_g(0, w), 1e-12);
        EXPECT_NEAR(N[7 + w], d1.N(0, w), 1e-12);
        EXPECT_NEAR(re[7 + w], gr1.re_g(0, w), 1e-12);
    }
    EXPECT_EQ(tsrls_band_dos_2d(&g, e.data(), -1, nullptr, nullptr,
                                N.data(), dos.data()),
              TSRLS_INVALID_INPUT);

    // the delta-function weights: band 0 as the C++ ones (node i Nb + j
    // whatever the strides); band 1 summed over the nodes as the C DOS
    // above (not node by node as the C++ weights at energies shifted by
    // 1: where the isocontour passes through a node, the transverse cuts
    // depend on the last bits the shift changes)
    tsrls_band_weights* w = nullptr;
    ASSERT_EQ(tsrls_band_delta_weights_2d(&g, e.data(), 7, nullptr,
                                          nullptr, &w),
              TSRLS_OK)
        << tsrls_last_error();
    const int64_t count = tsrls_band_weights_count(w);
    std::vector<int64_t> start(8), band(count), node(count);
    std::vector<double> value(count);
    ASSERT_EQ(tsrls_band_weights_get(w, start.data(), band.data(),
                                     node.data(), value.data()),
              TSRLS_OK);
    tsrls_band_weights_free(w);
    const BandDeltaWeights w0 = band_delta_weights(sq.grid(), e);
    for (int k = 0; k < 7; ++k) {
        std::size_t q = w0.start[k];
        double sum1 = 0.0;
        for (int64_t p = start[k]; p < start[k + 1]; ++p) {
            if (band[p] == 1) {
                sum1 += value[p];
                continue;
            }
            ASSERT_LT(q, w0.value.size());
            EXPECT_EQ(node[p], w0.node[q]);
            EXPECT_EQ(value[p], w0.value[q]);
            ++q;
        }
        EXPECT_EQ(q, std::size_t(w0.start[k + 1]));
        EXPECT_NEAR(sum1, dos[7 + k],
                    1e-12 * std::max(dos[7 + k], 1.0));
    }
    EXPECT_EQ(tsrls_band_delta_weights_2d(&g, e.data(), 7, nullptr,
                                          nullptr, nullptr),
              TSRLS_INVALID_INPUT);
}

TEST(Bands2D, OptionsMaskAndErrors)
{
    const Square sq(8);
    Eigen::VectorXd energies(2);
    energies << -1.0, 1.0;
    SpectraOptions opts;
    opts.volume_prefactor = 2.0;
    opts.degeneracy = 3.0;
    const BandDos d1 = band_dos(sq.grid(), energies);
    const BandDos d6 = band_dos(sq.grid(), energies, opts);
    EXPECT_NEAR(d6.N(0, 1), 6.0 * d1.N(0, 1), 1e-12);
    // two complementary masks (the first four rows of squares, the rest)
    // add up to the whole zone
    std::vector<std::uint8_t> m(64, 0);
    for (int k = 0; k < 64; ++k)
        m[k] = (k / 8) < 4;
    std::vector<std::uint8_t> m2(64);
    for (int k = 0; k < 64; ++k)
        m2[k] = !m[k];
    const BandSquareMask mask =
        BandSquareMask::row_major(m.data(), {1, 8, 8});
    const BandSquareMask mask2 =
        BandSquareMask::row_major(m2.data(), {1, 8, 8});
    const BandDos a = band_dos(sq.grid(), energies, {}, &mask);
    const BandDos b = band_dos(sq.grid(), energies, {}, &mask2);
    EXPECT_NEAR(a.N(0, 0) + b.N(0, 0), d1.N(0, 0), 1e-12);
    EXPECT_NEAR(a.dos(0, 1) + b.dos(0, 1), d1.dos(0, 1), 1e-12);
    const BandSquareMask bad =
        BandSquareMask::row_major(m.data(), {1, 4, 16});
    EXPECT_THROW(band_dos(sq.grid(), energies, {}, &bad), InvalidInput);
    std::vector<double> v(4, 0.0), g(8, 0.0);
    EXPECT_THROW(BandGrid2D(StridedView<const double, 3>::row_major(
                                v.data(), {1, 1, 4}),
                            StridedView<const double, 4>::row_major(
                                g.data(), {1, 1, 4, 2})),
                 InvalidInput);
    v[1] = NAN;
    EXPECT_THROW(BandGrid2D(StridedView<const double, 3>::row_major(
                                v.data(), {1, 2, 2}),
                            StridedView<const double, 4>::row_major(
                                g.data(), {1, 2, 2, 2})),
                 InvalidInput);
}

TEST(Bands2D, VelocityDos)
{
    // g from the same points as band_dos'; by the u <-> v symmetry M_00 =
    // M_11 and M_01 = 0 (to the quadrature's error); by the identity
    // int (dE/du_a)^2 delta(E - E) du = int_{E(u) < E} d^2E/du_a^2 du and
    // d^2E/du^2 + d^2E/dv^2 = -(2 pi)^2 E, the trace's derivative is
    // -(2 pi)^2 E g(E); the C interface's (band, component, energy)
    const Index n = 24;
    const Square sq(n);
    Eigen::VectorXd e(6);
    e << -5.0, -3.1, -1.3, 0.7, 2.9, 2.9 + 1e-4;
    const BandDos d = band_dos(sq.grid(), e);
    const BandVelocityDos v = band_velocity_dos(sq.grid(), e);
    ASSERT_EQ(v.tensor.size(), 3u);
    EXPECT_LT((v.dos - d.dos).abs().maxCoeff(),
              1e-13 * d.dos.abs().maxCoeff());
    const double big = v.tensor[0].abs().maxCoeff();
    EXPECT_EQ(v.tensor[0](0, 0), 0.0);
    EXPECT_LT((v.tensor[0] - v.tensor[1]).abs().maxCoeff(), 1e-6 * big);
    EXPECT_LT(v.tensor[2].abs().maxCoeff(), 1e-6 * big);
    const double slope = (v.total(0)(5) + v.total(1)(5) -
                          v.total(0)(4) - v.total(1)(4)) /
                         1e-4;
    EXPECT_NEAR(slope, -4.0 * pi * pi * 2.9 * d.dos(0, 4),
                1e-3 * std::abs(slope));

    tsrls_band_grid_2d g{};
    g.n_bands = 1;
    g.shape[0] = g.shape[1] = n;
    g.values = sq.E.data();
    g.values_strides[0] = n * n;
    g.values_strides[1] = n;
    g.values_strides[2] = 1;
    g.gradients = sq.dE.data();
    g.gradients_strides[0] = 2 * n * n;
    g.gradients_strides[1] = 2 * n;
    g.gradients_strides[2] = 2;
    g.gradients_strides[3] = 1;
    std::vector<double> t(3 * 6), vg(6);
    ASSERT_EQ(tsrls_band_velocity_dos_2d(&g, e.data(), 6, nullptr,
                                         nullptr, t.data(), vg.data()),
              TSRLS_OK)
        << tsrls_last_error();
    for (int w = 0; w < 6; ++w) {
        EXPECT_NEAR(vg[w], v.dos(0, w), 1e-13 * big);
        for (int c = 0; c < 3; ++c)
            EXPECT_NEAR(t[c * 6 + w], v.tensor[c](0, w), 1e-13 * big);
    }

    // a mask: half the zone's squares, which by the v -> -v symmetry
    // carry half of M_00
    std::vector<std::uint8_t> m(n * n);
    for (Index k = 0; k < n * n; ++k)
        m[k] = (k % n) < n / 2;
    const BandSquareMask mask =
        BandSquareMask::row_major(m.data(), {1, n, n});
    const BandVelocityDos vm =
        band_velocity_dos(sq.grid(), e, {}, &mask);
    EXPECT_LT((2.0 * vm.tensor[0] - v.tensor[0]).abs().maxCoeff(),
              1e-6 * big);
}

TEST(Bands2D, DeltaWeights)
{
    // the delta-function weights: summed over the nodes they are band_dos'
    // g; on the isocontour cos 2 pi u + cos 2 pi v = -E / 2, so by the u <->
    // v symmetry int cos(2 pi u) delta(E - E(k)) = -E / 4 g(E), which the
    // weights reproduce from the nodes' values to the error of the bilinear
    // interpolation, O(h^2)
    Eigen::VectorXd energies(5);
    energies << -5.0, -3.1, -1.3, 0.7, 2.9;
    auto worst_cos_error = [&](Index n) {
        const Square sq(n);
        const BandDos d = band_dos(sq.grid(), energies);
        const BandDeltaWeights w =
            band_delta_weights(sq.grid(), energies);
        EXPECT_EQ(w.start.size(), std::size_t(energies.size() + 1));
        EXPECT_EQ(w.start[1], 0); // below the band
        double worst = 0.0;
        for (Index k = 1; k < energies.size(); ++k) {
            double sum = 0.0, cos_sum = 0.0;
            for (Index p = w.start[k]; p < w.start[k + 1]; ++p) {
                EXPECT_EQ(w.band[p], 0);
                EXPECT_GT(w.value[p], 0.0);
                if (p > w.start[k]) // sorted by node
                    EXPECT_LT(w.node[p - 1], w.node[p]);
                sum += w.value[p];
                cos_sum += w.value[p] *
                           std::cos(2.0 * pi * double(w.node[p] / n) /
                                    double(n));
            }
            EXPECT_NEAR(sum, d.dos(0, k), 1e-12 * d.dos(0, k));
            worst =
                std::max(worst, std::abs(cos_sum + energies[k] / 4.0 *
                                                       d.dos(0, k)) /
                                    d.dos(0, k));
        }
        return worst;
    };
    const double e32 = worst_cos_error(32), e64 = worst_cos_error(64);
    EXPECT_LT(e32, 5e-3);
    EXPECT_GT(e32 / e64, 3.5);

    const Index n = 32;
    const Square sq(n);
    const BandDeltaWeights w = band_delta_weights(sq.grid(), energies);

    // the same with any number of threads
    for (const int threads : {1, 3}) {
        SpectraOptions o;
        o.num_threads = threads;
        const BandDeltaWeights wt =
            band_delta_weights(sq.grid(), energies, o);
        EXPECT_EQ(wt.start, w.start);
        EXPECT_EQ(wt.node, w.node);
        EXPECT_EQ(wt.value, w.value);
    }

    // a mask: half the zone's squares; the options' prefactors
    std::vector<std::uint8_t> m(n * n);
    for (Index k = 0; k < n * n; ++k)
        m[k] = (k / n) < n / 2;
    const BandSquareMask mask =
        BandSquareMask::row_major(m.data(), {1, n, n});
    SpectraOptions o;
    o.volume_prefactor = 2.0;
    const BandDeltaWeights wm =
        band_delta_weights(sq.grid(), energies, o, &mask);
    const BandDos dm = band_dos(sq.grid(), energies, o, &mask);
    for (Index k = 1; k < energies.size(); ++k) {
        double sum = 0.0;
        for (Index p = wm.start[k]; p < wm.start[k + 1]; ++p)
            sum += wm.value[p];
        EXPECT_NEAR(sum, dm.dos(0, k), 1e-12 * dm.dos(0, k));
    }
}

TEST(Patch2D, CertifiedLeafAgainstClosedForms)
{
    // E = (x - 1/2)^2 + 0.3 y on the unit square is certified along y,
    // where the crossing A = (W - u^2) / 0.3 (u = x - 1/2) is a polynomial
    // of x: N = int clip(A, 0, 1) dx and g = int [0 < A < 1] / 0.3 dx are
    // integrals of polynomials between the x where the clipping changes,
    // Re G = int ln|(W - u^2) / (W - u^2 - 0.3)| / 0.3 dx by a Gauss rule
    // graded toward the x where its logarithms are singular
    patch_2d::Coefficients c{};
    c[0][0] = 0.25;
    c[1][0] = -1.0;
    c[2][0] = 1.0;
    c[0][1] = 0.3;
    std::vector<patch_2d::Leaf> leaves;
    patch_2d::decompose(c, 0.0, 1.0, 0.0, 1.0, 0, 6, leaves);
    ASSERT_EQ(leaves.size(), 1u);
    ASSERT_EQ(leaves[0].axis, 1);
    const line::GaussRule01& r = line::gauss_rule01(4);
    auto points = [](double W, std::initializer_list<double> ks) {
        std::vector<double> xb{0.0, 1.0};
        for (double k : ks) {
            const double u2 = W - k;
            if (u2 > 0.0 && u2 < 0.25)
                for (double sg : {-1.0, 1.0})
                    xb.push_back(0.5 + sg * std::sqrt(u2));
        }
        std::sort(xb.begin(), xb.end());
        return xb;
    };
    double en = 0.0, eg = 0.0, er = 0.0, gs = 0.0, rs = 0.0;
    for (int k = 0; k <= 60; ++k) {
        const double W = -0.02 + 0.006 * k;
        double n = 0.0, g = 0.0, re = 0.0;
        const std::vector<double> xb = points(W, {0.0, 0.3});
        for (std::size_t i = 0; i + 1 < xb.size(); ++i)
            for (std::size_t j = 0; j < r.x.size(); ++j) {
                const double x = xb[i] + (xb[i + 1] - xb[i]) * r.x[j];
                const double wt = (xb[i + 1] - xb[i]) * r.w[j];
                const double A = (W - (x - 0.5) * (x - 0.5)) / 0.3;
                n += wt * std::clamp(A, 0.0, 1.0);
                g += wt * (A > 0.0 && A < 1.0 ? 1.0 / 0.3 : 0.0);
            }
        for (std::size_t i = 0; i + 1 < xb.size(); ++i) {
            const double p = xb[i], q = xb[i + 1], d = 0.5 * (q - p);
            for (int lev = 1; lev <= 45; ++lev)
                for (int side = 0; side < 2; ++side) {
                    const double s0 = d * std::ldexp(1.0, -lev),
                                 s1 = d * std::ldexp(1.0, 1 - lev);
                    for (std::size_t j = 0; j < r.x.size(); ++j) {
                        const double x =
                            side ? q - s0 - (s1 - s0) * r.x[j]
                                 : p + s0 + (s1 - s0) * r.x[j];
                        const double a = W - (x - 0.5) * (x - 0.5);
                        re += (s1 - s0) * r.w[j] *
                              std::log(std::abs(a / (a - 0.3))) / 0.3;
                    }
                }
        }
        double ln, lg, lr;
        patch_2d::leaf_integrals(c, leaves[0], W, true, ln, lg, lr);
        en = std::max(en, std::abs(ln - n));
        eg = std::max(eg, std::abs(lg - g));
        er = std::max(er, std::abs(lr - re));
        gs = std::max(gs, g);
        rs = std::max(rs, std::abs(re));
    }
    EXPECT_LT(en, 1e-13);
    EXPECT_LT(eg, 1e-12 * gs);
    EXPECT_LT(er, 3e-5 * rs);
    // a quadratic along y: the crossing Y = (sqrt(0.09 + 0.8 a) - 0.3) /
    // 0.4 (a = W - u^2) and g = 1 / (0.3 + 0.4 Y) are analytic across the
    // leaf but not polynomials, with a branch point (the turning point of
    // the isocontour at y = -0.75) at x = -0.1 for W = 1/4, just outside
    // the leaf, which the six transverse nodes resolve to ~1e-4
    c[0][2] = 0.2;
    leaves.clear();
    patch_2d::decompose(c, 0.0, 1.0, 0.0, 1.0, 0, 6, leaves);
    double en2 = 0.0, eg2 = 0.0, gs2 = 0.0;
    for (int k = 0; k <= 60; ++k) {
        const double W = -0.02 + 0.0125 * k;
        double n = 0.0, g = 0.0;
        const std::vector<double> xb = points(W, {0.0, 0.5});
        for (std::size_t i = 0; i + 1 < xb.size(); ++i)
            for (std::size_t j = 0; j < r.x.size(); ++j) {
                const double x = xb[i] + (xb[i + 1] - xb[i]) * r.x[j];
                const double wt = (xb[i + 1] - xb[i]) * r.w[j];
                const double a = W - (x - 0.5) * (x - 0.5);
                if (a <= 0.0)
                    continue;
                if (a >= 0.5) {
                    n += wt;
                    continue;
                }
                const double Y =
                    (std::sqrt(0.09 + 0.8 * a) - 0.3) / 0.4;
                n += wt * Y;
                g += wt / (0.3 + 0.4 * Y);
            }
        double ln = 0.0, lg = 0.0, lr = 0.0;
        for (const patch_2d::Leaf& l : leaves) {
            double a1, a2, a3;
            patch_2d::leaf_integrals(c, l, W, false, a1, a2, a3);
            ln += a1;
            lg += a2;
        }
        en2 = std::max(en2, std::abs(ln - n));
        eg2 = std::max(eg2, std::abs(lg - g));
        gs2 = std::max(gs2, g);
    }
    ASSERT_EQ(leaves.size(), 1u);
    EXPECT_LT(en2, 1e-4);
    EXPECT_LT(eg2, 2e-4 * gs2);
}

// E = alpha ((b + L u)^2 + v^2), L = 1 - b, on the unit square is
// monotone along u (certified at once, whatever the depth), and its
// isocontour W = alpha R^2 is a circle whose turning point (where dE/du =
// 0) lies b / L outside the face u = 0. g = acos(b / R) / (2 alpha L)
// exactly; the transverse integrand 1 / |dE/du| has a square-root
// singularity just beyond the interval's end, at a distance ~ b^2 / (2 R).
// With `axis` = 1 the roles of u and v swap; with `high` the turning point
// lies beyond the other face (u -> 1 - u).
namespace
{

struct NearMiss
{
    static constexpr double alpha = 1.3, R = 0.2;
    patch_2d::Coefficients c{};
    double W = alpha * R * R, exact;
    NearMiss(double ratio, int axis, bool high)
    {
        const double b = ratio * R, L = 1.0 - b;
        // along u: alpha (b + L u)^2, or alpha (1 - L u)^2 mirrored
        double a[3] = {alpha * b * b, 2.0 * alpha * b * L,
                       alpha * L * L};
        if (high) {
            a[0] = alpha;
            a[1] = -2.0 * alpha * L;
        }
        for (int k = 0; k < 3; ++k)
            (axis == 0 ? c[k][0] : c[0][k]) = a[k];
        (axis == 0 ? c[0][2] : c[2][0]) = alpha;
        exact = std::acos(ratio) / (2.0 * alpha * L);
    }
};

} // namespace

TEST(Patch2D, DeltaMeasureNearAnExteriorTurningPoint)
{
    // (NearMiss) both line axes and faces; points and integrals alike
    double worst = 0.0;
    for (double ratio : {0.5, 0.2, 0.05, 0.01, 1e-3, 1e-4, 1e-6})
        for (int axis : {0, 1})
            for (bool high : {false, true}) {
                const NearMiss nm(ratio, axis, high);
                const patch_2d::Coefficients& c = nm.c;
                const double W = nm.W, exact = nm.exact;
                std::vector<patch_2d::Leaf> leaves;
                patch_2d::decompose(c, 0.0, 1.0, 0.0, 1.0, 0, 10,
                                    leaves);
                double g = 0.0, points = 0.0;
                for (const patch_2d::Leaf& l : leaves) {
                    double n, lg, re;
                    patch_2d::leaf_integrals(c, l, W, false, n, lg, re);
                    g += lg;
                    patch_2d::leaf_points(
                        c, l, W, [&](double, double, double weight) {
                            EXPECT_GT(weight, 0.0);
                            points += weight;
                        });
                }
                EXPECT_NEAR(points, g, 1e-12 * exact);
                const double err = std::abs(g / exact - 1.0);
                EXPECT_LT(err, 1e-6)
                    << fmt::format("b/R {:g}, axis {}, {} face", ratio,
                                   axis, high ? "high" : "low");
                worst = std::max(worst, err);
            }
    fmt::print("largest relative error of g: {:.2e}\n", worst);
}

TEST(Pairs2D, DeltaMeasureNearAnExteriorTurningPoint)
{
    // the same isocontour through a pair's block: H = S/2 + v.sigma/2 with
    // S = E + E2, v = (0, 0, E2 - E) and E2 = 5 above E everywhere, so the
    // pair's lower band is NearMiss's E and its g the same
    double worst = 0.0;
    for (double ratio : {0.5, 0.2, 0.05, 0.01, 1e-3, 1e-4, 1e-6})
        for (int axis : {0, 1})
            for (bool high : {false, true}) {
                const NearMiss nm(ratio, axis, high);
                pairs2d::Patch p{};
                p.S = nm.c;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        p.v[2][i][j] = -nm.c[i][j];
                p.S[0][0] += 5.0;
                p.v[2][0][0] += 5.0;
                const double err = std::abs(
                    pairs2d::square_integrals(p, nm.W, false).g /
                        nm.exact -
                    1.0);
                EXPECT_LT(err, 1e-6)
                    << fmt::format("b/R {:g}, axis {}, {} face", ratio,
                                   axis, high ? "high" : "low");
                worst = std::max(worst, err);
            }
    fmt::print("largest relative error of the pair's g: {:.2e}\n",
               worst);
}
