#include "band_integrals.hpp"
#include "band_patches.hpp"
#include "cardano.hpp"
#include "cubic_line.hpp"
#include "line_tools.hpp"
#include "hermite.hpp"
#include "quadrature.hpp"
#include "tres_serols/bands.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;
using boost::math::double_constants::two_pi;

namespace
{

// A small band structure on a grid: band b is
//   E_b(u) = b + (1 + b) * (3 - cos 2pi u - cos 2pi v - cos 2pi w) / 2
// (they overlap, which the engine allows), stored row-major.
struct CosineBands
{
    Index n_bands, na, nb, nc;
    std::vector<double> values, gradients;

    CosineBands(Index n_bands, Index na, Index nb, Index nc)
        : n_bands(n_bands),
          na(na),
          nb(nb),
          nc(nc),
          values(n_bands * na * nb * nc),
          gradients(3 * values.size())
    {
        Index p = 0;
        for (Index b = 0; b < n_bands; ++b)
            for (Index i = 0; i < na; ++i)
                for (Index j = 0; j < nb; ++j)
                    for (Index k = 0; k < nc; ++k, ++p) {
                        const double u[3] = {double(i) / na,
                                             double(j) / nb,
                                             double(k) / nc};
                        const double amp = 0.5 * (1.0 + b);
                        values[p] =
                            b + amp * (3.0 - std::cos(two_pi * u[0]) -
                                       std::cos(two_pi * u[1]) -
                                       std::cos(two_pi * u[2]));
                        for (int a = 0; a < 3; ++a)
                            gradients[3 * p + a] =
                                amp * two_pi * std::sin(two_pi * u[a]);
                    }
    }

    BandGrid grid() const
    {
        return BandGrid(
            StridedView<const double, 4>::row_major(
                values.data(), {n_bands, na, nb, nc}),
            StridedView<const double, 5>::row_major(
                gradients.data(), {n_bands, na, nb, nc, 3}));
    }
};

} // namespace

TEST(GridShape, WrapsAndRejectsSmallSizes)
{
    const GridShape s(4, 5, 6);
    EXPECT_EQ(s.n_nodes(), 120);
    EXPECT_EQ(s.wrap(-1, 0), 3);
    EXPECT_EQ(s.wrap(5, 1), 0);
    EXPECT_EQ(s.flat(4, 0, 0), 0);
    EXPECT_EQ(s.unflat(s.flat(1, 2, 3)),
              (std::array<Index, 3>{1, 2, 3}));
    EXPECT_THROW(GridShape(1, 4, 4), InvalidInput);
}

TEST(Hermite, ReproducesACubicPolynomial)
{
    // f = x^3 - 2 x y + y^2 z + x y z: cubic per axis, so the patch is exact
    auto f = [](double x, double y, double z) {
        return x * x * x - 2 * x * y + y * y * z + x * y * z;
    };
    hermite::CornerData d;
    int row = 0;
    for (const auto& c : hermite::CORNERS) {
        const double x = c[0], y = c[1], z = c[2];
        d[row++] = f(x, y, z);
        d[row++] = 3 * x * x - 2 * y + y * z;
        d[row++] = -2 * x + 2 * y * z + x * z;
        d[row++] = y * y + x * y;
        d[row++] = -2 + z;
        d[row++] = 2 * y + x;
        d[row++] = y;
        d[row++] = 1;
    }
    const auto c = hermite::coefficients(d);
    const double x = 0.3, y = 0.7, z = 0.45;
    double v = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                v += c[16 * i + 4 * j + k] * std::pow(x, i) *
                     std::pow(y, j) * std::pow(z, k);
    EXPECT_NEAR(v, f(x, y, z), 1e-13);
}

TEST(Cardano, RootsAreAccurateWhenTheDepressedCubicHasSmallP)
{
    // a line of a CsCl band (p = -9e-6), where the formula with the other
    // sign of the discriminant's root cancels to noise; the roots are
    // -0.0747 and 1.535 +- 0.929i
    const double a[4] = {2.2946704575098757 - 2.2463772676214213,
                         0.60068889494899702, -0.6017385759148095,
                         0.20092941896172087};
    const auto z = cardano_roots(a[3], a[2], a[1], a[0]);
    int n_real = 0;
    for (const auto& zi : z)
        if (std::abs(zi.imag()) < 1e-6) {
            ++n_real;
            EXPECT_NEAR(zi.real(), -0.0746715, 1e-7);
        }
    EXPECT_EQ(n_real, 1);

    // a badly scaled cubic, roots 1.53e-4 and -667 +- 385i: the small root
    // from Vieta's product, not from t - b/3, which cancels
    const double s[4] = {0.054197811767039417, -353.82377353616693,
                         -0.79553209892370091, -0.00059622083804478088};
    const auto zs = cardano_roots(s[3], s[2], s[1], s[0]);
    const auto small =
        *std::min_element(zs.begin(), zs.end(), [](auto x, auto y) {
            return std::abs(x) < std::abs(y);
        });
    EXPECT_NEAR(small.real(), 1.5317736442513262e-4, 1e-18);

    // residuals relative to the size of the terms, on random cubics and
    // on cubics shifted to make p vanish (a2^2 = 3 a1 a3)
    std::mt19937 gen(7);
    auto rnd = [&gen] { return 2.0 * double(gen()) / gen.max() - 1.0; };
    for (int t = 0; t < 2000; ++t) {
        double c[4] = {rnd(), rnd(), rnd(), rnd()};
        if (t % 2)
            c[1] = c[2] * c[2] / (3.0 * c[3]) * (1.0 + 1e-9 * rnd());
        for (const auto& zi : cardano_roots(c[3], c[2], c[1], c[0])) {
            const std::complex<double> r =
                ((c[3] * zi + c[2]) * zi + c[1]) * zi + c[0];
            const double scale = std::abs(c[3] * zi * zi * zi) +
                                 std::abs(c[2] * zi * zi) +
                                 std::abs(c[1] * zi) + std::abs(c[0]);
            EXPECT_LT(std::abs(r), 1e-10 * scale) << "cubic " << t;
        }
    }
}

namespace
{

// PV int_0^1 dx / (W - A(x)) with A(x) - W = (x - za)(x - zb)(x - zc),
// za, zb outside [0, 1] and zc inside: with g(x) = -1 / ((x - za)(x - zb)),
// smooth on [0, 1], it is int (g(x) - g(zc)) / (x - zc) dx + g(zc)
// ln((1 - zc) / zc), the first term by 128-point Gauss-Legendre (exact to
// rounding for these smooth integrands).
double pv_reference(std::complex<double> za, std::complex<double> zb,
                    double zc)
{
    auto g = [&](double x) {
        return -1.0 / ((x - za) * (x - zb)).real();
    };
    const line::GaussRule01& rule = line::gauss_rule01(10);
    double sum = 0.0;
    for (std::size_t i = 0; i < rule.x.size(); ++i)
        sum += rule.w[i] * (g(rule.x[i]) - g(zc)) / (rule.x[i] - zc);
    return sum + g(zc) * std::log((1.0 - zc) / zc);
}

} // namespace

TEST(CubicLine, PartialFractionsAccurateForClosePairs)
{
    const std::complex<double> zc(0.4, 0.0);
    // two real roots at distance d around 1.6: the separate poles cancel
    // as eps / d, the merged double root errs as (d / D)^2; the crossover
    // (d ~ 2e-6 here) keeps both near eps^(2/3)
    for (double d : {5e-4, 1e-5, 3e-6, 1e-6, 1e-8, 1e-10}) {
        const std::complex<double> za(1.6 + 0.5 * d, 0.0),
            zb(1.6 - 0.5 * d, 0.0);
        const double ref = pv_reference(za, zb, zc.real());
        const double got =
            cubic_line::pv_integral({{za, zb, zc}, 3, 1.0}, 0.0, 1.0);
        EXPECT_NEAR(got, ref, 1e-10 * std::abs(ref))
            << "real pair, d " << d;
    }
    // the same at a distance D from the third root; the references are from
    // the separate poles in 60-digit arithmetic
    for (const auto& [D, ref] : std::vector<std::pair<double, double>>{
             {0.01, -1.6033443582343423},
             {0.001, -1.7226314193886292},
             {0.0001, -1.7347610347794433}}) {
        const double a = 0.4 + D, b = a + 4e-6 * D;
        const double got =
            cubic_line::pv_integral({{a, b, zc}, 3, 1.0}, 0.0, 1.0);
        EXPECT_NEAR(got, ref, 1e-6 * std::abs(ref))
            << "real pair, D " << D;
    }
    // a conjugate pair just beyond the end of the line: no cancellation,
    // and merging it would lose the pair's sharp peak
    for (double d : {1e-2, 1e-3, 1e-4, 2e-5, 1e-6}) {
        const std::complex<double> za(1.05, 0.5 * d),
            zb(1.05, -0.5 * d);
        const double ref = pv_reference(za, zb, zc.real());
        const double got =
            cubic_line::pv_integral({{za, zb, zc}, 3, 1.0}, 0.0, 1.0);
        EXPECT_NEAR(got, ref, 1e-12 * std::abs(ref))
            << "conjugate pair, d " << d;
    }
}

TEST(BandSpectra, SumRuleScalingAndMask)
{
    const CosineBands cb(2, 8, 8, 6);
    const BandGrid grid = cb.grid();
    Eigen::VectorXd e(3);
    e << -0.5, 1.7, 20.0; // below, inside, above everything
    const BandDos s = band_dos(grid, e);
    for (Index b = 0; b < 2; ++b) {
        EXPECT_NEAR(s.N(b, 0), 0.0, 1e-12);
        EXPECT_NEAR(s.N(b, 2), 1.0, 1e-10); // one state per band
    }
    EXPECT_GT(s.dos(0, 1), 0.0);
    const BandGreens gr = band_greens(grid, e);

    SpectraOptions o;
    o.degeneracy = 2.0;
    o.volume_prefactor = 3.0;
    const BandDos s6 = band_dos(grid, e, o);
    const BandGreens g6 = band_greens(grid, e, o);
    EXPECT_TRUE(((s6.N - 6.0 * s.N).abs() < 1e-12).all());
    EXPECT_TRUE(((g6.re_g - 6.0 * gr.re_g).abs() < 1e-12).all());
    EXPECT_TRUE(((g6.im_g + 6.0 * pi * s.dos).abs() < 1e-12).all());

    // masking band 1 out entirely leaves band 0 unchanged and band 1 empty
    std::vector<std::uint8_t> flags(2 * 8 * 8 * 6, 0);
    std::fill(flags.begin(), flags.begin() + 8 * 8 * 6, 1);
    const auto mask =
        BandCubeMask::row_major(flags.data(), {2, 8, 8, 6});
    const BandDos sm = band_dos(grid, e, {}, &mask);
    EXPECT_TRUE(((sm.N.row(0) - s.N.row(0)).abs() < 1e-14).all());
    EXPECT_TRUE((sm.N.row(1) == 0.0).all());
}

TEST(BandSpectra, TheTwoPathsAgree)
{
    // g from the DOS path (which skips every energy a leaf's band does not
    // reach) is -Im G / pi from the Green's-function path
    const CosineBands cb(3, 8, 7, 6);
    const BandGrid grid = cb.grid();
    const Eigen::VectorXd e =
        Eigen::VectorXd::LinSpaced(200, -1.0, 12.0);
    const BandDos s = band_dos(grid, e);
    const BandGreens g = band_greens(grid, e);
    const double scale = s.dos.abs().maxCoeff();
    EXPECT_LT((s.dos + g.im_g / pi).abs().maxCoeff(), 1e-12 * scale);
    EXPECT_GT(g.re_g.abs().maxCoeff(), 0.0);
}

TEST(BandNodeWeights, SumOverNodesIsTheBandsGAndReG)
{
    // with f = 1 at every node the trilinear interpolant is 1: the weights
    // summed over the nodes are g and Re G (an odd axis exercises the
    // third color of the parallel accumulation)
    const CosineBands cb(2, 6, 5, 4);
    const BandGrid grid = cb.grid();
    const Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(60, -0.5, 8.0);
    const BandDos d = band_dos(grid, e);
    const BandGreens g = band_greens(grid, e);
    const Index n_nodes = grid.shape().n_nodes();
    for (const bool greens : {false, true}) {
        const BandNodeWeights w =
            band_node_weights(grid, e, {}, nullptr, greens);
        EXPECT_EQ(w.pv.size() == 0, !greens);
        for (Index b = 0; b < 2; ++b)
            for (Index k = 0; k < e.size(); ++k) {
                const double sd =
                    w.delta.col(k).segment(b * n_nodes, n_nodes).sum();
                EXPECT_NEAR(sd, d.dos(b, k),
                            1e-12 * d.dos.abs().maxCoeff());
                if (greens) {
                    const double sp =
                        w.pv.col(k).segment(b * n_nodes, n_nodes).sum();
                    EXPECT_NEAR(sp, g.re_g(b, k),
                                1e-12 * g.re_g.abs().maxCoeff());
                }
            }
    }
}

TEST(BandSpectra, RangeFilterChangesNothing)
{
    // the DOS path skips the cubes that no energy reaches: N, g and the
    // node weights must be exactly those of the full scan, also for
    // energies just beyond the bands' extrema (where the fallback leaves of
    // a shallow max_depth reach slightly beyond the sampled values)
    const CosineBands cb(2, 8, 7, 6);
    const BandGrid grid = cb.grid();
    // band 0: [0, 3], band 1: [1, 7]
    Eigen::VectorXd e(9);
    e << -1e-7, 1e-9, 0.05, 0.3, 1.0 - 1e-8, 1.0 + 1e-8, 2.9,
        3.0 + 1e-9, 7.0 + 1e-7;
    for (const int depth : {1, 6}) {
        SpectraOptions o;
        o.max_depth = depth;
        const BandIntegrals a =
            band_integrals(grid, e, o, nullptr, false, true);
        const BandIntegrals b =
            band_integrals(grid, e, o, nullptr, false, false);
        EXPECT_TRUE((a.N == b.N).all()) << "depth " << depth;
        EXPECT_TRUE((a.dos == b.dos).all()) << "depth " << depth;
        const BandNodeWeights wa =
            band_node_weights(grid, e, o, nullptr, false, true);
        const BandNodeWeights wb =
            band_node_weights(grid, e, o, nullptr, false, false);
        EXPECT_TRUE((wa.delta.array() == wb.delta.array()).all())
            << "depth " << depth;
    }
}

TEST(BandDeltaWeights, MatchTheDenseWeightsAndTheDos)
{
    const CosineBands cb(2, 6, 5, 4);
    const BandGrid grid = cb.grid();
    Eigen::VectorXd e(5);
    e << -0.5, 0.7, 1.9, 2.95, 4.2;
    const Index n_nodes = grid.shape().n_nodes();
    const BandDos d = band_dos(grid, e);
    const BandNodeWeights dense =
        band_node_weights(grid, e, {}, nullptr, false);
    const BandDeltaWeights w = band_delta_weights(grid, e);
    ASSERT_EQ(w.start.size(), std::size_t(e.size() + 1));
    EXPECT_EQ(w.start.front(), 0);
    EXPECT_EQ(w.start.back(), Index(w.value.size()));
    EXPECT_EQ(w.start[1], 0); // below both bands
    const double tol = 1e-13 * dense.delta.cwiseAbs().maxCoeff();
    for (Index k = 0; k < e.size(); ++k) {
        Eigen::VectorXd sparse = Eigen::VectorXd::Zero(2 * n_nodes);
        for (Index p = w.start[k]; p < w.start[k + 1]; ++p) {
            EXPECT_GT(w.value[p], 0.0);
            if (p > w.start[k]) // sorted by band, then node
                EXPECT_LT(std::make_pair(w.band[p - 1], w.node[p - 1]),
                          std::make_pair(w.band[p], w.node[p]));
            sparse(w.band[p] * n_nodes + w.node[p]) = w.value[p];
        }
        EXPECT_LT((sparse - dense.delta.col(k)).cwiseAbs().maxCoeff(),
                  tol);
        for (Index b = 0; b < 2; ++b)
            EXPECT_NEAR(sparse.segment(b * n_nodes, n_nodes).sum(),
                        d.dos(b, k), 1e-12 * d.dos.abs().maxCoeff());
    }

    // the same with any number of threads
    for (const int threads : {1, 3}) {
        SpectraOptions o;
        o.num_threads = threads;
        const BandDeltaWeights wt = band_delta_weights(grid, e, o);
        EXPECT_EQ(wt.start, w.start);
        EXPECT_EQ(wt.band, w.band);
        EXPECT_EQ(wt.node, w.node);
        EXPECT_EQ(wt.value, w.value);
    }

    // the mask: band 1 alone
    std::vector<std::uint8_t> flags(2 * n_nodes, 0);
    std::fill(flags.begin() + n_nodes, flags.end(), 1);
    const auto mask =
        BandCubeMask::row_major(flags.data(), {2, 6, 5, 4});
    const BandDeltaWeights wm = band_delta_weights(grid, e, {}, &mask);
    for (Index p = 0; p < Index(wm.value.size()); ++p)
        EXPECT_EQ(wm.band[p], 1);
    EXPECT_GT(wm.value.size(), 0u);
}

TEST(BandVelocityDos, GIsTheDosAndTheTensorIsCubic)
{
    // on a cubic grid the tensor of these cubic bands is M_00 = M_11 = M_22
    // and diagonal, to the quadrature's error (the leaves and lines are not
    // symmetric under the cube's permutations)
    const CosineBands cb(2, 8, 8, 8);
    const BandGrid grid = cb.grid();
    Eigen::VectorXd e(5);
    e << -0.5, 0.7, 1.9, 2.95, 4.2;
    const BandDos d = band_dos(grid, e);
    const BandVelocityDos v = band_velocity_dos(grid, e);
    ASSERT_EQ(v.tensor.size(), 6u);
    EXPECT_LT((v.dos - d.dos).abs().maxCoeff(),
              1e-13 * d.dos.abs().maxCoeff());
    const double big = v.tensor[0].abs().maxCoeff();
    EXPECT_GT(big, 0.0);
    for (int c = 1; c < 3; ++c)
        EXPECT_LT((v.tensor[c] - v.tensor[0]).abs().maxCoeff(),
                  1e-4 * big);
    for (int c = 3; c < 6; ++c)
        EXPECT_LT(v.tensor[c].abs().maxCoeff(), 1e-6 * big);
    EXPECT_TRUE((v.tensor[0].col(0) == 0.0).all()); // below both bands
    EXPECT_NEAR(v.total(0)(1), v.tensor[0].col(1).sum(), 1e-14 * big);

    // the same with any number of threads, and the mask: band 1 alone
    SpectraOptions o;
    o.num_threads = 3;
    o.degeneracy = 2.0;
    const BandVelocityDos vt = band_velocity_dos(grid, e, o);
    for (int c = 0; c < 6; ++c)
        EXPECT_LT((vt.tensor[c] - 2.0 * v.tensor[c]).abs().maxCoeff(),
                  1e-13 * big);
    const Index n_nodes = grid.shape().n_nodes();
    std::vector<std::uint8_t> flags(2 * n_nodes, 0);
    std::fill(flags.begin() + n_nodes, flags.end(), 1);
    const auto mask =
        BandCubeMask::row_major(flags.data(), {2, 8, 8, 8});
    const BandVelocityDos vm = band_velocity_dos(grid, e, {}, &mask);
    EXPECT_TRUE((vm.tensor[0].row(0) == 0.0).all());
    EXPECT_LT(
        (vm.tensor[0].row(1) - v.tensor[0].row(1)).abs().maxCoeff(),
        1e-13 * big);
}

TEST(CApi, BandVelocityDos)
{
    const CosineBands cb(2, 6, 5, 4);
    const double e[3] = {0.7, 1.9, 4.2};
    tsrls_band_grid g{};
    g.n_bands = 2;
    g.shape[0] = 6;
    g.shape[1] = 5;
    g.shape[2] = 4;
    g.values = cb.values.data();
    const int64_t vs[4] = {6 * 5 * 4, 5 * 4, 4, 1};
    const int64_t gs[5] = {3 * 6 * 5 * 4, 3 * 5 * 4, 3 * 4, 3, 1};
    std::copy(vs, vs + 4, g.values_strides);
    g.gradients = cb.gradients.data();
    std::copy(gs, gs + 5, g.gradients_strides);
    std::vector<double> tensor(2 * 6 * 3), dos(2 * 3);
    SpectraOptions o;
    o.num_threads = 1;
    tsrls_spectra_options co;
    tsrls_spectra_options_default(&co);
    co.num_threads = 1;
    ASSERT_EQ(tsrls_band_velocity_dos(&g, e, 3, &co, nullptr,
                                      tensor.data(), dos.data()),
              TSRLS_OK)
        << tsrls_last_error();
    const BandVelocityDos ref = band_velocity_dos(
        cb.grid(), Eigen::Map<const Eigen::VectorXd>(e, 3), o);
    // (band, component, energy)
    for (int b = 0; b < 2; ++b)
        for (int w = 0; w < 3; ++w) {
            EXPECT_EQ(dos[b * 3 + w], ref.dos(b, w));
            for (int c = 0; c < 6; ++c)
                EXPECT_EQ(tensor[(b * 6 + c) * 3 + w],
                          ref.tensor[c](b, w));
        }
    EXPECT_EQ(tsrls_band_velocity_dos(&g, e, 3, nullptr, nullptr,
                                      nullptr, dos.data()),
              TSRLS_INVALID_INPUT);
}

TEST(Quadrature, LinesOfLowerDegree)
{
    // W = 1.5 x + 2.5 y + 3.5 z + 0.7 x^2 - 0.4 y z, exactly linear along z
    // (and quadratic along x): every per-band rule (N, g, Re G, the corner
    // weights with and without a phase, the quadrature points) must be
    // finite and continuous with the same patch plus eps (x^3 + y^3 + z^3)
    std::array<double, 64> c{}, ce{};
    c[16] = 1.5; // x
    c[4] = 2.5;  // y
    c[1] = 3.5;  // z
    c[32] = 0.7; // x^2
    c[5] = -0.4; // y z
    ce = c;
    const double eps = 1e-7;
    for (const int k : {48, 12, 3})
        ce[k] = eps;
    const std::vector<double> W{0.5, 2.0, 4.0, 6.5, 9.0};
    const std::size_t n = W.size();
    struct Result
    {
        std::vector<double> vol, regf, dos, pv, delta, points;
        std::vector<std::complex<double>> ppv, pdelta;
    };
    auto run = [&](const std::array<double, 64>& a) {
        Result r;
        r.vol.assign(n, 0.0);
        r.regf.assign(n, 0.0);
        r.dos.assign(n, 0.0);
        r.pv.assign(8 * n, 0.0);
        r.delta.assign(8 * n, 0.0);
        r.ppv.assign(2 * 8 * n, 0.0);
        r.pdelta.assign(2 * 8 * n, 0.0);
        const std::vector<Leaf> leaves =
            build_leaf_decomposition(a.data(), 6);
        cube_scan(a.data(), leaves, W, r.vol, r.regf, r.dos);
        cube_scan_corners(a.data(), leaves, W, r.pv, r.delta);
        cube_scan_phase_corners(a.data(), leaves, W,
                                {{0.0, 0.0, 0.0}, {0.3, -0.2, 0.5}},
                                r.ppv, r.pdelta);
        r.points.assign(n, 0.0);
        cube_scan_points(a.data(), leaves, W,
                         [&](std::size_t w,
                             const std::array<double, 3>& x,
                             double weight) {
                             r.points[w] += weight * (1.0 + x[2]);
                         });
        return r;
    };
    const Result a = run(c), b = run(ce);
    auto close = [&](const auto& x, const auto& y, const char* what) {
        ASSERT_EQ(x.size(), y.size()) << what;
        double scale = 0.0;
        for (const auto& v : y)
            scale = std::max(scale, std::abs(v));
        for (std::size_t k = 0; k < x.size(); ++k) {
            EXPECT_TRUE(std::isfinite(std::abs(x[k])))
                << what << " " << k;
            EXPECT_NEAR(std::abs(x[k] - y[k]), 0.0, 1e-5 * scale)
                << what << " " << k;
        }
    };
    close(a.vol, b.vol, "N");
    close(a.regf, b.regf, "Re G");
    close(a.dos, b.dos, "g");
    close(a.pv, b.pv, "corner pv");
    close(a.delta, b.delta, "corner delta");
    close(a.ppv, b.ppv, "phase pv");
    close(a.pdelta, b.pdelta, "phase delta");
    close(a.points, b.points, "points");
}

TEST(Quadrature, DeltaMeasureNearAnExteriorTurningPoint)
{
    // E = alpha ((b + L u)^2 + v^2 + w^2), L = 1 - b, on the unit cube (u
    // along `axis`, u -> 1 - u with `high`): at W = alpha R^2 a sphere
    // centered b / L outside the face u = 0, so the isosurface turns (dE/du
    // = 0) just beyond the face, where the lines' 1 / |dE/du| has a
    // square-root singularity just past the transverse segments' ends. g =
    // pi (R - b) / (4 alpha L): the octant of the zone X = b + L u in [b,
    // R] of the sphere, over |grad| = 2 alpha R and L. The delta points
    // alike.
    constexpr double alpha = 1.3, R = 0.2;
    double worst = 0.0;
    for (double ratio : {0.5, 0.2, 0.05, 0.01, 1e-3, 1e-4, 1e-6})
        for (int axis : {0, 1, 2})
            for (bool high : {false, true}) {
                const double b = ratio * R, L = 1.0 - b;
                double a[3] = {alpha * b * b, 2.0 * alpha * b * L,
                               alpha * L * L};
                if (high) {
                    a[0] = alpha;
                    a[1] = -2.0 * alpha * L;
                }
                std::array<double, 64> c{};
                auto at = [&](int ax, int p) -> double& {
                    return c[16 * (ax == 0 ? p : 0) +
                             4 * (ax == 1 ? p : 0) + (ax == 2 ? p : 0)];
                };
                for (int p = 0; p < 3; ++p)
                    at(axis, p) += a[p];
                for (int other = 0; other < 3; ++other)
                    if (other != axis)
                        at(other, 2) += alpha;
                const std::vector<double> W{alpha * R * R};
                const double exact = pi * (R - b) / (4.0 * alpha * L);
                const std::vector<Leaf> leaves =
                    build_leaf_decomposition(c.data(), 6);
                std::vector<double> vol(1), regf(1), dos(1);
                cube_scan(c.data(), leaves, W, vol, regf, dos, false);
                double points = 0.0;
                cube_scan_points(
                    c.data(), leaves, W,
                    [&](std::size_t, const std::array<double, 3>&,
                        double weight) { points += weight; });
                EXPECT_NEAR(points, dos[0], 1e-12 * exact);
                const double err = std::abs(dos[0] / exact - 1.0);
                EXPECT_LT(err, 1e-6)
                    << fmt::format("b/R {:g}, axis {}, {} face", ratio,
                                   axis, high ? "high" : "low");
                worst = std::max(worst, err);
            }
    fmt::print("largest relative error of g: {:.2e}\n", worst);
}

TEST(Quadrature, FarRuleOfBoxes)
{
    // W = 1 + 0.1 ((x - 1/2)^2 + (y - 1/2)^2 - (z - 1/2)^2 + 0.1 x y z), a
    // saddle at the center (fallback leaves around it), range about
    // [0.975, 1.06]; at energies far from it the phase corners' pv by the
    // far rule, on the whole cube and on the fallback leaves, against
    // Gauss rules of another size (48^3 on the cube; 8^3 on each eighth of
    // a leaf)
    std::array<double, 64> c{};
    c[0] = 1.025;
    c[16] = -0.1;
    c[32] = 0.1;
    c[4] = -0.1;
    c[8] = 0.1;
    c[1] = 0.1;
    c[2] = -0.1;
    c[21] = 0.01;
    const std::vector<std::array<double, 3>> theta = {
        {0.0, 0.0, 0.0}, {0.3, -0.2, 0.5}, {pi / 2, -pi, 2.0}};
    const std::size_t n_r = theta.size();
    // int_box phi_c e^{i theta.(x - b_c)} / (W - E) dx, by the n^3 rule
    auto reference = [&](const std::vector<double>& e,
                         const std::array<double, 3>& lo,
                         const std::array<double, 3>& hi, int rule,
                         std::vector<std::complex<double>>& out) {
        const line::GaussRule01& g = line::gauss_rule01(rule);
        const std::size_t n = g.x.size();
        // (summed in long double: 10^5 terms in one sum)
        std::vector<std::complex<long double>> sum(out.size());
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = 0; k < n; ++k) {
                    const double t[3] = {g.x[i], g.x[j], g.x[k]};
                    double x[3], wt = g.w[i] * g.w[j] * g.w[k];
                    for (int a = 0; a < 3; ++a) {
                        x[a] = lo[a] + (hi[a] - lo[a]) * t[a];
                        wt *= hi[a] - lo[a];
                    }
                    double E = 0.0;
                    for (int p = 0; p < 4; ++p)
                        for (int q = 0; q < 4; ++q)
                            for (int s = 0; s < 4; ++s)
                                E += c[p * 16 + q * 4 + s] *
                                     std::pow(x[0], p) *
                                     std::pow(x[1], q) *
                                     std::pow(x[2], s);
                    for (std::size_t r = 0; r < n_r; ++r)
                        for (int cc = 0; cc < 8; ++cc) {
                            const int b[3] = {cc >> 2, (cc >> 1) & 1,
                                              cc & 1};
                            double phi = 1.0, ph = 0.0;
                            for (int a = 0; a < 3; ++a) {
                                phi *= b[a] ? x[a] : 1.0 - x[a];
                                ph += theta[r][a] * (x[a] - b[a]);
                            }
                            for (std::size_t w = 0; w < e.size(); ++w) {
                                const std::complex<double> v =
                                    wt * phi * std::polar(1.0, ph) /
                                    (e[w] - E);
                                sum[(r * 8 + cc) * e.size() + w] +=
                                    std::complex<long double>(v);
                            }
                        }
                }
        for (std::size_t t = 0; t < out.size(); ++t)
            out[t] += std::complex<double>(sum[t]);
    };
    auto check = [&](const std::vector<std::complex<double>>& pv,
                     const std::vector<std::complex<double>>& delta,
                     const std::vector<std::complex<double>>& ref,
                     double tol, const char* what) {
        double scale = 0.0;
        for (const auto& v : ref)
            scale = std::max(scale, std::abs(v));
        for (std::size_t t = 0; t < ref.size(); ++t) {
            EXPECT_NEAR(std::abs(pv[t] - ref[t]), 0.0, tol * scale)
                << what << " " << t;
            EXPECT_EQ(delta[t], 0.0) << what << " " << t;
        }
    };

    // the whole cube
    const std::vector<double> far_e = {-2.0, 4.0};
    const std::size_t size = n_r * 8 * far_e.size();
    std::vector<std::complex<double>> ref(size), pv(size), delta(size);
    reference(far_e, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, 7, ref);
    cube_phase_corners(c.data(), 6, far_e, theta, pv, delta);
    check(pv, delta, ref, 1e-13, "cube");
    // (by the far rule, not by the leaves)
    std::vector<std::complex<double>> by_leaves(size),
        by_leaves_delta(size);
    cube_scan_phase_corners(c.data(),
                            build_leaf_decomposition(c.data(), 6),
                            far_e, theta, by_leaves, by_leaves_delta);
    EXPECT_NE(pv, by_leaves);

    // the fallback leaves
    const std::vector<double> leaf_e = {-2.0, 0.3, 4.0};
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(c.data(), 6);
    std::vector<Leaf> fallback;
    std::copy_if(leaves.begin(), leaves.end(),
                 std::back_inserter(fallback),
                 [](const Leaf& l) { return l.axis < 0; });
    ASSERT_FALSE(fallback.empty());
    ref.assign(n_r * 8 * leaf_e.size(), 0.0);
    pv = delta = ref;
    for (const Leaf& l : fallback)
        for (int o = 0; o < 8; ++o) {
            std::array<double, 3> lo, hi;
            for (int a = 0; a < 3; ++a) {
                const double mid = 0.5 * (l.lo[a] + l.hi[a]);
                const bool upper = (o >> a) & 1;
                lo[a] = upper ? mid : l.lo[a];
                hi[a] = upper ? l.hi[a] : mid;
            }
            reference(leaf_e, lo, hi, 2, ref);
        }
    cube_scan_phase_corners(c.data(), fallback, leaf_e, theta, pv,
                            delta);
    check(pv, delta, ref, 1e-13, "fallback leaves");

    // with an energy inside the range: that one by the leaves, the far
    // ones by the far rule, together as the leaves at every energy
    const std::vector<double> e = {-2.0, 1.0, 4.0};
    std::vector<std::complex<double>> leaf_pv(n_r * 8 * e.size()),
        leaf_delta = leaf_pv, cube_pv = leaf_pv, cube_delta = leaf_pv;
    cube_scan_phase_corners(c.data(), leaves, e, theta, leaf_pv,
                            leaf_delta);
    cube_phase_corners(c.data(), 6, e, theta, cube_pv, cube_delta);
    double scale = 0.0, dscale = 0.0;
    for (std::size_t t = 0; t < leaf_pv.size(); ++t) {
        scale = std::max(scale, std::abs(leaf_pv[t]));
        dscale = std::max(dscale, std::abs(leaf_delta[t]));
    }
    bool differ = false; // (the far energies by the far rule)
    for (std::size_t t = 0; t < leaf_pv.size(); ++t) {
        EXPECT_LT(std::abs(cube_pv[t] - leaf_pv[t]), 1e-13 * scale)
            << t;
        EXPECT_LT(std::abs(cube_delta[t] - leaf_delta[t]),
                  1e-13 * dscale)
            << t;
        differ = differ || cube_pv[t] != leaf_pv[t];
    }
    EXPECT_TRUE(differ);
}

TEST(Quadrature, FarSeriesAgainstDirectRules)
{
    // The totals' far energies by the Chebyshev series, at energies from
    // far below the range to far above it: on the whole cube
    // (cube_far_energies) and through the leaves (the lines' series and the
    // fallback leaves') against a 48^3 Gauss rule summed in long double;
    // and, for a band with certified leaves only, the leaves at every
    // energy against the same scan without far rules (every line by its
    // roots). Four bands: the saddle of FarRuleOfBoxes (fallback leaves
    // around it), a smooth one, one with an oscillating cubic face
    // (z + 0.02 x + 0.1 T_3(2 y - 1), whose Bernstein range is loose and
    // whose face cubics have roots near the segment at energies close to
    // the range) and a constant one (a range of width 0).
    std::array<double, 64> saddle{}, smooth{}, wavy{}, flat{};
    saddle[0] = 1.025;
    saddle[16] = -0.1;
    saddle[32] = 0.1;
    saddle[4] = -0.1;
    saddle[8] = 0.1;
    saddle[1] = 0.1;
    saddle[2] = -0.1;
    saddle[21] = 0.01;
    smooth[0] = 1.0;
    smooth[16] = 0.3;
    smooth[4] = 0.2;
    smooth[1] = 0.1;
    smooth[20] = 0.05;
    smooth[32] = -0.04;
    // 0.1 T_3(2 y - 1) = 0.1 (32 y^3 - 48 y^2 + 18 y - 1)
    wavy[0] = 1.0 - 0.1;
    wavy[4] = 1.8;
    wavy[8] = -4.8;
    wavy[12] = 3.2;
    wavy[1] = 1.0;
    wavy[16] = 0.02;
    flat[0] = 1.3;
    for (const auto* c : {&saddle, &smooth, &wavy, &flat}) {
        std::vector<double> e;
        for (int k = 0; k <= 80; ++k)
            e.push_back(-20.0 + 0.5 * k);
        const std::size_t n_e = e.size();

        // the whole cube
        std::vector<double> vol(n_e), regf(n_e);
        std::vector<std::size_t> near;
        cube_far_energies(c->data(), e, vol, regf, near);
        ASSERT_LT(near.size(), n_e);
        const line::GaussRule01& g = line::gauss_rule01(7);
        const std::size_t n = g.x.size();
        std::vector<long double> ref(n_e, 0.0L);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = 0; k < n; ++k) {
                    const double x[3] = {g.x[i], g.x[j], g.x[k]};
                    double E = 0.0;
                    for (int p = 0; p < 4; ++p)
                        for (int q = 0; q < 4; ++q)
                            for (int s = 0; s < 4; ++s)
                                E += (*c)[p * 16 + q * 4 + s] *
                                     std::pow(x[0], p) *
                                     std::pow(x[1], q) *
                                     std::pow(x[2], s);
                    const double w = g.w[i] * g.w[j] * g.w[k];
                    for (std::size_t t = 0; t < n_e; ++t)
                        ref[t] += w / (e[t] - E);
                }
        std::vector<bool> is_near(n_e, false);
        for (std::size_t w : near)
            is_near[w] = true;
        for (std::size_t t = 0; t < n_e; ++t)
            if (!is_near[t])
                // (the tensor rules themselves, without the series, are
                // within 1.2e-14 of this reference)
                EXPECT_NEAR(regf[t], double(ref[t]),
                            5e-14 * std::abs(double(ref[t])))
                    << e[t];

        // through the leaves: at the same far energies against the same
        // reference; and for the bands without fallback leaves (whose
        // samples are an approximation of their own) at every energy
        // against no far rules at all, every line by its roots
        const std::vector<Leaf> leaves =
            build_leaf_decomposition(c->data(), 3);
        std::vector<double> v1(n_e), r1(n_e), g1(n_e), v0(n_e), r0(n_e),
            g0(n_e);
        cube_scan(c->data(), leaves, e, v1, r1, g1, true, true);
        // (the oscillating face's leaf, the whole cube, has a transverse
        // rule error of its own, 4e-11 to 3e-6 of the reference)
        for (std::size_t t = 0; t < n_e; ++t)
            if (!is_near[t] && c != &wavy)
                EXPECT_NEAR(r1[t], double(ref[t]),
                            5e-14 * std::abs(double(ref[t])))
                    << e[t];
        if (std::any_of(leaves.begin(), leaves.end(),
                        [](const Leaf& l) { return l.axis < 0; }))
            continue;
        cube_scan(c->data(), leaves, e, v0, r0, g0, true, false);
        double scale = 0.0;
        for (double r : r0)
            scale = std::max(scale, std::abs(r));
        for (std::size_t t = 0; t < n_e; ++t) {
            EXPECT_NEAR(r1[t], r0[t], 1e-13 * scale) << e[t];
            EXPECT_NEAR(v1[t], v0[t], 1e-14) << e[t];
            EXPECT_NEAR(g1[t], g0[t], 1e-13) << e[t];
        }
    }
}

TEST(Quadrature, FallbackIsSmooth)
{
    // E = 1 + 0.3 x + 0.2 y + 0.1 z + 0.05 x y, range [1, 1.65], has a
    // certified axis: its exact N, g and Re G against the fallback's on the
    // whole cube (many equal sample values; energies at the extremes and on
    // the nodes too): the samples' spread density is within 0.5 % of g and
    // 0.7 % of Re G (N within 3e-4 of the volume).
    std::array<double, 64> c{};
    c[0] = 1.0;
    c[16] = 0.3;
    c[4] = 0.2;
    c[1] = 0.1;
    c[20] = 0.05;
    std::vector<double> e;
    for (int k = 0; k <= 130; ++k)
        e.push_back(1.0 + 0.005 * k);
    e.front() = 1.0;
    e.back() = 1.65;
    const std::size_t n_e = e.size();
    std::vector<double> vol(n_e), reg(n_e), dos(n_e);
    cube_scan(c.data(), build_leaf_decomposition(c.data(), 6), e, vol,
              reg, dos);
    const std::vector<Leaf> fallback{Leaf{{0, 0, 0}, {1, 1, 1}, -1}};
    std::vector<double> fvol(n_e), freg(n_e), fdos(n_e);
    cube_scan(c.data(), fallback, e, fvol, freg, fdos);
    double scale = 0.0, g_scale = 0.0, er = 0.0, eg = 0.0, en = 0.0;
    for (std::size_t w = 0; w < n_e; ++w) {
        scale = std::max(scale, std::abs(reg[w]));
        g_scale = std::max(g_scale, dos[w]);
    }
    for (std::size_t w = 0; w < n_e; ++w) {
        er = std::max(er, std::abs(freg[w] - reg[w]) / scale);
        eg = std::max(eg, std::abs(fdos[w] - dos[w]) / g_scale);
        en = std::max(en, std::abs(fvol[w] - vol[w]));
    }
    EXPECT_LT(er, 0.01);
    EXPECT_LT(eg, 0.007);
    EXPECT_LT(en, 5e-4); // (of the cube's volume, 1)
    // the corner and phase versions add up to the same Re G
    std::vector<double> pv(8 * n_e), delta(8 * n_e);
    cube_scan_corners(c.data(), fallback, e, pv, delta);
    const std::vector<std::array<double, 3>> theta{{0.0, 0.0, 0.0}};
    std::vector<std::complex<double>> ppv(8 * n_e), pdelta(8 * n_e);
    cube_scan_phase_corners(c.data(), fallback, e, theta, ppv, pdelta);
    for (std::size_t w = 0; w < n_e; ++w) {
        double sum = 0.0;
        for (int cc = 0; cc < 8; ++cc) {
            sum += pv[cc * n_e + w];
            EXPECT_NEAR(ppv[cc * n_e + w].real(), pv[cc * n_e + w],
                        1e-13 * scale);
        }
        EXPECT_NEAR(sum, freg[w], 1e-13 * scale);
        double g = 0.0;
        for (int cc = 0; cc < 8; ++cc) {
            g += delta[cc * n_e + w];
            EXPECT_NEAR(pdelta[cc * n_e + w].real(),
                        delta[cc * n_e + w], 1e-13 * g_scale);
        }
        EXPECT_NEAR(g, fdos[w], 1e-13 * g_scale);
    }
}

TEST(Quadrature, CertifiedLeafAgainstClosedForms)
{
    // E = (x - 1/2)^2 + 0.3 y + 0.1 z is certified along y, where the
    // crossing a = (W - u^2) / 0.3 - z / 3 (u = x - 1/2) is a polynomial of
    // the transverse coordinates: N and g are polynomials between the face
    // crossings, which the graded rule there (t^4 on the inner lines)
    // integrates to ~1e-10 rather than exactly. Re G against its closed
    // form: along y, ln|t / (t - 0.3)| / 0.3 with t = a - 0.1 z, a = W -
    // u^2; over z, (F(v) - F(v - 0.1)) / 0.1 with F(v) = v ln|v| - v; over x
    // a graded Gauss rule toward the x where F' is singular.
    std::array<double, 64> c{};
    c[0] = 0.25;  // (x - 1/2)^2 = x^2 - x + 1/4
    c[16] = -1.0; // x
    c[32] = 1.0;  // x^2
    c[4] = 0.3;   // y
    c[1] = 0.1;   // z
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(c.data(), 0);
    ASSERT_EQ(leaves.size(), 1u);
    ASSERT_EQ(leaves[0].axis, 1);
    std::vector<double> e;
    for (int k = 0; k <= 26; ++k)
        e.push_back(-0.02 + 0.026 * k);
    e.push_back(0.25);
    e.push_back(0.3);
    e.push_back(0.4);
    const std::size_t n_e = e.size();
    const line::GaussRule01& r = line::gauss_rule01(4);
    auto exact = [&](double W, double& n, double& g) {
        std::vector<double> xb{0.0, 1.0};
        for (double k : {0.0, 1.0 / 3.0, 1.0, 4.0 / 3.0}) {
            const double u2 = W - 0.3 * k;
            if (u2 > 0.0 && u2 < 0.25)
                for (double sg : {-1.0, 1.0})
                    xb.push_back(0.5 + sg * std::sqrt(u2));
        }
        std::sort(xb.begin(), xb.end());
        n = g = 0.0;
        for (std::size_t i = 0; i + 1 < xb.size(); ++i)
            for (std::size_t j = 0; j < r.x.size(); ++j) {
                const double x = xb[i] + (xb[i + 1] - xb[i]) * r.x[j];
                const double wt = (xb[i + 1] - xb[i]) * r.w[j];
                const double A = (W - (x - 0.5) * (x - 0.5)) / 0.3;
                const double z1 = std::clamp(3.0 * (A - 1.0), 0.0, 1.0);
                const double z2 = std::clamp(3.0 * A, 0.0, 1.0);
                n += wt *
                     (z1 + A * (z2 - z1) - (z2 * z2 - z1 * z1) / 6.0);
                g += wt * (z2 - z1) / 0.3;
            }
    };
    auto F = [](double v) {
        return v == 0.0 ? 0.0 : v * std::log(std::abs(v)) - v;
    };
    auto exact_re_g = [&](double W) {
        std::vector<double> xb{0.0, 1.0};
        for (double k : {0.0, 0.1, 0.3, 0.4}) {
            const double u2 = W - k;
            if (u2 > 0.0 && u2 < 0.25)
                for (double sg : {-1.0, 1.0})
                    xb.push_back(0.5 + sg * std::sqrt(u2));
        }
        std::sort(xb.begin(), xb.end());
        double sum = 0.0;
        for (std::size_t i = 0; i + 1 < xb.size(); ++i) {
            const double p = xb[i], q = xb[i + 1], d = 0.5 * (q - p);
            for (int k = 1; k <= 45; ++k)
                for (int side = 0; side < 2; ++side) {
                    const double s0 = d * std::ldexp(1.0, -k),
                                 s1 = d * std::ldexp(1.0, 1 - k);
                    for (std::size_t j = 0; j < r.x.size(); ++j) {
                        const double x =
                            side ? q - s0 - (s1 - s0) * r.x[j]
                                 : p + s0 + (s1 - s0) * r.x[j];
                        const double a = W - (x - 0.5) * (x - 0.5);
                        sum += (s1 - s0) * r.w[j] *
                               ((F(a) - F(a - 0.1)) -
                                (F(a - 0.3) - F(a - 0.4))) /
                               0.03;
                    }
                }
        }
        return sum;
    };
    std::vector<double> vol(n_e), reg(n_e), dos(n_e);
    cube_scan(c.data(), leaves, e, vol, reg, dos);
    double g_scale = 0.0, r_scale = 0.0;
    for (std::size_t w = 0; w < n_e; ++w) {
        g_scale = std::max(g_scale, dos[w]);
        r_scale = std::max(r_scale, std::abs(reg[w]));
    }
    for (std::size_t w = 0; w < n_e; ++w) {
        double n, g;
        exact(e[w], n, g);
        EXPECT_NEAR(vol[w], n, 1e-9) << "N, W " << e[w];
        EXPECT_NEAR(dos[w], g, 1e-9 * g_scale) << "g, W " << e[w];
        // (also at W = -0.02, 2 % below the band's minimum on the cube, a
        // near miss: the graded rule toward the complex crossings)
        EXPECT_NEAR(reg[w], exact_re_g(e[w]), 1e-5 * r_scale)
            << "Re G, W " << e[w];
    }
}

namespace
{

// Re G of E = sign (x - x0)^2 + (z - 1/2)^2 + 0.3 y on the unit cube,
// certified along y: (1 / 0.3) ln|(a - v^2) / (a - v^2 - 0.3)| over x and
// v = z - 1/2, a = W - sign (x - x0)^2, with v analytic (an antiderivative
// of ln|a - v^2| is (v + s) ln|v + s| + (v - s) ln|v - s| - 2 v, s =
// sqrt(a), for a >= 0, finite also at v = s; v ln(v^2 - a) - 2 v + 2
// sqrt(-a) atan(v / sqrt(-a)) for a < 0) and x by Gauss rules graded
// toward the x where a = 0 or 1/4.
double face_cube_re_g(double W, double x0, double sign)
{
    const line::GaussRule01& r = line::gauss_rule01(4);
    auto G = [](double a, double v) {
        if (a < 0.0) {
            const double s = std::sqrt(-a);
            return v * std::log(v * v - a) - 2.0 * v +
                   2.0 * s * std::atan(v / s);
        }
        auto xlogx = [](double t) {
            return t == 0.0 ? 0.0 : t * std::log(std::abs(t));
        };
        const double s = std::sqrt(a);
        return xlogx(v + s) + xlogx(v - s) - 2.0 * v;
    };
    std::vector<double> xb{0.0, x0, 1.0};
    for (double k : {0.0, 0.3})
        for (double t : {W - k, W - k - 0.25})
            if (sign * t > 0.0)
                for (double sg : {-1.0, 1.0}) {
                    const double x = x0 + sg * std::sqrt(sign * t);
                    if (x > 0.0 && x < 1.0)
                        xb.push_back(x);
                }
    std::sort(xb.begin(), xb.end());
    double sum = 0.0;
    for (std::size_t i = 0; i + 1 < xb.size(); ++i) {
        const double p = xb[i], q = xb[i + 1], d = 0.5 * (q - p);
        for (int k = 1; k <= 45; ++k)
            for (int side = 0; side < 2; ++side) {
                const double s0 = d * std::ldexp(1.0, -k),
                             s1 = d * std::ldexp(1.0, 1 - k);
                for (std::size_t j = 0; j < r.x.size(); ++j) {
                    const double x = side ? q - s0 - (s1 - s0) * r.x[j]
                                          : p + s0 + (s1 - s0) * r.x[j];
                    const double a = W - sign * (x - x0) * (x - x0);
                    sum += (s1 - s0) * r.w[j] *
                           ((G(a, 0.5) - G(a, -0.5)) -
                            (G(a - 0.3, 0.5) - G(a - 0.3, -0.5))) /
                           0.3;
                }
            }
    }
    return sum;
}

// The energies e with, for each special value of a cube in `special`,
// that value and the doubles just below and above it: at an exact
// coincidence of thresholds (a level curve tangent to an edge, a double
// root that rounding makes exact) the result must match its neighbors.
std::vector<double> with_neighbors(std::vector<double> e,
                                   const std::vector<double>& special)
{
    for (double v : special)
        for (double x : {std::nextafter(v, -HUGE_VAL), v,
                         std::nextafter(v, HUGE_VAL)})
            e.push_back(x);
    return e;
}

// g of E = (x - 1/2)^2 + (z - 1/2)^2 + 0.3 y on the unit cube: (H(W) -
// H(W - 0.3)) / 0.3, H(t) the area of u^2 + v^2 < t in the centered unit
// square (pi t up to t = 1/4, then less four circular segments).
double face_minimum_g(double W)
{
    auto H = [](double t) {
        if (t <= 0.0)
            return 0.0;
        if (t <= 0.25)
            return pi * t;
        if (t < 0.5) {
            const double r = std::sqrt(t - 0.25);
            return pi * t - 4.0 * t * std::atan(2.0 * r) + 2.0 * r;
        }
        return 1.0;
    };
    return (H(W) - H(W - 0.3)) / 0.3;
}

// g of E = (z - 1/2)^2 - (x - 0.6)^2 + 0.3 y on the unit cube: (1 / 0.3)
// the integral over x of L(W + (x - 0.6)^2) - L(W - 0.3 + (x - 0.6)^2), L(t)
// = min(1, 2 sqrt(t)) the length of (z - 1/2)^2 < t in [0, 1], by Gauss
// rules graded toward the x where the argument is 0 or 1/4.
double saddle_face_g(double W)
{
    const line::GaussRule01& r = line::gauss_rule01(4);
    auto L = [](double t) {
        return t <= 0.0 ? 0.0 : std::min(1.0, 2.0 * std::sqrt(t));
    };
    std::vector<double> xb{0.0, 0.6, 1.0};
    for (double k : {0.0, 0.3})
        for (double t : {k - W, k + 0.25 - W})
            if (t > 0.0)
                for (double sg : {-1.0, 1.0}) {
                    const double x = 0.6 + sg * std::sqrt(t);
                    if (x > 0.0 && x < 1.0)
                        xb.push_back(x);
                }
    std::sort(xb.begin(), xb.end());
    double sum = 0.0;
    for (std::size_t i = 0; i + 1 < xb.size(); ++i) {
        const double p = xb[i], q = xb[i + 1], d = 0.5 * (q - p);
        for (int k = 1; k <= 45; ++k)
            for (int side = 0; side < 2; ++side) {
                const double s0 = d * std::ldexp(1.0, -k),
                             s1 = d * std::ldexp(1.0, 1 - k);
                for (std::size_t j = 0; j < r.x.size(); ++j) {
                    const double x = side ? q - s0 - (s1 - s0) * r.x[j]
                                          : p + s0 + (s1 - s0) * r.x[j];
                    const double v = (x - 0.6) * (x - 0.6);
                    sum += (s1 - s0) * r.w[j] *
                           (L(W + v) - L(W - 0.3 + v)) / 0.3;
                }
            }
    }
    return sum;
}

} // namespace

TEST(Quadrature, FaceMinimumAgainstClosedForm)
{
    // E = (x - 1/2)^2 + (z - 1/2)^2 + 0.3 y: its minimum 0 is inside the
    // face y = 0, where the outer lines' turning curve has an extremum, so
    // the near misses below it come from the turning curves
    std::array<double, 64> c{};
    c[0] = 0.5;   // (x - 1/2)^2 + (z - 1/2)^2
    c[16] = -1.0; // x
    c[32] = 1.0;  // x^2
    c[1] = -1.0;  // z
    c[2] = 1.0;   // z^2
    c[4] = 0.3;   // y
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(c.data(), 6);
    // and the special values: the minimum, the lower face's level circle
    // tangent to the edges (0.25) and through the corners (0.5), the same
    // for the upper face (0.3, 0.55, 0.8)
    const std::vector<double> e =
        with_neighbors({-0.05, -0.02, -0.005, -0.001, 0.001, 0.01, 0.1,
                        0.6, 0.79, 0.801, 0.81, 0.84},
                       {0.0, 0.25, 0.3, 0.5, 0.55, 0.8});
    const std::size_t n_e = e.size();
    std::vector<double> vol(n_e), reg(n_e), dos(n_e), ex(n_e), exg(n_e);
    cube_scan(c.data(), leaves, e, vol, reg, dos);
    double r_scale = 0.0, g_scale = 0.0;
    for (std::size_t w = 0; w < n_e; ++w) {
        ex[w] = face_cube_re_g(e[w], 0.5, 1.0);
        exg[w] = face_minimum_g(e[w]);
        r_scale = std::max(r_scale, std::abs(ex[w]));
        g_scale = std::max(g_scale, std::abs(exg[w]));
    }
    // (to 7.7e-7, the near misses to 2e-8: graded toward the conjugate
    // pairs, sinh_piece)
    for (std::size_t w = 0; w < n_e; ++w) {
        EXPECT_NEAR(reg[w], ex[w], 2e-6 * r_scale)
            << "Re G, W " << e[w];
        EXPECT_NEAR(dos[w], exg[w], 2e-6 * g_scale) << "g, W " << e[w];
    }
}

TEST(Quadrature, SaddleFaceAgainstClosedForm)
{
    // E = (z - 1/2)^2 - (x - 0.6)^2 + 0.3 y: neither transverse axis is
    // monotonic on the face y = 0, whose turning curve (stationary in x at
    // 0.6) rises to 1/4 at the z ends; W just above 1/4 misses it just past
    // them (and W just above 0.55, the leaf's maximum, at its corners)
    std::array<double, 64> c{};
    c[0] = -0.11; // (z - 1/2)^2 - (x - 0.6)^2
    c[16] = 1.2;  // x
    c[32] = -1.0; // x^2
    c[1] = -1.0;  // z
    c[2] = 1.0;   // z^2
    c[4] = 0.3;   // y
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(c.data(), 6);
    // and the special values (the faces' corner, edge and saddle values)
    const std::vector<double> e = with_neighbors(
        {0.1, 0.24, 0.249, 0.2501, 0.251, 0.26, 0.4, 0.54, 0.551, 0.6},
        {-0.36, -0.16, -0.11, -0.06, 0.0, 0.09, 0.14, 0.19, 0.25, 0.3,
         0.39, 0.55});
    const std::size_t n_e = e.size();
    std::vector<double> vol(n_e), reg(n_e), dos(n_e), ex(n_e);
    cube_scan(c.data(), leaves, e, vol, reg, dos);
    double r_scale = 0.0;
    for (std::size_t w = 0; w < n_e; ++w) {
        ex[w] = face_cube_re_g(e[w], 0.6, -1.0);
        r_scale = std::max(r_scale, std::abs(ex[w]));
    }
    // (to 1.1e-6, with the turning curve's near misses past its ends,
    // TurningCurves::near_misses)
    for (std::size_t w = 0; w < n_e; ++w)
        EXPECT_NEAR(reg[w], ex[w], 3e-6 * r_scale)
            << "Re G, W " << e[w];
}

TEST(Quadrature, SaddleFaceInEveryOrientation)
{
    // The saddle cube of SaddleFaceAgainstClosedForm with its axes in each
    // of the six orders (which transverse axis is the outer one changes),
    // g and Re G. Its lower face's saddle value is 0, so the subnormals
    // next to it are special values too: at W = -5e-324 the turning
    // curves' samples differ from W by subnormals, whose product underflows
    // to -0: sign changes are found by comparing, not by multiplying.
    // the coefficient of x^i y^j z^k in the cube's own axes, (z - 1/2)^2 -
    // (x - 0.6)^2 + 0.3 y
    auto own = [](int i, int j, int k) {
        const int n = i + j + k;
        if (n == 0)
            return -0.11;
        if (n != i && n != j && n != k)
            return 0.0;
        if (i == 1)
            return 1.2;
        if (i == 2)
            return -1.0;
        if (j == 1)
            return 0.3;
        if (k == 1)
            return -1.0;
        if (k == 2)
            return 1.0;
        return 0.0;
    };
    const std::vector<double> e =
        with_neighbors({-1e-320, 1e-12, -0.5, -0.37, 0.1, 0.26, 0.4},
                       {-0.36, -0.16, -0.11, -0.06, 0.0, 0.09, 0.14,
                        0.19, 0.25, 0.3, 0.39, 0.55});
    const std::size_t n_e = e.size();
    std::vector<double> exg(n_e), exr(n_e);
    double g_scale = 0.0, r_scale = 0.0;
    for (std::size_t w = 0; w < n_e; ++w) {
        exg[w] = saddle_face_g(e[w]);
        exr[w] = face_cube_re_g(e[w], 0.6, -1.0);
        g_scale = std::max(g_scale, exg[w]);
        r_scale = std::max(r_scale, std::abs(exr[w]));
    }
    std::array<int, 3> perm{0, 1, 2};
    do {
        std::array<double, 64> c{};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                for (int d = 0; d < 4; ++d) {
                    // the cube's axis perm[m] is the library's axis m
                    const std::array<int, 3> p{a, b, d};
                    std::array<int, 3> q{};
                    for (int m = 0; m < 3; ++m)
                        q[perm[m]] = p[m];
                    c[16 * a + 4 * b + d] = own(q[0], q[1], q[2]);
                }
        const std::vector<Leaf> leaves =
            build_leaf_decomposition(c.data(), 6);
        std::vector<double> vol(n_e), reg(n_e), dos(n_e);
        cube_scan(c.data(), leaves, e, vol, reg, dos);
        // (Re G to 4e-5 with (z - 1/2)^2 the outer axis, at and below the
        // minimum -0.36: the inner lines' crossing just past x = 0 lies
        // 0.27 outside toward z = 0 and 1, beyond the graded rule's
        // reach, NEAR_END; the plain rule's error there is the size
        // effect of a whole-cube leaf. 3e-6 with -(x - 0.6)^2 outer.)
        for (std::size_t w = 0; w < n_e; ++w) {
            EXPECT_NEAR(dos[w], exg[w], 2e-6 * g_scale)
                << "g, W " << e[w] << ", axes " << perm[0] << perm[1]
                << perm[2];
            EXPECT_NEAR(reg[w], exr[w], 6e-5 * r_scale)
                << "Re G, W " << e[w] << ", axes " << perm[0] << perm[1]
                << perm[2];
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
}

TEST(Quadrature, NearlyTangentLinesAreNoCrossings)
{
    // A cube of CsCl's top band (6^3 nodes) whose leaf [0, 1/2]^3 is
    // certified along y with a tiny margin: at its face the lines next to a
    // crossing have a conjugate pair just off the real axis (-1e-12 +- 9e-7
    // i on a line 2e-9 from it), which is no crossing. g of the cube at W =
    // 7.9957 against the derivative of the volume below W on a 1024^3
    // midpoint grid (2.0912 - 2.0913 for h = 1e-3, 5e-4).
    const std::array<double, 64> c{
        7.91390937390148,        0.17991089952340716,
        0.0710346619213844,      -0.04202324891051168,
        -2.122542882195451e-12,  -3.715637544695798e-12,
        9.998931989639148e-12,   -4.16074148494485e-12,
        -2.103122016681377,      -1.8962892840333412,
        4.918201497728222,       -2.3892523130610166,
        1.1953492268302437,      1.0961820316394895,
        -3.1116117060662014,     1.524337176035113,
        0.1799108995269661,      -0.35808556214881593,
        -0.31156545350701464,    0.22669312178198747,
        -2.2644604683819825e-12, 4.970785068281192e-13,
        8.257345580085367e-12,   -6.044604591097026e-12,
        -1.896289284032065,      -0.32069096547307896,
        2.511688196447178,       -1.3976440070082266,
        1.096182031635034,       0.17474405446292596,
        -1.6985548657074312,     0.9654577872321626,
        0.07103466192014521,     -0.3115654534922527,
        0.5828339107327436,      -0.3791101187357298,
        6.1062812474562686e-12,  5.057803223639757e-12,
        -8.239808109691883e-11,  5.261754569406195e-11,
        4.918201497752856,       2.4926083348240833,
        -8.632153622917642,      4.1827252163644495,
        -3.1116117060950135,     -1.6794750040970912,
        4.711516904781902,       -2.034011858189731,
        -0.042023248912839026,   0.22669312177228246,
        -0.3791101187234445,     0.2406146505402859,
        -1.7194762463048888e-12, -3.825318974197648e-12,
        4.946733142124105e-11,   -3.15802085202241e-11,
        -2.389252313067546,      -1.3785641453890043,
        4.475564630867826,       -2.11065800436102,
        1.5243371760490145,      0.9463779256205975,
        -2.3268512727125485,     0.9216440903166598};
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(c.data(), 3);
    const std::vector<double> e{7.9957};
    std::vector<double> vol(1), reg(1), dos(1);
    cube_scan(c.data(), leaves, e, vol, reg, dos);
    EXPECT_NEAR(dos[0], 2.0912, 1e-3);
}

TEST(Quadrature, CrossingsNextToADoubleRootCount)
{
    // A cube of Si (a band of the 12^3 grid) certified whole along x: at W
    // = 1065.67 some lines cross next to a second real root just outside
    // the leaf, and the root finder returns the two as a pair ~1e-8 off the
    // real axis; the crossing must still count. Against the oracle
    // (tres_serols_oracle, tolerance 1e-9).
    const std::array<double, 64> c{
        1070.8628917940441,  161.65896857261393,    147.3186980760992,
        -25.694626805611676, 440.96731144382653,    -111.29962316379988,
        91.82554973175544,   -42.28075370380392,    97.86512249615144,
        -83.27529781938779,  21.080476497913786,    35.17492639960896,
        9.281739325366527,   32.915952410573766,    -48.38809785249847,
        2.2379504144310145,  -764.2852485890544,    -147.7126540476317,
        23.68619451852498,   20.200027815834922,    19.961962817323183,
        -35.099806135226345, -47.30700493147681,    22.704666686303952,
        112.0029237028445,   -23.96951029921513,    -76.36951056875097,
        55.164528744602585,  -32.222412343342,      27.679608911218907,
        35.99132090888682,   -30.11499236165009,    152.70797304884056,
        -55.78462287075553,  88.8510801389191,      -49.345046258354884,
        1.9324397677596128,  2.797557506385658,     -57.14871547457233,
        26.30111683244303,   -69.52209059246962,    56.27175892805667,
        118.61009158924708,  -105.61956648658213,   40.592018248119366,
        -18.757252976019004, -70.27566097845965,    59.37628349214583,
        5.3626391900219925,  41.83830834577333,     -80.38986496281795,
        41.61841023372182,   -20.080329107601933,   9.834897040818419,
        30.703619720852828,  -14.544378532766814,   28.44993501237952,
        -18.757252976019345, -52.44476530616976,    43.416535101606314,
        -23.01398442016655,  3.410605131648481e-13, 40.18862488153718,
        -28.455069608081658};
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(c.data(), 6);
    ASSERT_EQ(leaves.size(), 1u);
    const std::vector<double> e{1065.6695750118961};
    std::vector<double> vol(1), reg(1), dos(1);
    cube_scan(c.data(), leaves, e, vol, reg, dos);
    EXPECT_NEAR(vol[0], 0.50189920228011931, 1e-8);
    EXPECT_NEAR(dos[0], 0.0015138707219845805,
                1e-7 * 0.0015138707219845805);
}

TEST(Quadrature, CoincidingPairAndCrossingOnALine)
{
    // The frequencies of a band and of itself at q - q', omega(q') +
    // omega(q - q') (NaNbO3, rad/ps), in the cube with q / 2 at its center,
    // where they are stationary by symmetry. Next to that value a conjugate
    // pair of breakpoints and a real crossing come within 1e-9 of each
    // other on some lines, at energies that depend on rounding; merged,
    // the crossing must not end up inside the next segment.
    const hermite::Coefficients c = {
        64.79970253918867,       0.7283326773719181,
        -0.6247445964953088,     -0.4554221900544449,
        -2.0632281098728083e-26, 1.7666006188774315e-09,
        -2.2894427588305968e-09, 5.228421399531651e-10,
        0.21087511501269812,     0.08407342692188464,
        -0.3368505219350699,     0.2622932354865121,
        -0.048642123025815415,   -0.02517235499952182,
        0.2541210998943914,      -0.21397859486676868,
        -0.32185466589862816,    0.2284521535694027,
        1.3795451481929168,      -0.9866731663861373,
        -2.794129372318821e-09,  -2.212049414011356e-09,
        -4.596186046340598e-09,  4.309757424778941e-09,
        -0.0873576830416286,     -0.04320031436666788,
        -0.20902453311625316,    0.16190211521242487,
        0.07186197166091034,     0.004236451732764768,
        0.10191194381540858,     -0.07774420621330116,
        0.32185466609919094,     -0.2284521532066141,
        -1.3795451495050384,     0.9866731671410274,
        8.441298863607708e-09,   -4.609236608129248e-09,
        2.947797277571181e-08,   -1.7354755868503883e-08,
        0.08735759496965871,     0.04320029539974553,
        0.20902467977613906,     -0.1619021999742627,
        -0.07186191159993711,    -0.004236439301521344,
        -0.1019120584750554,     0.0777442736653144,
        -2.5747867097076174e-10, -2.3552854111486e-10,
        1.1707591006737937e-09,  -6.946270722282066e-10,
        -5.647169491288887e-09,  3.067385350348967e-09,
        -1.9672362676745015e-08, 1.1589475062890383e-08,
        5.24156907251794e-08,    7.54360213184313e-09,
        -1.0669898522011612e-07, 6.484020748098729e-08,
        -3.55678986656057e-08,   -4.82026399351021e-09,
        8.300707437375321e-08,   -5.103998681685318e-08};
    const double center = 64.990076217065948,
                 ulp = std::nextafter(center, 100.0) - center;
    std::vector<double> e;
    for (int n = -500; n < 500; ++n)
        e.push_back(center + n * ulp);
    std::vector<double> pv(8 * e.size()), delta(8 * e.size(), 0.0);
    cube_scan_corners(c.data(), build_leaf_decomposition(c.data(), 6),
                      e, pv, delta, false);
    for (std::size_t w = 0; w < e.size(); ++w) {
        double sum = 0.0;
        for (int corner = 0; corner < 8; ++corner)
            sum += delta[corner * e.size() + w];
        EXPECT_NEAR(sum, 3.171, 0.02) << "energy " << w;
    }
}

TEST(Quadrature, PointsReproduceTheCornerWeights)
{
    // weighted by the corner functions, the quadrature points of delta are
    // the corner weights, on certified and fallback leaves alike
    const CosineBands cb(1, 6, 5, 4);
    const BandGrid grid = cb.grid();
    const BandPatches patches(grid);
    const std::vector<double> e = {0.2, 0.9, 1.5, 2.6, 2.999};
    const std::size_t n_e = e.size();
    for (const int depth : {1, 6})
        for (const Index cube : {Index(0), Index(17), Index(57)}) {
            const hermite::Coefficients c = patches.patch(0, cube);
            const std::vector<Leaf> leaves =
                build_leaf_decomposition(c.data(), depth);
            std::vector<double> pv(8 * n_e), delta(8 * n_e, 0.0);
            cube_scan_corners(c.data(), leaves, e, pv, delta, false);
            std::vector<double> from_points(8 * n_e, 0.0);
            cube_scan_points(
                c.data(), leaves, e,
                [&](std::size_t w, const std::array<double, 3>& x,
                    double weight) {
                    for (int cc = 0; cc < 8; ++cc)
                        from_points[cc * n_e + w] +=
                            weight * ((cc >> 2) ? x[0] : 1 - x[0]) *
                            (((cc >> 1) & 1) ? x[1] : 1 - x[1]) *
                            ((cc & 1) ? x[2] : 1 - x[2]);
                });
            double scale = 0.0;
            for (double d : delta)
                scale = std::max(scale, std::abs(d));
            for (std::size_t t = 0; t < delta.size(); ++t)
                EXPECT_NEAR(from_points[t], delta[t], 1e-12 * scale)
                    << "depth " << depth << " cube " << cube;
        }
}

TEST(BandSpectra, RejectsInconsistentInput)
{
    const CosineBands cb(1, 4, 4, 4);
    std::vector<double> bad = cb.values;
    bad[5] = std::nan("");
    EXPECT_THROW(BandGrid(StridedView<const double, 4>::row_major(
                              bad.data(), {1, 4, 4, 4}),
                          StridedView<const double, 5>::row_major(
                              cb.gradients.data(), {1, 4, 4, 4, 3})),
                 InvalidInput);
    EXPECT_THROW(BandGrid(StridedView<const double, 4>::row_major(
                              cb.values.data(), {1, 4, 4, 4}),
                          StridedView<const double, 5>::row_major(
                              cb.gradients.data(), {1, 4, 4, 2, 3})),
                 InvalidInput);
}

TEST(CApi, ColumnMajorInputGivesTheSameResult)
{
    const CosineBands cb(2, 6, 5, 4);
    const double e[4] = {0.3, 1.0, 2.5, 4.0};
    // row-major
    tsrls_band_grid g{};
    g.n_bands = 2;
    g.shape[0] = 6;
    g.shape[1] = 5;
    g.shape[2] = 4;
    g.values = cb.values.data();
    const int64_t vs[4] = {6 * 5 * 4, 5 * 4, 4, 1};
    const int64_t gs[5] = {3 * 6 * 5 * 4, 3 * 5 * 4, 3 * 4, 3, 1};
    std::copy(vs, vs + 4, g.values_strides);
    g.gradients = cb.gradients.data();
    std::copy(gs, gs + 5, g.gradients_strides);
    std::vector<double> N1(8), d1(8), r1(8), i1(8);
    ASSERT_EQ(tsrls_band_dos(&g, e, 4, nullptr, nullptr, N1.data(),
                             d1.data()),
              TSRLS_OK);
    ASSERT_EQ(tsrls_band_greens(&g, e, 4, nullptr, nullptr, r1.data(),
                                i1.data()),
              TSRLS_OK);

    // the same data in column-major (Fortran) order
    std::vector<double> vf(cb.values.size()), gf(cb.gradients.size());
    const int64_t fvs[4] = {1, 2, 2 * 6, 2 * 6 * 5};
    const int64_t fgs[5] = {1, 2, 2 * 6, 2 * 6 * 5, 2 * 6 * 5 * 4};
    for (Index b = 0; b < 2; ++b)
        for (Index i = 0; i < 6; ++i)
            for (Index j = 0; j < 5; ++j)
                for (Index k = 0; k < 4; ++k) {
                    vf[b * fvs[0] + i * fvs[1] + j * fvs[2] +
                       k * fvs[3]] = cb.values[b * vs[0] + i * vs[1] +
                                               j * vs[2] + k];
                    for (int a = 0; a < 3; ++a)
                        gf[b * fgs[0] + i * fgs[1] + j * fgs[2] +
                           k * fgs[3] + a * fgs[4]] =
                            cb.gradients[b * gs[0] + i * gs[1] +
                                         j * gs[2] + k * gs[3] + a];
                }
    g.values = vf.data();
    std::copy(fvs, fvs + 4, g.values_strides);
    g.gradients = gf.data();
    std::copy(fgs, fgs + 5, g.gradients_strides);
    std::vector<double> N2(8), d2(8), r2(8), i2(8);
    ASSERT_EQ(tsrls_band_dos(&g, e, 4, nullptr, nullptr, N2.data(),
                             d2.data()),
              TSRLS_OK);
    ASSERT_EQ(tsrls_band_greens(&g, e, 4, nullptr, nullptr, r2.data(),
                                i2.data()),
              TSRLS_OK);
    for (int t = 0; t < 8; ++t) {
        EXPECT_NEAR(N1[t], N2[t], 1e-14);
        EXPECT_NEAR(d1[t], d2[t], 1e-12);
        EXPECT_NEAR(r1[t], r2[t], 1e-12);
        EXPECT_NEAR(i1[t], -pi * d1[t], 1e-12);
    }
}

TEST(CApi, BandDeltaWeights)
{
    const CosineBands cb(2, 6, 5, 4);
    const double e[3] = {0.7, 1.9, 4.2};
    tsrls_band_grid g{};
    g.n_bands = 2;
    g.shape[0] = 6;
    g.shape[1] = 5;
    g.shape[2] = 4;
    g.values = cb.values.data();
    const int64_t vs[4] = {6 * 5 * 4, 5 * 4, 4, 1};
    const int64_t gs[5] = {3 * 6 * 5 * 4, 3 * 5 * 4, 3 * 4, 3, 1};
    std::copy(vs, vs + 4, g.values_strides);
    g.gradients = cb.gradients.data();
    std::copy(gs, gs + 5, g.gradients_strides);
    tsrls_band_weights* w = nullptr;
    ASSERT_EQ(tsrls_band_delta_weights(&g, e, 3, nullptr, nullptr, &w),
              TSRLS_OK);
    const int64_t n = tsrls_band_weights_count(w);
    std::vector<int64_t> start(4), band(n), node(n);
    std::vector<double> value(n);
    ASSERT_EQ(tsrls_band_weights_get(w, start.data(), band.data(),
                                     node.data(), value.data()),
              TSRLS_OK);
    tsrls_band_weights_free(w);

    const BandDeltaWeights ref = band_delta_weights(
        cb.grid(), Eigen::Map<const Eigen::VectorXd>(e, 3));
    EXPECT_EQ(n, Index(ref.value.size()));
    for (int t = 0; t < 4; ++t)
        EXPECT_EQ(start[t], ref.start[t]);
    for (int64_t p = 0; p < n; ++p) {
        EXPECT_EQ(band[p], ref.band[p]);
        EXPECT_EQ(node[p], ref.node[p]);
        EXPECT_EQ(value[p], ref.value[p]);
    }
    EXPECT_EQ(tsrls_band_weights_count(nullptr), -1);
    EXPECT_EQ(
        tsrls_band_delta_weights(&g, e, 3, nullptr, nullptr, nullptr),
        TSRLS_INVALID_INPUT);
}

TEST(CApi, ReportsErrors)
{
    tsrls_band_grid g{};
    double out[1];
    const double e[1] = {0.0};
    EXPECT_EQ(tsrls_band_dos(&g, e, 1, nullptr, nullptr, out, out),
              TSRLS_INVALID_INPUT);
    EXPECT_STRNE(tsrls_last_error(), "");
    EXPECT_STREQ(tsrls_version(), TRES_SEROLS_TEST_VERSION);
}
