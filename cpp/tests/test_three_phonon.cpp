#include "tres_serols/errors.hpp"
#include "tres_serols/three_phonon.hpp"
#include "tres_serols/tres_serols.h"

#include "simple_cubic.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

using namespace tres_serols;
using tres_serols::test_fixtures::SimpleCubic;

namespace
{

const SimpleCubic& crystal()
{
    static const SimpleCubic c(8);
    return c;
}

double max_omega(const SimpleCubic& c)
{
    return std::sqrt(*std::max_element(c.W.begin(), c.W.end()));
}

using Key = std::tuple<Index, Index, Index, Index>; // (w, j, k, node)

std::map<Key, double> as_map(const ThreePhononWeights& r)
{
    std::map<Key, double> m;
    for (Index w = 0; w + 1 < Index(r.start.size()); ++w)
        for (Index p = r.start[w]; p < r.start[w + 1]; ++p)
            m[{w, r.second[p], r.third[p], r.node[p]}] = r.value[p];
    return m;
}

} // namespace

TEST(ThreePhonon, EachCompositeBandHoldsOneState)
{
    // emission: E_jk = omega_j(q') + omega_k(q - q') >= 0; integrated over
    // omega, the weights of each (j, k) add up to one state (the zone's
    // volume), cones included
    const SimpleCubic& c = crystal();
    const Index n_e = 600;
    const double top = 2.0 * max_omega(c) * 1.01;
    const Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(n_e, 0.0, top);
    const ThreePhononWeights r =
        three_phonon_weights(c.grid(), {3, 1, 0}, -1, e);
    EXPECT_GT(r.n_cone_cells_integrated, 0);
    std::vector<double> g(9 * n_e, 0.0);
    for (Index w = 0; w < n_e; ++w)
        for (Index p = r.start[w]; p < r.start[w + 1]; ++p) {
            EXPECT_GT(r.value[p], 0.0);
            g[(3 * r.second[p] + r.third[p]) * n_e + w] += r.value[p];
        }
    const double h = top / (n_e - 1);
    for (int jk = 0; jk < 9; ++jk) {
        double states = 0.0;
        for (Index w = 0; w + 1 < n_e; ++w)
            states += 0.5 * h * (g[jk * n_e + w] + g[jk * n_e + w + 1]);
        EXPECT_NEAR(states, 1.0, 0.01) << "composite " << jk;
    }
}

TEST(ThreePhonon, EmissionIsSymmetricInTheTwoOutgoingPhonons)
{
    // (j, k) at q' and (k, j) at q - q' are the same process: the weights
    // match, including those of the cones at q' = 0 and q' = q. The
    // mirrored patches are integrated by the same certified quadrature in
    // mirrored coordinates, which agree to its accuracy (~1e-4 of the
    // largest weight at a node), not to rounding; the totals of each
    // process, where those local errors largely cancel, agree better.
    const SimpleCubic& c = crystal();
    const std::array<Index, 3> q = {3, 1, 0};
    Eigen::VectorXd e(4);
    e << 0.4, 0.9, 1.6, 2.4;
    const ThreePhononWeights r =
        three_phonon_weights(c.grid(), q, -1, e);
    const std::map<Key, double> m = as_map(r);
    const GridShape s(c.N, c.N, c.N);
    double scale = 0.0;
    double totals[4][3][3] = {};
    for (const auto& [key, v] : m) {
        const auto [w, j, k, node] = key;
        scale = std::max(scale, v);
        totals[w][j][k] += v;
    }
    for (const auto& [key, v] : m) {
        const auto [w, j, k, node] = key;
        const auto u = s.unflat(node);
        const Key mirror{w, k, j,
                         s.flat(q[0] - u[0], q[1] - u[1], q[2] - u[2])};
        const auto it = m.find(mirror);
        const double other = it == m.end() ? 0.0 : it->second;
        EXPECT_NEAR(v, other, 1e-3 * scale)
            << "w " << w << " (" << j << ", " << k << ") node " << node;
    }
    for (int w = 0; w < 4; ++w)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(totals[w][j][k], totals[w][k][j],
                            1e-5 * totals[w][j][k])
                    << "w " << w << " (" << j << ", " << k << ")";
}

TEST(ThreePhonon, TheResultDoesNotDependOnTheThreads)
{
    const SimpleCubic& c = crystal();
    Eigen::VectorXd e(3);
    e << 0.5, 1.2, 2.0;
    ThreePhononOptions o;
    o.num_threads = 1;
    const ThreePhononWeights a =
        three_phonon_weights(c.grid(), {2, 2, 1}, 1, e, o);
    o.num_threads = 3;
    const ThreePhononWeights b =
        three_phonon_weights(c.grid(), {2, 2, 1}, 1, e, o);
    EXPECT_EQ(a.start, b.start);
    EXPECT_EQ(a.second, b.second);
    EXPECT_EQ(a.third, b.third);
    EXPECT_EQ(a.node, b.node);
    EXPECT_EQ(a.value, b.value);
}

TEST(ThreePhonon, OneIntegratorForManyQueries)
{
    // built once from the acoustic velocity blocks around Gamma alone (no
    // full velocity matrices), the integrator answers every query as the
    // one-shot function does
    const SimpleCubic& c = crystal();
    const std::vector<std::complex<double>> box =
        acoustic_velocity_box(c.grid());
    PhononGrid without_velocities = c.grid();
    without_velocities.velocities.reset();
    const ThreePhononIntegrator integrator(
        without_velocities,
        StridedView<const std::complex<double>, 6>::row_major(
            box.data(), {5, 5, 5, 3, 3, 3}));
    Eigen::VectorXd e(3);
    e << 0.5, 1.2, 2.0;
    for (const auto& [q, sign] :
         std::vector<std::pair<std::array<Index, 3>, int>>{
             {{2, 2, 1}, 1}, {{3, 1, 0}, -1}, {{0, 0, 1}, -1}}) {
        const ThreePhononWeights a = integrator.weights(q, sign, e);
        const ThreePhononWeights b =
            three_phonon_weights(c.grid(), q, sign, e);
        EXPECT_EQ(a.start, b.start);
        EXPECT_EQ(a.node, b.node);
        EXPECT_EQ(a.value, b.value);
    }
    EXPECT_GT(integrator.model_residual(), 0.0);
    // what the input held at Gamma: 0, so a note and no warning
    ASSERT_EQ(integrator.notes().size(), 1u);
    EXPECT_NE(integrator.notes()[0].find("omega = [0, 0, 0]"),
              std::string::npos)
        << integrator.notes()[0];
    EXPECT_TRUE(integrator.warnings().empty());
    // and with more than rounding there, a warning
    SimpleCubic d = c;
    const double w_max = *std::max_element(d.W.begin(), d.W.end());
    d.W[0] = 1e-8 * w_max;
    PhononGrid perturbed = d.grid();
    perturbed.velocities.reset();
    const ThreePhononIntegrator warned(
        perturbed,
        StridedView<const std::complex<double>, 6>::row_major(
            box.data(), {5, 5, 5, 3, 3, 3}));
    ASSERT_EQ(warned.warnings().size(), 1u);
    EXPECT_NE(warned.warnings()[0].find("not ~0"), std::string::npos);
    // the shape of the acoustic blocks is checked
    EXPECT_THROW(
        ThreePhononIntegrator(
            c.grid(),
            StridedView<const std::complex<double>, 6>::row_major(
                box.data(), {5, 5, 5, 3, 9, 1})),
        InvalidInput);
}

TEST(ThreePhonon, WithoutTheAcousticBlockEachCompositeHoldsOneState)
{
    // every cube through the patches: no cone cells, still one state per
    // composite band, and weights that differ only at cubes with a cone
    const SimpleCubic& c = crystal();
    const Index n_e = 200;
    const double top = 2.0 * max_omega(c) * 1.01;
    const Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(n_e, 0.0, top);
    ThreePhononOptions o;
    o.acoustic_block = false;
    const ThreePhononWeights r =
        three_phonon_weights(c.grid(), {3, 1, 0}, -1, e, o);
    EXPECT_EQ(r.n_cone_cells, 0);
    EXPECT_EQ(r.model_residual, 0.0);
    std::vector<double> states(9, 0.0);
    const double h = top / (n_e - 1);
    for (Index w = 0; w < n_e; ++w)
        for (Index p = r.start[w]; p < r.start[w + 1]; ++p)
            states[3 * r.second[p] + r.third[p]] +=
                (w == 0 || w == n_e - 1 ? 0.5 : 1.0) * h * r.value[p];
    for (int jk = 0; jk < 9; ++jk)
        EXPECT_NEAR(states[jk], 1.0, 0.01) << "composite " << jk;

    // nodes at least two steps from both cones (Gamma and q)
    const Eigen::VectorXd few =
        Eigen::VectorXd::LinSpaced(3, 0.3, 0.7) * top;
    const auto patches =
        as_map(three_phonon_weights(c.grid(), {3, 1, 0}, -1, few, o));
    const auto with_block =
        as_map(three_phonon_weights(c.grid(), {3, 1, 0}, -1, few));
    const auto distance = [&](Index node, std::array<Index, 3> to) {
        const std::array<Index, 3> m = {node / 64, node / 8 % 8,
                                        node % 8};
        Index d = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const Index x = (m[axis] - to[axis] + 8) % 8;
            d = std::max(d, std::min(x, 8 - x));
        }
        return d;
    };
    Index n_far = 0;
    for (const auto& [key, value] : with_block) {
        const Index node = std::get<3>(key);
        if (distance(node, {0, 0, 0}) < 2 ||
            distance(node, {3, 1, 0}) < 2)
            continue;
        ++n_far;
        const auto it = patches.find(key);
        ASSERT_NE(it, patches.end());
        EXPECT_EQ(it->second, value);
    }
    EXPECT_GT(n_far, 0);
}

TEST(ThreePhonon, WithoutTheAcousticBlockNoIsolationIsNeeded)
{
    // a fourth band crossing the acoustic ones next to Gamma
    const SimpleCubic& c = crystal();
    const Index N = c.N, n_nodes = N * N * N;
    std::vector<double> W(4 * n_nodes), grad(12 * n_nodes);
    std::vector<std::complex<double>> U(16 * n_nodes), V(48 * n_nodes);
    const double flat = 0.05 * max_omega(c) * max_omega(c);
    for (Index p = 0; p < n_nodes; ++p) {
        std::array<int, 4> order = {0, 1, 2, 3};
        const auto w = [&](int b) {
            return b < 3 ? c.W[b * n_nodes + p] : flat;
        };
        std::sort(order.begin(), order.end(),
                  [&](int x, int y) { return w(x) < w(y); });
        for (int s = 0; s < 4; ++s) {
            const int b = order[s];
            W[s * n_nodes + p] = w(b);
            for (int a = 0; a < 3 && b < 3; ++a)
                grad[3 * (s * n_nodes + p) + a] =
                    c.grad[3 * (b * n_nodes + p) + a];
            for (int r = 0; r < 4; ++r)
                U[(p * 4 + r) * 4 + s] = b == 3 || r == 3
                                             ? double(b == r)
                                             : c.U[(p * 3 + r) * 3 + b];
        }
    }
    const PhononGrid grid{
        BandGrid(StridedView<const double, 4>::row_major(W.data(),
                                                         {4, N, N, N}),
                 StridedView<const double, 5>::row_major(
                     grad.data(), {4, N, N, N, 3})),
        StridedView<const std::complex<double>, 5>::row_major(
            U.data(), {N, N, N, 4, 4}),
        StridedView<const std::complex<double>, 6>::row_major(
            V.data(), {N, N, N, 3, 4, 4})};
    Eigen::VectorXd e(1);
    e << 0.5 * max_omega(c);
    EXPECT_THROW(three_phonon_weights(grid, {2, 1, 0}, 1, e),
                 GammaIsolationError);
    ThreePhononOptions o;
    o.acoustic_block = false;
    EXPECT_FALSE(
        three_phonon_weights(grid, {2, 1, 0}, 1, e, o).value.empty());
}

TEST(ThreePhonon, CInterfaceMatchesCpp)
{
    const SimpleCubic& c = crystal();
    const int64_t N = c.N, n = 3;
    tsrls_phonon_grid g{};
    g.bands.n_bands = n;
    g.bands.shape[0] = g.bands.shape[1] = g.bands.shape[2] = N;
    g.bands.values = c.W.data();
    const int64_t vs[4] = {N * N * N, N * N, N, 1};
    const int64_t gs[5] = {3 * N * N * N, 3 * N * N, 3 * N, 3, 1};
    const int64_t es[5] = {N * N * n * n, N * n * n, n * n, n, 1};
    const int64_t ws[6] = {
        N * N * 3 * n * n, N * 3 * n * n, 3 * n * n, n * n, n, 1};
    std::copy(vs, vs + 4, g.bands.values_strides);
    g.bands.gradients = c.grad.data();
    std::copy(gs, gs + 5, g.bands.gradients_strides);
    g.eigenvectors = reinterpret_cast<const double*>(c.U.data());
    std::copy(es, es + 5, g.eigenvectors_strides);
    g.velocities = reinterpret_cast<const double*>(c.V.data());
    std::copy(ws, ws + 6, g.velocities_strides);

    const double omega[3] = {0.5, 1.2, 2.0};
    const int64_t q[3] = {2, 2, 1};
    tsrls_three_phonon_options o;
    tsrls_three_phonon_options_default(&o);
    o.num_threads = 2;
    tsrls_three_phonon_result* h = nullptr;
    ASSERT_EQ(tsrls_three_phonon_weights(&g, q, 1, omega, 3, &o, &h),
              TSRLS_OK);
    const int64_t count = tsrls_three_phonon_result_count(h);
    std::vector<int64_t> start(4), second(count), third(count),
        node(count);
    std::vector<double> value(count);
    ASSERT_EQ(tsrls_three_phonon_result_get(h, start.data(),
                                            second.data(), third.data(),
                                            node.data(), value.data()),
              TSRLS_OK);
    int64_t n_cells = 0, n_integrated = 0;
    double residual = 0.0;
    ASSERT_EQ(tsrls_three_phonon_result_stats(h, &n_cells,
                                              &n_integrated, &residual),
              TSRLS_OK);
    tsrls_three_phonon_result_free(h);

    const ThreePhononWeights ref = three_phonon_weights(
        c.grid(), {2, 2, 1}, 1,
        Eigen::Map<const Eigen::VectorXd>(omega, 3));
    ASSERT_EQ(count, Index(ref.value.size()));
    for (int t = 0; t < 4; ++t)
        EXPECT_EQ(start[t], ref.start[t]);
    for (int64_t p = 0; p < count; ++p) {
        EXPECT_EQ(second[p], ref.second[p]);
        EXPECT_EQ(third[p], ref.third[p]);
        EXPECT_EQ(node[p], ref.node[p]);
        EXPECT_EQ(value[p], ref.value[p]);
    }
    EXPECT_EQ(n_cells, ref.n_cone_cells);
    EXPECT_EQ(n_integrated, ref.n_cone_cells_integrated);
    EXPECT_EQ(residual, ref.model_residual);

    // nonanalytic_at_gamma reaches the library (the crystal's bands are
    // all acoustic, so it changes nothing here)
    EXPECT_EQ(o.nonanalytic_at_gamma, 0);
    o.nonanalytic_at_gamma = 1;
    ASSERT_EQ(tsrls_three_phonon_weights(&g, q, 1, omega, 3, &o, &h),
              TSRLS_OK);
    ThreePhononOptions on;
    on.nonanalytic_at_gamma = true;
    const ThreePhononWeights ref_on = three_phonon_weights(
        c.grid(), {2, 2, 1}, 1,
        Eigen::Map<const Eigen::VectorXd>(omega, 3), on);
    EXPECT_EQ(tsrls_three_phonon_result_count(h),
              Index(ref_on.value.size()));
    tsrls_three_phonon_result_free(h);
    o.nonanalytic_at_gamma = 0;

    // and so does acoustic_block
    EXPECT_EQ(o.acoustic_block, 1);
    o.acoustic_block = 0;
    ASSERT_EQ(tsrls_three_phonon_weights(&g, q, 1, omega, 3, &o, &h),
              TSRLS_OK);
    ASSERT_EQ(tsrls_three_phonon_result_stats(h, &n_cells,
                                              &n_integrated, &residual),
              TSRLS_OK);
    EXPECT_EQ(n_cells, 0);
    tsrls_three_phonon_result_free(h);
    o.acoustic_block = 1;

    // the integrator, from the acoustic blocks around Gamma alone
    const std::vector<std::complex<double>> box =
        acoustic_velocity_box(c.grid());
    const int64_t bs[6] = {5 * 5 * 27, 5 * 27, 27, 9, 3, 1};
    tsrls_phonon_grid g_no_v = g;
    g_no_v.velocities = nullptr;
    tsrls_three_phonon_integrator* integrator = nullptr;
    ASSERT_EQ(tsrls_three_phonon_integrator_create(
                  &g_no_v, reinterpret_cast<const double*>(box.data()),
                  bs, &o, &integrator),
              TSRLS_OK);
    ASSERT_EQ(tsrls_three_phonon_integrator_weights(integrator, q, 1,
                                                    omega, 3, &h),
              TSRLS_OK);
    std::vector<double> value2(count);
    ASSERT_EQ(tsrls_three_phonon_result_count(h), count);
    ASSERT_EQ(tsrls_three_phonon_result_get(
                  h, nullptr, nullptr, nullptr, nullptr, value2.data()),
              TSRLS_OK);
    tsrls_three_phonon_result_free(h);
    tsrls_three_phonon_integrator_free(integrator);
    EXPECT_EQ(value2, value);

    // errors through the status
    EXPECT_EQ(
        tsrls_three_phonon_weights(&g, q, 0, omega, 3, nullptr, &h),
        TSRLS_INVALID_INPUT);
    EXPECT_EQ(tsrls_three_phonon_result_count(nullptr), -1);
}

TEST(ThreePhonon, RejectsInvalidInput)
{
    const SimpleCubic& c = crystal();
    Eigen::VectorXd e(1);
    e << 1.0;
    EXPECT_THROW(three_phonon_weights(c.grid(), {1, 0, 0}, 0, e),
                 InvalidInput);
    EXPECT_THROW(three_phonon_weights(c.grid(false), {1, 0, 0}, 1, e),
                 InvalidInput);
    EXPECT_THROW(three_phonon_weights(c.grid(), {8, 0, 0}, 1, e),
                 InvalidInput);
    // an imaginary frequency away from Gamma
    SimpleCubic bad(8);
    bad.W[2 * 512 + 100] = -1.0;
    EXPECT_THROW(three_phonon_weights(bad.grid(), {1, 0, 0}, 1, e),
                 InvalidInput);
}
