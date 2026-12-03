// The three-phonon weights in two dimensions, on the square layer of
// square_layer.hpp (anisotropic TA and LA, a flexural ZA ~ q^2 in omega
// that crosses them, odd under the horizontal mirror): the states each
// composite band holds, the symmetry of emission, the mirror's sectors,
// threads, the integrator, and errors.
#include "tres_serols/errors.hpp"
#include "tres_serols/three_phonon.hpp"
#include "tres_serols/tres_serols.h"

#include "square_layer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <tuple>
#include <vector>

using namespace tres_serols;
using tres_serols::test_fixtures::SquareLayer;

namespace
{

const SquareLayer& layer()
{
    static const SquareLayer l(16);
    return l;
}

double max_omega(const SquareLayer& l)
{
    return std::sqrt(*std::max_element(l.W.begin(), l.W.end()));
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

ThreePhononOptions flexural()
{
    ThreePhononOptions o;
    o.n_flexural = 1;
    return o;
}

// The states held by each (j, k) over the energies e (trapezoids).
std::vector<double> states(const ThreePhononWeights& r,
                           const Eigen::VectorXd& e)
{
    const Index n_e = e.size();
    std::vector<double> g(9 * n_e, 0.0), out(9, 0.0);
    for (Index w = 0; w < n_e; ++w)
        for (Index p = r.start[w]; p < r.start[w + 1]; ++p)
            g[(3 * r.second[p] + r.third[p]) * n_e + w] += r.value[p];
    const double h = e[1] - e[0];
    for (int jk = 0; jk < 9; ++jk)
        for (Index w = 0; w + 1 < n_e; ++w)
            out[jk] +=
                0.5 * h * (g[jk * n_e + w] + g[jk * n_e + w + 1]);
    return out;
}

} // namespace

TEST(ThreePhonon2D, EachCompositeBandHoldsOneState)
{
    // emission: integrated over omega, the weights of each (j, k) add up
    // to one state (the zone's area), cones included; with the mirror's
    // sectors the bands are renumbered node by node, so only the total over
    // the pairs is kept, nine states
    const SquareLayer& l = layer();
    const Index n_e = 800;
    const Eigen::VectorXd e =
        Eigen::VectorXd::LinSpaced(n_e, 0.0, 2.0 * max_omega(l) * 1.01);
    const ThreePhononWeights r =
        three_phonon_weights(l.grid(), {5, 2}, -1, e, flexural());
    EXPECT_GT(r.n_cone_cells_integrated, 0);
    // nonnegative, to rounding
    double scale = 0.0;
    for (double v : r.value)
        scale = std::max(scale, std::abs(v));
    for (Index p = 0; p < Index(r.value.size()); ++p)
        EXPECT_GE(r.value[p], -1e-12 * scale);
    const std::vector<double> s = states(r, e);
    for (int jk = 0; jk < 9; ++jk)
        EXPECT_NEAR(s[jk], 1.0, 0.01) << "composite " << jk;
    const ThreePhononWeights rm =
        three_phonon_weights(l.grid(true), {5, 2}, -1, e, flexural());
    double total = 0.0;
    for (double v : states(rm, e))
        total += v;
    EXPECT_NEAR(total, 9.0, 0.05);
}

TEST(ThreePhonon2D, EmissionIsSymmetricInTheTwoOutgoingPhonons)
{
    // (j, k) at q' and (k, j) at q - q' are the same process, as in three
    // dimensions: node by node to the quadrature's accuracy, the totals of
    // each process better
    const SquareLayer& l = layer();
    const std::array<Index, 2> q = {5, 2};
    Eigen::VectorXd e(4);
    e << 0.8, 1.6, 2.6, 3.6;
    for (const bool mirror : {false, true}) {
        const ThreePhononWeights r =
            three_phonon_weights(l.grid(mirror), q, -1, e, flexural());
        const std::map<Key, double> m = as_map(r);
        double scale = 0.0;
        double totals[4][3][3] = {};
        for (const auto& [key, v] : m) {
            const auto [w, j, k, node] = key;
            scale = std::max(scale, v);
            totals[w][j][k] += v;
        }
        const Index N = l.N;
        for (const auto& [key, v] : m) {
            const auto [w, j, k, node] = key;
            const Index i0 = ((q[0] - node / N) % N + N) % N,
                        i1 = ((q[1] - node % N) % N + N) % N;
            const auto it = m.find({w, k, j, i0 * N + i1});
            const double other = it == m.end() ? 0.0 : it->second;
            EXPECT_NEAR(v, other, 1e-3 * scale)
                << "mirror " << mirror << " w " << w << " (" << j
                << ", " << k << ") node " << node;
        }
        for (int w = 0; w < 4; ++w)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    EXPECT_NEAR(totals[w][j][k], totals[w][k][j],
                                1e-4 * scale)
                        << "mirror " << mirror << " w " << w << " ("
                        << j << ", " << k << ")";
    }
}

TEST(ThreePhonon2D, TheResultDoesNotDependOnTheThreads)
{
    const SquareLayer& l = layer();
    Eigen::VectorXd e(3);
    e << 0.9, 2.2, 3.5;
    ThreePhononOptions o = flexural();
    o.num_threads = 1;
    const ThreePhononWeights a =
        three_phonon_weights(l.grid(true), {3, 7}, 1, e, o);
    o.num_threads = 3;
    const ThreePhononWeights b =
        three_phonon_weights(l.grid(true), {3, 7}, 1, e, o);
    EXPECT_EQ(a.start, b.start);
    EXPECT_EQ(a.second, b.second);
    EXPECT_EQ(a.third, b.third);
    EXPECT_EQ(a.node, b.node);
    EXPECT_EQ(a.value, b.value);
}

TEST(ThreePhonon2D, OneIntegratorForManyQueries)
{
    // built from the acoustic velocity blocks around Gamma alone, the
    // integrator answers every query as the one-shot function does
    const SquareLayer& l = layer();
    const std::vector<std::complex<double>> box =
        acoustic_velocity_box(l.grid(), 2);
    PhononGrid2D without_velocities = l.grid(true);
    without_velocities.velocities.reset();
    const ThreePhononIntegrator2D integrator(
        without_velocities,
        StridedView<const std::complex<double>, 5>::row_major(
            box.data(), {5, 5, 2, 3, 3}),
        flexural());
    // (the sorting's note about the nodes where bands of the two sectors
    // are degenerate, Gamma among them, is expected; nothing about the
    // models)
    for (const std::string& w : integrator.warnings())
        EXPECT_EQ(w.find("model"), std::string::npos) << w;
    // what the input held at Gamma (0)
    ASSERT_EQ(integrator.notes().size(), 1u);
    EXPECT_NE(integrator.notes()[0].find("omega = [0, 0, 0]"),
              std::string::npos)
        << integrator.notes()[0];
    Eigen::VectorXd e(3);
    e << 0.9, 2.2, 3.5;
    for (const auto& [q, sign] :
         std::vector<std::pair<std::array<Index, 2>, int>>{
             {{3, 7}, 1}, {{5, 2}, -1}, {{0, 1}, -1}, {{8, 8}, 1}}) {
        const ThreePhononWeights a = integrator.weights(q, sign, e);
        const ThreePhononWeights b =
            three_phonon_weights(l.grid(true), q, sign, e, flexural());
        EXPECT_EQ(a.start, b.start);
        EXPECT_EQ(a.node, b.node);
        EXPECT_EQ(a.value, b.value);
    }
    EXPECT_GT(integrator.model_residual(), 0.0);
    EXPECT_LT(integrator.model_residual(), 1e-2);
    EXPECT_THROW(
        ThreePhononIntegrator2D(
            l.grid(),
            StridedView<const std::complex<double>, 5>::row_major(
                box.data(), {5, 5, 2, 9, 1})),
        InvalidInput);
}

TEST(ThreePhonon2D, CInterfaceMatchesCpp)
{
    const SquareLayer& l = layer();
    const int64_t N = l.N;
    tsrls_phonon_grid_2d g{};
    g.bands.n_bands = 3;
    g.bands.shape[0] = g.bands.shape[1] = N;
    g.bands.values = l.W.data();
    const int64_t vs[3] = {N * N, N, 1};
    const int64_t gs[4] = {2 * N * N, 2 * N, 2, 1};
    const int64_t us[4] = {9 * N, 9, 3, 1};
    const int64_t ws[5] = {18 * N, 18, 9, 3, 1};
    std::copy(vs, vs + 3, g.bands.values_strides);
    g.bands.gradients = l.grad.data();
    std::copy(gs, gs + 4, g.bands.gradients_strides);
    g.eigenvectors = reinterpret_cast<const double*>(l.U.data());
    std::copy(us, us + 4, g.eigenvectors_strides);
    g.velocities = reinterpret_cast<const double*>(l.V.data());
    std::copy(ws, ws + 5, g.velocities_strides);
    g.mirror = l.mirror;
    g.mirror_strides[0] = 3;
    g.mirror_strides[1] = 1;
    tsrls_three_phonon_options o;
    tsrls_three_phonon_options_default(&o);
    EXPECT_EQ(o.gamma_acoustic_radius, 2);
    o.n_flexural = 1;
    const double e[2] = {1.1, 2.7};
    const int64_t q[2] = {3, 7};

    auto read = [](tsrls_three_phonon_result* r) {
        const int64_t count = tsrls_three_phonon_result_count(r);
        std::vector<int64_t> start(3), second(count), third(count),
            node(count);
        std::vector<double> value(count);
        EXPECT_EQ(tsrls_three_phonon_result_get(
                      r, start.data(), second.data(), third.data(),
                      node.data(), value.data()),
                  TSRLS_OK);
        tsrls_three_phonon_result_free(r);
        return std::make_tuple(start, node, value);
    };
    const ThreePhononWeights ref = three_phonon_weights(
        l.grid(true), {3, 7}, 1,
        Eigen::Map<const Eigen::VectorXd>(e, 2), flexural());
    auto check = [&](const auto& got) {
        const auto& [start, node, value] = got;
        ASSERT_EQ(value.size(), ref.value.size());
        for (int t = 0; t < 3; ++t)
            EXPECT_EQ(start[t], ref.start[t]);
        for (std::size_t p = 0; p < value.size(); ++p) {
            EXPECT_EQ(node[p], ref.node[p]);
            EXPECT_EQ(value[p], ref.value[p]);
        }
    };
    tsrls_three_phonon_result* r = nullptr;
    ASSERT_EQ(tsrls_three_phonon_weights_2d(&g, q, 1, e, 2, &o, &r),
              TSRLS_OK)
        << tsrls_last_error();
    check(read(r));

    // the integrator, from the acoustic blocks around Gamma alone
    const std::vector<std::complex<double>> box =
        acoustic_velocity_box(l.grid(), 2);
    const int64_t bs[5] = {90, 18, 9, 3, 1};
    tsrls_three_phonon_integrator_2d* integrator = nullptr;
    g.velocities = nullptr;
    ASSERT_EQ(tsrls_three_phonon_integrator_2d_create(
                  &g, reinterpret_cast<const double*>(box.data()), 5,
                  bs, &o, &integrator),
              TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_three_phonon_integrator_2d_weights(integrator, q, 1,
                                                       e, 2, &r),
              TSRLS_OK);
    check(read(r));
    tsrls_three_phonon_integrator_2d_free(integrator);

    // errors through the status
    EXPECT_EQ(tsrls_three_phonon_weights_2d(&g, q, 1, e, 2, &o, &r),
              TSRLS_INVALID_INPUT); // no velocity matrices
    EXPECT_EQ(tsrls_three_phonon_integrator_2d_create(
                  &g, reinterpret_cast<const double*>(box.data()), 1,
                  bs, &o, &integrator),
              TSRLS_INVALID_INPUT);
}

TEST(ThreePhonon2D, RejectsInvalidInput)
{
    const SquareLayer& l = layer();
    Eigen::VectorXd e(1);
    e << 1.0;
    EXPECT_THROW(three_phonon_weights(l.grid(), {16, 0}, 1, e),
                 InvalidInput);
    EXPECT_THROW(three_phonon_weights(l.grid(), {0, 0}, 2, e),
                 InvalidInput);
    PhononGrid2D off = l.grid();
    off.offset = {0.5 / 16, 0.0};
    EXPECT_THROW(three_phonon_weights(off, {1, 0}, 1, e), InvalidInput);
    SquareLayer bad(16);
    bad.W[3 * 16 + 5] = -1.0; // band 0 at node (3, 5)
    EXPECT_THROW(three_phonon_weights(bad.grid(), {1, 0}, 1, e),
                 InvalidInput);
}
