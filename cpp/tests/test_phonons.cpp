#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/tres_serols.h"

#include "simple_cubic.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Eigenvalues>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;
using tres_serols::test_fixtures::SimpleCubic;

namespace
{

const SimpleCubic& crystal()
{
    static const SimpleCubic c(6);
    return c;
}

// Every (band, cube) is integrated by exactly one treatment.
void expect_exact_coverage(const PhononRun& r, Index n_bands,
                           Index n_cubes)
{
    for (Index b = 0; b < n_bands; ++b)
        for (Index p = 0; p < n_cubes; ++p) {
            int n = r.plan.single_cubes[b * n_cubes + p] != 0;
            for (const auto& [pair, mask] : r.plan.pair_cubes)
                if (pair[0] == b || pair[1] == b)
                    n += mask[p] != 0;
            if (b < 3 && r.plan.acoustic_cubes)
                n += (*r.plan.acoustic_cubes)[p] != 0;
            ASSERT_EQ(n, 1) << "band " << b << ", cube " << p;
        }
}

// "stage chunk/n_chunks energies_done"
std::string fmt_stage(const PhononProgress& p)
{
    return std::string(p.stage) + " " + std::to_string(p.chunk) + "/" +
           std::to_string(p.n_chunks) + " " +
           std::to_string(p.energies_done);
}

} // namespace

TEST(Phonons, WithoutEigenvectorsEveryBandIsIntegratedAlone)
{
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    const PhononGreens r =
        phonon_greens(c.grid(false), c.energies(20), o);
    ASSERT_EQ(r.channels.size(), 3u);
    EXPECT_EQ(r.n_bands(), 3);
    // the TA pair touches along Gamma-X: a warning, and per-band
    ASSERT_EQ(r.warnings.size(), 1u);
    EXPECT_NE(r.warnings[0].find("no eigenvectors"), std::string::npos);
    const PhononDos d = phonon_dos(c.grid(false), c.omegas(20), o);
    EXPECT_NEAR(d.total_N()(19), 3.0, 1e-9);
    // the same as the per-band engine
    SpectraOptions so;
    so.max_depth = 3;
    const BandGreens s = band_greens(c.bands(), c.energies(20), so);
    EXPECT_LT((r.total_re_g() - s.total_re_g()).norm(),
              1e-12 * s.total_re_g().norm());
}

TEST(Phonons, TheTwoPathsAgree)
{
    // N and g in omega from the DOS path against the Green's-function path
    // in W = omega^2: g(omega) = 2 omega g_W(omega^2), g_W = -Im G / pi
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    const Eigen::VectorXd omega = c.omegas(40);
    const PhononDos d = phonon_dos(c.grid(), omega, o);
    const PhononGreens g =
        phonon_greens(c.grid(), omega.cwiseProduct(omega), o);
    ASSERT_EQ(d.channels, g.channels);
    const Eigen::VectorXd from_greens =
        -2.0 / pi * omega.cwiseProduct(g.total_im_g());
    EXPECT_LT((d.total_dos() - from_greens).cwiseAbs().maxCoeff(),
              1e-10 * d.total_dos().cwiseAbs().maxCoeff());
    EXPECT_NEAR(d.total_N()(39), 3.0, 1e-6);
}

TEST(Phonons, PairsAndTheAcousticBlockAtGamma)
{
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    const PhononDos r = phonon_dos(c.grid(), c.omegas(30), o);
    EXPECT_TRUE(r.warnings.empty()) << r.summary();
    ASSERT_TRUE(r.plan.acoustic_cubes.has_value());
    Index n_acoustic = 0;
    for (auto v : *r.plan.acoustic_cubes)
        n_acoustic += v != 0;
    EXPECT_EQ(n_acoustic, 64);
    ASSERT_TRUE(r.gamma_stats.has_value());
    EXPECT_EQ(r.gamma_stats->model_cubes, 64);
    const Channel acoustic{0, 1, 2};
    EXPECT_NE(std::find(r.channels.begin(), r.channels.end(), acoustic),
              r.channels.end());
    expect_exact_coverage(r, 3, c.N * c.N * c.N);
    EXPECT_NEAR(r.total_N()(29), 3.0, 1e-6);
    // channels are sorted by (lowest band, size)
    for (std::size_t k = 1; k < r.channels.size(); ++k)
        EXPECT_LE(std::make_pair(r.channels[k - 1].front(),
                                 r.channels[k - 1].size()),
                  std::make_pair(r.channels[k].front(),
                                 r.channels[k].size()));
}

// The acoustic bands are set to 0 at Gamma whatever the input holds
// there: a note says what it held, a warning whether that is more than
// rounding, and the results are those of an input with 0 there.
TEST(Phonons, NotesTheAcousticBandsAtGamma)
{
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 2;
    o.gamma_acoustic_radius = 1;
    const Eigen::VectorXd omega = c.omegas(9);
    const PhononDos clean = phonon_dos(c.grid(), omega, o);
    ASSERT_EQ(clean.notes.size(), 1u);
    EXPECT_NE(clean.summary().find("note: the acoustic bands [0, 1, 2] "
                                   "at Gamma, set to 0, had omega = "
                                   "[0, 0, 0]"),
              std::string::npos)
        << clean.summary();
    EXPECT_TRUE(clean.warnings.empty()) << clean.summary();
    const double w_max = *std::max_element(c.W.begin(), c.W.end());
    const Index n = c.N * c.N * c.N;
    for (const double level : {1e-12, 1e-8}) {
        SimpleCubic d = c;
        for (Index b = 0; b < 3; ++b)
            d.W[b * n] = (b == 0 ? -level : level) * w_max;
        const PhononDos r = phonon_dos(d.grid(), omega, o);
        ASSERT_EQ(r.notes.size(), 1u);
        EXPECT_NE(r.notes[0].find(
                      fmt::format("{:.3g}", -std::sqrt(level * w_max))),
                  std::string::npos)
            << r.notes[0];
        EXPECT_EQ(r.warnings.size(), level > 1e-9 ? 1u : 0u)
            << r.summary();
        EXPECT_TRUE((r.N == clean.N).all()) << level;
        EXPECT_TRUE((r.dos == clean.dos).all()) << level;
    }
}

TEST(Phonons, RejectsInconsistentInput)
{
    const auto& c = crystal();
    PhononOptions o;
    o.gamma_acoustic_radius = 1;
    // the Gamma treatment needs the eigenvectors and velocities
    EXPECT_THROW(phonon_greens(c.grid(false), c.energies(5), o),
                 InvalidInput);
    // Gamma must be the node the offset says
    PhononGrid shifted = c.grid();
    shifted.offset = {0.5, 0.0, 0.0};
    EXPECT_THROW(phonon_dos(shifted, c.omegas(5), o), InvalidInput);
    o.fd_order = 3;
    EXPECT_THROW(phonon_greens(c.grid(), c.energies(5), o),
                 InvalidInput);
}

TEST(Phonons, CInterfaceMatchesCpp)
{
    const auto& c = crystal();
    const Index N = c.N;
    const Eigen::VectorXd e = c.energies(15);
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    const PhononGreens want = phonon_greens(c.grid(), e, o);
    const PhononDos want_dos = phonon_dos(c.grid(), c.omegas(15), o);

    tsrls_phonon_grid g{};
    g.bands.n_bands = 3;
    g.bands.shape[0] = g.bands.shape[1] = g.bands.shape[2] = N;
    g.bands.values = c.W.data();
    const int64_t vs[4] = {N * N * N, N * N, N, 1};
    std::copy(vs, vs + 4, g.bands.values_strides);
    g.bands.gradients = c.grad.data();
    const int64_t gs[5] = {3 * N * N * N, 3 * N * N, 3 * N, 3, 1};
    std::copy(gs, gs + 5, g.bands.gradients_strides);
    g.eigenvectors = reinterpret_cast<const double*>(c.U.data());
    const int64_t us[5] = {9 * N * N, 9 * N, 9, 3, 1};
    std::copy(us, us + 5, g.eigenvectors_strides);
    g.velocities = reinterpret_cast<const double*>(c.V.data());
    const int64_t ws[6] = {27 * N * N, 27 * N, 27, 9, 3, 1};
    std::copy(ws, ws + 6, g.velocities_strides);

    tsrls_phonon_options opts;
    tsrls_phonon_options_default(&opts);
    opts.max_depth = 3;
    opts.gamma_acoustic_radius = 1;
    tsrls_phonon_result* res = nullptr;
    ASSERT_EQ(tsrls_phonon_greens(&g, e.data(), e.size(), &opts, &res),
              TSRLS_OK)
        << tsrls_last_error();
    const int64_t n_ch = tsrls_phonon_result_n_channels(res);
    ASSERT_EQ(n_ch, static_cast<int64_t>(want.channels.size()));
    for (int64_t k = 0; k < n_ch; ++k) {
        int64_t bands[3];
        const int64_t m = tsrls_phonon_result_channel(res, k, bands);
        ASSERT_EQ(m, static_cast<int64_t>(want.channels[k].size()));
        for (int64_t b = 0; b < m; ++b)
            EXPECT_EQ(bands[b], want.channels[k][b]);
    }
    BandArray re_g(n_ch, e.size()), im_g(n_ch, e.size());
    ASSERT_EQ(tsrls_phonon_result_greens(res, re_g.data(), im_g.data()),
              TSRLS_OK);
    EXPECT_LT((re_g - want.re_g).abs().maxCoeff(), 1e-12);
    EXPECT_LT((im_g - want.im_g).abs().maxCoeff(), 1e-12);
    EXPECT_NE(
        std::string(tsrls_phonon_result_summary(res)).find("plan"),
        std::string::npos);
    // a Green's-function result has no DOS
    EXPECT_EQ(tsrls_phonon_result_dos(res, re_g.data(), im_g.data()),
              TSRLS_INVALID_INPUT);
    tsrls_phonon_result_free(res);

    // the DOS path in omega
    const Eigen::VectorXd omega = c.omegas(15);
    ASSERT_EQ(
        tsrls_phonon_dos(&g, omega.data(), omega.size(), &opts, &res),
        TSRLS_OK)
        << tsrls_last_error();
    BandArray N_(n_ch, omega.size()), dos(n_ch, omega.size());
    ASSERT_EQ(tsrls_phonon_result_dos(res, N_.data(), dos.data()),
              TSRLS_OK);
    EXPECT_LT((N_ - want_dos.N).abs().maxCoeff(), 1e-12);
    EXPECT_LT((dos - want_dos.dos).abs().maxCoeff(), 1e-12);
    tsrls_phonon_result_free(res);

    // nonanalytic_at_gamma reaches the library: it needs 7 nodes per axis
    EXPECT_EQ(opts.nonanalytic_at_gamma, 0);
    opts.nonanalytic_at_gamma = 1;
    res = nullptr;
    EXPECT_EQ(
        tsrls_phonon_dos(&g, omega.data(), omega.size(), &opts, &res),
        TSRLS_INVALID_INPUT);
    EXPECT_NE(std::string(tsrls_last_error()).find("at least 7 nodes"),
              std::string::npos);
    opts.nonanalytic_at_gamma = 0;

    // errors come back as a status and a message
    g.velocities = nullptr;
    res = nullptr;
    EXPECT_EQ(tsrls_phonon_greens(&g, e.data(), e.size(), &opts, &res),
              TSRLS_INVALID_INPUT);
    EXPECT_EQ(res, nullptr);
    EXPECT_NE(std::string(tsrls_last_error()).find("velocity"),
              std::string::npos);
}

TEST(Phonons, ProjectedPathsAddUpToTheScalarOnes)
{
    // the modes of the projected DOS add up to the DOS, the trace of the
    // Green's matrix of one cell is the Green's function: every channel
    // (single bands, the TA pair, the acoustic block at Gamma)
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    const Eigen::VectorXd omega = c.omegas(12);
    const PhononDos d = phonon_dos(c.grid(), omega, o);
    const PhononPdos p = phonon_pdos(c.grid(), omega, o);
    EXPECT_EQ(p.channels, d.channels);
    ASSERT_EQ(p.pdos.rows(), 3);
    const double scale = d.total_dos().cwiseAbs().maxCoeff();
    EXPECT_LT((p.pdos.colwise().sum().transpose() - d.total_dos())
                  .cwiseAbs()
                  .maxCoeff(),
              1e-12 * scale);

    const Eigen::VectorXd W = omega.cwiseProduct(omega);
    const PhononGreens g = phonon_greens(c.grid(), W, o);
    const PhononGreensMatrix m =
        phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o);
    ASSERT_EQ(m.pv.size(), std::size_t(W.size()));
    for (Index w = 0; w < W.size(); ++w) {
        EXPECT_NEAR(m.delta[w].trace().real(), -g.total_im_g()(w) / pi,
                    1e-12 * scale);
        EXPECT_NEAR(m.pv[w].trace().real(), g.total_re_g()(w),
                    1e-7 * g.total_re_g().cwiseAbs().maxCoeff());
        EXPECT_NEAR(m.greens(w).trace().imag(), g.total_im_g()(w),
                    1e-12 * pi * scale);
    }
}

TEST(Phonons, SupercellGreensMatrix)
{
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    const Eigen::VectorXd W = c.energies(3);
    const PhononGreensMatrix m =
        phonon_greens_matrix(c.grid(), W, {2, 1, 1}, o);
    EXPECT_TRUE(m.warnings.empty()) << m.summary();
    for (const auto* v : {&m.pv, &m.delta})
        for (const Eigen::MatrixXcd& G : *v) {
            ASSERT_EQ(G.rows(), 6);
            EXPECT_EQ((G - G.adjoint()).cwiseAbs().maxCoeff(), 0.0);
            // block (c, c') depends on R_c - R_c' only
            EXPECT_EQ((G.block(0, 0, 3, 3) - G.block(3, 3, 3, 3))
                          .cwiseAbs()
                          .maxCoeff(),
                      0.0);
        }
    // lattice vectors past N / 4 are flagged
    const PhononGreensMatrix big =
        phonon_greens_matrix(c.grid(), W, {3, 1, 1}, o);
    ASSERT_EQ(big.warnings.size(), 1u);
    EXPECT_NE(big.warnings[0].find("supercell spans"),
              std::string::npos);
    EXPECT_THROW(phonon_greens_matrix(c.grid(false), W, {1, 1, 1}, o),
                 InvalidInput);
    EXPECT_THROW(phonon_greens_matrix(c.grid(), W, {0, 1, 1}, o),
                 InvalidInput);
}

TEST(Phonons, DeltaWeights)
{
    // the node weights contract to the one-cell Gamma^delta, which (with
    // Gamma^PV) is phonon_greens_matrix's: every channel (single bands, the
    // TA pair, the acoustic block at Gamma)
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    const Eigen::VectorXd W = c.omegas(9).cwiseAbs2();
    const PhononGrid grid = c.grid();
    const PhononDeltaWeights d = phonon_delta_weights(grid, W, o);
    const PhononGreensMatrix m =
        phonon_greens_matrix(grid, W, {1, 1, 1}, o);
    EXPECT_EQ(d.channels, m.channels);
    ASSERT_EQ(d.start.size(), std::size_t(W.size() + 1));
    ASSERT_EQ(d.start.back(), Index(d.value.size()));
    const GridShape& shape = grid.bands.shape();
    const auto& U = *grid.eigenvectors;
    double scale = 0.0;
    for (const Eigen::MatrixXcd& G : m.delta)
        scale = std::max(scale, G.cwiseAbs().maxCoeff());
    for (Index w = 0; w < W.size(); ++w) {
        // up to rounding (the two paths add the same terms in different
        // orders)
        EXPECT_LT((d.delta[w] - m.delta[w]).cwiseAbs().maxCoeff(),
                  1e-12 * scale);
        EXPECT_LT((d.pv[w] - m.pv[w]).cwiseAbs().maxCoeff(),
                  1e-12 * m.pv[w].cwiseAbs().maxCoeff());
        Eigen::MatrixXcd sum = Eigen::MatrixXcd::Zero(3, 3);
        std::map<std::array<Index, 3>, std::complex<double>> entries;
        for (Index e = d.start[w]; e < d.start[w + 1]; ++e) {
            const auto [i, j, k] = shape.unflat(d.node[e]);
            Eigen::Matrix3cd u;
            for (Index a = 0; a < 3; ++a)
                for (Index b = 0; b < 3; ++b)
                    u(a, b) = U(i, j, k, a, b);
            sum += u.col(d.row[e]) * d.value[e] *
                   u.col(d.col[e]).adjoint();
            entries[{d.node[e], d.row[e], d.col[e]}] = d.value[e];
        }
        EXPECT_LT((sum - d.delta[w]).cwiseAbs().maxCoeff(),
                  1e-12 * scale);
        // Hermitian, and banded (fewer entries than dense matrices)
        for (const auto& [key, v] : entries)
            EXPECT_EQ(entries.at({key[0], key[2], key[1]}),
                      std::conj(v));
        EXPECT_LT(d.start[w + 1] - d.start[w], 9 * shape.n_nodes());
    }
    EXPECT_THROW(phonon_delta_weights(c.grid(false), W, o),
                 InvalidInput);
}

TEST(Phonons, ProjectedProgress)
{
    // every stage of every chunk is reported, in order, the fraction never
    // decreases, and the results do not change (up to rounding: the
    // threads' order of summation)
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    o.projected_memory_mb = 1e-4; // one energy per chunk
    const Eigen::VectorXd W = c.omegas(2).cwiseAbs2();
    const PhononGreensMatrix want =
        phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o);

    std::vector<PhononProgress> seen;
    o.progress = [&](const PhononProgress& p) { seen.push_back(p); };
    o.progress_interval = 0.0;
    const PhononGreensMatrix got =
        phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o);
    for (Index w = 0; w < W.size(); ++w) {
        EXPECT_LE((got.pv[w] - want.pv[w]).cwiseAbs().maxCoeff(),
                  1e-12 * want.pv[w].cwiseAbs().maxCoeff());
        EXPECT_LE((got.delta[w] - want.delta[w]).cwiseAbs().maxCoeff(),
                  1e-12 * want.delta[w].cwiseAbs().maxCoeff());
    }
    std::vector<std::string> stages;
    for (std::size_t k = 0; k < seen.size(); ++k) {
        EXPECT_EQ(seen[k].n_energies, W.size());
        if (k > 0) {
            EXPECT_GE(seen[k].fraction, seen[k - 1].fraction);
            EXPECT_GE(seen[k].elapsed, seen[k - 1].elapsed);
        }
        if (stages.empty() || fmt_stage(seen[k]) != stages.back())
            stages.push_back(fmt_stage(seen[k]));
    }
    const std::vector<std::string> per_chunk{"Gamma model", "cubes"};
    std::vector<std::string> want_stages{"setup 0/0 0"};
    for (int k = 0; k < 2; ++k)
        for (const std::string& s : per_chunk)
            want_stages.push_back(s + " " + std::to_string(k) + "/2 " +
                                  std::to_string(k));
    want_stages.push_back("done 2/2 2");
    EXPECT_EQ(stages, want_stages);
    EXPECT_EQ(seen.back().fraction, 1.0);
    // reports within the cubes' stage, not only at its start
    EXPECT_GT(seen.size(), want_stages.size());

    // an exception from the callback stops the computation: at a stage's
    // start (the second chunk's model), or within one (the first chunk's
    // cubes, from inside a parallel region)
    struct Stop
    {
    };
    for (const std::string at : {"Gamma model", "cubes"}) {
        int calls = 0, at_stage = 0;
        o.progress = [&](const PhononProgress& p) {
            ++calls;
            if (p.stage == at && ++at_stage == 2)
                throw Stop{};
        };
        EXPECT_THROW(phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o),
                     Stop)
            << at;
        EXPECT_GT(calls, 1);
    }
}

TEST(Phonons, ExtremaOfTheBandsAtNodes)
{
    // At W = 0 (Gamma) and at the top of the bands, both at nodes, some
    // lines are tangent to the isosurface at their ends, where their
    // principal values and delta parts diverge: Re G and g must still be
    // those of the energies around.
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    const double top = *std::max_element(c.W.begin(), c.W.end());
    for (const double W0 : {0.0, top}) {
        Eigen::VectorXd W(8);
        W << -1e-6, -1e-12, 0.0, 1e-18, 1e-15, 1e-12, 1e-9, 1e-6;
        W.array() += W0;
        const PhononGreensMatrix m =
            phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o);
        const PhononGreens greens = phonon_greens(c.grid(), W, o);
        const Eigen::VectorXd re_g = greens.total_re_g(),
                              g = -greens.total_im_g() / pi;
        // Re G and g have a square-root singularity at the top
        const double tol = W0 == 0.0 ? 2e-3 : 0.15,
                     g_tol = W0 == 0.0 ? 2e-4 : 0.1;
        for (Index w = 0; w < W.size(); ++w) {
            EXPECT_NEAR(m.pv[w].trace().real(), re_g(0),
                        tol * std::abs(re_g(0)))
                << "W0 " << W0 << " energy " << w;
            EXPECT_NEAR(re_g(w), re_g(0), tol * std::abs(re_g(0)))
                << "W0 " << W0 << " energy " << w;
            EXPECT_NEAR(m.delta[w].trace().real(), g(0), g_tol)
                << "W0 " << W0 << " energy " << w;
            EXPECT_NEAR(g(w), g(0), g_tol)
                << "W0 " << W0 << " energy " << w;
        }
    }
}

TEST(Phonons, CInterfaceProjectedPaths)
{
    const auto& c = crystal();
    const Index N = c.N;
    PhononOptions o;
    o.max_depth = 3;
    const Eigen::VectorXd omega = c.omegas(5);
    const Eigen::VectorXd W = omega.cwiseProduct(omega);
    const PhononPdos want_p = phonon_pdos(c.grid(), omega, o);
    const PhononGreensMatrix want_m =
        phonon_greens_matrix(c.grid(), W, {1, 2, 1}, o);

    tsrls_phonon_grid g{};
    g.bands.n_bands = 3;
    g.bands.shape[0] = g.bands.shape[1] = g.bands.shape[2] = N;
    g.bands.values = c.W.data();
    const int64_t vs[4] = {N * N * N, N * N, N, 1};
    std::copy(vs, vs + 4, g.bands.values_strides);
    g.bands.gradients = c.grad.data();
    const int64_t gs[5] = {3 * N * N * N, 3 * N * N, 3 * N, 3, 1};
    std::copy(gs, gs + 5, g.bands.gradients_strides);
    g.eigenvectors = reinterpret_cast<const double*>(c.U.data());
    const int64_t us[5] = {9 * N * N, 9 * N, 9, 3, 1};
    std::copy(us, us + 5, g.eigenvectors_strides);
    g.velocities = reinterpret_cast<const double*>(c.V.data());
    const int64_t ws[6] = {27 * N * N, 27 * N, 27, 9, 3, 1};
    std::copy(ws, ws + 6, g.velocities_strides);
    tsrls_phonon_options opts;
    tsrls_phonon_options_default(&opts);
    opts.max_depth = 3;

    tsrls_phonon_result* res = nullptr;
    ASSERT_EQ(
        tsrls_phonon_pdos(&g, omega.data(), omega.size(), &opts, &res),
        TSRLS_OK)
        << tsrls_last_error();
    std::vector<double> pdos(3 * omega.size());
    ASSERT_EQ(tsrls_phonon_result_pdos(res, pdos.data()), TSRLS_OK);
    for (Index a = 0; a < 3; ++a)
        for (Index w = 0; w < omega.size(); ++w)
            EXPECT_EQ(pdos[a * omega.size() + w], want_p.pdos(a, w));
    EXPECT_EQ(tsrls_phonon_result_matrix_dim(res), -1);
    tsrls_phonon_result_free(res);

    const int supercell[3] = {1, 2, 1};
    ASSERT_EQ(tsrls_phonon_greens_matrix(&g, W.data(), W.size(),
                                         supercell, &opts, &res),
              TSRLS_OK)
        << tsrls_last_error();
    const int64_t dim = tsrls_phonon_result_matrix_dim(res);
    ASSERT_EQ(dim, 6);
    std::vector<std::complex<double>> pv(W.size() * dim * dim),
        delta(W.size() * dim * dim);
    ASSERT_EQ(tsrls_phonon_result_greens_matrix(
                  res, reinterpret_cast<double*>(pv.data()),
                  reinterpret_cast<double*>(delta.data())),
              TSRLS_OK);
    for (Index w = 0; w < W.size(); ++w)
        for (Index i = 0; i < dim; ++i)
            for (Index j = 0; j < dim; ++j) {
                EXPECT_EQ(pv[(w * dim + i) * dim + j],
                          want_m.pv[w](i, j));
                EXPECT_EQ(delta[(w * dim + i) * dim + j],
                          want_m.delta[w](i, j));
            }
    EXPECT_EQ(tsrls_phonon_result_pdos(res, pdos.data()),
              TSRLS_INVALID_INPUT);
    EXPECT_EQ(tsrls_phonon_result_n_delta_weights(res), -1);
    tsrls_phonon_result_free(res);

    const PhononDeltaWeights want_d =
        phonon_delta_weights(c.grid(), W, o);
    ASSERT_EQ(
        tsrls_phonon_delta_weights(&g, W.data(), W.size(), &opts, &res),
        TSRLS_OK)
        << tsrls_last_error();
    ASSERT_EQ(tsrls_phonon_result_matrix_dim(res), 3);
    std::vector<std::complex<double>> pv1(W.size() * 9);
    ASSERT_EQ(tsrls_phonon_result_greens_matrix(
                  res, reinterpret_cast<double*>(pv1.data()), nullptr),
              TSRLS_OK);
    for (Index w = 0; w < W.size(); ++w)
        for (Index i = 0; i < 3; ++i)
            for (Index j = 0; j < 3; ++j)
                EXPECT_EQ(pv1[(w * 3 + i) * 3 + j], want_d.pv[w](i, j));
    const int64_t nnz = tsrls_phonon_result_n_delta_weights(res);
    ASSERT_EQ(nnz, int64_t(want_d.value.size()));
    std::vector<int64_t> start(W.size() + 1), node(nnz), row(nnz),
        col(nnz);
    std::vector<std::complex<double>> value(nnz);
    ASSERT_EQ(tsrls_phonon_result_delta_weights(
                  res, start.data(), node.data(), row.data(),
                  col.data(), reinterpret_cast<double*>(value.data())),
              TSRLS_OK);
    for (std::size_t w = 0; w < start.size(); ++w)
        EXPECT_EQ(start[w], want_d.start[w]);
    for (int64_t e = 0; e < nnz; ++e) {
        EXPECT_EQ(node[e], want_d.node[e]);
        EXPECT_EQ(row[e], want_d.row[e]);
        EXPECT_EQ(col[e], want_d.col[e]);
        EXPECT_EQ(value[e], want_d.value[e]);
    }
    tsrls_phonon_result_free(res);

    // the progress: reported through to "done", or stopped by a nonzero
    // return
    struct Log
    {
        std::vector<std::string> stages;
        std::string stop_at;
    } log;
    opts.progress = [](const tsrls_phonon_progress* p, void* data) {
        auto& l = *static_cast<Log*>(data);
        l.stages.push_back(p->stage);
        return int(l.stages.back() == l.stop_at);
    };
    opts.progress_data = &log;
    ASSERT_EQ(
        tsrls_phonon_pdos(&g, omega.data(), omega.size(), &opts, &res),
        TSRLS_OK)
        << tsrls_last_error();
    tsrls_phonon_result_free(res);
    ASSERT_GE(log.stages.size(), 2u);
    EXPECT_EQ(log.stages.front(), "setup");
    EXPECT_EQ(log.stages.back(), "done");
    log = {{}, "cubes"};
    res = nullptr;
    EXPECT_EQ(
        tsrls_phonon_pdos(&g, omega.data(), omega.size(), &opts, &res),
        TSRLS_STOPPED);
    EXPECT_EQ(res, nullptr);
    EXPECT_EQ(log.stages.back(), "cubes");
    EXPECT_NE(std::string(tsrls_last_error()).find("progress"),
              std::string::npos);
    const tsrls_phonon_progress p{"cubes", 1, 4, 2, 5, 0.25, 3725.0};
    EXPECT_EQ(tsrls_progress_stderr(&p, nullptr), 0);
}

TEST(Phonons, VelocityDos)
{
    // every channel (single bands, the TA pair, the acoustic block at
    // Gamma): g from the same points as phonon_dos' g, a symmetric
    // nonnegative diagonal, nothing at omega = 0; and the C interface
    const auto& c = crystal();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 1;
    Eigen::VectorXd omega = c.omegas(12);
    omega[0] = 0.0;
    const PhononDos d = phonon_dos(c.grid(), omega, o);
    const PhononVelocityDos v = phonon_velocity_dos(c.grid(), omega, o);
    EXPECT_EQ(v.channels, d.channels);
    ASSERT_EQ(v.tensor.size(), 6u);
    const double scale = d.dos.abs().maxCoeff();
    EXPECT_LT((v.dos - d.dos).abs().maxCoeff(), 1e-12 * scale);
    for (int q = 0; q < 6; ++q)
        EXPECT_TRUE((v.tensor[q].col(0) == 0.0).all());
    for (int q = 0; q < 3; ++q)
        EXPECT_TRUE((v.total(q).array() >= 0.0).all());
    // the diagonal of the cubic crystal's total: equal components
    const double big = v.total(0).cwiseAbs().maxCoeff();
    EXPECT_GT(big, 0.0);
    for (int q = 1; q < 3; ++q)
        EXPECT_LT((v.total(q) - v.total(0)).cwiseAbs().maxCoeff(),
                  0.05 * big);

    const Index N = c.N;
    tsrls_phonon_grid g{};
    g.bands.n_bands = 3;
    g.bands.shape[0] = g.bands.shape[1] = g.bands.shape[2] = N;
    g.bands.values = c.W.data();
    const int64_t vs[4] = {N * N * N, N * N, N, 1};
    std::copy(vs, vs + 4, g.bands.values_strides);
    g.bands.gradients = c.grad.data();
    const int64_t gs[5] = {3 * N * N * N, 3 * N * N, 3 * N, 3, 1};
    std::copy(gs, gs + 5, g.bands.gradients_strides);
    g.eigenvectors = reinterpret_cast<const double*>(c.U.data());
    const int64_t us[5] = {9 * N * N, 9 * N, 9, 3, 1};
    std::copy(us, us + 5, g.eigenvectors_strides);
    g.velocities = reinterpret_cast<const double*>(c.V.data());
    const int64_t ws[6] = {27 * N * N, 27 * N, 27, 9, 3, 1};
    std::copy(ws, ws + 6, g.velocities_strides);
    tsrls_phonon_options opts;
    tsrls_phonon_options_default(&opts);
    opts.max_depth = 3;
    opts.gamma_acoustic_radius = 1;
    tsrls_phonon_result* res = nullptr;
    ASSERT_EQ(tsrls_phonon_velocity_dos(&g, omega.data(), omega.size(),
                                        &opts, &res),
              TSRLS_OK)
        << tsrls_last_error();
    const int64_t n_ch = tsrls_phonon_result_n_channels(res);
    ASSERT_EQ(n_ch, static_cast<int64_t>(v.channels.size()));
    const Index n_e = omega.size();
    std::vector<double> tensor(n_ch * 6 * n_e), dos(n_ch * n_e);
    ASSERT_EQ(tsrls_phonon_result_velocity_dos(res, tensor.data(),
                                               dos.data()),
              TSRLS_OK);
    for (int64_t ch = 0; ch < n_ch; ++ch)
        for (Index e = 0; e < n_e; ++e) {
            EXPECT_NEAR(dos[ch * n_e + e], v.dos(ch, e), 1e-12 * scale);
            for (int q = 0; q < 6; ++q)
                EXPECT_NEAR(tensor[(ch * 6 + q) * n_e + e],
                            v.tensor[q](ch, e), 1e-12 * big);
        }
    // a velocity result has no N, and a DOS result no tensor
    EXPECT_EQ(tsrls_phonon_result_dos(res, nullptr, dos.data()),
              TSRLS_INVALID_INPUT);
    tsrls_phonon_result_free(res);
    ASSERT_EQ(
        tsrls_phonon_dos(&g, omega.data(), omega.size(), &opts, &res),
        TSRLS_OK);
    EXPECT_EQ(
        tsrls_phonon_result_velocity_dos(res, tensor.data(), nullptr),
        TSRLS_INVALID_INPUT);
    tsrls_phonon_result_free(res);
}
