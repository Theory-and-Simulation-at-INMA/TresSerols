// The pair quadrature's far-line rule (Gauss-Legendre with a rigorous error
// bound for energies outside a line's range) against the root-based line
// integrals it replaces.
#include "bernstein_bridge.hpp"
#include "block3_quadrature.hpp"
#include "gamma_quadrature.hpp"
#include "line_tools.hpp"
#include "pair_quadrature.hpp"
#include "quadrature.hpp"
#include "silicon_pair_cube.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

using namespace tres_serols;

namespace
{

// A tricubic patch: offset, a slope along x, and random small terms.
std::array<double, 64> patch(std::mt19937& rng, double offset,
                             double slope, double noise)
{
    std::uniform_real_distribution<double> u(-noise, noise);
    std::array<double, 64> c{};
    for (double& x : c)
        x = u(rng);
    c[0] = offset;
    c[16] = slope; // x^1
    return c;
}

struct Scan
{
    std::vector<double> N, re_g, dos;
    PairScanStats stats;
};

Scan scan(const std::vector<PairPatch>& patches,
          const std::vector<double>& e, bool far_rule)
{
    Scan s{std::vector<double>(e.size()),
           std::vector<double>(e.size()),
           std::vector<double>(e.size()),
           {}};
    scan_pair_patches(patches, e.data(), static_cast<int>(e.size()), 1,
                      1, s.N.data(), s.re_g.data(), s.dos.data(),
                      &s.stats, true, far_rule);
    return s;
}

double max_rel_dev(const std::vector<double>& a,
                   const std::vector<double>& b)
{
    double dev = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dev = std::max(dev, std::abs(a[i] - b[i]));
        scale = std::max(scale, std::abs(b[i]));
    }
    return dev / scale;
}

} // namespace

TEST(PairQuadrature, GaussRulesAreExact)
{
    for (int r = 0; r < line::N_GAUSS_RULES; ++r) {
        const auto& g = line::gauss_rule01(r);
        const int n = line::GAUSS_RULE_SIZES[r];
        for (int d : {0, 1, 2 * n - 1}) {
            double s = 0.0;
            for (int i = 0; i < n; ++i)
                s += g.w[i] * std::pow(g.x[i], d);
            EXPECT_NEAR(s, 1.0 / (d + 1), 1e-14)
                << "n " << n << " d " << d;
        }
    }
}

TEST(PairQuadrature, BernsteinRangeEnclosesThePolynomial)
{
    const double a[7] = {0.3, -2.0, 5.0, 1.0, -4.0, 0.5, 0.7};
    const auto r = line::bernstein_range01(a, 6);
    for (int i = 0; i <= 200; ++i) {
        const double v = line::eval_real(a, 6, i / 200.0);
        EXPECT_GE(v, r[0] - 1e-14);
        EXPECT_LE(v, r[1] + 1e-14);
    }
    // exact at the ends
    EXPECT_LE(r[0], a[0]);
    double sum = 0.0;
    for (double x : a)
        sum += x;
    EXPECT_GE(r[1], sum);
}

TEST(PairQuadrature, FarLineRuleMatchesTheLineIntegrals)
{
    std::mt19937 rng(7);
    std::vector<std::array<double, 64>> S(4);
    std::vector<std::array<std::array<double, 64>, 3>> V(4);
    std::vector<PairPatch> patches;
    for (int c = 0; c < 4; ++c) {
        // a cube spanning a small part of the spectrum, as on real grids
        S[c] = patch(rng, 1.0 + c, 0.3, 0.002);
        for (auto& v : V[c])
            v = patch(rng, 0.05, 0.05, 0.002);
        patches.push_back(
            {S[c].data(),
             {V[c][0].data(), V[c][1].data(), V[c][2].data()}});
    }
    std::vector<double> e;
    for (int i = 0; i < 400; ++i)
        e.push_back(-2.0 + 10.0 * i / 399.0);
    const Scan with = scan(patches, e, true);
    const Scan without = scan(patches, e, false);
    // most energies by the cube rule (pair_far_energies), the rest by the
    // leaves' far lines and roots
    std::vector<double> v0(e.size()), r0(e.size());
    std::vector<std::size_t> near;
    pair_far_energies(patches[0], e, v0, r0, near);
    EXPECT_LT(near.size(), e.size() / 2);
    EXPECT_GT(near.size(), 0u);
    EXPECT_GT(with.stats.n_far_lines, 0);
    EXPECT_EQ(without.stats.n_far_lines, 0);
    EXPECT_LT(max_rel_dev(with.N, without.N), 1e-13);
    EXPECT_LT(max_rel_dev(with.re_g, without.re_g), 1e-12);
    EXPECT_LT(max_rel_dev(with.dos, without.dos), 1e-12);
}

TEST(Block3Quadrature, FarLineRuleMatchesTheLineIntegrals)
{
    // a 3x3 block spanning a small part of the spectrum, as on real grids
    std::mt19937 rng(11);
    std::array<std::array<double, 64>, BLOCK3_COMPONENTS> H;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        H[c] = c < 3 ? patch(rng, 1.0 + c, 0.3, 0.002)
                     : patch(rng, 0.02, 0.02, 0.002);
    Block3Patch p;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        p.H[c] = H[c].data();
    std::vector<double> e;
    for (int i = 0; i < 300; ++i)
        e.push_back(-2.0 + 10.0 * i / 299.0);
    std::array<std::vector<double>, 3> with, without;
    Block3ScanStats st_with, st_without;
    for (auto* out : {&with, &without}) {
        const bool on = out == &with;
        for (auto& v : *out)
            v.assign(e.size(), 0.0);
        scan_block3_patches({p}, e.data(), static_cast<int>(e.size()),
                            1, 1, (*out)[0].data(), (*out)[1].data(),
                            (*out)[2].data(),
                            on ? &st_with : &st_without, true, on);
    }
    std::vector<double> v0(e.size()), r0(e.size());
    std::vector<std::size_t> near;
    block3_far_energies(p, e, v0, r0, near); // 111 of 300 taken
    EXPECT_LT(near.size(), 3 * e.size() / 4);
    EXPECT_GT(near.size(), 0u);
    EXPECT_GT(st_with.n_far_lines, 0);
    EXPECT_EQ(st_without.n_far_lines, 0);
    EXPECT_LT(max_rel_dev(with[0], without[0]), 1e-13); // N
    EXPECT_LT(max_rel_dev(with[1], without[1]), 1e-12); // Re G
    EXPECT_LT(max_rel_dev(with[2], without[2]), 1e-12); // g
}

TEST(GammaQuadrature, FarPanelRuleMatchesThePanelIntegrals)
{
    // H(x) = diag(mu_b |x|^2) plus a small coupling 0.3 x y in H12, over the
    // 8 cubes touching Gamma; energies from inside the spectrum to well
    // beyond it
    const int D = 2, n1 = D + 1;
    std::vector<double> c(BLOCK3_COMPONENTS * n1 * n1 * n1, 0.0);
    auto at = [&](int comp, int i, int j, int k) -> double& {
        return c[((comp * n1 + i) * n1 + j) * n1 + k];
    };
    const double mu[3] = {2.0, 3.0, 5.0};
    for (int b = 0; b < 3; ++b) {
        at(b, 2, 0, 0) = mu[b];
        at(b, 0, 2, 0) = mu[b];
        at(b, 0, 0, 2) = mu[b];
    }
    at(3, 1, 1, 0) = 0.3;
    std::vector<int> signs;
    for (int o = 0; o < 8; ++o)
        for (int a = 0; a < 3; ++a)
            signs.push_back((o >> a) & 1 ? 1 : -1);
    std::vector<double> e;
    for (int i = 0; i < 120; ++i)
        e.push_back(0.05 + 40.0 * i / 119.0);
    std::array<std::vector<double>, 3> with, without;
    GammaScanStats st_with, st_without;
    for (auto* out : {&with, &without}) {
        const bool on = out == &with;
        for (auto& v : *out)
            v.assign(e.size(), 0.0);
        scan_gamma_cubes(GammaModel{c.data(), D}, signs.data(), 8,
                         e.data(), static_cast<int>(e.size()), 24, 1,
                         (*out)[0].data(), (*out)[1].data(),
                         (*out)[2].data(), on ? &st_with : &st_without,
                         true, on);
    }
    EXPECT_GT(st_with.n_far_panels, 0);
    EXPECT_EQ(st_without.n_far_panels, 0);
    EXPECT_LT(max_rel_dev(with[0], without[0]), 1e-13); // N
    EXPECT_LT(max_rel_dev(with[1], without[1]), 1e-12); // Re G
    EXPECT_LT(max_rel_dev(with[2], without[2]), 1e-12); // g
}

TEST(GammaQuadrature, FarRunsMatchTheRootsOnBothPathsAndAnyThreads)
{
    // degree 4: anisotropic quadratic and quartic diagonal terms, real and
    // complex couplings; energies across the spectrum on the box's faces
    // (where the pyramids have breakpoints) and beyond
    const int D = 4, n1 = D + 1;
    std::vector<double> c(BLOCK3_COMPONENTS * n1 * n1 * n1, 0.0);
    auto at = [&](int comp, int i, int j, int k) -> double& {
        return c[((comp * n1 + i) * n1 + j) * n1 + k];
    };
    const double mu[3][3] = {
        {2.0, 2.5, 3.0}, {3.0, 3.5, 2.0}, {5.0, 4.0, 4.5}};
    for (int b = 0; b < 3; ++b) {
        at(b, 2, 0, 0) = mu[b][0];
        at(b, 0, 2, 0) = mu[b][1];
        at(b, 0, 0, 2) = mu[b][2];
        at(b, 4, 0, 0) = -0.1;
        at(b, 2, 2, 0) = 0.05 * (b + 1);
    }
    at(3, 1, 1, 0) = 0.3;   // Re H12 ~ x y
    at(6, 0, 1, 1) = 0.2;   // Im H13 ~ y z
    at(7, 1, 0, 1) = -0.25; // Re H23 ~ x z
    at(8, 2, 1, 1) = 0.04;  // Im H23 ~ x^2 y z
    std::vector<int> signs;
    for (int o = 0; o < 8; ++o)
        for (int a = 0; a < 3; ++a)
            signs.push_back((o >> a) & 1 ? 1 : -1);
    std::vector<double> e;
    for (int i = 0; i < 60; ++i)
        e.push_back(0.05 + 60.0 * i / 59.0);
    for (bool want_re_g : {true, false}) {
        std::array<std::vector<double>, 3> with, without, threads;
        GammaScanStats st_with, st_without, st_threads;
        auto scan = [&](std::array<std::vector<double>, 3>& out,
                        GammaScanStats& st, bool far, int n_threads) {
            for (auto& v : out)
                v.assign(e.size(), 0.0);
            scan_gamma_cubes(GammaModel{c.data(), D}, signs.data(), 8,
                             e.data(), static_cast<int>(e.size()), 24,
                             n_threads, out[0].data(), out[1].data(),
                             out[2].data(), &st, want_re_g, far);
        };
        scan(with, st_with, true, 1);
        scan(without, st_without, false, 4);
        scan(threads, st_threads, true, 3);
        EXPECT_GT(st_with.n_far_panels, 0);
        EXPECT_LT(st_with.n_panels, st_without.n_panels / 4);
        EXPECT_LT(max_rel_dev(with[0], without[0]), 1e-13); // N
        EXPECT_LT(max_rel_dev(with[2], without[2]), 1e-12); // g
        if (want_re_g)
            EXPECT_LT(max_rel_dev(with[1], without[1]), 1e-12); // Re G
        // the same sums in the same order on any number of threads
        for (int q = 0; q < 3; ++q)
            EXPECT_EQ(with[q], threads[q]);
    }
}

TEST(GammaQuadrature, FarRunsMatchTheRootsInTheProjectedMoments)
{
    // the model of the test above, two phases and monomials up to degree 2
    const int D = 4, n1 = D + 1;
    std::vector<double> c(BLOCK3_COMPONENTS * n1 * n1 * n1, 0.0);
    auto at = [&](int comp, int i, int j, int k) -> double& {
        return c[((comp * n1 + i) * n1 + j) * n1 + k];
    };
    const double mu[3][3] = {
        {2.0, 2.5, 3.0}, {3.0, 3.5, 2.0}, {5.0, 4.0, 4.5}};
    for (int b = 0; b < 3; ++b) {
        at(b, 2, 0, 0) = mu[b][0];
        at(b, 0, 2, 0) = mu[b][1];
        at(b, 0, 0, 2) = mu[b][2];
        at(b, 4, 0, 0) = -0.1;
        at(b, 2, 2, 0) = 0.05 * (b + 1);
    }
    at(3, 1, 1, 0) = 0.3;
    at(6, 0, 1, 1) = 0.2;
    at(7, 1, 0, 1) = -0.25;
    at(8, 2, 1, 1) = 0.04;
    std::vector<int> signs;
    for (int o = 0; o < 8; ++o)
        for (int a = 0; a < 3; ++a)
            signs.push_back((o >> a) & 1 ? 1 : -1);
    std::vector<double> e;
    for (int i = 0; i < 30; ++i)
        e.push_back(0.05 + 60.0 * i / 29.0);
    const std::vector<std::array<double, 3>> theta{{0.0, 0.0, 0.0},
                                                   {0.4, -0.7, 1.1}};
    auto max_dev = [](const std::vector<std::complex<double>>& a,
                      const std::vector<std::complex<double>>& b) {
        double d = 0.0, m = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            d = std::max(d, std::abs(a[i] - b[i]));
            m = std::max(m, std::abs(b[i]));
        }
        return d / m;
    };
    for (bool want_re_g : {true, false}) {
        std::vector<std::complex<double>> pv_with, delta_with,
            pv_without, delta_without;
        GammaScanStats st_with, st_without;
        scan_gamma_moments(GammaModel{c.data(), D}, signs.data(), 8,
                           e.data(), static_cast<int>(e.size()), 24, 2,
                           theta, 4, pv_with, delta_with, &st_with,
                           want_re_g, true);
        scan_gamma_moments(GammaModel{c.data(), D}, signs.data(), 8,
                           e.data(), static_cast<int>(e.size()), 24, 2,
                           theta, 4, pv_without, delta_without,
                           &st_without, want_re_g, false);
        EXPECT_GT(st_with.n_far_panels, 0);
        EXPECT_LT(st_with.n_panels, st_without.n_panels / 4);
        EXPECT_LT(max_dev(delta_with, delta_without), 1e-12);
        if (want_re_g)
            EXPECT_LT(max_dev(pv_with, pv_without), 1e-12);
    }
}

TEST(BandQuadrature, FarLineRuleMatchesTheLineIntegrals)
{
    std::mt19937 rng(5);
    std::vector<double> e;
    for (int i = 0; i < 400; ++i)
        e.push_back(-2.0 + 10.0 * i / 399.0);
    for (int trial = 0; trial < 4; ++trial) {
        const auto c = patch(rng, 1.0 + trial, 0.3, 0.002);
        const auto leaves = build_leaf_decomposition(c.data(), 3);
        std::array<std::vector<double>, 3> with, without;
        for (auto* out : {&with, &without}) {
            for (auto& v : *out)
                v.assign(e.size(), 0.0);
            cube_scan(c.data(), leaves, e, (*out)[0], (*out)[1],
                      (*out)[2], true, out == &with);
        }
        EXPECT_LT(max_rel_dev(with[0], without[0]), 1e-13); // N
        EXPECT_LT(max_rel_dev(with[1], without[1]), 1e-12); // Re G
        EXPECT_LT(max_rel_dev(with[2], without[2]), 1e-12); // g
    }
}

TEST(BandQuadrature, FarCubeRuleMatchesTheLeaves)
{
    // the energies far from the whole cube by one tensor rule, the others
    // by the leaves: as the leaves at every energy
    std::mt19937 rng(11);
    std::vector<double> e;
    for (int i = 0; i < 400; ++i)
        e.push_back(-2.0 + 10.0 * i / 399.0);
    for (int trial = 0; trial < 4; ++trial) {
        const auto c = patch(rng, 1.0 + trial, 0.3, 0.002);
        const auto leaves = build_leaf_decomposition(c.data(), 3);
        std::array<std::vector<double>, 3> all, split;
        for (auto& v : all)
            v.assign(e.size(), 0.0);
        cube_scan(c.data(), leaves, e, all[0], all[1], all[2], true);
        for (auto& v : split)
            v.assign(e.size(), 0.0);
        std::vector<std::size_t> near;
        cube_far_energies(c.data(), e, split[0], split[1], near);
        EXPECT_GT(e.size() - near.size(), e.size() / 2);
        EXPECT_GT(near.size(), 0u);
        std::vector<double> e_near;
        for (std::size_t w : near)
            e_near.push_back(e[w]);
        std::array<std::vector<double>, 3> n;
        for (auto& v : n)
            v.assign(near.size(), 0.0);
        cube_scan(c.data(), leaves, e_near, n[0], n[1], n[2], true);
        for (std::size_t i = 0; i < near.size(); ++i)
            for (int q = 0; q < 3; ++q)
                split[q][near[i]] += n[q][i];
        EXPECT_LT(max_rel_dev(split[0], all[0]), 1e-13); // N
        EXPECT_LT(max_rel_dev(split[1], all[1]), 1e-12); // Re G
        EXPECT_LT(max_rel_dev(split[2], all[2]), 1e-12); // g
    }
}

TEST(BlockQuadratures, FarCubeRuleMatchesTheLeavesInTheCornerWeights)
{
    // the projected corner weights with two phases: the energies far from
    // the cube by one contraction (uncapped), the others by the leaves,
    // against the leaves at every energy; and the cube functions, which
    // take the contraction only where it is the cheaper, against the
    // leaves too
    std::mt19937 rng(13);
    std::vector<double> e;
    for (int i = 0; i < 120; ++i)
        e.push_back(-2.0 + 10.0 * i / 119.0);
    const std::vector<std::array<double, 3>> theta{{0.0, 0.0, 0.0},
                                                   {0.4, -0.7, 1.1}};
    using Cx = std::complex<double>;
    auto dev = [](const std::vector<Cx>& a, const std::vector<Cx>& b) {
        double d = 0.0, m = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            d = std::max(d, std::abs(a[i] - b[i]));
            m = std::max(m, std::abs(b[i]));
        }
        return d / m;
    };
    // the far energies' contraction plus the leaves at the others, into
    // [row n_e + w]
    auto split = [&](auto far, auto leaves, std::size_t rows,
                     std::vector<Cx>& pv, std::vector<Cx>& delta) {
        pv.assign(rows * e.size(), 0.0);
        delta = pv;
        std::vector<std::size_t> near;
        far(pv, near);
        EXPECT_LT(near.size(), 3 * e.size() / 4);
        EXPECT_GT(near.size(), 0u);
        std::vector<double> en;
        for (std::size_t w : near)
            en.push_back(e[w]);
        std::vector<Cx> pn(rows * near.size()), dn(rows * near.size());
        leaves(en, pn, dn);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t i = 0; i < near.size(); ++i) {
                pv[r * e.size() + near[i]] += pn[r * near.size() + i];
                delta[r * e.size() + near[i]] +=
                    dn[r * near.size() + i];
            }
    };
    const double inf = std::numeric_limits<double>::infinity();
    // a pair
    const auto S = patch(rng, 1.0, 0.3, 0.002);
    std::array<std::array<double, 64>, 3> V;
    for (auto& v : V)
        v = patch(rng, 0.05, 0.05, 0.002);
    const PairPatch pp{S.data(),
                       {V[0].data(), V[1].data(), V[2].data()}};
    const auto pl = build_pair_leaf_decomposition(pp, 1);
    const std::size_t pair_rows = theta.size() * 8 * 4;
    std::vector<Cx> lpv(pair_rows * e.size()), ldelta(lpv.size()), pv,
        delta;
    pair_cube_scan_phase_corners(pp, pl, e, theta, lpv, ldelta, true);
    split(
        [&](std::vector<Cx>& out, std::vector<std::size_t>& near) {
            pair_far_phase_corners(pp, e, theta, inf, out, near);
        },
        [&](const std::vector<double>& en, std::vector<Cx>& p,
            std::vector<Cx>& d) {
            pair_cube_scan_phase_corners(pp, pl, en, theta, p, d, true);
        },
        pair_rows, pv, delta);
    EXPECT_LT(dev(pv, lpv), 1e-13);
    EXPECT_LT(dev(delta, ldelta), 1e-13);
    pv.assign(lpv.size(), 0.0);
    delta = pv;
    pair_cube_phase_corners(pp, 1, e, theta, pv, delta, true);
    EXPECT_LT(dev(pv, lpv), 1e-13);
    EXPECT_LT(dev(delta, ldelta), 1e-13);
    // a 3x3 block
    std::array<std::array<double, 64>, BLOCK3_COMPONENTS> H;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        H[c] = c < 3 ? patch(rng, 1.0 + c, 0.3, 0.002)
                     : patch(rng, 0.02, 0.02, 0.002);
    Block3Patch bp;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        bp.H[c] = H[c].data();
    const auto bl = build_block3_leaf_decomposition(bp, 1);
    const std::size_t block_rows = theta.size() * 8 * 9;
    lpv.assign(block_rows * e.size(), 0.0);
    ldelta = lpv;
    block3_cube_scan_phase_corners(bp, bl, e, theta, lpv, ldelta, true);
    split(
        [&](std::vector<Cx>& out, std::vector<std::size_t>& near) {
            block3_far_phase_corners(bp, e, theta, inf, out, near);
        },
        [&](const std::vector<double>& en, std::vector<Cx>& p,
            std::vector<Cx>& d) {
            block3_cube_scan_phase_corners(bp, bl, en, theta, p, d,
                                           true);
        },
        block_rows, pv, delta);
    EXPECT_LT(dev(pv, lpv), 1e-13);
    EXPECT_LT(dev(delta, ldelta), 1e-13);
    pv.assign(lpv.size(), 0.0);
    delta = pv;
    block3_cube_phase_corners(bp, 1, e, theta, pv, delta, true);
    EXPECT_LT(dev(pv, lpv), 1e-13);
    EXPECT_LT(dev(delta, ldelta), 1e-13);
}

TEST(PairQuadrature, NearTangentBreakpointsDoNotDependOnTheEnergies)
{
    // a cube of silicon's top pair where the isosurface at SI_W nearly
    // touches faces of its leaves: g there must not depend on the other
    // energies (the warm starts), must agree between the two paths, and
    // must match a brute-force sum (1.673e-2 to 1.677e-2 from 1000^2 and
    // 2000^2 (x, y) lines with the roots along z)
    // Energies densely around SI_W, each computed alone, in the list
    // forwards and backwards, on both paths: one value each.
    using namespace tres_serols::test;
    const PairPatch patch{SI_S, {SI_V, SI_V + 64, SI_V + 128}};
    std::vector<double> e;
    for (int i = -120; i <= 120; ++i)
        e.push_back(SI_W + 0.25 * i);
    auto g_of = [&](const std::vector<double>& energies,
                    bool want_re_g) {
        const std::size_t n = energies.size();
        std::vector<double> N(n), re(n), g(n);
        scan_pair_patches({patch}, energies.data(), static_cast<int>(n),
                          1, 1, N.data(), re.data(), g.data(), nullptr,
                          want_re_g);
        return g;
    };
    std::vector<double> alone;
    for (double W : e)
        alone.push_back(g_of({W}, true)[0]);
    const double scale = *std::max_element(alone.begin(), alone.end());
    const std::vector<double> back(e.rbegin(), e.rend());
    for (bool want_re_g : {true, false}) {
        const std::vector<double> fwd = g_of(e, want_re_g),
                                  bwd = g_of(back, want_re_g);
        for (std::size_t i = 0; i < e.size(); ++i) {
            EXPECT_NEAR(fwd[i], alone[i], 1e-13 * scale) << e[i];
            EXPECT_NEAR(bwd[e.size() - 1 - i], alone[i], 1e-13 * scale)
                << e[i];
        }
    }
    EXPECT_NEAR(alone[120], 1.675e-2, 0.003 * 1.675e-2);
}

TEST(BlockQuadratures, DosPathMatchesGreensPath)
{
    // the DOS path (no Re G; energies outside a leaf's sheets skipped)
    // gives the Green's-function path's N and g
    std::mt19937 rng(9);
    std::vector<double> e;
    for (int i = 0; i < 300; ++i)
        e.push_back(-2.0 + 10.0 * i / 299.0);
    // a pair
    std::vector<std::array<double, 64>> S(3);
    std::vector<std::array<std::array<double, 64>, 3>> V(3);
    std::vector<PairPatch> pairs;
    for (int c = 0; c < 3; ++c) {
        S[c] = patch(rng, 1.0 + c, 0.3, 0.02);
        for (auto& v : V[c])
            v = patch(rng, 0.05, 0.05, 0.02);
        pairs.push_back(
            {S[c].data(),
             {V[c][0].data(), V[c][1].data(), V[c][2].data()}});
    }
    std::array<std::vector<double>, 3> dos_path, greens_path;
    for (auto* out : {&dos_path, &greens_path}) {
        for (auto& v : *out)
            v.assign(e.size(), 0.0);
        PairScanStats st;
        scan_pair_patches(pairs, e.data(), static_cast<int>(e.size()),
                          1, 1, (*out)[0].data(), (*out)[1].data(),
                          (*out)[2].data(), &st, out == &greens_path);
    }
    EXPECT_LT(max_rel_dev(dos_path[0], greens_path[0]), 1e-13); // N
    EXPECT_LT(max_rel_dev(dos_path[2], greens_path[2]), 1e-12); // g
    for (double x : dos_path[1])
        EXPECT_EQ(x, 0.0); // no Re G
    // a 3x3 block
    std::array<std::array<double, 64>, BLOCK3_COMPONENTS> H;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        H[c] = c < 3 ? patch(rng, 1.0 + c, 0.3, 0.02)
                     : patch(rng, 0.02, 0.02, 0.01);
    Block3Patch p;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        p.H[c] = H[c].data();
    for (auto* out : {&dos_path, &greens_path}) {
        for (auto& v : *out)
            v.assign(e.size(), 0.0);
        Block3ScanStats st;
        scan_block3_patches({p}, e.data(), static_cast<int>(e.size()),
                            1, 1, (*out)[0].data(), (*out)[1].data(),
                            (*out)[2].data(), &st, out == &greens_path);
    }
    EXPECT_LT(max_rel_dev(dos_path[0], greens_path[0]), 1e-13);
    EXPECT_LT(max_rel_dev(dos_path[2], greens_path[2]), 1e-12);
}

TEST(PairQuadrature, EnergyAtADegenerateCorner)
{
    // A pair patch (S, then v) from InAs's TA pair (ShengBTE's Test-VASP
    // force constants, 12^3 grid), touching along a line through the cube's
    // first corner, at W equal to the band value at that corner, where the
    // edges have double roots at the corner (found only to ~sqrt(eps)). g
    // and Re G must be continuous in W there (to the quadrature's accuracy
    // at the apex of an uncertified leaf, ~1e-4).
    static const double coeffs[256] = {
        171.67988654618216,      -1.5527212583984823e-15,
        17.526810901707687,      -1.3341633254366236,
        2.3155120451159782e-14,  0.175485868690271,
        -2.0452481768832396,     2.0452481768678128,
        17.526810898748156,      -1.0320098345406667,
        5.1177131061091661,      -1.450720990999937,
        -1.3341633224764233,     1.0320098341350219,
        -4.4904360219590229,     1.6061856645013894,
        2.3154915356492374e-14,  0.17548586923118131,
        -2.0452481773248263,     2.0452481771292721,
        -31.402103549446981,     -1.0132383435654018,
        -5.4679981051928337,     3.7769826667457735,
        -8.3710155057176401,     -0.45715811166599019,
        -7.9441293284777146,     3.8223062468902924,
        8.3710155060718385,      0.55357723268852199,
        6.4010327079715381,      -3.4375713452571688,
        17.52681089955529,       -1.0320098338132908,
        5.117713096171526,       -1.4507209846261571,
        -8.3710155045581409,     -0.45715811278926743,
        -7.9441293223307241,     3.8223062435405382,
        24.679034981724634,      9.5203340560891938,
        37.479621397925897,      -37.557129231558079,
        -19.719651642984587,     -5.4501856540473348,
        -16.470682800086351,     19.015350796940723,
        -1.3341633232843817,     1.0320098334749794,
        -4.490436013189635,      1.6061856588710106,
        8.3710155051554942,      0.55357723336258191,
        6.4010327043566946,      -3.4375713432874093,
        -19.719651639854334,     -5.4501856547131844,
        -16.470682808670489,     19.015350802640626,
        13.3914113030526,        2.8953761591049991,
        5.5660811153578891,      -8.7958990597987992,
        -5.2716911930348016e-15, 1.4291513570520532e-17,
        -0.11960829390322193,    0.0074172793228109496,
        3.8750615600486089e-16,  11.573218521014615,
        2.1589703806879044,      -2.1609149159952938,
        0.11960829223332048,     1.9842649477322021,
        -3.8599952166854754,     3.4211935467090133,
        -0.0074172776529930137,  -1.9823204125860949,
        3.9585404890379583,      -2.5990898727828413,
        1.2843424593443198e-15,  -11.573218520093608,
        -2.1526890422980909,     2.1507087545072689,
        -0.22088957326335357,    -1.5602883092213915e-06,
        0.03627036205227252,     -0.023155755493513841,
        -0.057972608941381482,   -1.271920433375783,
        1.4188715665487166,      -1.0554636896386604,
        0.057972608948901078,    0.67631212814945485,
        -1.1637129423038353,     0.87980386277485323,
        0.11960829386643716,     -1.990551632224772,
        3.8599860867959546,      -3.4536179400246638,
        -0.057972607841328253,   1.2725368553009773,
        -1.1716419183215123,     0.89066670512714907,
        0.18349832621271675,     0.0093884507911422208,
        -0.63306091897647421,    0.52018064260591756,
        -0.13992790986656875,    -0.78413923902235538,
        -0.31560746495266656,    0.046178278163752751,
        -0.0074172792859116378,  1.9925319196710021,
        -3.9260844872025373,     2.5990722910257702,
        0.057972608260595811,    -0.67954181527173674,
        0.95862420144270999,     -0.73815527001601922,
        -0.13992790768713589,    0.76449091203474495,
        1.0101853473423503,      -0.63975361571888278,
        0.092865035016719027,    0.0089498803446302379,
        -0.17473162399764686,    0.15842215741004462,
        -4.2802095944773829e-14, -1.4420653686392092e-13,
        -1.1556404848890448e-10, 1.1569437332541129e-10,
        5.1896199260391186e-13,  0.00020602759212373645,
        -255.30933612937986,     255.17321484926256,
        -2.2643663229961148e-10, 255.34296248653732,
        -0.766149612390018,      762.4096432830836,
        2.2630518018277261e-10,  -255.20684120594132,
        -761.51013247115259,     -0.25543308574474766,
        -1.6494710385291986e-13, -0.00020602746829547397,
        255.30933612879085,      -255.17321484884818,
        -1.5202091611007013e-11, -3.0897556118563645e-11,
        1.1082012285072883e-11,  1.6928796375902862e-11,
        -1.3011549619054074e-10, -763.02331491802624,
        -8468.2446469322203,     6179.7054012676854,
        1.0474513448203136e-10,  508.80824518958008,
        5671.0380402166747,      -4145.5597500558424,
        2.1217490224323835e-10,  -255.34296248570348,
        0.76614960901332307,     -762.40964328082021,
        -1.0827310014718156e-10, 763.02331491871212,
        8468.2446469312545,      -6179.7054012673643,
        6.8483368777438981e-10,  -1.9566285163537677e-09,
        1.1614048039314335e-08,  -6.8091012004397135e-09,
        -6.5063383877219493e-10, -0.048491616270659454,
        -585.45938221038,        585.62633514664731,
        -2.1203521404090223e-10, 255.20684120551903,
        761.51013247360231,      0.2554330840475299,
        4.7398630124376263e-11,  -508.80824519006546,
        -5671.03804021622,       4145.5597500557706,
        -2.2896696137462246e-10, 0.048491618303887263,
        585.4593821939352,       -585.62633513683102,
        2.9597711305694842e-10,  -4.7369248840975165e-10,
        5.83154164967141e-09,    -3.5503179960091736e-09,
        -3.1063567872125521e-13, 1.474420394478279e-17,
        -15.136060349067174,     0.93863366763253242,
        2.3263324210028339e-14,  -0.091453976647116991,
        0.38040633061168982,     -0.62874354725545956,
        15.136060348145977,      -0.41348520775002456,
        0.029925010720685194,    -2.0787666153534827,
        -0.93863366671136883,    0.66182242432213922,
        2.0224501855826107,      0.019426147664597309,
        2.3255898369329741e-14,  0.091453976610852125,
        0.41447795998482956,     -0.66281489367874824,
        -27.952893841091139,     -0.00019745656322811556,
        4.5899025121880754,      -2.9302894922183711,
        -7.336254776780418,      0.049056490506697803,
        15.632839071985785,      -10.419585409767912,
        7.3362547768250153,      -0.20971053013562196,
        -12.968288047562382,     8.9562033455335524,
        15.136060348159377,      -0.38207538217420922,
        -0.031079888583494295,   -2.0244404238202578,
        -7.3362547775127993,     0.02894966120742265,
        15.653309852065405,      -10.43496413933584,
        23.221147601800531,      1.1880783484149959,
        -80.111906284863224,     65.827255789424413,
        -17.707445537103339,     -1.2370979678444969,
        43.953582817934205,      -37.560274513124504,
        -0.93863366672404613,    0.63041231597172598,
        2.0847561320269832,      -0.021650811495671482,
        7.3362547773847631,      -0.19899629111078068,
        -12.985059199501578,     8.9689887966638864,
        -17.707445537740718,     -1.2493355648710229,
        43.94310613137074,       -37.5548541389946,
        11.751783951347889,      1.1325791620565924,
        -22.111748442541071,     20.047835762345443,
    };
    const double W0 = 85.839943273091237;
    const PairPatch patch{coeffs,
                          {coeffs + 64, coeffs + 128, coeffs + 192}};
    for (int depth : {0, 1}) {
        const auto leaves = build_pair_leaf_decomposition(patch, depth);
        const std::vector<double> W{W0, W0 * (1.0 + 1e-12),
                                    W0 * (1.0 - 1e-12)};
        std::vector<double> vol(3), regf(3), dos(3);
        pair_cube_scan(patch, leaves, W, vol, regf, dos);
        for (int k = 1; k < 3; ++k) {
            EXPECT_NEAR(dos[0], dos[k], 5e-3 * std::abs(dos[k]));
            EXPECT_NEAR(regf[0], regf[k], 5e-3 * std::abs(regf[k]));
        }
    }
}

TEST(PairQuadrature, ShiftedPairTouchingAtACorner)
{
    // Sheets E0 + c(x) +- |v(x)| / 2 touching along the x axis, c's
    // minimum at the first corner, as at an optical doublet of BAs (E0 =
    // 13451.77). Shifted by E0, with W, any pair must give what it gives
    // unshifted, however close W is to the pair's own energy.
    const double E0 = 13451.769998005115;
    auto run = [](double shift, const std::vector<double>& w,
                  int depth) {
        std::array<double, 64> S{};
        std::array<std::array<double, 64>, 3> V{};
        auto at = [](int i, int j, int k) {
            return 16 * i + 4 * j + k;
        };
        // s = 2 (shift + x^2 + y^2 / 2 + 0.8 z^2 + 0.3 x y)
        S[0] = 2.0 * shift;
        S[at(2, 0, 0)] = 2.0;
        S[at(0, 2, 0)] = 1.0;
        S[at(0, 0, 2)] = 1.6;
        S[at(1, 1, 0)] = 0.6;
        // v = 0.4 (y, z, y - z) (1 + x)
        for (int i : {0, 1}) {
            V[0][at(i, 1, 0)] = 0.4;
            V[1][at(i, 0, 1)] = 0.4;
            V[2][at(i, 1, 0)] = 0.4;
            V[2][at(i, 0, 1)] = -0.4;
        }
        const PairPatch patch{S.data(),
                              {V[0].data(), V[1].data(), V[2].data()}};
        const auto leaves = build_pair_leaf_decomposition(patch, depth);
        std::vector<double> W(w.size());
        for (std::size_t i = 0; i < w.size(); ++i)
            W[i] = shift + w[i];
        std::array<std::vector<double>, 3> out;
        for (auto& v : out)
            v.assign(w.size(), 0.0);
        pair_cube_scan(patch, leaves, W, out[0], out[1], out[2]);
        return out;
    };
    // the shifted energies' offsets, exact (Sterbenz): E0 itself, its
    // neighbouring doubles, and energies across the sheets
    std::vector<double> w{0.0, std::nextafter(E0, 0.0) - E0,
                          std::nextafter(E0, 2.0 * E0) - E0};
    for (double x : {-0.5, 0.01, 0.1, 0.4, 0.9, 1.7, 2.5})
        w.push_back((E0 + x) - E0);
    for (int depth : {0, 1}) {
        const auto ref = run(0.0, w, depth), got = run(E0, w, depth);
        for (int q = 0; q < 3; ++q) {
            double scale = 0.0;
            for (double x : ref[q])
                scale = std::max(scale, std::abs(x));
            for (std::size_t i = 0; i < w.size(); ++i)
                EXPECT_NEAR(got[q][i], ref[q][i], 1e-9 * scale)
                    << "depth " << depth << " quantity " << q << " w "
                    << w[i];
        }
    }
}

TEST(PairQuadrature, VelocityOfLinearSheets)
{
    // S = 2 a.x and v = (2 b.x, 0, 0) on the cube, where b.x >= 0: the
    // sheets W_(-/+) = (S -/+ |v|) / 2 = (a -/+ b).x are linear, with
    // constant gradients c_(-/+) = a -/+ b. Above the lower sheet's range
    // (4.5) only the upper one meets W, and the tensor is c_+ c_+^T g.
    const double a[3] = {1.0, 2.0, 3.0}, b[3] = {0.5, 0.5, 0.5};
    std::array<double, 64> S{}, vx{}, vy{}, vz{};
    // x^1: c[16], y^1: c[4], z^1: c[1]
    const int lin[3] = {16, 4, 1};
    for (int k = 0; k < 3; ++k) {
        S[lin[k]] = 2.0 * a[k];
        vx[lin[k]] = 2.0 * b[k];
    }
    const std::vector<PairPatch> patches{
        {S.data(), {vx.data(), vy.data(), vz.data()}}};
    const std::vector<double> W{5.0, 6.0, 7.0};
    std::vector<double> t(6 * W.size()), dos(W.size());
    scan_pair_velocity(patches, W.data(), static_cast<int>(W.size()), 2,
                       1, t.data(), dos.data());
    const double c[3] = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    const int A_[6] = {0, 1, 2, 1, 0, 0}, B_[6] = {0, 1, 2, 2, 2, 1};
    for (std::size_t w = 0; w < W.size(); ++w) {
        EXPECT_GT(dos[w], 0.0);
        for (int q = 0; q < 6; ++q)
            EXPECT_NEAR(t[q * W.size() + w] / dos[w],
                        c[A_[q]] * c[B_[q]], 1e-12 * 16.0)
                << "W " << W[w] << " component " << q;
    }
}

TEST(PairQuadrature, VelocityOfCurvedSheetsMatchesTheBandEngine)
{
    // As VelocityOfLinearSheets with a curved S = 2 (a.x + q x^2 - r y z +
    // e (x^3 + y^3 + z^3)): the upper sheet W_+ = (a + b).x + q x^2 - r y z
    // + e (x^3 + y^3 + z^3), alone at these energies, has a gradient that
    // varies over the cube, and the pair's tensor must equal the per-band
    // engine's for that polynomial (the cubic terms keep every line a
    // genuine cubic, as the per-band engine's Cardano roots need).
    const double a[3] = {1.0, 2.0, 3.0}, b[3] = {0.5, 0.5, 0.5};
    const double q = 0.7, r = 0.4, e = 0.05;
    std::array<double, 64> S{}, vx{}, vy{}, vz{}, band{};
    const int lin[3] = {16, 4, 1};
    for (int k = 0; k < 3; ++k) {
        S[lin[k]] = 2.0 * a[k];
        vx[lin[k]] = 2.0 * b[k];
        band[lin[k]] = a[k] + b[k];
    }
    S[32] = 2.0 * q; // x^2
    S[5] = -2.0 * r; // y z
    band[32] = q;
    band[5] = -r;
    for (const int k : {48, 12, 3}) { // x^3, y^3, z^3
        S[k] = 2.0 * e;
        band[k] = e;
    }
    const std::vector<PairPatch> patches{
        {S.data(), {vx.data(), vy.data(), vz.data()}}};
    const std::vector<double> W{5.0, 6.0, 7.0};
    const std::size_t n = W.size();
    std::vector<double> t(6 * n), dos(n);
    scan_pair_velocity(patches, W.data(), static_cast<int>(n), 2, 1,
                       t.data(), dos.data());
    // the per-band engine on W_+
    std::vector<double> tb(6 * n, 0.0), db(n, 0.0);
    const int A_[6] = {0, 1, 2, 1, 0, 0}, B_[6] = {0, 1, 2, 2, 2, 1};
    cube_scan_points(
        band.data(), build_leaf_decomposition(band.data(), 6), W,
        [&](std::size_t w, const std::array<double, 3>& x,
            double weight) {
            const std::array<double, 3> g =
                line::patch_gradient(band.data(), x);
            for (int k = 0; k < 6; ++k)
                tb[k * n + w] += weight * g[A_[k]] * g[B_[k]];
            db[w] += weight;
        });
    for (std::size_t w = 0; w < n; ++w) {
        // (two different quadratures of the same integral)
        EXPECT_NEAR(dos[w], db[w], 1e-6 * db[w]) << "W " << W[w];
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(t[k * n + w], tb[k * n + w],
                        1e-5 * std::abs(tb[0 * n + w]))
                << "W " << W[w] << " component " << k;
    }
}

TEST(Block3Quadrature, VelocityMatchesTheBandEngineOnADiagonalBlock)
{
    // A diagonal block of three curved sheets h_s (crossing one another):
    // its tensor is the sum of the per-band engine's for the three
    // polynomials, to the two quadratures' accuracy.
    std::array<std::array<double, 64>, BLOCK3_COMPONENTS> H{};
    const double slope[3][3] = {
        {1.0, 2.0, 3.0}, {3.0, 1.0, 2.0}, {2.0, 2.5, 1.5}};
    const double curve[3] = {0.7, -0.4, 0.3};
    const int lin[3] = {16, 4, 1};
    for (int s = 0; s < 3; ++s) {
        for (int k = 0; k < 3; ++k)
            H[s][lin[k]] = slope[s][k];
        H[s][32] = curve[s]; // x^2
        H[s][5] = -curve[s]; // y z
        for (const int k : {48, 12, 3})
            H[s][k] = 0.05 * (s + 1);
    }
    Block3Patch patch;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        patch.H[c] = H[c].data();
    const std::vector<double> W{2.0, 3.0, 4.0};
    const std::size_t n = W.size();
    std::vector<double> t(6 * n), dos(n);
    scan_block3_velocity({patch}, W.data(), static_cast<int>(n), 2, 1,
                         t.data(), dos.data());
    std::vector<double> tb(6 * n, 0.0), db(n, 0.0);
    const int A_[6] = {0, 1, 2, 1, 0, 0}, B_[6] = {0, 1, 2, 2, 2, 1};
    for (int s = 0; s < 3; ++s)
        cube_scan_points(
            H[s].data(), build_leaf_decomposition(H[s].data(), 6), W,
            [&](std::size_t w, const std::array<double, 3>& x,
                double weight) {
                const std::array<double, 3> g =
                    line::patch_gradient(H[s].data(), x);
                for (int k = 0; k < 6; ++k)
                    tb[k * n + w] += weight * g[A_[k]] * g[B_[k]];
                db[w] += weight;
            });
    for (std::size_t w = 0; w < n; ++w) {
        EXPECT_NEAR(dos[w], db[w], 1e-6 * db[w]) << "W " << W[w];
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(t[k * n + w], tb[k * n + w],
                        1e-5 * std::abs(tb[0 * n + w]))
                << "W " << W[w] << " component " << k;
    }
}
