// The shared kernel for rational integrands along a line (rational_line.hpp)
// against references that do not use it: P built from chosen roots, so
// the partial fractions are exact, in long double; and dense Gauss-Legendre
// where the integrand is smooth. Also the per-band cubic's own closed
// forms (cubic_line.hpp) against the kernel.

#include "cubic_line.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "poly_roots.hpp"
#include "rational_line.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <vector>

using namespace tres_serols;

namespace
{

// P = lead prod (x - z_i), real (z closed under conjugation), ascending,
// rounded to double.
std::vector<double> from_roots(
    double lead, const std::vector<std::complex<double>>& z)
{
    std::vector<std::complex<long double>> c{
        std::complex<long double>(lead)};
    for (const std::complex<double>& r : z) {
        std::vector<std::complex<long double>> next(c.size() + 1, 0.0L);
        for (std::size_t i = 0; i < c.size(); ++i) {
            next[i + 1] += c[i];
            next[i] -=
                c[i] * std::complex<long double>(r.real(), r.imag());
        }
        c = next;
    }
    std::vector<double> out(c.size());
    for (std::size_t i = 0; i < c.size(); ++i)
        out[i] = double(c[i].real());
    return out;
}

// The roots of the rounded P (rounding moves close roots, a close real
// pair may even become a conjugate pair), by Aberth's iteration in long
// double from the chosen roots: the reference is then P's own PV.
std::vector<std::complex<double>> roots_of_rounded(
    const std::vector<double>& P,
    const std::vector<std::complex<double>>& guess)
{
    const int n = static_cast<int>(guess.size());
    std::vector<std::complex<long double>> z(n);
    for (int i = 0; i < n; ++i) // distinct, off the axis, starts
        z[i] = std::complex<long double>(guess[i].real(),
                                         guess[i].imag()) +
               std::complex<long double>(1e-12L * (i + 1),
                                         1e-12L * (i % 2 ? -1 : 1));
    for (int it = 0; it < 200; ++it)
        for (int k = 0; k < n; ++k) {
            std::complex<long double> p = P.back(), dp = 0.0L;
            for (std::size_t e = P.size() - 1; e-- > 0;) {
                dp = dp * z[k] + p;
                p = p * z[k] + std::complex<long double>(P[e]);
            }
            if (p == 0.0L)
                continue;
            const std::complex<long double> ratio = p / dp;
            std::complex<long double> s = 0.0L;
            for (int j = 0; j < n; ++j)
                if (j != k)
                    s += 1.0L / (z[k] - z[j]);
            z[k] -= ratio / (1.0L - ratio * s);
        }
    std::vector<std::complex<double>> out(n);
    for (int i = 0; i < n; ++i) {
        // a root within rounding of the axis is real
        const bool real = std::abs(z[i].imag()) < 1e-17L;
        out[i] = std::complex<double>(double(z[i].real()),
                                      real ? 0.0 : double(z[i].imag()));
    }
    return out;
}

// 2^-k
double pow2(int k)
{
    return std::ldexp(1.0, -k);
}

// PV int_lo^hi N / P, N = sum n_e x^e, by partial fractions over the exact
// distinct roots, in long double (the principal value for a real root
// inside, the principal log otherwise).
long double exact_pv(double lead,
                     const std::vector<std::complex<double>>& z,
                     const std::vector<double>& N, double lo, double hi)
{
    std::complex<long double> s = 0.0L;
    for (std::size_t i = 0; i < z.size(); ++i) {
        const std::complex<long double> zi(z[i].real(), z[i].imag());
        std::complex<long double> den = lead, num = 0.0L;
        for (std::size_t j = 0; j < z.size(); ++j)
            if (j != i)
                den *= zi - std::complex<long double>(z[j].real(),
                                                      z[j].imag());
        for (std::size_t e = N.size(); e-- > 0;)
            num = num * zi + std::complex<long double>(N[e]);
        std::complex<long double> J;
        if (z[i].imag() == 0.0)
            J = std::log(
                std::abs((std::complex<long double>(hi) - zi) /
                         (std::complex<long double>(lo) - zi)));
        else
            J = std::log((zi - std::complex<long double>(hi)) /
                         (zi - std::complex<long double>(lo)));
        s += num / den * J;
    }
    return s.real();
}

// The derivative of a single polynomial numerator, for NearPoles.
struct Derivative
{
    const rational::PolyNumerators<1, 7>& n;
    void operator()(std::complex<double> x,
                    std::complex<double>* out) const
    {
        std::complex<double> v = 0.0;
        for (int e = 7; e >= 1; --e)
            v = v * x + double(e) * n.c[0][e];
        out[0] = v;
    }
};

// The kernel's PV of N / P on [lo, hi], in the given form.
double kernel_pv(const std::vector<double>& P,
                 std::vector<std::complex<double>> z,
                 const std::vector<double>& N, double lo, double hi,
                 rational::Form form)
{
    constexpr int D = 8;
    const int deg = static_cast<int>(P.size()) - 1;
    const auto poles = rational::poles<D>(
        P.data(), deg, z.data(), static_cast<int>(z.size()), lo, hi,
        rational::Ends::closed, form);
    rational::PolyNumerators<1, 7> num{};
    for (std::size_t e = 0; e < N.size(); ++e)
        num.c[0][e] = N[e];
    std::complex<double> out[1];
    if (form == rational::Form::partial_fractions)
        rational::PartialFractions<D, 1>(poles, num)
            .pv(rational::PlainLine(lo, hi), out);
    else
        rational::NearPoles<D, 1>(poles, num, Derivative{num})
            .pv(rational::PlainLine(lo, hi), out);
    return out[0].real();
}

constexpr rational::Form FORMS[2] = {rational::Form::partial_fractions,
                                     rational::Form::near_poles};

const std::vector<double> N_TEST{0.7, -1.3, 0.4, 2.1};

} // namespace

TEST(RationalLine, SeparateRootsMatchExactPartialFractions)
{
    const std::vector<std::complex<double>> z{
        0.3125,
        0.765625,
        std::complex<double>(0.5, 0.375),
        std::complex<double>(0.5, -0.375),
        -1.875,
        3.25};
    const auto P = from_roots(1.5, z);
    const double ref =
        double(exact_pv(1.5, roots_of_rounded(P, z), N_TEST, 0.0, 1.0));
    for (const rational::Form form : FORMS)
        EXPECT_NEAR(kernel_pv(P, z, N_TEST, 0.0, 1.0, form), ref,
                    1e-12 * std::abs(ref))
            << "form " << int(form);
}

TEST(RationalLine, CloseRealPairIsMerged)
{
    // two real roots d apart inside the line: the merged form's error
    // ~ (d / D)^2, far below the separate poles' cancellation
    for (int k : {30, 24, 20}) {
        const double a = 0.421875, d = pow2(k);
        const std::vector<std::complex<double>> z{
            a, a + d, std::complex<double>(0.125, 0.75),
            std::complex<double>(0.125, -0.75), 2.5};
        const auto P = from_roots(-1.0, z);
        const double ref = double(
            exact_pv(-1.0, roots_of_rounded(P, z), N_TEST, 0.0, 1.0));
        for (const rational::Form form : FORMS)
            EXPECT_NEAR(kernel_pv(P, z, N_TEST, 0.0, 1.0, form), ref,
                        1e-9 * std::abs(ref))
                << "d 2^-" << k;
    }
}

TEST(RationalLine, ExactDoubleRootGivesTheLimitOfSplitRoots)
{
    // an exact double root inside: the finite part, the d -> 0 limit of
    // the PV with the two roots d apart
    const std::vector<std::complex<double>> other{
        std::complex<double>(0.25, 0.5),
        std::complex<double>(0.25, -0.5), -1.125};
    std::vector<std::complex<double>> zd{0.625, 0.625};
    zd.insert(zd.end(), other.begin(), other.end());
    const auto P = from_roots(2.0, zd);
    std::vector<std::complex<double>> split{0.625 - 5e-10,
                                            0.625 + 5e-10};
    split.insert(split.end(), other.begin(), other.end());
    const double ref = double(exact_pv(2.0, split, N_TEST, 0.0, 1.0));
    for (const rational::Form form : FORMS)
        EXPECT_NEAR(kernel_pv(P, zd, N_TEST, 0.0, 1.0, form), ref,
                    1e-7 * std::abs(ref))
            << "form " << int(form);
}

TEST(RationalLine, RootsAsAWarmStartedSolverLeavesThem)
{
    // a close conjugate pair, and a close real pair, given 1e-9 off (the
    // rounding of a backward-stable root there): the same result as from
    // the exact roots (each P exact in double, so its roots are exactly
    // these; the PV of the conjugate pair, ~ pi / e, is as sensitive to e
    // as a reference can be)
    const double e = pow2(22), d = pow2(21);
    const std::vector<std::complex<double>> pair{
        std::complex<double>(0.3125, e),
        std::complex<double>(0.3125, -e), 1.625, -2.5};
    const auto P1 = from_roots(1.0, pair);
    const double ref1 = double(exact_pv(1.0, pair, N_TEST, 0.0, 1.0));
    for (const rational::Form form : FORMS)
        EXPECT_NEAR(
            kernel_pv(P1,
                      {std::complex<double>(0.3125 + 1e-9, e + 1e-9),
                       std::complex<double>(0.3125 - 1e-9, -e), 1.625,
                       -2.5},
                      N_TEST, 0.0, 1.0, form),
            ref1, 1e-10 * std::abs(ref1))
            << "form " << int(form);
    const std::vector<std::complex<double>> real{0.703125, 0.703125 + d,
                                                 1.625, -2.5};
    const auto P2 = from_roots(1.0, real);
    const double ref2 = double(exact_pv(1.0, real, N_TEST, 0.0, 1.0));
    for (const rational::Form form : FORMS)
        EXPECT_NEAR(kernel_pv(P2,
                              {0.703125 - 1e-9, 0.703125 + d + 1e-9,
                               1.625, -2.5},
                              N_TEST, 0.0, 1.0, form),
                    ref2, 1e-10 * std::abs(ref2))
            << "form " << int(form);
}

TEST(RationalLine, RootOnAnEndTakesTheFinitePart)
{
    // a simple root at lo: int dx / x diverges at 0; the finite part drops
    // log |0| (so N/P = 1/x on [0, 1] gives 0)
    const std::vector<std::complex<double>> z{0.0};
    const auto P = from_roots(1.0, z);
    for (const rational::Form form : FORMS)
        EXPECT_NEAR(kernel_pv(P, z, {1.0}, 0.0, 1.0, form), 0.0, 1e-15)
            << "form " << int(form);
    // and a double root at hi: int dx / (x - 1)^2 has the finite part -1
    // (one form rounds to about 1e-13 here, depending on the machine)
    const std::vector<std::complex<double>> z2{1.0, 1.0};
    const auto P2 = from_roots(1.0, z2);
    for (const rational::Form form : FORMS)
        EXPECT_NEAR(kernel_pv(P2, z2, {1.0}, 0.0, 1.0, form), -1.0,
                    1e-12)
            << "form " << int(form);
}

TEST(RationalLine, DeltaPartCountsEachCrossing)
{
    // P = (x - 0.25)(x - 0.6)(x^2 + 1): crossings at 0.25 and 0.6, N = 1
    const std::vector<std::complex<double>> z{
        0.25, 0.6, std::complex<double>(0.0, 1.0),
        std::complex<double>(0.0, -1.0)};
    const auto P = from_roots(1.0, z);
    std::vector<std::complex<double>> zz = z;
    const auto poles =
        rational::poles<4>(P.data(), 4, zz.data(), 4, 0.0, 1.0);
    rational::PolyNumerators<1, 0> one{};
    one.c[0][0] = 1.0;
    std::complex<double> out[1] = {0.0};
    rational::delta<4, 1>(
        poles, rational::PlainLine(0.0, 1.0), one,
        [](double) { return 1.0; }, out);
    // 1 / |P'| at each: |(x - other)(x^2 + 1)|
    const double ref =
        1.0 / (0.35 * (0.0625 + 1.0)) + 1.0 / (0.35 * (0.36 + 1.0));
    EXPECT_NEAR(out[0].real(), ref, 1e-13 * ref);
}

TEST(RationalLine, TangencySplitByRoundingIsNoCrossing)
{
    // a double root at lo (a sheet touching W with zero slope where the
    // line starts), split by rounding into two roots 3e-22 apart, and a
    // simple root at 0.5: one crossing, at 0.5, not two more with P' at
    // rounding level
    const auto P =
        from_roots(2.0, {0.0, 0.0, 0.5, std::complex<double>(0.25, 1.5),
                         std::complex<double>(0.25, -1.5), 3.0});
    std::vector<std::complex<double>> zz{
        0.0,
        -3e-22,
        0.5,
        std::complex<double>(0.25, 1.5),
        std::complex<double>(0.25, -1.5),
        3.0};
    for (const rational::Form form : FORMS) {
        std::vector<std::complex<double>> roots = zz;
        const auto poles =
            rational::poles<8>(P.data(), 6, roots.data(), 6, 0.0, 1.0,
                               rational::Ends::closed, form);
        ASSERT_EQ(poles.n_cross, 1) << "form " << int(form);
        EXPECT_NEAR(poles.cross[0], 0.5, 1e-14) << "form " << int(form);
    }
}

TEST(RationalLine, NearPolesWithAClusterOneLineLengthAway)
{
    // four roots within 1e-4 of 2, one line length past [0, 1] (a block of
    // bands at the next grid node, where two sheets touch at W): as poly_
    // roots places them, their partial fractions' residues, ~ 1e5, cancel
    // only as well as the roots are known; NearPoles integrates N / P
    // there by the line's rule, as smooth as it is. One root, 0.99998
    // from the line, is still near and in closed form, its residue as
    // accurate as the root: ~ 1e-8 relative, against O(1) for the
    // partial fractions of all of them
    const std::vector<std::complex<double>> z{
        2.0000239000859517,
        1.9999773127618279,
        std::complex<double>(1.9998729070205854, 4.046e-02),
        std::complex<double>(1.9998729070205854, -4.046e-02),
        -18.399199398857402,
        -20.190512891804119};
    const auto P = from_roots(51.1, z);
    const double ref = double(
        exact_pv(51.1, roots_of_rounded(P, z), N_TEST, 0.0, 1.0));
    std::complex<double> found[6];
    const int n = poly_roots(P.data(), 6, found, 1e-13, 0);
    ASSERT_EQ(n, 6);
    EXPECT_NEAR(kernel_pv(P, {found, found + n}, N_TEST, 0.0, 1.0,
                          rational::Form::near_poles),
                ref, 1e-6 * std::abs(ref));
}

// real_crossings against poles() on all the roots: random polynomials of
// degree 6, 9 and 24 with real roots in and around [0, 1] and complex
// ones, the same crossings and P' there wherever it does not defer; and
// for polynomials like a Gamma panel's (three real roots in and around
// [0, 1], the others off the axis or farther) it defers only for close
// roots.
TEST(RationalLine, RealCrossingsAgreeWithPoles)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-0.5, 1.5), im(0.01, 1.0),
        far_re(-2.0, 3.0), far_im(0.2, 2.0);
    int deferred = 0, total = 0;
    auto check = [&](int deg, bool panel) {
        std::vector<std::complex<double>> z;
        if (panel) {
            for (int r = 0; r < 3; ++r)
                z.push_back(u(rng));
            while (static_cast<int>(z.size()) + 2 <= deg) {
                const std::complex<double> c(far_re(rng), far_im(rng));
                z.push_back(c);
                z.push_back(std::conj(c));
            }
        }
        while (static_cast<int>(z.size()) + 2 <= deg && u(rng) > 0.3) {
            const std::complex<double> c(u(rng), im(rng));
            z.push_back(c);
            z.push_back(std::conj(c));
        }
        while (static_cast<int>(z.size()) < deg)
            z.push_back(u(rng));
        const auto P = from_roots(u(rng) + 2.0, z);
        rational::Poles<24> real;
        total += panel;
        if (!rational::real_crossings<24>(P.data(), deg, real)) {
            deferred += panel;
            return;
        }
        std::complex<double> r[24];
        const int n = poly_roots(P.data(), deg, r, 1e-13, 0);
        const auto all =
            rational::poles<24>(P.data(), deg, r, n, 0.0, 1.0);
        ASSERT_EQ(real.n_cross, all.n_cross) << deg;
        double ref[24];
        std::copy(all.cross, all.cross + all.n_cross, ref);
        std::sort(ref, ref + all.n_cross);
        for (int i = 0; i < real.n_cross; ++i) {
            // the root of the rounded P by Newton in long double, and
            // the root's condition: sum |a_k t^k| / |P'(t)|
            long double t = ref[i], p = 0.0L, dp = 0.0L, ddp = 0.0L;
            for (int it = 0; it < 8; ++it) {
                p = P[deg];
                dp = 0.0L;
                ddp = 0.0L;
                for (int k = deg - 1; k >= 0; --k) {
                    ddp = ddp * t + dp;
                    dp = dp * t + p;
                    p = p * t + P[k];
                }
                t -= p / dp;
            }
            double size = 0.0, dsize = 0.0;
            for (int k = 0; k <= deg; ++k) {
                size +=
                    std::abs(P[k]) * std::pow(std::abs(double(t)), k);
                if (k > 0)
                    dsize += k * std::abs(P[k]) *
                             std::pow(std::abs(double(t)), k - 1);
            }
            const double eps = std::numeric_limits<double>::epsilon();
            const double cond = size / std::abs(double(dp));
            // (Newton stops at a bracket 4 eps wide, or 4 eps |t|)
            const double tol_t = 64.0 * eps * cond + 8.0 * eps;
            EXPECT_NEAR(real.cross[i], double(t), tol_t) << deg;
            // P' at a root off by up to tol_t moves by P'' tol_t (ddp is
            // P''/2), besides the rounding of P' itself
            EXPECT_NEAR(real.dP_cross[i], double(dp),
                        256.0 * eps * dsize * (1.0 + cond) +
                            2.0 * std::abs(double(ddp)) * tol_t)
                << deg;
        }
    };
    for (bool panel : {false, true})
        for (int deg : {6, 9, 24})
            for (int k = 0; k < 300; ++k)
                check(deg, panel);
    // only close roots (1e-3 apart, about 1 in 200 here) defer
    EXPECT_LT(deferred, total / 50);
}

// What real_crossings leaves to poles(): a root on or just past an end,
// two roots closer than the cluster scale; a line with no root at all
// needs nothing.
TEST(RationalLine, RealCrossingsDefersTheDelicateCases)
{
    rational::Poles<6> p;
    // a root at 0 and one 1e-13 past 1
    auto P = from_roots(1.0, {0.0, 0.5, 2.0});
    EXPECT_FALSE(rational::real_crossings<6>(P.data(), 3, p));
    P = from_roots(1.0, {1.0 + 1e-13, 0.5, 2.0});
    EXPECT_FALSE(rational::real_crossings<6>(P.data(), 3, p));
    // a grazing line: two roots 1e-6 apart
    P = from_roots(1.0, {0.4, 0.4 + 1e-6, 2.0});
    EXPECT_FALSE(rational::real_crossings<6>(P.data(), 3, p));
    // a near miss (a conjugate pair 1e-6 off the axis): no crossing, or
    // left to poles()
    P = from_roots(1.0, {std::complex<double>(0.4, 1e-6),
                         std::complex<double>(0.4, -1e-6), 2.0});
    if (rational::real_crossings<6>(P.data(), 3, p)) {
        EXPECT_EQ(p.n_cross, 0);
    }
    // no root near [0, 1]
    P = from_roots(1.0, {std::complex<double>(0.4, 1.0),
                         std::complex<double>(0.4, -1.0), 2.0, -3.0});
    ASSERT_TRUE(rational::real_crossings<6>(P.data(), 4, p));
    EXPECT_EQ(p.n_cross, 0);
}

// Close to the cases poles() decides with care: conjugate pairs 1e-9 to
// 1e-6 off the axis (no crossing, or left to poles()), and real roots on
// the dyadic points 1/2 and 1/4 (found: the pieces are not split there);
// wherever real_crossings decides, the same crossings as poles().
TEST(RationalLine, RealCrossingsNearRealPairsAndDyadicRoots)
{
    auto agree = [](const std::vector<double>& P, int deg) {
        rational::Poles<24> real;
        if (!rational::real_crossings<24>(P.data(), deg, real))
            return false;
        std::complex<double> r[24];
        const int n = poly_roots(P.data(), deg, r, 1e-13, 0);
        const auto all =
            rational::poles<24>(P.data(), deg, r, n, 0.0, 1.0);
        EXPECT_EQ(real.n_cross, all.n_cross);
        double ref[24];
        std::copy(all.cross, all.cross + all.n_cross, ref);
        std::sort(ref, ref + all.n_cross);
        for (int i = 0; i < std::min(real.n_cross, all.n_cross); ++i)
            EXPECT_NEAR(real.cross[i], ref[i], 1e-12);
        return true;
    };
    for (double im : {1e-9, 1e-8, 1e-7, 1e-6}) {
        const auto P =
            from_roots(1.0, {std::complex<double>(0.3, im),
                             std::complex<double>(0.3, -im), 0.7,
                             std::complex<double>(2.0, 0.5),
                             std::complex<double>(2.0, -0.5)});
        rational::Poles<24> real;
        if (rational::real_crossings<24>(P.data(), 5, real)) {
            // one crossing, at 0.7
            ASSERT_EQ(real.n_cross, 1) << im;
            EXPECT_NEAR(real.cross[0], 0.7, 1e-12);
        }
        agree(P, 5);
    }
    int decided = 0;
    for (double x : {0.5, 0.25}) {
        const auto P =
            from_roots(1.0, {x, 0.9, std::complex<double>(-1.0, 0.3),
                             std::complex<double>(-1.0, -0.3), 3.0});
        decided += agree(P, 5);
    }
    EXPECT_EQ(decided, 2);
}

// no_crossings: true only where P's Bernstein coefficients on [0, 1]
// prove that it keeps one sign there (without splitting, so not always
// where it does) and it has no root just past an end.
TEST(RationalLine, NoCrossingsIsRealCrossingsWithoutAny)
{
    // a conjugate pair well off [0, 1], real roots outside
    auto P =
        from_roots(1.0, {std::complex<double>(0.5, 1.0),
                         std::complex<double>(0.5, -1.0), -3.0, 4.0});
    EXPECT_TRUE(rational::no_crossings<6>(P.data(), 4));
    // a pair close to [0, 1]: one sign, but the coefficients do not show
    // it, where real_crossings' splits do
    P = from_roots(1.0, {std::complex<double>(0.5, 0.3),
                         std::complex<double>(0.5, -0.3), -1.0, 2.0});
    EXPECT_FALSE(rational::no_crossings<6>(P.data(), 4));
    rational::Poles<6> q;
    EXPECT_TRUE(rational::real_crossings<6>(P.data(), 4, q));
    EXPECT_EQ(q.n_cross, 0);
    // a crossing inside
    P = from_roots(1.0, {0.5, -1.0, 2.0});
    EXPECT_FALSE(rational::no_crossings<6>(P.data(), 3));
    // a root 1e-13 past an end, which poles() counts
    P = from_roots(1.0, {-1e-13, -1.0, 2.0});
    EXPECT_FALSE(rational::no_crossings<6>(P.data(), 3));
    // a root 0.01 past an end: no crossing, as real_crossings finds
    P = from_roots(1.0, {-0.01, 3.0});
    EXPECT_TRUE(rational::no_crossings<6>(P.data(), 2));
    rational::Poles<6> p;
    EXPECT_TRUE(rational::real_crossings<6>(P.data(), 2, p));
    EXPECT_EQ(p.n_cross, 0);
    // constants
    const double one[1] = {1.0}, zero[1] = {0.0};
    EXPECT_TRUE(rational::no_crossings<6>(one, 0));
    EXPECT_FALSE(rational::no_crossings<6>(zero, 0));
}

// bracketed_root: a simple root to its tolerance in few evaluations; a
// flat slope stops at |f| <= ftol; the bracket's ends may be either way
// round.
TEST(LineTools, BracketedRoot)
{
    int calls = 0;
    auto f = [&](double x) {
        ++calls;
        return std::cos(x) - x;
    };
    const double root = 0.7390851332151607;
    double x = line::bracketed_root(f, 0.0, 1.0, f(0.0), f(1.0), 0.0);
    EXPECT_NEAR(x, root, 1e-13);
    EXPECT_LE(calls, 14); // bisection to 1e-13 takes about 45
    x = line::bracketed_root(f, 1.0, 0.0, f(1.0), f(0.0), 0.0);
    EXPECT_NEAR(x, root, 1e-13);
    // (x - 0.3)^3 is flat at its root: with ftol, stopped where |f| <=
    // ftol, so within ftol^(1/3) of it
    auto g = [](double t) { return (t - 0.3) * (t - 0.3) * (t - 0.3); };
    x = line::bracketed_root(g, 0.0, 1.0, g(0.0), g(1.0), 1e-12);
    EXPECT_LE(std::abs(g(x)), 1e-12);
    EXPECT_NEAR(x, 0.3, 2e-4);
}

// The tabulated 6-point rule GL6_X, GL6_W on [-1, 1] is gauss_rule01's
// 6-point rule on [0, 1], mapped, and integrates x^k exactly up to
// k = 11.
TEST(LineTools, TabulatedSixPointRuleMatchesTheComputedOne)
{
    ASSERT_EQ(line::GAUSS_RULE_SIZES[1], 6);
    const line::GaussRule01& g = line::gauss_rule01(1);
    ASSERT_EQ(g.x.size(), 6u);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(2.0 * g.x[i] - 1.0, line::GL6_X[i], 1e-15) << i;
        EXPECT_NEAR(2.0 * g.w[i], line::GL6_W[i], 1e-15) << i;
    }
    for (int k = 0; k <= 11; ++k) {
        double sum = 0.0;
        for (int i = 0; i < 6; ++i)
            sum += line::GL6_W[i] * std::pow(line::GL6_X[i], k);
        const double exact = k % 2 == 0 ? 2.0 / (k + 1) : 0.0;
        EXPECT_NEAR(sum, exact, 1e-15) << "k = " << k;
    }
}

TEST(RationalLine, PhaseAgainstDenseQuadrature)
{
    // poles 0.3 off the line: a smooth integrand, against a composite
    // Gauss-Legendre rule; with the phase e^{i kappa x}
    const std::vector<std::complex<double>> z{
        std::complex<double>(0.4, 0.3), std::complex<double>(0.4, -0.3),
        std::complex<double>(0.9, 0.35),
        std::complex<double>(0.9, -0.35), -0.5};
    const auto P = from_roots(1.3, z);
    const double kappa = 2.4;
    std::vector<std::complex<double>> zz = z;
    const auto poles =
        rational::poles<8>(P.data(), 5, zz.data(), 5, 0.0, 1.0);
    rational::PolyNumerators<1, 7> num{};
    for (std::size_t e = 0; e < N_TEST.size(); ++e)
        num.c[0][e] = N_TEST[e];
    std::complex<double> out[1];
    rational::PartialFractions<8, 1>(poles, num)
        .pv(PhaseLine(0.0, 1.0, kappa), out);
    // reference: composite Gauss-Legendre (200 panels x 8 points)
    const auto& g = line::gauss_rule01(2); // 8 points
    std::complex<double> ref = 0.0;
    const int panels = 200;
    for (int q = 0; q < panels; ++q)
        for (int j = 0; j < 8; ++j) {
            const double x = (q + g.x[j]) / panels;
            double Px = 0.0, Nx = 0.0;
            for (std::size_t e = P.size(); e-- > 0;)
                Px = Px * x + P[e];
            for (std::size_t e = N_TEST.size(); e-- > 0;)
                Nx = Nx * x + N_TEST[e];
            ref +=
                g.w[j] / panels * Nx / Px * std::polar(1.0, kappa * x);
        }
    EXPECT_NEAR(std::abs(out[0] - ref), 0.0, 1e-11 * std::abs(ref));
}

TEST(RationalLine, CubicClosedFormsAgreeWithTheKernel)
{
    // the per-band engine keeps closed forms for its cubics (Cardano's
    // roots, its own merge rule); they must give the kernel's
    // Re PV int dx / (W - A) = -PV int dx / P, P = A - W: random cubics,
    // and cubics with a close real or conjugate pair inside the line
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    auto check = [](double A0, double A1, double A2, double A3,
                    double lo, double hi) {
        const cubic_line::LineRoots lr =
            cubic_line::line_roots(A3, A2, A1, A0);
        const double closed = cubic_line::pv_integral(lr, lo, hi);
        const double P[4] = {A0, A1, A2, A3};
        std::complex<double> z[3] = {lr.z[0], lr.z[1], lr.z[2]};
        const auto poles = rational::poles<3>(P, 3, z, lr.n, lo, hi);
        rational::PolyNumerators<1, 0> one{};
        one.c[0][0] = 1.0;
        std::complex<double> v[1];
        rational::PartialFractions<3, 1>(poles, one)
            .pv(rational::PlainLine(lo, hi), v);
        EXPECT_NEAR(closed, -v[0].real(),
                    1e-9 * (1.0 + std::abs(closed)))
            << A0 << " " << A1 << " " << A2 << " " << A3;
    };
    for (int i = 0; i < 200; ++i)
        check(u(rng), u(rng), u(rng), u(rng), 0.0, 1.0);
    for (double d : {1e-4, 1e-6, 1e-8}) {
        // (x - 0.4)^2 - d^2 times (x - 2): two real roots 2d apart
        check(-2.0 * (0.16 - d * d), 0.16 - d * d + 1.6, -2.8, 1.0, 0.0,
              1.0);
        // (x - 0.4)^2 + d^2 times (x - 2): a conjugate pair
        check(-2.0 * (0.16 + d * d), 0.16 + d * d + 1.6, -2.8, 1.0, 0.0,
              1.0);
    }
}

TEST(CubicLine, DoubleRootAtAnEnd)
{
    // W - A = -(x - 1)^2 (x + 3) and -(x - 1)^2 on [0, 1]: the principal
    // value diverges at the tangency on the end. Without that end's
    // 1 / (x - 1) term, what is left is 1 for the quadratic, and of order
    // one for the cubic (with a logarithm, cut off at 1e-12), wherever
    // rounding puts the double root.
    for (const double shift : {0.0, 2.3e-16, -2.3e-16, 1e-13, -1e-13}) {
        const double x0 = 1.0 + shift;
        const auto [c, c1] =
            cubic_line::pv_moments({{x0, x0, -3.0}, 3, 1.0}, 0.0, 1.0);
        EXPECT_LT(std::abs(c), 3.0) << "shift " << shift;
        EXPECT_LT(std::abs(c1), 10.0) << "shift " << shift;
        const auto [q, q1] =
            cubic_line::pv_moments({{x0, x0, 0.0}, 2, 1.0}, 0.0, 1.0);
        EXPECT_NEAR(q, 1.0, 1e-6) << "shift " << shift;
        EXPECT_LT(std::abs(q1), 30.0) << "shift " << shift;
        const double p = rational::PlainLine(0.0, 1.0).J2(x0).real();
        EXPECT_NEAR(p, -1.0, 1e-6) << "shift " << shift;
    }
}
