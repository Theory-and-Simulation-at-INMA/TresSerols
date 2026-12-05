// poly_roots (poly_roots.hpp) on polynomials built from chosen roots, in
// long double: from a cold start, and from warm starts that need the
// structure of the estimates to change (a conjugate pair reaching the real
// axis, two real roots becoming a pair) or that come from another
// effective degree (the leading coefficient trimmed on one side only).

#include "poly_roots.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

using namespace tres_serols;

namespace
{

// lead prod (x - z_i), ascending, rounded to double (z closed under
// conjugation)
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
        out[i] = static_cast<double>(c[i].real());
    return out;
}

// every expected root matched by a distinct found one within tol
void expect_roots(const std::vector<std::complex<double>>& expected,
                  const std::complex<double>* found, int n_found,
                  double tol)
{
    ASSERT_EQ(n_found, static_cast<int>(expected.size()));
    std::vector<bool> used(expected.size(), false);
    for (const std::complex<double>& z : expected) {
        int best = -1;
        double d = 1e300;
        for (int k = 0; k < n_found; ++k)
            if (!used[k] && std::abs(found[k] - z) < d) {
                d = std::abs(found[k] - z);
                best = k;
            }
        ASSERT_GE(best, 0);
        used[best] = true;
        EXPECT_LE(d, tol * (1.0 + std::abs(z)))
            << "root " << z.real() << " + " << z.imag() << " i";
    }
}

int solve(const std::vector<double>& a, std::complex<double>* roots,
          int n_initial)
{
    return poly_roots(a.data(), static_cast<int>(a.size()) - 1, roots,
                      1e-13, n_initial);
}

} // namespace

TEST(PolyRoots, ColdStartRandomSextics)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    for (int trial = 0; trial < 200; ++trial) {
        // 0 to 3 conjugate pairs, the rest real
        const int pairs = trial % 4;
        std::vector<std::complex<double>> z;
        for (int p = 0; p < pairs; ++p) {
            const std::complex<double> c(u(rng),
                                         0.1 + std::abs(u(rng)));
            z.push_back(c);
            z.push_back(std::conj(c));
        }
        while (z.size() < 6)
            z.emplace_back(u(rng), 0.0);
        std::complex<double> roots[6];
        expect_roots(z, roots, solve(from_roots(1.5, z), roots, 0),
                     1e-9);
    }
}

// warm starts from a nearby polynomial whose roots have another structure
TEST(PolyRoots, WarmStartPairReachesTheAxis)
{
    const std::vector<std::complex<double>> before{
        {0.3, 1e-3}, {0.3, -1e-3}, {-1.0, 0.0},
        {1.7, 0.0},  {2.0, 0.5},   {2.0, -0.5}};
    const std::vector<std::complex<double>> after{
        {0.29, 0.0}, {0.31, 0.0}, {-1.0, 0.0},
        {1.7, 0.0},  {2.0, 0.5},  {2.0, -0.5}};
    std::complex<double> roots[6];
    std::copy(before.begin(), before.end(), roots);
    expect_roots(after, roots, solve(from_roots(1.0, after), roots, 6),
                 1e-10);
}

TEST(PolyRoots, WarmStartRealRootsBecomeAPair)
{
    const std::vector<std::complex<double>> before{
        {0.29, 0.0}, {0.31, 0.0}, {-1.0, 0.0},
        {1.7, 0.0},  {2.0, 0.5},  {2.0, -0.5}};
    const std::vector<std::complex<double>> after{
        {0.3, 2e-3}, {0.3, -2e-3}, {-1.0, 0.0},
        {1.7, 0.0},  {2.0, 0.5},   {2.0, -0.5}};
    std::complex<double> roots[6];
    std::copy(before.begin(), before.end(), roots);
    expect_roots(after, roots, solve(from_roots(1.0, after), roots, 6),
                 1e-10);
}

// One fewer root: the leading coefficient falls below the trim level, the
// largest root going to infinity; the guesses still hold six roots.
TEST(PolyRoots, WarmStartFromAHigherDegree)
{
    const std::vector<std::complex<double>> five{
        {0.5, 0.0}, {-1.0, 0.0}, {1.2, 0.8}, {1.2, -0.8}, {-0.4, 0.0}};
    std::vector<double> a = from_roots(1.0, five);
    a.push_back(1e-15); // the trimmed leading coefficient
    // the guesses: perturbed roots plus a far one
    std::vector<std::complex<double>> guesses{
        {0.51, 0.0},   {-1.01, 0.0}, {1.21, 0.79},
        {1.21, -0.79}, {-0.41, 0.0}, {1e6, 0.0}};
    std::complex<double> roots[6];
    std::copy(guesses.begin(), guesses.end(), roots);
    expect_roots(five, roots, solve(a, roots, 6), 1e-10);
}

// The same with the two largest guesses a conjugate pair (one member is
// kept): the result must not depend on it.
TEST(PolyRoots, WarmStartFromAHigherDegreeSplitsAPair)
{
    const std::vector<std::complex<double>> five{
        {0.5, 0.0}, {-1.0, 0.0}, {1.2, 0.8}, {1.2, -0.8}, {-0.4, 0.0}};
    std::vector<double> a = from_roots(1.0, five);
    std::vector<std::complex<double>> guesses{
        {0.51, 0.0},  {-1.01, 0.0}, {1.21, 0.79}, {1.21, -0.79},
        {-0.41, 0.0}, {3.0, 4.0},   {3.0, -4.0}};
    a.push_back(0.0);
    a.push_back(1e-16);
    std::complex<double> roots[7];
    std::copy(guesses.begin(), guesses.end(), roots);
    // seven guesses for five roots: the two largest dropped
    expect_roots(five, roots, solve(a, roots, 7), 1e-10);
    // seven guesses for six roots: one member of the pair kept
    std::vector<std::complex<double>> six = five;
    six.emplace_back(5.0, 0.0);
    std::vector<double> b = from_roots(1.0, six);
    b.push_back(1e-16);
    std::copy(guesses.begin(), guesses.end(), roots);
    expect_roots(six, roots, solve(b, roots, 7), 1e-10);
}

// More roots than guesses: the missing ones are added.
TEST(PolyRoots, WarmStartFromALowerDegree)
{
    const std::vector<std::complex<double>> six{
        {0.5, 0.0},  {-1.0, 0.0}, {1.2, 0.8},
        {1.2, -0.8}, {-0.4, 0.0}, {40.0, 0.0}};
    const std::vector<std::complex<double>> guesses{
        {0.51, 0.0}, {-1.01, 0.0}, {1.21, 0.79}, {1.21, -0.79}};
    for (int n_initial : {4, 5}) {
        std::complex<double> roots[6];
        std::copy(guesses.begin(), guesses.end(), roots);
        if (n_initial == 5)
            roots[4] = {-0.41, 0.0};
        expect_roots(six, roots,
                     solve(from_roots(1.0, six), roots, n_initial),
                     1e-10);
    }
}

// a conjugate pair of guesses that close to the axis (the previous
// polynomial's near-double root) is taken as two real estimates; made
// equal, they must not stop at once, both at the pair's real part, a
// stationary point of P between its two roots (as on graphite's band
// pair, on a line through its isosurface's turning point)
TEST(PolyRoots, WarmStartFromAPairOnTheAxis)
{
    const std::vector<std::complex<double>> z{
        {0.966, 0.0},  {1.034, 0.0},  {5.25, 4.42},
        {5.25, -4.42}, {-7.98, 2.85}, {-7.98, -2.85}};
    std::complex<double> roots[6] = {{1.0, 1.5e-9},  {5.24, 4.41},
                                     {-7.99, 2.84},  {-7.99, -2.84},
                                     {1.0, -1.5e-9}, {5.24, -4.41}};
    expect_roots(z, roots, solve(from_roots(-0.047, z), roots, 6),
                 1e-10);
}

// two guesses that coincide to rounding (the previous polynomial's double
// root, split by rounding) at a stationary point of P, between two real
// roots: each guess, repelled by the other, steps by about their
// distance, which must not pass for convergence (a block of bands at a
// node where two sheets touch W with zero slope, then the next line)
TEST(PolyRoots, WarmStartWithGuessesCoincidentToRounding)
{
    const std::vector<std::complex<double>> z{
        {0.38068816734005395, 0.0},
        {-0.37508342199091854, 0.0},
        {14.056092923602778, 0.0},
        {-8.4053889229771404, 0.0},
        {25.47659652218136, 0.0},
        {-0.0096401682702786, 0.6916768},
        {-0.0096401682702786, -0.6916768},
        {20.31737391700662, 6.952177},
        {20.31737391700662, -6.952177}};
    for (const double second : {0.0, -3e-22, 1e-16}) {
        std::complex<double> roots[9];
        std::copy(z.begin(), z.end(), roots);
        roots[0] = 0.0;
        roots[1] = second;
        expect_roots(z, roots, solve(from_roots(5.034, z), roots, 9),
                     1e-10);
    }
}

// two guesses at the same point, between two real roots
TEST(PolyRoots, WarmStartWithCoincidentGuesses)
{
    const std::vector<std::complex<double>> z{{0.5, 0.0},  {0.6, 0.0},
                                              {-1.0, 0.0}, {1.0, 1.0},
                                              {1.0, -1.0}, {2.0, 0.0}};
    std::complex<double> roots[6] = {{0.55, 0.0}, {0.55, 0.0},
                                     {-1.0, 0.0}, {1.0, 1.0},
                                     {1.0, -1.0}, {2.0, 0.0}};
    expect_roots(z, roots, solve(from_roots(1.0, z), roots, 6), 1e-10);
}
