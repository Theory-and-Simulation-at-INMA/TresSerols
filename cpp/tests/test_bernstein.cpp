#include "bernstein.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <random>

namespace bern = tres_serols::bernstein;

namespace
{

// Bernstein basis of degree 3 at t
std::array<double, 4> basis(double t)
{
    const double s = 1.0 - t;
    return {s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t};
}

double evaluate(const bern::Coefficients<3>& c,
                const std::array<double, 3>& x)
{
    const auto bx = basis(x[0]), by = basis(x[1]), bz = basis(x[2]);
    double v = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                v += c[16 * i + 4 * j + k] * bx[i] * by[j] * bz[k];
    return v;
}

bern::Coefficients<3> random_coefficients(std::mt19937& rng)
{
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    bern::Coefficients<3> c{};
    for (auto& v : c)
        v = u(rng);
    return c;
}

} // namespace

TEST(Bernstein, RestrictionRepresentsTheSamePolynomial)
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int trial = 0; trial < 50; ++trial) {
        const auto c = random_coefficients(rng);
        std::array<double, 3> lo{}, hi{};
        for (int a = 0; a < 3; ++a) {
            const double p = u(rng), q = u(rng);
            lo[a] = std::min(p, q);
            hi[a] = std::max(p, q) + 1e-3;
        }
        const auto sub = bern::restrict_to_box<3>(c, lo, hi);
        for (int s = 0; s < 10; ++s) {
            const std::array<double, 3> t{u(rng), u(rng), u(rng)};
            std::array<double, 3> x{};
            for (int a = 0; a < 3; ++a)
                x[a] = lo[a] + t[a] * (hi[a] - lo[a]);
            const double want = evaluate(c, x);
            EXPECT_NEAR(evaluate(sub, t), want,
                        1e-12 * (1.0 + std::abs(want)));
        }
    }
}

TEST(Bernstein, DerivativeCoefficientsBoundTheDerivative)
{
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double h = 1e-6;
    for (int trial = 0; trial < 50; ++trial) {
        const auto c = random_coefficients(rng);
        for (int axis = 0; axis < 3; ++axis) {
            const auto [lo, hi] = bern::derivative_range<3>(c, axis);
            for (int s = 0; s < 20; ++s) {
                std::array<double, 3> x{u(rng), u(rng), u(rng)};
                x[axis] = std::clamp(x[axis], h, 1.0 - h);
                auto xp = x, xm = x;
                xp[axis] += h;
                xm[axis] -= h;
                const double d =
                    (evaluate(c, xp) - evaluate(c, xm)) / (2 * h);
                EXPECT_GE(d, lo - 1e-6);
                EXPECT_LE(d, hi + 1e-6);
            }
        }
    }
}

TEST(Bernstein, MonotonePolynomialHasOneSignedDerivativeRange)
{
    // c = x (Bernstein coefficients i/3 along axis 0): derivative 1 everywhere
    bern::Coefficients<3> c{};
    for (int i = 0; i < 4; ++i)
        for (int jk = 0; jk < 16; ++jk)
            c[16 * i + jk] = i / 3.0;
    const auto [lo, hi] = bern::derivative_range<3>(c, 0);
    EXPECT_NEAR(lo, 1.0, 1e-14);
    EXPECT_NEAR(hi, 1.0, 1e-14);
    const auto sub =
        bern::restrict_to_box<3>(c, {0.25, 0, 0}, {0.75, 1, 1});
    const auto [slo, shi] = bern::derivative_range<3>(sub, 0);
    EXPECT_NEAR(slo, 0.5, 1e-14); // d/dt of x = 0.25 + 0.5 t
    EXPECT_NEAR(shi, 0.5, 1e-14);
}
