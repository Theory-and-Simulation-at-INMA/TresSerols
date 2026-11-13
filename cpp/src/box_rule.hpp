// Tensor Gauss-Legendre rules over a box for integrands with poles off the
// box (energies far from a patch's range), shared by the band, pair and
// acoustic-block scans: the tricubic patches' values on the rule's grid
// and the smallest rule within a tolerance, from a rigorous error bound.
//
// The bound: on the polyellipse E_r^3 (the box mapped to [0, 1]^3, foci 0
// and 1 along each axis) |t| + |1 - t| <= a = (r + 1/r) / 2, so a tricubic
// deviates from the centre of its Bernstein range by at most its half-range
// times a^9. If the integrand stays below M(r) there, the tensor rule's
// error is at most three times the one-dimensional bound (32/15) M r^{-2n}
// / (r^2 - 1), times the box's volume.
#pragma once

#include "line_tools.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace tres_serols::box
{

// the largest rule of the boxes: 32 nodes per axis
constexpr int MAX_RULE = 6;

// The tricubic c (64 power-basis coefficients, c[i*16 + j*4 + k]) on the
// box's tensor grid of the rule, [(i n + j) n + k].
inline void values(const double c[64], const std::array<double, 3>& lo,
                   const std::array<double, 3>& hi, int rule,
                   std::vector<double>& out)
{
    const line::GaussRule01& g = line::gauss_rule01(rule);
    const std::size_t n = g.x.size();
    out.resize(n * n * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = lo[0] + (hi[0] - lo[0]) * g.x[i];
        double cx[16]; // contracted along the first axis
        for (int q = 0; q < 16; ++q)
            cx[q] = ((c[48 + q] * x + c[32 + q]) * x + c[16 + q]) * x +
                    c[q];
        for (std::size_t j = 0; j < n; ++j) {
            const double y = lo[1] + (hi[1] - lo[1]) * g.x[j];
            double cy[4];
            for (int s = 0; s < 4; ++s)
                cy[s] =
                    ((cx[12 + s] * y + cx[8 + s]) * y + cx[4 + s]) * y +
                    cx[s];
            for (std::size_t k = 0; k < n; ++k) {
                const double z = lo[2] + (hi[2] - lo[2]) * g.x[k];
                out[(i * n + j) * n + k] =
                    ((cy[3] * z + cy[2]) * z + cy[1]) * z + cy[0];
            }
        }
    }
}

// The rule's tensor weights, [(i n + j) n + k].
inline void weights(int rule, std::vector<double>& out)
{
    const line::GaussRule01& g = line::gauss_rule01(rule);
    const std::size_t n = g.x.size();
    out.resize(n * n * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t k = 0; k < n; ++k)
                out[(i * n + j) * n + k] = g.w[i] * g.w[j] * g.w[k];
}

// The smallest rule (an index of line::GAUSS_RULE_SIZES, up to MAX_RULE)
// for an integrand with |f| <= scale / (G - reach a^9) on E_r^3 (the poles
// at least G from the centre matrix's spectrum, which they leave by at
// most reach a^9), whose error must stay below tol (times the volume);
// -1 if none is within it.
inline int rule_for(double G, double reach, double scale, double tol)
{
    double n_needed = 1e300;
    for (double r : {1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0,
                     12.0, 16.0, 32.0}) {
        const double a = 0.5 * (r + 1.0 / r);
        const double far = reach * std::pow(a, 9);
        if (!(far < 0.95 * G))
            break; // and for every larger r
        const double M = scale / (G - far);
        const double bound = 3.0 * (32.0 / 15.0) * M / (r * r - 1.0);
        n_needed =
            std::min(n_needed, std::log(std::max(bound / tol, 1.0)) /
                                   (2.0 * std::log(r)));
    }
    for (int k = 0; k <= MAX_RULE; ++k)
        if (line::GAUSS_RULE_SIZES[k] >= n_needed)
            return k;
    return -1;
}

} // namespace tres_serols::box
