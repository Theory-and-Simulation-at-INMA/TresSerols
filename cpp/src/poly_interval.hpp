// The integrals of a polynomial p(x) over an interval [0, S] at one energy
// W, from the roots of p(x) - W: the length where p < W, the delta term
// sum 1 / |p'(x_r)| over the crossings, and PV int_0^S dx / (W - p(x)) by
// partial fractions. Used for the acoustic models at Gamma, whose degree
// exceeds the cubic segments' (segment_1d.hpp).
#pragma once

#include "cubic_line.hpp"
#include "poly_roots.hpp"

#include <algorithm>
#include <complex>
#include <vector>

namespace tres_serols
{
namespace poly_interval
{

constexpr int MAX_DEGREE = 8;

// p and p' at x (real or complex) from the coefficients c[0 .. degree].
template<class T>
inline void eval(const double* c, int degree, T x, T& p, T& dp)
{
    p = c[degree];
    dp = 0.0;
    for (int k = degree - 1; k >= 0; --k) {
        dp = dp * x + p;
        p = p * x + c[k];
    }
}

// The integrals of p (coefficients c[0 .. degree], degree <= MAX_DEGREE)
// over [0, S] at the energy W; with want_re_g also the PV integral.
inline void integrals(const double* c, int degree, double S, double W,
                      bool want_re_g, double& n, double& g, double& re)
{
    n = g = re = 0.0;
    double a[MAX_DEGREE + 1];
    for (int k = 0; k <= degree; ++k)
        a[k] = c[k];
    a[0] -= W;
    std::complex<double> z[MAX_DEGREE];
    const int nz = poly_roots(a, degree, z);
    if (nz == 0) { // constant
        if (a[0] < 0.0)
            n = S;
        if (want_re_g && a[0] != 0.0)
            re = -S / a[0];
        return;
    }
    double x[MAX_DEGREE];
    int nx = 0;
    for (int k = 0; k < nz; ++k)
        if (std::abs(z[k].imag()) < 1e-9 * S && z[k].real() >= 0.0 &&
            z[k].real() < S)
            x[nx++] = z[k].real();
    std::sort(x, x + nx);
    // below at 0: by the value, or (a crossing there) the first nonzero
    // derivative
    bool below = a[0] < 0.0;
    if (a[0] == 0.0)
        for (int k = 1; k <= nz; ++k)
            if (a[k] != 0.0) {
                below = a[k] < 0.0;
                break;
            }
    double start = 0.0;
    for (int k = 0; k < nx; ++k) {
        double p, dp;
        eval(a, nz, x[k], p, dp);
        if (std::abs(dp) > 0.0)
            g += 1.0 / std::abs(dp);
        if (x[k] == 0.0)
            continue; // the start's own crossing: sign set above
        if (below)
            n += x[k] - start;
        start = x[k];
        below = !below;
    }
    if (below)
        n += S - start;
    n = std::clamp(n, 0.0, S);
    if (!want_re_g)
        return;
    // 1 / (W - p) = -1 / (p - W) = -sum_k 1 / ((p - W)'(z_k) (x - z_k))
    std::complex<double> sum = 0.0;
    for (int k = 0; k < nz; ++k) {
        std::complex<double> p, dp;
        eval<std::complex<double>>(a, nz, z[k], p, dp);
        sum += cubic_line::clog(z[k], 0.0, S) / dp;
    }
    re = -std::real(sum);
}

// The crossings of p with W in [0, S] that integrals() sums g over, with
// their weights 1 / |p'(x)|, appended to x and w: the same roots and filter.
inline void crossings(const double* c, int degree, double S, double W,
                      std::vector<double>& x, std::vector<double>& w)
{
    double a[MAX_DEGREE + 1];
    for (int k = 0; k <= degree; ++k)
        a[k] = c[k];
    a[0] -= W;
    std::complex<double> z[MAX_DEGREE];
    const int nz = poly_roots(a, degree, z);
    for (int k = 0; k < nz; ++k)
        if (std::abs(z[k].imag()) < 1e-9 * S && z[k].real() >= 0.0 &&
            z[k].real() < S) {
            double p, dp;
            eval(a, nz, z[k].real(), p, dp);
            if (std::abs(dp) > 0.0) {
                x.push_back(z[k].real());
                w.push_back(1.0 / std::abs(dp));
            }
        }
}

} // namespace poly_interval
} // namespace tres_serols
