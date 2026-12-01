// The integrals of one band over one segment of a one-dimensional grid,
// where it is the cubic Hermite polynomial A(x), x in [0, 1], through the
// two nodes' values and derivatives: the length where A < W, the delta
// term sum 1 / |A'(x_r)| over the crossings, and PV int_0^1 dx / (W -
// A(x)), from the roots of A(x) - W (cubic_line.hpp), or by the far-line
// rule at energies outside the segment's range.
#pragma once

#include "cubic_line.hpp"
#include "poly_roots.hpp"

#include <algorithm>
#include <array>
#include <complex>

namespace tres_serols
{
namespace segment_1d
{

// The power-basis coefficients of the Hermite cubic on [0, 1] through
// values w0, w1 and derivatives d0, d1 (with respect to x).
inline void hermite(double w0, double w1, double d0, double d1,
                    double A[4])
{
    A[0] = w0;
    A[1] = d0;
    A[2] = 3.0 * (w1 - w0) - 2.0 * d0 - d1;
    A[3] = 2.0 * (w0 - w1) + d0 + d1;
}

// The roots of A(x) - W, by the Aberth iteration, which drops negligible
// leading coefficients: an exactly quadratic (or linear) segment has 2 (or
// 1) roots, where Cardano's formula would divide by a vanishing cubic
// coefficient. Returns their number (0: constant).
inline int roots(const double A[4], double W, std::complex<double> z[3])
{
    const double a[4] = {A[0] - W, A[1], A[2], A[3]};
    return poly_roots(a, 3, z);
}

// The crossings in [0, 1) (a crossing at a node belongs to the segment it
// starts), ascending; returns their number. A root within rounding of an
// end is on it: at an energy equal to a node's value, the segment that
// starts there has its root at 0 up to rounding (kept, at 0), and the one
// that ends there at 1 up to rounding (left to the next): each node's
// crossing in exactly one segment.
inline int crossings(const std::complex<double>* z, int n_roots,
                     double x[3])
{
    constexpr double EPS = 1e-12;
    int n = 0;
    for (int k = 0; k < n_roots; ++k)
        if (std::abs(z[k].imag()) < 1e-9 && z[k].real() >= -EPS &&
            z[k].real() < 1.0 - EPS)
            x[n++] = std::max(z[k].real(), 0.0);
    std::sort(x, x + n);
    return n;
}

// PV int_0^1 dx / (W - A(x)) for A(x) - W = a prod_k (x - z_k), k < n:
// partial fractions, with the three-root case's merged form for a close
// pair (cubic_line::regf_from_roots).
inline double pv_integral(const std::complex<double>* z, int n,
                          double a)
{
    using cubic_line::clog;
    using C = std::complex<double>;
    if (n == 3)
        return cubic_line::regf_from_roots(z[0], z[1], z[2], a, 0.0,
                                           1.0);
    if (n == 1)
        return std::real(-clog(z[0], 0.0, 1.0) / a);
    // two roots: 1 / ((x - z0)(x - z1)) = (1/(x - z0) - 1/(x - z1)) / (z0
    // - z1), or, for a double root z0, int (x - z0)^-2 dx = -1/(1 - z0) -
    // 1/z0
    const C d = z[0] - z[1];
    if (std::abs(d) < 1e-9 * (1.0 + std::abs(z[0]))) {
        const C z0 = 0.5 * (z[0] + z[1]);
        return std::real(-(-1.0 / (1.0 - z0) - 1.0 / z0) / a);
    }
    return std::real(-(clog(z[0], 0.0, 1.0) - clog(z[1], 0.0, 1.0)) /
                     (d * a));
}

// Length of {x in [0, 1]: A(x) < W}, given the crossings.
inline double length_below(const double A[4], double W, const double* x,
                           int n)
{
    double length = 0.0, start = 0.0;
    bool below =
        A[0] < W ||
        (A[0] == W && (A[1] < 0.0 || (A[1] == 0.0 && A[2] < 0.0)));
    for (int k = 0; k < n; ++k) {
        if (x[k] == 0.0)
            continue; // the start's own crossing: sign set above
        if (below)
            length += x[k] - start;
        start = x[k];
        below = !below;
    }
    if (below)
        length += 1.0 - start;
    return std::clamp(length, 0.0, 1.0);
}

// The segment's N (length below W), g (sum 1 / |A'|) and, with want_re_g,
// PV int_0^1 dx / (W - A(x)), all in segment units.
inline void integrals(const double A[4], double W, bool want_re_g,
                      cubic_line::FarLine& far, double& n, double& g,
                      double& re)
{
    n = g = re = 0.0;
    double vol = 0.0, regf = 0.0;
    if (far.add(W, 1.0, 1.0, vol, regf, want_re_g)) {
        n = vol;
        re = regf;
        return;
    }
    std::complex<double> z[3];
    const int nz = roots(A, W, z);
    double x[3];
    const int nx = crossings(z, nz, x);
    n = length_below(A, W, x, nx);
    for (int k = 0; k < nx; ++k) {
        const double d = std::abs(A[1] + 2.0 * A[2] * x[k] +
                                  3.0 * A[3] * x[k] * x[k]);
        if (d > 0.0)
            g += 1.0 / d;
    }
    if (want_re_g && nz > 0)
        re = pv_integral(z, nz, A[nz]);
}

} // namespace segment_1d
} // namespace tres_serols
