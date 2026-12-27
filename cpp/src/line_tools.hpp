// Helpers shared by the block quadratures (pair_quadrature.cpp for 2x2
// blocks, block3_quadrature.cpp for 3x3 blocks): restricting tricubic
// patches to lines, evaluating and root-finding the resulting univariate
// polynomials, splitting intervals at breakpoints, Gauss-Legendre nodes, and
// the Bernstein sign test used for certification.
#pragma once

#include "poly3.hpp"
#include "poly_roots.hpp"

#include <boost/math/constants/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace tres_serols
{
namespace line
{

constexpr double GL6_X[6] = {-0.9324695142031521, -0.6612093864662645,
                             -0.2386191860831969, 0.2386191860831969,
                             0.6612093864662645,  0.9324695142031521};
constexpr double GL6_W[6] = {0.1713244923791704, 0.3607615730481386,
                             0.4679139345726910, 0.4679139345726910,
                             0.3607615730481386, 0.1713244923791704};

// Tolerances for calling a root real / inside the unit interval, in the
// leaf-local coordinate t in [0,1].
constexpr double REAL_TOL = 1e-9;
constexpr double INTERVAL_EPS = 1e-12;

// Gauss-Legendre rules on [0, 1] with n = 4 ... 128 nodes
// (nodes by Newton's method on P_n from the classical asymptotic
// approximation of its zeros, cos(pi (i + 3/4) / (n + 1/2)); weights
// 1 / ((1 - x^2) P_n'(x)^2) for x in [-1, 1], half of Abramowitz and
// Stegun's 25.4.29 for the interval of length 1), for the far-line rule.
constexpr int N_GAUSS_RULES = 11;
constexpr int GAUSS_RULE_SIZES[N_GAUSS_RULES] = {4,  6,  8,  12, 16, 24,
                                                 32, 48, 64, 96, 128};
struct GaussRule01
{
    std::vector<double> x, w;
};
inline const GaussRule01& gauss_rule01(int r)
{
    using boost::math::double_constants::pi;
    static const std::array<GaussRule01, N_GAUSS_RULES> rules = [] {
        std::array<GaussRule01, N_GAUSS_RULES> out;
        for (int r = 0; r < N_GAUSS_RULES; ++r) {
            const int n = GAUSS_RULE_SIZES[r];
            out[r].x.resize(n);
            out[r].w.resize(n);
            for (int i = 0; i < n; ++i) {
                double x = std::cos(pi * (i + 0.75) / (n + 0.5)),
                       dp = 1.0;
                for (int it = 0; it < 100; ++it) {
                    double p0 = 1.0, p1 = x;
                    for (int k = 2; k <= n; ++k) {
                        const double p2 =
                            ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                        p0 = p1;
                        p1 = p2;
                    }
                    dp = n * (x * p1 - p0) / (x * x - 1.0);
                    const double dx = p1 / dp;
                    x -= dx;
                    if (std::abs(dx) < 1e-16)
                        break;
                }
                double p0 = 1.0, p1 = x;
                for (int k = 2; k <= n; ++k) {
                    const double p2 =
                        ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n * (x * p1 - p0) / (x * x - 1.0);
                out[r].x[n - 1 - i] = 0.5 * (x + 1.0);
                out[r].w[n - 1 - i] = 1.0 / ((1.0 - x * x) * dp * dp);
            }
        }
        return out;
    }();
    return rules[r];
}

// Smallest and largest Bernstein coefficients of the polynomial a[0..m] on
// [0, 1]: rigorous bounds of its range there.
inline std::array<double, 2> bernstein_range01(const double* a, int m)
{
    double lo = std::numeric_limits<double>::infinity(),
           hi = -std::numeric_limits<double>::infinity();
    for (int j = 0; j <= m; ++j) {
        // b_j = sum_{i <= j} C(j, i) / C(m, i) a_i
        double b = 0.0, cj = 1.0, cm = 1.0;
        for (int i = 0; i <= j; ++i) {
            b += cj / cm * a[i];
            cj = cj * (j - i) / (i + 1);
            cm = cm * (m - i) / (i + 1);
        }
        lo = std::min(lo, b);
        hi = std::max(hi, b);
    }
    return {lo, hi};
}

// A root of f in [a, b], where fa = f(a) and fb = f(b) have opposite
// signs (either end may be the larger), by Chandrupatla's method
// (T. R. Chandrupatla, Adv. Eng. Softw. 28, 145 (1997)): inverse
// quadratic interpolation where it is safe, bisection elsewhere. To xtol
// in the position (the bracket shrunk to xtol + 4 eps |x|), or where
// |f| <= ftol; the end of the final bracket with the smaller |f|.
//
// The bracket is [x1, x2] (x1 the newest point, f1 and f2 of opposite
// signs) and x3 the point it last dropped; each step tries
// x = x1 + t (x2 - x1). In the scaled coordinates where x2, x3 -> 0, 1
// and f2, f3 -> 0, 1, x1 is at xi = (x1 - x2) / (x3 - x2), in (0, 1),
// and f1 at phi = (f1 - f2) / (f3 - f2). The inverse quadratic x(f)
// through the three points has a linear derivative; it is positive at f2
// and at f3, so that the quadratic is monotone and its zero inside the
// bracket, if and only if phi^2 < xi and (1 - phi)^2 < 1 - xi. Then t is its zero
// (from the Lagrange form, the weights of x2 and x3); otherwise t = 1/2.
// t is kept at least the tolerance away from either end, so that every
// step shrinks the bracket.
template<class F>
double bracketed_root(F f, double a, double b, double fa, double fb,
                      double ftol, double xtol = 1e-13)
{
    constexpr double EPS = std::numeric_limits<double>::epsilon();
    if (std::abs(fa) < std::abs(fb)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }
    // the better end may already do
    if (fb == 0.0 || std::abs(fb) <= ftol)
        return b;
    double x1 = b, f1 = fb, x2 = a, f2 = fa, x3 = a, f3 = fa;
    double t = 0.5;
    for (int it = 0; it < 100; ++it) {
        const double x = x1 + t * (x2 - x1);
        const double fx = f(x);
        if ((fx > 0.0) == (f1 > 0.0)) {
            // the root is between x and x2: x1 dropped
            x3 = x1;
            f3 = f1;
        }
        else {
            // between x and x1: x2 dropped
            x3 = x2;
            f3 = f2;
            x2 = x1;
            f2 = f1;
        }
        x1 = x;
        f1 = fx;
        const bool newest_better = std::abs(f1) <= std::abs(f2);
        const double x_best = newest_better ? x1 : x2;
        const double f_best = newest_better ? f1 : f2;
        if (f_best == 0.0 || std::abs(f_best) <= ftol)
            return x_best;
        // the tolerance as a fraction of the bracket
        const double tl = (2.0 * EPS * std::abs(x_best) + 0.5 * xtol) /
                          std::abs(x2 - x1);
        if (tl >= 0.5)
            return x_best;
        const double xi = (x1 - x2) / (x3 - x2);
        const double phi = (f1 - f2) / (f3 - f2);
        if (phi * phi < xi && (1.0 - phi) * (1.0 - phi) < 1.0 - xi)
            t = f1 / (f2 - f1) * (f3 / (f2 - f3)) +
                (x3 - x1) / (x2 - x1) * (f1 / (f3 - f1)) *
                    (f2 / (f3 - f2));
        else
            t = 0.5;
        t = std::min(std::max(t, tl), 1.0 - tl);
    }
    return std::abs(f1) <= std::abs(f2) ? x1 : x2;
}

inline void gauss_legendre_interval(double lo, double hi, double x[6],
                                    double w[6])
{
    const double c1 = 0.5 * (hi - lo), c2 = 0.5 * (hi + lo);
    for (int i = 0; i < 6; ++i) {
        x[i] = c1 * GL6_X[i] + c2;
        w[i] = c1 * GL6_W[i];
    }
}

// The smoothstep-substituted 6-point Gauss-Legendre rule on [a, b]: x = a
// + h (3 t^2 - 2 t^3) absorbs the square-root and logarithmic behavior at
// both ends (where an isocontour meets a face).
inline void smoothstep6(double a, double b, double x[6], double w[6])
{
    const double h = b - a;
    for (int i = 0; i < 6; ++i) {
        const double t = 0.5 * (GL6_X[i] + 1.0);
        x[i] = a + h * t * t * (3.0 - 2.0 * t);
        w[i] = 0.5 * GL6_W[i] * h * 6.0 * t * (1.0 - t);
    }
}

inline void other_axes(int axis, int& oa, int& ob)
{
    if (axis == 0) {
        oa = 1;
        ob = 2;
    }
    else if (axis == 1) {
        oa = 0;
        ob = 2;
    }
    else {
        oa = 0;
        ob = 1;
    }
}

// Cubic in coordinate `axis` of the tricubic patch c, with the other two
// coordinates fixed at p[] (p[axis] is ignored).
inline void line_cubic(const double c[64], int axis, const double p[3],
                       double A[4])
{
    double pw[3][4];
    for (int d = 0; d < 3; ++d) {
        pw[d][0] = 1.0;
        for (int e = 1; e < 4; ++e)
            pw[d][e] = pw[d][e - 1] * p[d];
    }
    A[0] = A[1] = A[2] = A[3] = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) {
                const int idx[3] = {i, j, k};
                double f = c[i * 16 + j * 4 + k];
                for (int d = 0; d < 3; ++d)
                    if (d != axis)
                        f *= pw[d][idx[d]];
                A[idx[axis]] += f;
            }
}

// Cubic A(x) re-expressed in t, with x = x0 + s*t.
inline void restrict_cubic(const double A[4], double x0, double s,
                           double B[4])
{
    const double x02 = x0 * x0, x03 = x02 * x0;
    B[0] = A[0] + A[1] * x0 + A[2] * x02 + A[3] * x03;
    B[1] = (A[1] + 2.0 * A[2] * x0 + 3.0 * A[3] * x02) * s;
    B[2] = (A[2] + 3.0 * A[3] * x0) * s * s;
    B[3] = A[3] * s * s * s;
}

// The patch c along coordinate `axis` (other coordinates at p[]), restricted
// to x = x0 + span * t: a cubic in t.
inline void patch_on_line(const double c[64], int axis,
                          const double p[3], double x0, double span,
                          double B[4])
{
    double A[4];
    line_cubic(c, axis, p, A);
    restrict_cubic(A, x0, span, B);
}

// The gradient of the tricubic sum_{ijk} c[16 i + 4 j + k] x^i y^j z^k at x
// (cube-local coordinates), and with `value` its value there.
inline std::array<double, 3> patch_gradient(
    const double c[64], const std::array<double, 3>& x,
    double* value = nullptr)
{
    double p[3][4], d[3][4];
    for (int a = 0; a < 3; ++a) {
        p[a][0] = 1.0;
        d[a][0] = 0.0;
        for (int m = 1; m < 4; ++m) {
            p[a][m] = p[a][m - 1] * x[a];
            d[a][m] = m * p[a][m - 1];
        }
    }
    // contract z, then y, then x: (P, dP/dz) per (i, j), then (P, dP/dy,
    // dP/dz) per i
    std::array<double, 3> g{0.0, 0.0, 0.0};
    double f = 0.0;
    for (int i = 0; i < 4; ++i) {
        double s = 0.0, sy = 0.0, sz = 0.0;
        for (int j = 0; j < 4; ++j) {
            const double* cij = c + 16 * i + 4 * j;
            double v = 0.0, vz = 0.0;
            for (int k = 0; k < 4; ++k) {
                v += cij[k] * p[2][k];
                vz += cij[k] * d[2][k];
            }
            s += v * p[1][j];
            sy += v * d[1][j];
            sz += vz * p[1][j];
        }
        g[0] += s * d[0][i];
        g[1] += sy * p[0][i];
        g[2] += sz * p[0][i];
        f += s * p[0][i];
    }
    if (value)
        *value = f;
    return g;
}

// out[0 .. na+nb] += factor * a * b (a of degree na, b of degree nb).
inline void add_product(const double* a, int na, const double* b,
                        int nb, double factor, double* out)
{
    for (int i = 0; i <= na; ++i)
        for (int j = 0; j <= nb; ++j)
            out[i + j] += factor * a[i] * b[j];
}

inline double eval_real(const double* a, int n, double t)
{
    double r = a[n];
    for (int i = n - 1; i >= 0; --i)
        r = r * t + a[i];
    return r;
}

inline std::complex<double> eval_complex(const double* a, int n,
                                         std::complex<double> z)
{
    std::complex<double> r = a[n];
    for (int i = n - 1; i >= 0; --i)
        r = r * z + a[i];
    return r;
}

// Roots of a degree-D polynomial, warm-started from (and updating) the
// previous call's roots.
template<int D> struct RootCache
{
    std::complex<double> z[D];
    int n = 0;
};

template<int D> int roots_of(const double P[D + 1], RootCache<D>& cache)
{
    cache.n = poly_roots(P, D, cache.z, 1e-13, cache.n);
    return cache.n;
}

inline bool is_real(std::complex<double> z)
{
    return std::abs(z.imag()) <= REAL_TOL * (1.0 + std::abs(z.real()));
}

// Whether a function is tangent to the level it crosses, given its slope
// and curvature at the crossing and the rounding of its values: at a
// distance d from an extremum the slope is f'' d and the function f'' d^2 /
// 2 away from the extremum, so a slope this small is rounding.
inline bool tangent(double slope, double curvature, double rounding)
{
    return slope * slope <= 2.0 * std::abs(curvature) * rounding;
}

// The rounding of an energy put together from terms adding up to `size`.
inline double energy_rounding(double size)
{
    return 4.0 * std::numeric_limits<double>::epsilon() * size;
}

// Breakpoints closer than this to an end of [0, 1] are dropped. A multiple
// root at an end (the isosurface through a corner where a block is
// degenerate, at W equal to the degenerate value there: a cone with its apex
// on the corner) is only found to ~ sqrt(machine epsilon); kept, it would
// cut a sliver of that width whose Gauss lines pass, to rounding, through
// the apex, where P loses its low-order coefficients to cancellation and
// the line integrals divide by ~0. Dropping a genuine breakpoint this close
// to an end leaves only a kink in the first segment.
constexpr double BREAKPOINT_EPS = 1e-6;

// Real roots of P inside (0, 1), at least BREAKPOINT_EPS from either end,
// appended as x0 + s*t to `out`.
template<int D>
void interior_real_roots(const double P[D + 1], double x0, double s,
                         RootCache<D>& cache, std::vector<double>& out)
{
    const int n = roots_of<D>(P, cache);
    for (int i = 0; i < n; ++i)
        if (is_real(cache.z[i]) && cache.z[i].real() > BREAKPOINT_EPS &&
            cache.z[i].real() < 1.0 - BREAKPOINT_EPS)
            out.push_back(x0 + s * cache.z[i].real());
}

// The 6-point Gauss-Legendre rule on the piece from `near` to `far`,
// graded toward the singular point s at or beyond `near`: x = s + (far -
// s) tau^k with Gauss in tau over [tau_0, 1], tau_0 = ((near - s) / (far -
// s))^(1/k). With s at `near` (tau_0 = 0) it is x = near + h t^k, which
// turns a square root there into a smooth integrand and a logarithm into
// t^(k-1) ln t; with s beyond it (a singularity just outside the segment,
// or off the real axis) the logarithm becomes k ln tau, smooth on [tau_0,
// 1].
inline void graded_piece(double near, double far, double s, int k,
                         double x[6], double w[6])
{
    const double sign = far > near ? 1.0 : -1.0, L = std::abs(far - s);
    const double tau0 = std::pow(std::abs(near - s) / L, 1.0 / k);
    for (int i = 0; i < 6; ++i) {
        const double tau = tau0 + (1.0 - tau0) * 0.5 * (GL6_X[i] + 1.0);
        const double tk1 = std::pow(tau, k - 1);
        x[i] = s + sign * L * tk1 * tau;
        w[i] = (1.0 - tau0) * 0.5 * GL6_W[i] * k * L * tk1;
    }
}

// The share of a segment next to a singular end that is graded; the rest
// takes the plain rule. Grading the whole segment samples its far end
// poorly, the more so the higher the power: on [0, 1], with a singularity
// at 1.3, t^4 over all of it errs by 7e-3, t^4 on [0, 1/4] and the plain
// rule on the rest by 1e-6, which also integrates ln x to 1e-6.
constexpr double GRADED_SHARE = 0.25;

// A conjugate pair closer to the real axis than this share of the range
// (of a line's cubic, or of a turning curve's near miss) is taken for a
// double root split by rounding, and graded as a real point: at a double
// root the solver's imaginary parts are ~sqrt(eps), and the map for pairs
// (sinh_piece) would resolve the pair as one.
constexpr double DOUBLE_ROOT = 1e-6;

// The two 6-point Gauss-Legendre rules on the piece from `near` to
// `far` after x = c + d sinh(u), d > 0, split at the midpoint in u: for a
// conjugate pair c +- i d at or beyond `near`, which the substitution
// turns into ln((x - c)^2 + d^2) dx = 2 d cosh(u) (ln d + ln cosh(u)) du,
// analytic in u (and 1 / sqrt((x - c)^2 + d^2) dx into du). Next to a
// pair 0 +- i d on [0, 1/8] and the plain rule on [1/8, 1/2] it
// integrates a logarithm to <= 1.3e-6 for d from 1e-5 to 1/2, an inverse
// square root to 8e-7 relative; graded_piece toward the real point d
// beyond the end (t^4) errs by up to 2.7e-5 and 1.7e-2. Over the whole
// piece it would sample the far end poorly.
inline void sinh_piece(double near, double far, double c, double d,
                       double x[12], double w[12])
{
    const double u0 = std::asinh((near - c) / d),
                 u2 = std::asinh((far - c) / d), u1 = 0.5 * (u0 + u2);
    for (int half = 0; half < 2; ++half) {
        const double ua = half ? u1 : u0, ub = half ? u2 : u1;
        for (int i = 0; i < 6; ++i) {
            const double u = ua + (ub - ua) * 0.5 * (GL6_X[i] + 1.0);
            const double e = std::exp(u), ie = 1.0 / e;
            x[6 * half + i] = c + d * 0.5 * (e - ie);
            w[6 * half + i] =
                std::abs(ub - ua) * 0.25 * GL6_W[i] * d * (e + ie);
        }
    }
}

// The plain 6-point Gauss-Legendre rule on [lo, hi].
inline void plain_piece(double lo, double hi, double x[6], double w[6])
{
    for (int i = 0; i < 6; ++i) {
        x[i] = lo + (hi - lo) * 0.5 * (GL6_X[i] + 1.0);
        w[i] = (hi - lo) * 0.5 * GL6_W[i];
    }
}

// The most nodes endpoint_rule returns.
constexpr int MAX_RULE_NODES = 36;

// The 6-point Gauss-Legendre rule on [a, b], graded toward the singular
// point s_a + i d_a at or beyond a when k_a > 0 (and likewise k_b, s_b + i
// d_b at or beyond b). A conjugate pair (d_a > 0) takes sinh_piece on the
// first GRADED_SHARE of the segment and the plain rule on the rest. A real
// point takes graded_piece of power k_a: with share < 1 on the first share
// of the segment and the plain rule on the rest, with share >= 1 over the
// whole segment (each half if both ends are singular, the pairs' too).
// Returns the number of nodes, 6 to 36.
inline int endpoint_rule(double a, double b, int k_a, int k_b,
                         double x[MAX_RULE_NODES],
                         double w[MAX_RULE_NODES], double s_a,
                         double s_b, double share = GRADED_SHARE,
                         double d_a = 0.0, double d_b = 0.0)
{
    if (share >= 1.0 && (k_a > 0 || k_b > 0)) {
        // the piece from `near` to `far` graded toward s + i d, at x + n
        auto graded = [&](double near, double far, double s, double d,
                          int k, int n) {
            if (d == 0.0) {
                graded_piece(near, far, s, k, x + n, w + n);
                return n + 6;
            }
            const double mid = near + GRADED_SHARE * (far - near);
            sinh_piece(near, mid, s, d, x + n, w + n);
            plain_piece(std::min(mid, far), std::max(mid, far),
                        x + n + 12, w + n + 12);
            return n + 18;
        };
        if (k_a > 0 && k_b > 0) {
            const double m = 0.5 * (a + b);
            return graded(b, m, s_b, d_b, k_b,
                          graded(a, m, s_a, d_a, k_a, 0));
        }
        return k_a > 0 ? graded(a, b, s_a, d_a, k_a, 0)
                       : graded(b, a, s_b, d_b, k_b, 0);
    }
    const double h = b - a;
    double lo = a, hi = b;
    int n = 0;
    if (k_a > 0) {
        lo = a + share * h;
        if (d_a > 0.0) {
            sinh_piece(a, lo, s_a, d_a, x, w);
            n += 12;
        }
        else {
            graded_piece(a, lo, s_a, k_a, x, w);
            n += 6;
        }
    }
    if (k_b > 0) {
        hi = b - share * h;
        if (d_b > 0.0) {
            sinh_piece(b, hi, s_b, d_b, x + n, w + n);
            n += 12;
        }
        else {
            graded_piece(b, hi, s_b, k_b, x + n, w + n);
            n += 6;
        }
    }
    plain_piece(lo, hi, x + n, w + n);
    return n + 6;
}

inline int endpoint_rule(double a, double b, int k_a, int k_b,
                         double x[MAX_RULE_NODES],
                         double w[MAX_RULE_NODES])
{
    return endpoint_rule(a, b, k_a, k_b, x, w, a, b);
}

// Sorted, deduplicated breakpoints of [lo,hi] (endpoints included).
inline void finish_breakpoints(std::vector<double>& bp, double lo,
                               double hi)
{
    bp.push_back(lo);
    bp.push_back(hi);
    std::sort(bp.begin(), bp.end());
    std::size_t m = 1;
    for (std::size_t i = 1; i < bp.size(); ++i)
        if (bp[i] - bp[m - 1] > 1e-12 * (1.0 + std::abs(hi - lo)))
            bp[m++] = bp[i];
    bp.resize(m);
    bp.back() = hi;
}

// Smallest Bernstein coefficient of p on the box, divided by the largest in
// magnitude: > 0 certifies p > 0 throughout the box.
inline double bernstein_margin(const Poly3& p, const double lo[3],
                               const double hi[3])
{
    const std::vector<double> b = p.restricted(lo, hi).bernstein();
    double bmin = b[0], bmax = 0.0;
    for (double v : b) {
        bmin = std::min(bmin, v);
        bmax = std::max(bmax, std::abs(v));
    }
    return bmax > 0.0 ? bmin / bmax : -1.0;
}

// A margin certifies only when positive beyond rounding, and an axis beats
// another only by more than rounding: a polynomial that vanishes on part
// of the box (where bands touch) has its smallest Bernstein coefficients
// at the level of rounding, of either sign, and a symmetry of the data
// ties the margins of two axes.
inline constexpr double MARGIN_TOL = 1e-9;

inline bool certifies(double margin)
{
    return margin > MARGIN_TOL;
}

inline bool beats(double margin, double best)
{
    return margin > best + MARGIN_TOL;
}

} // namespace line
} // namespace tres_serols
