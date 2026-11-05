// Helpers shared by the block quadratures (pair_quadrature.cpp for 2x2
// blocks, block3_quadrature.cpp for 3x3 blocks): restricting tricubic
// patches to lines, evaluating and root-finding the resulting univariate
// polynomials, splitting intervals at breakpoints, Gauss-Legendre nodes, and
// the Bernstein sign test used for certification.
#pragma once

#include "poly3.hpp"
#include "poly_roots.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace tres_serols
{
namespace line
{

using C = std::complex<double>;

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
// (nodes by Newton's method on P_n; weights 1 / ((1 - x^2) P_n'(x)^2) for
// x in [-1, 1]), for the far-line rule.
constexpr int N_GAUSS_RULES = 11;
constexpr int GAUSS_RULE_SIZES[N_GAUSS_RULES] = {4,  6,  8,  12, 16, 24,
                                                 32, 48, 64, 96, 128};
struct GaussRule01
{
    std::vector<double> x, w;
};
inline const GaussRule01& gauss_rule01(int r)
{
    static const std::array<GaussRule01, N_GAUSS_RULES> rules = [] {
        std::array<GaussRule01, N_GAUSS_RULES> out;
        for (int r = 0; r < N_GAUSS_RULES; ++r) {
            const int n = GAUSS_RULE_SIZES[r];
            out[r].x.resize(n);
            out[r].w.resize(n);
            for (int i = 0; i < n; ++i) {
                double x = std::cos(M_PI * (i + 0.75) / (n + 0.5)),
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
    double lo = 1e300, hi = -1e300;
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

// Accumulates elapsed seconds into a counter (no-op without one).
class Lap
{
public:
    using Clock = std::chrono::steady_clock;
    explicit Lap(bool on)
        : on_(on), t_(on ? Clock::now() : Clock::time_point{})
    {
    }
    void to(double* counter)
    {
        if (!on_)
            return;
        const auto t = Clock::now();
        *counter += std::chrono::duration<double>(t - t_).count();
        t_ = t;
    }

private:
    bool on_;
    Clock::time_point t_;
};

inline void gauss_legendre_interval(double lo, double hi, double x[6],
                                    double w[6])
{
    const double c1 = 0.5 * (hi - lo), c2 = 0.5 * (hi + lo);
    for (int i = 0; i < 6; ++i) {
        x[i] = c1 * GL6_X[i] + c2;
        w[i] = c1 * GL6_W[i];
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

inline C eval_complex(const double* a, int n, C z)
{
    C r = a[n];
    for (int i = n - 1; i >= 0; --i)
        r = r * z + a[i];
    return r;
}

// Roots of a degree-D polynomial, warm-started from (and updating) the
// previous call's roots.
template<int D> struct RootCache
{
    C z[D];
    int n = 0;
};

template<int D> int roots_of(const double P[D + 1], RootCache<D>& cache)
{
    cache.n = poly_roots(P, D, cache.z, 1e-13, cache.n);
    return cache.n;
}

inline bool is_real(C z)
{
    return std::abs(z.imag()) <= REAL_TOL * (1.0 + std::abs(z.real()));
}

// Conjugate pairs among the n roots of a real polynomial: partner[i] = j if
// z_i and z_j are a clearly complex conjugate pair, -1 otherwise (roots
// numerically real, or no matching partner: then every root is left
// unpaired, and callers treat each on its own).
template<int D> std::array<int, D> conjugate_pairs(const C* z, int n)
{
    std::array<int, D> partner;
    partner.fill(-1);
    for (int i = 0; i < n; ++i) {
        if (is_real(z[i]) || z[i].imag() < 0.0)
            continue;
        const C target = std::conj(z[i]);
        int best = -1;
        double best_d = 1e-8 * (1.0 + std::abs(z[i]));
        for (int j = 0; j < n; ++j) {
            if (j == i || partner[j] >= 0 || is_real(z[j]))
                continue;
            const double d = std::abs(z[j] - target);
            if (d <= best_d) {
                best_d = d;
                best = j;
            }
        }
        if (best < 0) {
            partner.fill(-1);
            return partner;
        }
        partner[i] = best;
        partner[best] = i;
    }
    // every clearly complex root must be paired
    for (int i = 0; i < n; ++i)
        if (!is_real(z[i]) && partner[i] < 0) {
            partner.fill(-1);
            return partner;
        }
    return partner;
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

// The 6-point Gauss-Legendre rule on [a, b], with the substitution x = a +
// h t^2 (h = b - a; x = b - h t^2 at b) at an end that is singular. It
// turns a square-root or logarithmic behaviour at that end into a smooth or
// mild integrand (t ln t), while the other end keeps the plain rule, and
// it only doubles a polynomial's degree: six points stay exact up to
// degree 5. The smoothstep, at both ends whatever they are, triples it.
// With both ends singular, each half separately. Returns the number of
// nodes, 6 or 12.
inline int endpoint_rule(double a, double b, bool sing_a, bool sing_b,
                         double x[12], double w[12])
{
    if (sing_a && sing_b) {
        const double m = 0.5 * (a + b);
        endpoint_rule(a, m, true, false, x, w);
        endpoint_rule(m, b, false, true, x + 6, w + 6);
        return 12;
    }
    const double h = b - a;
    for (int i = 0; i < 6; ++i) {
        const double t = 0.5 * (GL6_X[i] + 1.0), wt = 0.5 * GL6_W[i];
        if (sing_a || sing_b) {
            x[i] = sing_a ? a + h * t * t : b - h * t * t;
            w[i] = 2.0 * h * t * wt;
        }
        else {
            x[i] = a + h * t;
            w[i] = h * wt;
        }
    }
    return 6;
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

} // namespace line
} // namespace tres_serols
