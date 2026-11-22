// Bicubic patches and their integration (the two-dimensional engine): the
// patch of one band on one grid square, its decomposition into leaves on
// which an axis is certified monotone, and a leaf's N, g and PV integral of
// 1 / (W - patch) at one energy, in patch-local units (the square is
// [0, 1]^2).
#pragma once

#include "line_tools.hpp"
#include "segment_1d.hpp"
#include "tres_serols/bands_2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace tres_serols
{
namespace patch_2d
{

// c[i][j]: the coefficient of x^i y^j, (x, y) in [0, 1]^2.
using Coeffs = std::array<std::array<double, 4>, 4>;

// The bicubic Hermite patch through the corners' values f, derivatives fx,
// fy and mixed derivatives fxy (all in patch-local units), corner (a, b)
// at (x, y) = (a, b): C = A F A^T, F[r][s] with r, s indexing (value at 0,
// value at 1, derivative at 0, derivative at 1) along x and y.
inline Coeffs hermite(const double f[2][2], const double fx[2][2],
                      const double fy[2][2], const double fxy[2][2])
{
    static const double A[4][4] = {
        {1, 0, 0, 0}, {0, 0, 1, 0}, {-3, 3, -2, -1}, {2, -2, 1, 1}};
    double F[4][4];
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            F[a][b] = f[a][b];
            F[a][2 + b] = fy[a][b];
            F[2 + a][b] = fx[a][b];
            F[2 + a][2 + b] = fxy[a][b];
        }
    double AF[4][4] = {};
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k)
            for (int r = 0; r < 4; ++r)
                AF[i][k] += A[i][r] * F[r][k];
    Coeffs c{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                c[i][j] += AF[i][k] * A[j][k];
    return c;
}

// The bicubic patch of band b on square (i0, j0) (the one with node (i0,
// j0) as its lowest corner), in square-local units: derivatives scaled by
// the spacings, mixed derivatives by symmetrized periodic central
// differences of the gradients.
inline Coeffs square_patch(const BandGrid2D& bands, Index b, Index i0,
                           Index j0)
{
    const Index na = bands.n_a(), nb = bands.n_b();
    const double ha = 1.0 / double(na), hb = 1.0 / double(nb);
    auto wrap = [](Index i, Index n) { return ((i % n) + n) % n; };
    auto mixed = [&](Index i, Index j) {
        const double dxy = (bands.gradient(b, i, wrap(j + 1, nb), 0) -
                            bands.gradient(b, i, wrap(j - 1, nb), 0)) /
                           (2.0 * hb);
        const double dyx = (bands.gradient(b, wrap(i + 1, na), j, 1) -
                            bands.gradient(b, wrap(i - 1, na), j, 1)) /
                           (2.0 * ha);
        return 0.5 * (dxy + dyx);
    };
    double f[2][2], fx[2][2], fy[2][2], fxy[2][2];
    for (int a = 0; a < 2; ++a)
        for (int c = 0; c < 2; ++c) {
            const Index i = wrap(i0 + a, na), j = wrap(j0 + c, nb);
            f[a][c] = bands.value(b, i, j);
            fx[a][c] = ha * bands.gradient(b, i, j, 0);
            fy[a][c] = hb * bands.gradient(b, i, j, 1);
            fxy[a][c] = ha * hb * mixed(i, j);
        }
    return hermite(f, fx, fy, fxy);
}

// The patch's value at (x, y) in its own coordinates.
inline double value(const Coeffs& c, double x, double y)
{
    double v = 0.0;
    for (int i = 3; i >= 0; --i) {
        double row = 0.0;
        for (int j = 3; j >= 0; --j)
            row = row * y + c[i][j];
        v = v * x + row;
    }
    return v;
}

// The cubic p(x0 + L s) in s, from p's coefficients a.
inline void restrict_1d(const double a[4], double x0, double L,
                        double b[4])
{
    // binomial expansion of (x0 + L s)^i
    for (int k = 0; k < 4; ++k)
        b[k] = 0.0;
    for (int i = 0; i < 4; ++i) {
        double binom = 1.0; // C(i, k)
        for (int k = 0; k <= i; ++k) {
            b[k] += a[i] * binom * std::pow(x0, i - k) * std::pow(L, k);
            binom = binom * (i - k) / (k + 1);
        }
    }
}

// The patch restricted to [x0, x0 + Lx] x [y0, y0 + Ly], in (s, t) in
// [0, 1]^2.
inline Coeffs restrict_2d(const Coeffs& c, double x0, double Lx,
                          double y0, double Ly)
{
    Coeffs r{};
    for (int j = 0; j < 4; ++j) { // along x for each power of y
        double a[4] = {c[0][j], c[1][j], c[2][j], c[3][j]}, b[4];
        restrict_1d(a, x0, Lx, b);
        for (int i = 0; i < 4; ++i)
            r[i][j] = b[i];
    }
    for (int i = 0; i < 4; ++i) { // along y for each power of s
        double a[4] = {r[i][0], r[i][1], r[i][2], r[i][3]}, b[4];
        restrict_1d(a, y0, Ly, b);
        for (int j = 0; j < 4; ++j)
            r[i][j] = b[j];
    }
    return r;
}

// Power basis to Bernstein coefficients on [0, 1] along one dimension
// (degree m): b_j = sum_{i <= j} C(j, i) / C(m, i) a_i.
inline void to_bernstein(const double* a, int m, double* b)
{
    for (int j = 0; j <= m; ++j) {
        double s = 0.0, cj = 1.0, cm = 1.0;
        for (int i = 0; i <= j; ++i) {
            s += cj / cm * a[i];
            cj = cj * (j - i) / (i + 1);
            cm = cm * (m - i) / (i + 1);
        }
        b[j] = s;
    }
}

// Bernstein coefficients of the polynomial p[i][j] (degrees mx, my <= 3) on
// [0, 1]^2, flattened.
inline std::vector<double> bernstein_2d(const double p[4][4], int mx,
                                        int my)
{
    double tmp[4][4];
    for (int j = 0; j <= my; ++j) {
        double a[4], b[4];
        for (int i = 0; i <= mx; ++i)
            a[i] = p[i][j];
        to_bernstein(a, mx, b);
        for (int i = 0; i <= mx; ++i)
            tmp[i][j] = b[i];
    }
    std::vector<double> out;
    for (int i = 0; i <= mx; ++i) {
        double b[4];
        to_bernstein(tmp[i], my, b);
        for (int j = 0; j <= my; ++j)
            out.push_back(b[j]);
    }
    return out;
}

// The range of the restricted patch r on its rectangle (Bernstein bounds).
inline std::array<double, 2> range(const Coeffs& r)
{
    double p[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            p[i][j] = r[i][j];
    const std::vector<double> b = bernstein_2d(p, 3, 3);
    const auto [lo, hi] = std::minmax_element(b.begin(), b.end());
    return {*lo, *hi};
}

// How firmly the restricted patch r is monotone along `axis` (0: s, 1: t):
// min |b| / max |b| over the Bernstein coefficients of its derivative if
// they all have the same sign, else 0.
inline double monotone_margin(const Coeffs& r, int axis)
{
    double d[4][4] = {};
    if (axis == 0)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j)
                d[i][j] = (i + 1) * r[i + 1][j];
    else
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j)
                d[i][j] = (j + 1) * r[i][j + 1];
    const std::vector<double> b =
        axis == 0 ? bernstein_2d(d, 2, 3) : bernstein_2d(d, 3, 2);
    double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
    bool pos = true, neg = true;
    for (double x : b) {
        pos = pos && x > 0.0;
        neg = neg && x < 0.0;
        lo = std::min(lo, std::abs(x));
        hi = std::max(hi, std::abs(x));
    }
    return (pos || neg) && hi > 0.0 ? lo / hi : 0.0;
}

struct Leaf
{
    double x0, x1, y0, y1;
    int axis;       // the integration axis (0: x, 1: y)
    bool certified; // false: at max_depth, best-effort axis
    // a lower bound, in leaf widths across the axis, on how far beyond a
    // transverse interval's end an isocontour can turn (turning_bound); 0:
    // unknown, every end is checked
    double turning = 0.0;
};

// A lower bound on E_a^2 / (2 |E_aa E_t|) over the restricted patch r
// (along `axis`, across the other; r's own unit coordinates), from the
// Bernstein coefficients of its derivatives: how far, in units of the
// rectangle across the axis, beyond any point of it the isocontour through
// that point can turn by its second-order expansion (turning_beyond). 0
// when E_a can vanish.
inline double turning_bound(const Coeffs& r, int axis)
{
    double da[4][4] = {}, daa[4][4] = {}, dt[4][4] = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            // r[i][j] multiplies s^i t^j; k along the axis, l across
            const int k = axis == 0 ? i : j, l = axis == 0 ? j : i;
            const double v = r[i][j];
            auto at = [&](double (&d)[4][4], int kk,
                          int ll) -> double& {
                return axis == 0 ? d[kk][ll] : d[ll][kk];
            };
            if (k >= 1)
                at(da, k - 1, l) += k * v;
            if (k >= 2)
                at(daa, k - 2, l) += k * (k - 1) * v;
            if (l >= 1)
                at(dt, k, l - 1) += l * v;
        }
    auto bounds = [](const double (&d)[4][4]) {
        const std::vector<double> b = bernstein_2d(d, 3, 3);
        double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
        bool pos = true, neg = true;
        for (double x : b) {
            pos = pos && x > 0.0;
            neg = neg && x < 0.0;
            lo = std::min(lo, std::abs(x));
            hi = std::max(hi, std::abs(x));
        }
        return std::array<double, 2>{pos || neg ? lo : 0.0, hi};
    };
    const double a_min = bounds(da)[0], aa_max = bounds(daa)[1],
                 t_max = bounds(dt)[1];
    if (!(a_min > 0.0))
        return 0.0;
    if (!(aa_max * t_max > 0.0))
        return std::numeric_limits<double>::infinity();
    return a_min * a_min / (2.0 * aa_max * t_max);
}

// The quadtree of leaves of the patch c on [0, 1]^2: a rectangle whose
// patch is certified monotone along an axis is a leaf (the firmer axis);
// otherwise it splits into four, down to max_depth.
inline void decompose(const Coeffs& c, double x0, double x1, double y0,
                      double y1, int depth, int max_depth,
                      std::vector<Leaf>& out)
{
    const Coeffs r = restrict_2d(c, x0, x1 - x0, y0, y1 - y0);
    const double mx = monotone_margin(r, 0), my = monotone_margin(r, 1);
    if (mx > 1e-9 || my > 1e-9) {
        const int axis = mx >= my ? 0 : 1;
        out.push_back(
            {x0, x1, y0, y1, axis, true, turning_bound(r, axis)});
        return;
    }
    if (depth >= max_depth) {
        out.push_back({x0, x1, y0, y1, 0, false});
        return;
    }
    const double xm = 0.5 * (x0 + x1), ym = 0.5 * (y0 + y1);
    decompose(c, x0, xm, y0, ym, depth + 1, max_depth, out);
    decompose(c, xm, x1, y0, ym, depth + 1, max_depth, out);
    decompose(c, x0, xm, ym, y1, depth + 1, max_depth, out);
    decompose(c, xm, x1, ym, y1, depth + 1, max_depth, out);
}

// The cubic in the coordinate along `axis` at the transverse value tau
// (patch-local), restricted to [lo, lo + L].
inline void line_cubic(const Coeffs& c, int axis, double tau, double lo,
                       double L, double B[4])
{
    double a[4];
    for (int k = 0; k < 4; ++k) {
        double s = 0.0;
        for (int m = 3; m >= 0; --m)
            s = s * tau + (axis == 0 ? c[k][m] : c[m][k]);
        a[k] = s;
    }
    restrict_1d(a, lo, L, B);
}

// The smoothstep-substituted 6-point Gauss-Legendre rule on [a, b]: x = a
// + h (3 t^2 - 2 t^3) absorbs the square-root and logarithmic behaviour at
// both ends (where the isocontour meets a face).
inline void smoothstep6(double a, double b, double x[6], double w[6])
{
    const double h = b - a;
    for (int i = 0; i < 6; ++i) {
        const double t = 0.5 * (line::GL6_X[i] + 1.0);
        x[i] = a + h * t * t * (3.0 - 2.0 * t);
        w[i] = 0.5 * line::GL6_W[i] * h * 6.0 * t * (1.0 - t);
    }
}

// The patch's derivative along `axis`, its second derivative along it and
// its derivative across it, at (x, y).
struct AxisDerivatives
{
    double along = 0.0, along2 = 0.0, across = 0.0;
};

inline AxisDerivatives axis_derivatives(const Coeffs& c, int axis,
                                        double x, double y)
{
    const double px[4] = {1.0, x, x * x, x * x * x},
                 py[4] = {1.0, y, y * y, y * y * y};
    // powers along and across the axis
    const double* pal = axis == 0 ? px : py;
    const double* pac = axis == 0 ? py : px;
    AxisDerivatives d;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            // the monomial x^i y^j as (along)^k (across)^l
            const int k = axis == 0 ? i : j, l = axis == 0 ? j : i;
            const double v = c[i][j];
            if (k >= 1)
                d.along += k * v * pal[k - 1] * pac[l];
            if (k >= 2)
                d.along2 += k * (k - 1) * v * pal[k - 2] * pac[l];
            if (l >= 1)
                d.across += l * v * pal[k] * pac[l - 1];
        }
    return d;
}

// Where the isocontour through (along, t) on a line along `axis` turns,
// i.e. reaches dE/d(along) = 0, by the patch's second-order expansion
// there: at t* = t + E_a^2 / (2 E_aa E_t). There the lines' 1 /
// |dE/d(along)| has a square-root singularity. The distance |t* - t| is
// folded into `below` (t* < t) or `above` (t* > t), keeping the smaller.
inline void turning_point(const Coeffs& c, int axis, double along,
                          double t, double& below, double& above)
{
    const AxisDerivatives d = axis == 0
                                  ? axis_derivatives(c, 0, along, t)
                                  : axis_derivatives(c, 1, t, along);
    const double den = 2.0 * d.along2 * d.across;
    if (!(den != 0.0))
        return;
    const double shift = d.along * d.along / den;
    if (shift >= 0.0)
        above = std::min(above, shift);
    if (shift <= 0.0)
        below = std::min(below, -shift);
}

// The same for rays (the Gamma models): the isocontour F(r, t) = 0, F =
// sum_j p_j(t) r^j along a ray labelled by t, through its root (r, t), with
// dp the coefficients' derivatives in t (n coefficients each).
inline void ray_turning_point(const double* p, const double* dp, int n,
                              double r, double& below, double& above)
{
    // r^j, r^(j - 1), r^(j - 2) as j runs
    double fr = 0.0, frr = 0.0, ft = 0.0, r0 = 1.0, r1 = 0.0, r2 = 0.0;
    for (int j = 0; j < n; ++j) {
        ft += dp[j] * r0;
        fr += j * p[j] * r1;
        frr += j * (j - 1) * p[j] * r2;
        r2 = j == 0 ? 0.0 : (j == 1 ? 1.0 : r2 * r);
        r1 = j == 0 ? 1.0 : r1 * r;
        r0 *= r;
    }
    const double den = 2.0 * frr * ft;
    if (!(den != 0.0))
        return;
    const double shift = fr * fr / den;
    if (shift >= 0.0)
        above = std::min(above, shift);
    if (shift <= 0.0)
        below = std::min(below, -shift);
}

// A transverse interval [t0, t1] of a leaf's lines, with how far below t0
// and above t1 the isocontour turns (turning_point; infinity: not near).
struct Interval
{
    double t0, t1;
    double below = std::numeric_limits<double>::infinity(),
           above = std::numeric_limits<double>::infinity();
};

// The most nodes transverse_rule returns.
constexpr int MAX_TRANSVERSE_NODES = 12;

// The transverse rule of a leaf's lines on the interval: the smoothstep
// rule, unless the isocontour turns just beyond an end (between 1e-13 and
// 2 times the interval's length), where the lines' integrand 1 /
// |dE/d(along)| has a square-root singularity just outside the interval,
// which the smoothstep cannot resolve and no subdivision of the leaf
// removes. Then the half next to each such end takes the 6-point rule
// graded (power 2) towards that turning point, and the half next to an end
// without one the plain rule (an end where the isocontour turns exactly is
// graded towards the end itself). Returns the number of nodes (6 or 12);
// the weights include the interval's length.
inline int transverse_rule(const Interval& iv,
                           double x[MAX_TRANSVERSE_NODES],
                           double w[MAX_TRANSVERSE_NODES])
{
    const double h = iv.t1 - iv.t0;
    const double d0 = iv.below / h, d1 = iv.above / h;
    auto near_miss = [](double d) { return d > 1e-13 && d < 2.0; };
    if (!near_miss(d0) && !near_miss(d1)) {
        smoothstep6(iv.t0, iv.t1, x, w);
        return 6;
    }
    const double m = 0.5 * (iv.t0 + iv.t1);
    auto half = [&](double end, double d, double sign, double* xh,
                    double* wh) {
        if (d < 2.0)
            line::graded_piece(end, m,
                               end + sign * (d > 1e-13 ? d * h : 0.0),
                               2, xh, wh);
        else
            line::plain_piece(std::min(end, m), std::max(end, m), xh,
                              wh);
    };
    half(iv.t0, d0, -1.0, x, w);
    half(iv.t1, d1, 1.0, x + 6, w + 6);
    return 12;
}

// The Re G refinement's default tolerance per unit (patch-local) area and
// its maximum number of bisections (on the square lattice, tighter values
// change Re G by less than its interpolation error at 32 x 32 nodes).
constexpr double RE_TOL = 1e-6;
// The DOS path's tolerance on g across a leaf's lines, per unit width.
constexpr double G_TOL = 1e-6;
constexpr int MAX_REFINE = 6;

struct Sums
{
    double n = 0.0, g = 0.0, re = 0.0;
};

// The lines along `axis` (over [lo_a, lo_a + L_a]) integrated across the
// interval by transverse_rule.
inline Sums across(const Coeffs& c, int axis, double lo_a, double L_a,
                   const Interval& iv, double W, bool want_re_g)
{
    Sums s;
    double xs[MAX_TRANSVERSE_NODES], ws[MAX_TRANSVERSE_NODES];
    const int nq = transverse_rule(iv, xs, ws);
    for (int q = 0; q < nq; ++q) {
        double B[4];
        line_cubic(c, axis, xs[q], lo_a, L_a, B);
        cubic_line::FarLine far(B, 0.0, 1.0);
        double sn, sg, sr;
        segment_1d::integrals(B, W, want_re_g, far, sn, sg, sr);
        s.n += ws[q] * L_a * sn;
        s.g += ws[q] * L_a * sg;
        s.re += ws[q] * L_a * sr;
    }
    return s;
}

// Re G across the interval is integrable but can be nearly singular
// (log-like where the isocontour passes just outside the leaf, or meets a
// face at a cut), so the rule is refined by bisection until the halves
// agree with the whole; the halves keep the interval's turning points at
// its own ends (a midpoint has none). The final intervals are appended to
// `intervals` if given (the projected paths integrate their weights on
// the same ones).
inline Sums across_adaptive(const Coeffs& c, int axis, double lo_a,
                            double L_a, const Interval& iv, double W,
                            const Sums& whole, double tol, int depth,
                            std::vector<Interval>* intervals = nullptr)
{
    const double tm = 0.5 * (iv.t0 + iv.t1);
    const Interval lo{iv.t0, tm, iv.below},
        hi{tm, iv.t1, Interval{}.below, iv.above};
    const Sums l = across(c, axis, lo_a, L_a, lo, W, true),
               r = across(c, axis, lo_a, L_a, hi, W, true);
    const Sums s{l.n + r.n, l.g + r.g, l.re + r.re};
    if (depth <= 0 || std::abs(s.re - whole.re) <= tol) {
        if (intervals) {
            intervals->push_back(lo);
            intervals->push_back(hi);
        }
        return s;
    }
    const Sums a = across_adaptive(c, axis, lo_a, L_a, lo, W, l,
                                   0.5 * tol, depth - 1, intervals),
               b = across_adaptive(c, axis, lo_a, L_a, hi, W, r,
                                   0.5 * tol, depth - 1, intervals);
    return {a.n + b.n, a.g + b.g, a.re + b.re};
}

// As across_adaptive, for the DOS path: N and g alone, bisected until g
// (which a saddle inside the square makes steep across the lines, a log
// or a square root) agrees with the coarser estimate to tol.
inline Sums across_adaptive_g(
    const Coeffs& c, int axis, double lo_a, double L_a,
    const Interval& iv, double W, const Sums& whole, double tol,
    int depth, std::vector<Interval>* intervals = nullptr)
{
    const double tm = 0.5 * (iv.t0 + iv.t1);
    const Interval lo{iv.t0, tm, iv.below},
        hi{tm, iv.t1, Interval{}.below, iv.above};
    const Sums l = across(c, axis, lo_a, L_a, lo, W, false),
               r = across(c, axis, lo_a, L_a, hi, W, false);
    const Sums s{l.n + r.n, l.g + r.g, 0.0};
    if (depth <= 0 || std::abs(s.g - whole.g) <= tol) {
        if (intervals) {
            intervals->push_back(lo);
            intervals->push_back(hi);
        }
        return s;
    }
    const Sums a = across_adaptive_g(c, axis, lo_a, L_a, lo, W, l,
                                     0.5 * tol, depth - 1, intervals),
               b = across_adaptive_g(c, axis, lo_a, L_a, hi, W, r,
                                     0.5 * tol, depth - 1, intervals);
    return {a.n + b.n, a.g + b.g, 0.0};
}

// The leaf's line axis and extent along it, and its transverse intervals:
// between its ends and where the isocontour W meets its two faces across
// the axis, each with the isocontour's turning points just beyond its ends
// (where the leaf's turning bound does not rule them out).
struct LeafLines
{
    int axis;
    double lo_a, L_a, lo_t, hi_t;
    std::vector<Interval> intervals;
};

inline LeafLines leaf_lines(const Coeffs& c, const Leaf& leaf, double W)
{
    LeafLines out;
    const int a = out.axis = leaf.axis;
    out.lo_a = a == 0 ? leaf.x0 : leaf.y0;
    out.L_a = (a == 0 ? leaf.x1 : leaf.y1) - out.lo_a;
    out.lo_t = a == 0 ? leaf.y0 : leaf.x0;
    out.hi_t = a == 0 ? leaf.y1 : leaf.x1;
    // the cuts, each with the face it lies on (NaN: an end of the leaf)
    const double none = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::array<double, 2>> cuts{{out.lo_t, none},
                                            {out.hi_t, none}};
    for (double face : {out.lo_a, out.lo_a + out.L_a}) {
        // the cubic in the transverse coordinate on this face
        double B[4];
        line_cubic(c, 1 - a, face, out.lo_t, out.hi_t - out.lo_t, B);
        std::complex<double> z[3];
        const int nz = segment_1d::roots(B, W, z);
        double x[3];
        const int nx = segment_1d::crossings(z, nz, x);
        for (int k = 0; k < nx; ++k)
            if (x[k] > 1e-12 && x[k] < 1.0 - 1e-12)
                cuts.push_back(
                    {out.lo_t + (out.hi_t - out.lo_t) * x[k], face});
    }
    std::sort(cuts.begin(), cuts.end(),
              [](const auto& p, const auto& q) { return p[0] < q[0]; });
    // the turning points beyond each cut, unless the bound rules them out
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> below(cuts.size(), inf),
        above(cuts.size(), inf);
    if (!(leaf.turning >= 2.0))
        for (std::size_t k = 0; k < cuts.size(); ++k) {
            const double t = cuts[k][0];
            if (!std::isnan(cuts[k][1])) {
                // a face crossing: its point is known
                turning_point(c, a, cuts[k][1], t, below[k], above[k]);
                continue;
            }
            // an end of the leaf: the lines' roots there
            double B[4];
            line_cubic(c, a, t, out.lo_a, out.L_a, B);
            std::complex<double> z[3];
            const int nz = segment_1d::roots(B, W, z);
            for (int r = 0; r < nz; ++r)
                if (std::abs(z[r].imag()) < 1e-9 &&
                    z[r].real() >= 0.0 && z[r].real() <= 1.0)
                    turning_point(c, a,
                                  out.lo_a + out.L_a * z[r].real(), t,
                                  below[k], above[k]);
        }
    for (std::size_t k = 0; k + 1 < cuts.size(); ++k)
        if (cuts[k + 1][0] - cuts[k][0] > 0.0)
            out.intervals.push_back(
                {cuts[k][0], cuts[k + 1][0], below[k], above[k + 1]});
    return out;
}

// The transverse intervals on which leaf_integrals evaluates its rule at
// W (refined as for Re G with want_re_g, as for g without).
inline std::vector<Interval> leaf_intervals(const Coeffs& c,
                                            const LeafLines& ll,
                                            double W, bool want_re_g,
                                            double re_tol = RE_TOL)
{
    std::vector<Interval> out;
    for (const Interval& iv : ll.intervals) {
        const Sums s =
            across(c, ll.axis, ll.lo_a, ll.L_a, iv, W, want_re_g);
        if (want_re_g)
            across_adaptive(c, ll.axis, ll.lo_a, ll.L_a, iv, W, s,
                            re_tol * (iv.t1 - iv.t0) * ll.L_a,
                            MAX_REFINE, &out);
        else
            across_adaptive_g(c, ll.axis, ll.lo_a, ll.L_a, iv, W, s,
                              G_TOL * (iv.t1 - iv.t0) * ll.L_a,
                              MAX_REFINE, &out);
    }
    return out;
}

// The leaf's N (area below W), g (int delta(W - patch)) and, with
// want_re_g, PV int 1 / (W - patch), in patch-local units: lines along the
// leaf's axis (exact, cubic roots), Gauss-Legendre across, split where the
// isocontour meets the leaf's two faces across the axis; `re_tol` is the
// tolerance of the Re G refinement per unit area (in patch-local units,
// where Re G is of the order of the patch's area over the bandwidth).
inline void leaf_integrals(const Coeffs& c, const Leaf& leaf, double W,
                           bool want_re_g, double& n, double& g,
                           double& re, double re_tol = RE_TOL)
{
    n = g = re = 0.0;
    const LeafLines ll = leaf_lines(c, leaf, W);
    const int a = ll.axis;
    for (const Interval& iv : ll.intervals) {
        Sums s = across(c, a, ll.lo_a, ll.L_a, iv, W, want_re_g);
        if (want_re_g)
            s = across_adaptive(c, a, ll.lo_a, ll.L_a, iv, W, s,
                                re_tol * (iv.t1 - iv.t0) * ll.L_a,
                                MAX_REFINE);
        else
            s = across_adaptive_g(c, a, ll.lo_a, ll.L_a, iv, W, s,
                                  G_TOL * (iv.t1 - iv.t0) * ll.L_a,
                                  MAX_REFINE);
        n += s.n;
        g += s.g;
        re += s.re;
    }
}

// The quadrature points of delta(W - patch) on the leaf, those of the g of
// leaf_integrals (DOS path): emit(x, y, weight) for each root of a line
// (patch-local coordinates) at each node of the transverse rule, with
// weight the node's weight times L_a / |dA/ds|, so that
//   int_leaf f(x, y) delta(W - patch) dx dy = sum weight f(x, y)
// for smooth f, and the weights add up to leaf_integrals' g.
template<class Emit>
inline void leaf_points(const Coeffs& c, const Leaf& leaf, double W,
                        Emit&& emit)
{
    const LeafLines ll = leaf_lines(c, leaf, W);
    const int a = ll.axis;
    for (const Interval& iv : leaf_intervals(c, ll, W, false)) {
        double ts[MAX_TRANSVERSE_NODES], ws[MAX_TRANSVERSE_NODES];
        const int nq = transverse_rule(iv, ts, ws);
        for (int q = 0; q < nq; ++q) {
            double A[4];
            line_cubic(c, a, ts[q], ll.lo_a, ll.L_a, A);
            std::complex<double> z[3];
            const int nz = segment_1d::roots(A, W, z);
            double s[3];
            const int ns = segment_1d::crossings(z, nz, s);
            for (int r = 0; r < ns; ++r) {
                const double d = std::abs(A[1] + 2.0 * A[2] * s[r] +
                                          3.0 * A[3] * s[r] * s[r]);
                if (!(d > 0.0))
                    continue;
                const double along = ll.lo_a + ll.L_a * s[r];
                const double weight = ws[q] * ll.L_a / d;
                if (a == 0)
                    emit(along, ts[q], weight);
                else
                    emit(ts[q], along, weight);
            }
        }
    }
}

// The leaves of the patch c (decompose, to max_depth) and their ranges.
struct SquareLeaves
{
    std::vector<Leaf> leaves;
    std::vector<std::array<double, 2>> ranges;
};

inline SquareLeaves square_leaves(const Coeffs& c, int max_depth)
{
    SquareLeaves out;
    decompose(c, 0.0, 1.0, 0.0, 1.0, 0, max_depth, out.leaves);
    for (const Leaf& l : out.leaves)
        out.ranges.push_back(range(
            restrict_2d(c, l.x0, l.x1 - l.x0, l.y0, l.y1 - l.y0)));
    return out;
}

// The quadrature points of delta(W[w] - patch) on the whole square, for
// each of the n_e energies W: emit(w, x, y, weight) as leaf_points, on the
// leaves whose range contains W[w].
template<class Emit>
inline void square_points(const Coeffs& c, const SquareLeaves& sl,
                          const double* W, std::size_t n_e, Emit&& emit)
{
    for (std::size_t w = 0; w < n_e; ++w)
        for (std::size_t k = 0; k < sl.leaves.size(); ++k) {
            if (W[w] < sl.ranges[k][0] || W[w] > sl.ranges[k][1])
                continue;
            leaf_points(c, sl.leaves[k], W[w],
                        [&](double x, double y, double weight) {
                            emit(w, x, y, weight);
                        });
        }
}

} // namespace patch_2d
} // namespace tres_serols
