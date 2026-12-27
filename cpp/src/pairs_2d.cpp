#include "pairs_2d.hpp"

#include "blocks.hpp"
#include "phase_moments.hpp"
#include "sectors_2d.hpp"
#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <limits>

using boost::math::double_constants::pi;

namespace tres_serols::pairs2d
{

namespace
{

Index wrap(Index i, Index n)
{
    return ((i % n) + n) % n;
}

// The pair's eigenvectors (n x 2) and values at node (i, j), periodic.
blocks::Vectors<2> vectors(const PhononGrid2D& grid, Index b, Index i,
                           Index j)
{
    const Index na = grid.bands.n_a(), nb = grid.bands.n_b(),
                n = grid.bands.n_bands();
    const auto& U = *grid.eigenvectors;
    blocks::Vectors<2> out(n, 2);
    for (Index a = 0; a < n; ++a)
        for (int c = 0; c < 2; ++c)
            out(a, c) = U(wrap(i, na), wrap(j, nb), a, b + c);
    return out;
}

blocks::Values<2> values(const PhononGrid2D& grid, Index b, Index i,
                         Index j)
{
    const Index na = grid.bands.n_a(), nb = grid.bands.n_b();
    blocks::Values<2> out;
    for (int c = 0; c < 2; ++c)
        out[c] = grid.bands.value(b + c, wrap(i, na), wrap(j, nb));
    return out;
}

// S and v from H
std::array<double, 4> components(const Eigen::Matrix2cd& H)
{
    const auto v = blocks::components<2>(H);
    return {(H(0, 0) + H(1, 1)).real(), v[0], v[1], v[2]};
}

// The pair along a line of the square: S(x) and v(x) as cubics on [0, 1]
// (axis 0: x along the first axis at y = tau; axis 1 the other way).
struct LineCubics
{
    double S[4], v[3][4];
};

LineCubics line(const Patch& p, int axis, double tau)
{
    LineCubics out;
    patch_2d::line_cubic(p.S, axis, tau, 0.0, 1.0, out.S);
    for (int k = 0; k < 3; ++k)
        patch_2d::line_cubic(p.v[k], axis, tau, 0.0, 1.0, out.v[k]);
    return out;
}

// det(W - H) = (W - S/2)^2 - |v|^2 / 4 and P_W = 2 W - S along the line
void dets(const LineCubics& l, double W, std::vector<double>& P,
          std::vector<double>& PW)
{
    P.assign(7, 0.0);
    PW.assign(4, 0.0);
    double a[4]; // W - S/2
    for (int k = 0; k < 4; ++k) {
        a[k] = -0.5 * l.S[k];
        PW[k] = -l.S[k];
    }
    a[0] += W;
    PW[0] += 2.0 * W;
    for (int r = 0; r < 4; ++r)
        for (int s = 0; s < 4; ++s) {
            P[r + s] += a[r] * a[s];
            for (int k = 0; k < 3; ++k)
                P[r + s] -= 0.25 * l.v[k][r] * l.v[k][s];
        }
    while (P.size() > 1 && P.back() == 0.0)
        P.pop_back();
}

// The rounding of the pair's energies, (S +- |v|) / 2, against W.
double rounding(const LineCubics& l, double W)
{
    double size = std::abs(W);
    for (int k = 0; k < 4; ++k)
        size += 0.5 * (std::abs(l.S[k]) + std::abs(l.v[0][k]) +
                       std::abs(l.v[1][k]) + std::abs(l.v[2][k]));
    return line::energy_rounding(size);
}

double eval3(const double* c, double x)
{
    return ((c[3] * x + c[2]) * x + c[1]) * x + c[0];
}

// the number of the pair's bands below W at x
int count_below(const LineCubics& l, double x, double W)
{
    const double S = eval3(l.S, x);
    double v2 = 0.0;
    for (int k = 0; k < 3; ++k)
        v2 += std::pow(eval3(l.v[k], x), 2);
    const double r = 0.5 * std::sqrt(v2);
    return int(0.5 * S - r < W) + int(0.5 * S + r < W);
}

// The polynomial c(1 - x)
void reverse(double c[4])
{
    const double b[4] = {eval3(c, 1.0),
                         -(c[1] + 2.0 * c[2] + 3.0 * c[3]),
                         c[2] + 3.0 * c[3], -c[3]};
    std::copy(b, b + 4, c);
}

// The pair along a line of the square at W: its cubics, P, P_W and the roots
// of P, in the coordinate x or, `backwards`, 1 - x, whichever starts at the
// end where the bands are closer to W. Where both touch W on an end, P is as
// small as the square of their distance to it: expanded about the other
// end, rounding would replace it.
struct PairLine
{
    LineCubics l;
    bool backwards;
    std::vector<double> PW;
    phase_moments::BlockRoots roots;

    PairLine(const Patch& p, int axis, double tau, double W)
        : PairLine(line(p, axis, tau), W)
    {
    }

    // x from the line's own coordinate, and back
    double flip(double x) const
    {
        return backwards ? 1.0 - x : x;
    }
    // [lo, hi] in the line's own coordinate
    std::array<double, 2> range(double lo, double hi) const
    {
        return backwards ? std::array<double, 2>{1.0 - hi, 1.0 - lo}
                         : std::array<double, 2>{lo, hi};
    }
    // the crossings from lo to hi, in the line's own coordinate
    std::vector<double> crossings(double lo, double hi) const
    {
        const std::array<double, 2> r = range(lo, hi);
        return phase_moments::crossings(roots, r[0], r[1]);
    }

private:
    PairLine(const LineCubics& l_, double W)
        : l(l_),
          backwards(distance(l_, 1.0, W) < distance(l_, 0.0, W)),
          roots(block(W))
    {
    }

    // how far the pair's bands are from W at x, both of them
    static double distance(const LineCubics& l, double x, double W)
    {
        double d = std::abs(W - 0.5 * eval3(l.S, x));
        for (int k = 0; k < 3; ++k)
            d += 0.5 * std::abs(eval3(l.v[k], x));
        return d;
    }

    // l in the line's own coordinate, PW, and P with its roots
    phase_moments::BlockRoots block(double W)
    {
        if (backwards) {
            reverse(l.S);
            for (int k = 0; k < 3; ++k)
                reverse(l.v[k]);
        }
        std::vector<double> P;
        dets(l, W, P, PW);
        return phase_moments::BlockRoots(
            std::move(P), PW, rounding(l, W),
            backwards ? rational::Ends::half_open_backwards
                      : rational::Ends::half_open);
    }
};

// A piece of a square's rule: lines along `axis` over [s0, s1], at the
// transverse values in [t0, t1] (the square's coordinates), and how far
// below t0 and above t1 the isocontour turns (patch_2d::Interval).
struct Piece
{
    int axis;
    double s0, s1, t0, t1;
    double below = std::numeric_limits<double>::infinity(),
           above = std::numeric_limits<double>::infinity();
};

// value and gradient of the bicubic sum c[i][j] x^i y^j
double bicubic(const patch_2d::Coefficients& c, double x, double y,
               double g[2])
{
    double v = 0.0;
    g[0] = g[1] = 0.0;
    double xi = 1.0;
    for (int i = 0; i < 4; ++i) {
        double yj = 1.0;
        for (int j = 0; j < 4; ++j) {
            v += c[i][j] * xi * yj;
            if (i > 0)
                g[0] += i * c[i][j] * std::pow(x, i - 1) * yj;
            if (j > 0)
                g[1] += j * c[i][j] * xi * std::pow(y, j - 1);
            yj *= y;
        }
        xi *= x;
    }
    return v;
}

// The velocity part of a line's crossings: at each, the point (along `axis`,
// tau across), the weight of g there and the sheet's gradient.
void line_velocity(const Patch& p, int axis, double tau,
                   const PairLine& pl, const std::vector<double>& cross,
                   double t[3])
{
    for (double c : cross) {
        const double d = pl.roots.derivative(c);
        const double pw = phase_moments::eval_real(pl.PW, c);
        if (!(std::abs(d) > std::numeric_limits<double>::min()) ||
            pw == 0.0)
            continue;
        const double weight = std::abs(pw) / std::abs(d);
        const double along = pl.flip(c), x = axis == 0 ? along : tau,
                     y = axis == 0 ? tau : along;
        double gS[2], grad[2];
        bicubic(p.S, x, y, gS);
        grad[0] = gS[0];
        grad[1] = gS[1];
        for (int k = 0; k < 3; ++k) {
            double gv[2];
            const double vk = bicubic(p.v[k], x, y, gv);
            grad[0] += vk * gv[0] / pw;
            grad[1] += vk * gv[1] / pw;
        }
        grad[0] *= 0.5;
        grad[1] *= 0.5;
        t[0] += weight * grad[0] * grad[0];
        t[1] += weight * grad[1] * grad[1];
        t[2] += weight * grad[0] * grad[1];
    }
}

// N, g and PV int Tr (W - H)^-1 along the line at tau over [lo, hi]; with
// want_velocity, the velocity tensor.
Sums line_integrals(const Patch& p, int axis, double tau, double W,
                    bool want_re_g, double lo, double hi,
                    bool want_velocity)
{
    const PairLine pl(p, axis, tau, W);
    const std::vector<double> cross = pl.crossings(lo, hi);
    const std::array<double, 2> own = pl.range(lo, hi);
    Sums s;
    double a = own[0];
    for (std::size_t k = 0; k <= cross.size(); ++k) {
        const double b = k < cross.size() ? cross[k] : own[1];
        if (b > a)
            s.n += count_below(pl.l, 0.5 * (a + b), W) * (b - a);
        a = b;
    }
    for (double c : cross) {
        const double d = pl.roots.derivative(c);
        if (std::abs(d) > std::numeric_limits<double>::min())
            s.g += std::abs(phase_moments::eval_real(pl.PW, c) / d);
    }
    if (want_velocity)
        line_velocity(p, axis, tau, pl, cross, s.t);
    if (want_re_g) {
        phase_moments::CPoly num(pl.PW.begin(), pl.PW.end());
        std::vector<std::complex<double>> dd, vv;
        phase_moments::block_moments(pl.roots, {num}, pl.PW,
                                     PhaseLine(own[0], own[1], 0.0),
                                     true, dd, vv);
        s.re = vv[0].real();
    }
    return s;
}

// --- the leaves ------------------------------------------------------
//
// Along a line, det(W - H) has a root wherever the line meets the
// isocontour; where the line is tangent to it, two roots merge and g has an
// inverse square-root singularity across the lines. As for the per-band
// patches (patch_2d::decompose), the square splits into leaves on which
// det(W - H) is certified monotone along an axis (the Bernstein
// coefficients of its derivative share a sign): each line along that axis
// crosses the isocontour at most once, the tangencies lie on the leaves'
// faces, and so at the ends of the transverse intervals, which their rule
// (patch_2d::transverse_rule) absorbs. A leaf where det(W - H) has a certified sign has
// no crossing at all.

// A polynomial of degrees mx, my <= 6: c[i][j] the coefficient of x^i y^j.
struct Poly2
{
    int mx = 0, my = 0;
    std::array<std::array<double, 7>, 7> c{};
};

Poly2 from_patch(const patch_2d::Coefficients& a)
{
    Poly2 p;
    p.mx = p.my = 3;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            p.c[i][j] = a[i][j];
    return p;
}

Poly2 product(const Poly2& a, const Poly2& b)
{
    Poly2 p;
    p.mx = a.mx + b.mx;
    p.my = a.my + b.my;
    for (int i = 0; i <= a.mx; ++i)
        for (int j = 0; j <= a.my; ++j)
            for (int k = 0; k <= b.mx; ++k)
                for (int l = 0; l <= b.my; ++l)
                    p.c[i + k][j + l] += a.c[i][j] * b.c[k][l];
    return p;
}

// a(x) -> a(x0 + L s), degree m, in place (a Taylor shift, then the scale)
void shift_1d(double* a, int m, double x0, double L)
{
    for (int i = 0; i < m; ++i)
        for (int k = m - 1; k >= i; --k)
            a[k] += x0 * a[k + 1];
    double f = 1.0;
    for (int k = 0; k <= m; ++k) {
        a[k] *= f;
        f *= L;
    }
}

// p on [x0, x0 + Lx] x [y0, y0 + Ly], in that rectangle's unit coordinates
Poly2 restrict_2d(const Poly2& p, double x0, double Lx, double y0,
                  double Ly)
{
    Poly2 r = p;
    for (int j = 0; j <= r.my; ++j) {
        double a[7];
        for (int i = 0; i <= r.mx; ++i)
            a[i] = r.c[i][j];
        shift_1d(a, r.mx, x0, Lx);
        for (int i = 0; i <= r.mx; ++i)
            r.c[i][j] = a[i];
    }
    for (int i = 0; i <= r.mx; ++i)
        shift_1d(r.c[i].data(), r.my, y0, Ly);
    return r;
}

Poly2 derivative(const Poly2& p, int axis)
{
    Poly2 d;
    d.mx = axis == 0 ? std::max(p.mx - 1, 0) : p.mx;
    d.my = axis == 1 ? std::max(p.my - 1, 0) : p.my;
    for (int i = 0; i <= d.mx; ++i)
        for (int j = 0; j <= d.my; ++j)
            d.c[i][j] =
                axis == 0 ? (i < p.mx ? (i + 1) * p.c[i + 1][j] : 0.0)
                          : (j < p.my ? (j + 1) * p.c[i][j + 1] : 0.0);
    return d;
}

// min |b| / max |b| over the Bernstein coefficients of p on [0, 1]^2 if
// they all have one strict sign, else 0
double margin(const Poly2& p)
{
    double tmp[7][7];
    for (int j = 0; j <= p.my; ++j) {
        double a[7], b[7];
        for (int i = 0; i <= p.mx; ++i)
            a[i] = p.c[i][j];
        patch_2d::to_bernstein(a, p.mx, b);
        for (int i = 0; i <= p.mx; ++i)
            tmp[i][j] = b[i];
    }
    double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
    bool pos = true, neg = true;
    for (int i = 0; i <= p.mx; ++i) {
        double b[7];
        patch_2d::to_bernstein(tmp[i], p.my, b);
        for (int j = 0; j <= p.my; ++j) {
            pos = pos && b[j] > 0.0;
            neg = neg && b[j] < 0.0;
            lo = std::min(lo, std::abs(b[j]));
            hi = std::max(hi, std::abs(b[j]));
        }
    }
    return (pos || neg) && hi > 0.0 ? lo / hi : 0.0;
}

// det(W - H) = W^2 - W S + (S^2 - |v|^2) / 4 on the square
Poly2 det_poly(const Patch& p, double W)
{
    const Poly2 S = from_patch(p.S);
    Poly2 out = product(S, S);
    for (int k = 0; k < 3; ++k) {
        const Poly2 v = from_patch(p.v[k]);
        const Poly2 v2 = product(v, v);
        for (int i = 0; i <= 6; ++i)
            for (int j = 0; j <= 6; ++j)
                out.c[i][j] -= v2.c[i][j];
    }
    for (int i = 0; i <= 6; ++i)
        for (int j = 0; j <= 6; ++j)
            out.c[i][j] *= 0.25;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out.c[i][j] -= W * S.c[i][j];
    out.c[0][0] += W * W;
    return out;
}

constexpr int MAX_DEPTH = 6;

struct Leaf
{
    double x0, x1, y0, y1;
    int axis;   // the lines' direction (0: x, 1: y)
    bool empty; // det(W - H) has a certified sign: no crossing
};

void decompose(const Poly2& P, double x0, double x1, double y0,
               double y1, int depth, std::vector<Leaf>& out)
{
    const Poly2 r = restrict_2d(P, x0, x1 - x0, y0, y1 - y0);
    if (margin(r) > 0.0) {
        out.push_back({x0, x1, y0, y1, 0, true});
        return;
    }
    const double mx = margin(derivative(r, 0)),
                 my = margin(derivative(r, 1));
    if (mx > 1e-9 || my > 1e-9) {
        out.push_back({x0, x1, y0, y1, mx >= my ? 0 : 1, false});
        return;
    }
    if (depth >= MAX_DEPTH) {
        // (next to a cone's apex at W close to it): the transverse
        // refinement does what it can
        out.push_back({x0, x1, y0, y1, 0, false});
        return;
    }
    const double xm = 0.5 * (x0 + x1), ym = 0.5 * (y0 + y1);
    decompose(P, x0, xm, y0, ym, depth + 1, out);
    decompose(P, xm, x1, y0, ym, depth + 1, out);
    decompose(P, x0, xm, ym, y1, depth + 1, out);
    decompose(P, xm, x1, ym, y1, depth + 1, out);
}

constexpr double TOL = 1e-7;
constexpr int MAX_REFINE = 10;

// the lines across [t0, t1] by patch_2d::transverse_rule (graded toward
// a turning point of the isocontour just below t0 or above t1)
Sums across(const Patch& p, const Piece& pc, double t0, double t1,
            double below, double above, double W, bool want_re_g,
            bool want_velocity = false)
{
    Sums s;
    double ts[patch_2d::MAX_TRANSVERSE_NODES],
        ws[patch_2d::MAX_TRANSVERSE_NODES];
    const int nq =
        patch_2d::transverse_rule({t0, t1, below, above}, ts, ws);
    for (int q = 0; q < nq; ++q) {
        const Sums r = line_integrals(p, pc.axis, ts[q], W, want_re_g,
                                      pc.s0, pc.s1, want_velocity);
        s.n += ws[q] * r.n;
        s.g += ws[q] * r.g;
        s.re += ws[q] * r.re;
        for (int k = 0; k < 3; ++k)
            s.t[k] += ws[q] * r.t[k];
    }
    return s;
}

Sums sum(const Sums& a, const Sums& b)
{
    Sums s{a.n + b.n, a.g + b.g, a.re + b.re};
    for (int k = 0; k < 3; ++k)
        s.t[k] = a.t[k] + b.t[k];
    return s;
}

// (refined by N, g and Re G only: the velocity tensor rides on the same
// points as g; the halves keep the turning points at the interval's own
// ends, a midpoint has none)
Sums across_adaptive(const Patch& p, const Piece& pc, double t0,
                     double t1, double below, double above, double W,
                     bool want_re_g, const Sums& whole, int depth,
                     std::vector<Piece>* pieces,
                     bool want_velocity = false)
{
    const double tm = 0.5 * (t0 + t1),
                 none = std::numeric_limits<double>::infinity();
    const Sums l = across(p, pc, t0, tm, below, none, W, want_re_g,
                          want_velocity),
               r = across(p, pc, tm, t1, none, above, W, want_re_g,
                          want_velocity);
    const Sums s = sum(l, r);
    auto close = [](double a, double b) {
        return std::abs(a - b) <=
               TOL * std::max(std::abs(a), std::abs(b)) + 1e-14;
    };
    if (depth <= 0 || (close(s.n, whole.n) && close(s.g, whole.g) &&
                       (!want_re_g || close(s.re, whole.re)))) {
        if (pieces) {
            pieces->push_back(
                {pc.axis, pc.s0, pc.s1, t0, tm, below, none});
            pieces->push_back(
                {pc.axis, pc.s0, pc.s1, tm, t1, none, above});
        }
        return s;
    }
    const Sums a = across_adaptive(p, pc, t0, tm, below, none, W,
                                   want_re_g, l, depth - 1, pieces,
                                   want_velocity),
               b = across_adaptive(p, pc, tm, t1, none, above, W,
                                   want_re_g, r, depth - 1, pieces,
                                   want_velocity);
    return sum(a, b);
}

double eval(const Poly2& p, double x, double y)
{
    double s = 0.0;
    for (int i = p.mx; i >= 0; --i) {
        double t = 0.0;
        for (int j = p.my; j >= 0; --j)
            t = t * y + p.c[i][j];
        s = s * x + t;
    }
    return s;
}

// The isocontour det(W - H) = 0 through (along, t) on a line along `axis`
// turns where d det / d(along) = 0, by its second-order expansion at t* = t
// + D_a^2 / (2 D_aa D_t) (patch_2d::turning_point, for D = det(W - H)):
// |t* - t| folded into below or above.
struct DetDerivatives
{
    Poly2 a, aa, t;
};

void turning_point(const DetDerivatives& d, int axis, double along,
                   double t, double& below, double& above)
{
    const double x = axis == 0 ? along : t, y = axis == 0 ? t : along;
    const double den = 2.0 * eval(d.aa, x, y) * eval(d.t, x, y);
    if (!(den != 0.0))
        return;
    const double da = eval(d.a, x, y), shift = da * da / den;
    if (shift >= 0.0)
        above = std::min(above, shift);
    if (shift <= 0.0)
        below = std::min(below, -shift);
}

// The square's integrals and (if given) the pieces of its rule: per leaf,
// lines along its axis, cut across where the isocontour meets the leaf's
// faces at the lines' ends.
Sums integrate(const Patch& p, double W, bool want_re_g,
               std::vector<Piece>* pieces, bool want_velocity = false)
{
    std::vector<Leaf> leaves;
    const Poly2 D = det_poly(p, W);
    decompose(D, 0.0, 1.0, 0.0, 1.0, 0, leaves);
    // D's derivatives along and across each axis
    const DetDerivatives dd[2] = {
        {derivative(D, 0), derivative(derivative(D, 0), 0),
         derivative(D, 1)},
        {derivative(D, 1), derivative(derivative(D, 1), 1),
         derivative(D, 0)}};
    const double inf = std::numeric_limits<double>::infinity(),
                 none = std::numeric_limits<double>::quiet_NaN();
    Sums out;
    for (const Leaf& leaf : leaves) {
        const int a = leaf.axis;
        const Piece pc{
            a, a == 0 ? leaf.x0 : leaf.y0, a == 0 ? leaf.x1 : leaf.y1,
            a == 0 ? leaf.y0 : leaf.x0, a == 0 ? leaf.y1 : leaf.x1};
        if (leaf.empty && !want_re_g) {
            // no crossing: the count is constant
            const double sm = 0.5 * (pc.s0 + pc.s1),
                         tm = 0.5 * (pc.t0 + pc.t1);
            out.n += count_below(line(p, a, tm), sm, W) *
                     (pc.s1 - pc.s0) * (pc.t1 - pc.t0);
            continue;
        }
        // the cuts, each with the face it lies on (NaN: an end of the leaf)
        std::vector<std::array<double, 2>> cuts{{pc.t0, none},
                                                {pc.t1, none}};
        if (!leaf.empty)
            for (double face : {pc.s0, pc.s1}) {
                const PairLine pl(p, 1 - a, face, W);
                for (double own : pl.crossings(pc.t0, pc.t1)) {
                    const double c = pl.flip(own);
                    if (c > pc.t0 + 1e-12 && c < pc.t1 - 1e-12)
                        cuts.push_back({c, face});
                }
            }
        std::sort(
            cuts.begin(), cuts.end(),
            [](const auto& u, const auto& v) { return u[0] < v[0]; });
        // the isocontour's turning points beyond each cut: at a face
        // crossing its point is known, at an end of the leaf the line's
        // roots there
        std::vector<double> below(cuts.size(), inf),
            above(cuts.size(), inf);
        if (!leaf.empty)
            for (std::size_t k = 0; k < cuts.size(); ++k) {
                const double t = cuts[k][0];
                if (!std::isnan(cuts[k][1])) {
                    turning_point(dd[a], a, cuts[k][1], t, below[k],
                                  above[k]);
                    continue;
                }
                const PairLine pl(p, a, t, W);
                for (double own : pl.crossings(pc.s0, pc.s1))
                    turning_point(dd[a], a, pl.flip(own), t, below[k],
                                  above[k]);
            }
        for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
            const double t0 = cuts[k][0], t1 = cuts[k + 1][0];
            if (t1 - t0 <= 1e-14)
                continue;
            const double lo = below[k], hi = above[k + 1];
            const Sums s =
                across_adaptive(p, pc, t0, t1, lo, hi, W, want_re_g,
                                across(p, pc, t0, t1, lo, hi, W,
                                       want_re_g, want_velocity),
                                MAX_REFINE, pieces, want_velocity);
            out = sum(out, s);
        }
    }
    return out;
}

} // namespace

Plan plan(const PhononGrid2D& grid,
          const std::vector<std::uint8_t>& active, double alpha,
          double min_overlap,
          const std::optional<std::set<BandPair>>& allowed)
{
    const BandGrid2D& bands = grid.bands;
    const Index na = bands.n_a(), nb = bands.n_b(), n = bands.n_bands();
    const double ha = 1.0 / double(na), hb = 1.0 / double(nb);
    Plan out;
    double scale = std::numeric_limits<double>::min();
    for (Index b = 0; b < n; ++b)
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nb; ++j)
                scale = std::max(scale, std::abs(bands.value(b, i, j)));
    // per pair, the squares with a corner within alpha cells of a contact
    std::map<Index, std::vector<std::uint8_t>> needed;
    for (Index b = 0; b + 1 < n; ++b) {
        if (allowed && !allowed->count({b, b + 1}))
            continue;
        // bands of different sectors do not interact (see PhononGrid2D)
        if (!sectors2d::same(grid.sectors, b, b + 1))
            continue;
        std::vector<std::uint8_t> flagged(na * nb, 0);
        Index n_flagged = 0;
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nb; ++j) {
                const double g =
                    bands.value(b + 1, i, j) - bands.value(b, i, j);
                const double gx = ha * (bands.gradient(b + 1, i, j, 0) -
                                        bands.gradient(b, i, j, 0)),
                             gy = hb * (bands.gradient(b + 1, i, j, 1) -
                                        bands.gradient(b, i, j, 1));
                const double grad = std::hypot(gx, gy);
                const double d =
                    g <= 1e-12 * scale
                        ? 0.0
                        : (grad > 0.0 ? g / grad
                                      : std::numeric_limits<
                                            double>::infinity());
                if (d < alpha) {
                    flagged[i * nb + j] = 1;
                    ++n_flagged;
                }
            }
        if (n_flagged == 0)
            continue;
        std::vector<std::uint8_t> sq(na * nb, 0);
        Index n_sq = 0;
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nb; ++j) {
                bool any = false;
                for (int a = 0; a < 2 && !any; ++a)
                    for (int c = 0; c < 2 && !any; ++c)
                        any = flagged[wrap(i + a, na) * nb +
                                      wrap(j + c, nb)];
                const Index k = i * nb + j;
                if (any && active[b * na * nb + k] &&
                    active[(b + 1) * na * nb + k]) {
                    sq[k] = 1;
                    ++n_sq;
                }
            }
        if (n_sq > 0)
            needed[b] = std::move(sq);
    }
    if (!grid.eigenvectors) {
        for (const auto& [b, sq] : needed)
            out.notes.push_back(fmt::format(
                "bands {} and {} touch: {} squares integrated one by "
                "one "
                "(the pair's block needs the eigenvectors)",
                b, b + 1, std::count(sq.begin(), sq.end(), 1)));
        return out;
    }
    // two pairs sharing a band in one square: both one by one
    Index n_conflict = 0;
    for (auto& [b, sq] : needed) {
        const auto next = needed.find(b + 1);
        if (next == needed.end())
            continue;
        for (Index k = 0; k < na * nb; ++k)
            if (sq[k] && next->second[k]) {
                sq[k] = next->second[k] = 0;
                ++n_conflict;
            }
    }
    if (n_conflict > 0)
        out.notes.push_back(fmt::format(
            "{} squares where three bands meet: integrated one by one",
            n_conflict));
    // the checks over each square's stencil (offsets -2 .. 3): the pair
    // isolated from the other bands, and its subspace close to the first
    // corner's
    for (auto& [b, sq] : needed) {
        Index n_rejected = 0;
        // the neighbors that matter: those of the pair's sector
        const Index first = sectors2d::begin(grid.sectors, b),
                    stop = sectors2d::end(grid.sectors, n, b);
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nb; ++j) {
                if (!sq[i * nb + j])
                    continue;
                const blocks::Vectors<2> T = vectors(grid, b, i, j);
                bool ok = true;
                for (Index di = -2; di <= 3 && ok; ++di)
                    for (Index dj = -2; dj <= 3 && ok; ++dj) {
                        const Index pi = wrap(i + di, na),
                                    pj = wrap(j + dj, nb);
                        const double tol = 1e-8 * scale;
                        if (b > first &&
                            !(bands.value(b, pi, pj) -
                                  bands.value(b - 1, pi, pj) >
                              tol))
                            ok = false;
                        if (b + 2 < stop &&
                            !(bands.value(b + 2, pi, pj) -
                                  bands.value(b + 1, pi, pj) >
                              tol))
                            ok = false;
                        const Eigen::Matrix2cd O =
                            vectors(grid, b, i + di, j + dj).adjoint() *
                            T;
                        if (Eigen::JacobiSVD<Eigen::Matrix2cd>(O)
                                .singularValues()[1] < min_overlap)
                            ok = false;
                    }
                if (!ok) {
                    sq[i * nb + j] = 0;
                    ++n_rejected;
                }
            }
        const Index n_sq = std::count(sq.begin(), sq.end(), 1);
        if (n_rejected > 0)
            out.notes.push_back(fmt::format(
                "bands {} and {}: {} of their contact's squares "
                "integrated "
                "one by one (another band too close, or the pair's "
                "subspace turning too far)",
                b, b + 1, n_rejected));
        if (n_sq > 0)
            out.squares[b] = std::move(sq);
    }
    return out;
}

Patch square_patch(const PhononGrid2D& grid, Index b, Index i, Index j,
                   int fd_order)
{
    const Index na = grid.bands.n_a(), nb = grid.bands.n_b();
    const double ha = 1.0 / double(na), hb = 1.0 / double(nb);
    const blocks::Vectors<2> T = vectors(grid, b, i, j);
    // the components on the stencil -2 .. 3, in the frame aligned with T,
    // and (with the velocities) their gradients d/du_a
    std::array<double, 4> c[6][6];
    std::array<double, 4> dc[6][6][2];
    const bool vel = bool(grid.velocities);
    Patch out;
    for (int di = -2; di <= 3; ++di)
        for (int dj = -2; dj <= 3; ++dj) {
            const blocks::Frame<2> f = blocks::closest_frame<2>(
                vectors(grid, b, i + di, j + dj),
                values(grid, b, i + di, j + dj), T);
            c[di + 2][dj + 2] = components(f.H);
            if (di >= 0 && di <= 1 && dj >= 0 && dj <= 1)
                out.Q[2 * di + dj] = f.Q;
            if (!vel)
                continue;
            for (int a = 0; a < 2; ++a) {
                Eigen::Matrix2cd V;
                for (int r = 0; r < 2; ++r)
                    for (int s = 0; s < 2; ++s)
                        V(r, s) = (*grid.velocities)(wrap(i + di, na),
                                                     wrap(j + dj, nb),
                                                     a, b + r, b + s);
                dc[di + 2][dj + 2][a] =
                    components(f.Q.adjoint() * V * f.Q);
            }
        }
    // gradients from finite differences of the components
    auto grad = [&](int di, int dj, int a, int k) {
        if (vel)
            return dc[di + 2][dj + 2][a][k];
        const double h = a == 0 ? ha : hb;
        auto at = [&](int s) {
            return a == 0 ? c[di + s + 2][dj + 2][k]
                          : c[di + 2][dj + s + 2][k];
        };
        if (fd_order == 2)
            return (at(1) - at(-1)) / (2.0 * h);
        return (-at(2) + 8.0 * at(1) - 8.0 * at(-1) + at(-2)) /
               (12.0 * h);
    };
    for (int k = 0; k < 4; ++k) {
        double f[2][2], fx[2][2], fy[2][2], fxy[2][2];
        for (int a = 0; a < 2; ++a)
            for (int d = 0; d < 2; ++d) {
                f[a][d] = c[a + 2][d + 2][k];
                fx[a][d] = ha * grad(a, d, 0, k);
                fy[a][d] = hb * grad(a, d, 1, k);
                double mixed;
                if (vel)
                    mixed =
                        0.5 *
                        ((grad(a, d + 1, 0, k) - grad(a, d - 1, 0, k)) /
                             (2.0 * hb) +
                         (grad(a + 1, d, 1, k) - grad(a - 1, d, 1, k)) /
                             (2.0 * ha));
                else
                    mixed = (c[a + 3][d + 3][k] - c[a + 3][d + 1][k] -
                             c[a + 1][d + 3][k] + c[a + 1][d + 1][k]) /
                            (4.0 * ha * hb);
                fxy[a][d] = ha * hb * mixed;
            }
        const patch_2d::Coefficients co =
            patch_2d::hermite(f, fx, fy, fxy);
        if (k == 0)
            out.S = co;
        else
            out.v[k - 1] = co;
    }
    return out;
}

Sums square_integrals(const Patch& p, double W, bool want_re_g)
{
    return integrate(p, W, want_re_g, nullptr);
}

Sums square_velocity(const Patch& p, double W)
{
    return integrate(p, W, false, nullptr, true);
}

void add_square_weights(const Patch& p, Index b, Index i, Index j,
                        double W,
                        const std::vector<std::array<int, 2>>& Rs,
                        const std::array<Index, 2>& shape,
                        const std::array<double, 2>& offset,
                        bool want_re_g, lowdim::NodeWeights& nw,
                        Index e)
{
    const Index na = shape[0], nbb = shape[1], n = nw.n_bands;
    const std::size_t n_R = Rs.size();
    const double area = 1.0 / double(na * nbb);
    std::vector<Piece> pieces;
    integrate(p, W, want_re_g, &pieces);
    // per R: the phase at the square's lowest corner and its rates
    std::vector<std::complex<double>> base(n_R);
    std::vector<std::array<double, 2>> kappa(n_R);
    for (std::size_t r = 0; r < n_R; ++r) {
        base[r] = std::polar(
            1.0,
            2.0 * pi *
                (Rs[r][0] * (offset[0] + double(i) / double(na)) +
                 Rs[r][1] * (offset[1] + double(j) / double(nbb))));
        kappa[r] = {2.0 * pi * Rs[r][0] / double(na),
                    2.0 * pi * Rs[r][1] / double(nbb)};
    }
    // X per part, R and corner (2 a + c): the 2 x 2 integral of the corner
    // function times adj(W - H) K
    std::vector<Eigen::Matrix2cd> X[2];
    for (auto& x : X)
        x.assign(n_R * 4, Eigen::Matrix2cd::Zero());
    // (per direction of the line's own coordinate)
    std::vector<PhaseLine> lines[2];
    for (const Piece& pc : pieces) {
        const int a = pc.axis, t = 1 - a;
        for (auto& l : lines)
            l.clear();
        for (std::size_t r = 0; r < n_R; ++r) {
            lines[0].emplace_back(pc.s0, pc.s1, kappa[r][a]);
            lines[1].emplace_back(1.0 - pc.s1, 1.0 - pc.s0,
                                  -kappa[r][a]);
        }
        // the rule of the pair's g (across), so that the weights add up
        // to it
        double ts[patch_2d::MAX_TRANSVERSE_NODES],
            ws[patch_2d::MAX_TRANSVERSE_NODES];
        const int nq = patch_2d::transverse_rule(
            {pc.t0, pc.t1, pc.below, pc.above}, ts, ws);
        for (int q = 0; q < nq; ++q) {
            const PairLine pl(p, a, ts[q], W);
            const LineCubics& l = pl.l;
            // adj(W - H) = [[W - H22, H12], [H21, W - H11]]: H11 = (S +
            // v3)/2, H22 = (S - v3)/2, H12 = (v1 - i v2)/2; numerators for
            // the corners along x, 1 and x
            std::vector<phase_moments::CPoly> num;
            for (int pw = 0; pw < 2; ++pw)
                for (int ent = 0; ent < 4; ++ent) {
                    phase_moments::CPoly poly(5, 0.0);
                    for (int k = 0; k < 4; ++k) {
                        std::complex<double> coef = 0.0;
                        switch (ent) {
                            case 0: // (0, 0): W - H22
                                coef = -0.5 * (l.S[k] - l.v[2][k]);
                                break;
                            case 1: // (0, 1): H12
                                coef = 0.5 * std::complex<double>(
                                                 l.v[0][k], -l.v[1][k]);
                                break;
                            case 2: // (1, 0): H21
                                coef = 0.5 * std::complex<double>(
                                                 l.v[0][k], l.v[1][k]);
                                break;
                            default: // (1, 1): W - H11
                                coef = -0.5 * (l.S[k] + l.v[2][k]);
                        }
                        poly[k + pw] += coef;
                    }
                    if (ent == 0 || ent == 3)
                        poly[pw] += W;
                    num.push_back(std::move(poly));
                }
            for (std::size_t r = 0; r < n_R; ++r) {
                std::vector<std::complex<double>> dd, vv;
                phase_moments::block_moments(pl.roots, num, pl.PW,
                                             lines[pl.backwards][r],
                                             want_re_g, dd, vv);
                const std::complex<double> f =
                    area * ws[q] * base[r] *
                    std::polar(1.0, kappa[r][t] * ts[q] +
                                        kappa[r][a] * pl.flip(0.0));
                for (int part = 0; part < (want_re_g ? 2 : 1); ++part) {
                    const std::vector<std::complex<double>>& m =
                        part ? vv : dd;
                    // ca: the corner along the line, ct across it
                    for (int ca = 0; ca < 2; ++ca)
                        for (int ct = 0; ct < 2; ++ct) {
                            const double tf = ct ? ts[q] : 1.0 - ts[q];
                            const int corner =
                                a == 0 ? 2 * ca + ct : 2 * ct + ca;
                            Eigen::Matrix2cd& x =
                                X[part][r * 4 + corner];
                            for (int ent = 0; ent < 4; ++ent) {
                                const std::complex<double> mk =
                                    (ca == 1) != pl.backwards
                                        ? m[4 + ent]
                                        : m[ent] - m[4 + ent];
                                x(ent / 2, ent % 2) += f * tf * mk;
                            }
                        }
                }
            }
        }
    }
    // into each corner's eigenvectors, Wt = Q X Q^H (explicit products: this
    // runs in parallel, and Eigen's products may go to BLAS)
    for (int part = 0; part < (want_re_g ? 2 : 1); ++part)
        for (std::size_t r = 0; r < n_R; ++r) {
            std::complex<double>* w = nw.at(part, e, Index(r));
            std::complex<double>* adj =
                nw.adjacent_at(part, e, Index(r));
            for (int ca = 0; ca < 2; ++ca)
                for (int ct = 0; ct < 2; ++ct) {
                    const Eigen::Matrix2cd& Q = p.Q[2 * ca + ct];
                    const Eigen::Matrix2cd& x =
                        X[part][r * 4 + 2 * ca + ct];
                    std::complex<double> wt[2][2];
                    for (int s = 0; s < 2; ++s)
                        for (int t = 0; t < 2; ++t) {
                            std::complex<double> sum = 0.0;
                            for (int u = 0; u < 2; ++u)
                                for (int v = 0; v < 2; ++v)
                                    sum += Q(s, u) * x(u, v) *
                                           std::conj(Q(t, v));
                            wt[s][t] = sum;
                        }
                    const Index m =
                        wrap(i + ca, na) * nbb + wrap(j + ct, nbb);
                    w[m * n + b] += wt[0][0];
                    w[m * n + b + 1] += wt[1][1];
                    adj[2 * (m * n + b)] += wt[0][1];
                    adj[2 * (m * n + b) + 1] += wt[1][0];
                }
        }
}

} // namespace tres_serols::pairs2d
