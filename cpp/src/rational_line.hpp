// Integrals of rational integrands along a line, shared by every path
// that integrates a polynomial P(x) (real) against numerators N_k(x):
//
//   delta part: sum over the real roots x* of P inside the line of
//               N_k(x*) s(x*) e^{i kappa x*} / |P'(x*)|, s = +-1 a sign the
//               caller supplies (sgn P_W for a block of bands);
//   PV part:    PV int N_k(x) e^{i kappa x} / P(x) dx.
//
// P's roots come from the caller (Cardano, or poly_roots warm-started from
// the previous line). Poles settles them where that matters (a close pair
// from its local quadratic in double-double arithmetic, a root without a
// conjugate partner put on the real axis), so that neither the values nor
// the real/complex classification depend on the root finder's starting
// guesses, and groups them: two roots closer than their distance to
// everything else warrants become one double pole (the confluent form),
// an exact coincidence always does.
//
// The PV part comes in two forms over the same poles:
//
//   PartialFractions: every root a pole, each integrated in closed form
//     (PhaseLine's J1, J2, or PlainLine's without a phase), the quotient
//     of N by P integrated exactly; when every root is far from the line,
//     the 16-point rule on N / P instead. For the cubics of single bands,
//     whose roots are all well determined.
//   NearPoles: the poles near the line in closed form, the rest of the
//     integrand, smooth on the line, by 16-point Gauss-Legendre. Far
//     roots never enter, at the price of 16 evaluations of N / P per
//     line: poorly determined ones of high-degree polynomials, roots
//     pushed to infinity by trimming negligible leading coefficients, and
//     the clusters of a block of bands at a node where its bands touch at
//     W (a multiple root there, split by rounding into close roots whose
//     residues, ~ 1 / P', cancel only as well as the roots are known).
//     For blocks of bands and the acoustic model at Gamma.
#pragma once

#include "accurate_poly.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>
#include <vector>

namespace tres_serols::rational
{

// PhaseLine's integrals at kappa = 0, without its tables: int_lo^hi
// dx / (x - z)^k (k = 1, 2) in closed form, the principal value for a real
// root inside, the finite part for a root on an end; and polynomials.
class PlainLine
{
public:
    PlainLine(double lo, double hi) : lo_(lo), hi_(hi)
    {
    }
    double lo() const
    {
        return lo_;
    }
    double hi() const
    {
        return hi_;
    }
    std::complex<double> phase(double) const
    {
        return 1.0;
    }
    std::complex<double> J1(std::complex<double> z) const
    {
        const std::complex<double> zh = z - hi_, zl = z - lo_;
        if (z.imag() == 0.0) {
            // log |z - hi| - log |z - lo|, an end's term dropped
            const double a = std::abs(zh.real()),
                         b = std::abs(zl.real());
            return (a > 0.0 ? std::log(a) : 0.0) -
                   (b > 0.0 ? std::log(b) : 0.0);
        }
        return std::log(zh / zl);
    }
    std::complex<double> J2(std::complex<double> z) const
    {
        return double_pole_integral(z, lo_, hi_);
    }
    // int_lo^hi q(x) dx, q real, ascending
    std::complex<double> poly(const double* q, int degree) const
    {
        double s = 0.0, ph = hi_, pl = lo_;
        for (int e = 0; e <= degree; ++e) {
            s += q[e] * (ph - pl) / (e + 1);
            ph *= hi_;
            pl *= lo_;
        }
        return s;
    }

private:
    double lo_, hi_;
};

// The phase at node j of the line's 16-point rule.
inline std::complex<double> node_phase(const PlainLine&, int)
{
    return 1.0;
}
inline std::complex<double> node_phase(const PhaseLine& l, int j)
{
    return l.node_phases()[j];
}

// int over the line of a polynomial with complex coefficients.
template<class Line>
std::complex<double> line_poly(const Line& line,
                               const std::complex<double>* q,
                               int degree)
{
    double re[32], im[32];
    for (int e = 0; e <= degree; ++e) {
        re[e] = q[e].real();
        im[e] = q[e].imag();
    }
    return line.poly(re, degree) +
           std::complex<double>(0.0, 1.0) * line.poly(im, degree);
}

// Which roots the PV part takes as poles.
enum class Form
{
    partial_fractions, // all of them
    near_poles         // those within the line's length of it
};

// How a line's crossings are counted: on [lo, hi] (a line on its own;
// roots within rounding outside an end are put on it), or on [lo, hi)
// (consecutive segments of a path, which share their ends: a crossing on
// an end belongs to the segment it starts), or on (lo, hi] (the same,
// traversed backwards).
enum class Ends
{
    closed,
    half_open,
    half_open_backwards
};

// P (degree deg, ascending) and its roots on the line [lo, hi]: the poles,
// settled and grouped, and the real crossings inside.
template<int D> struct Poles
{
    double lo = 0.0, hi = 1.0;
    const double* P = nullptr;
    int deg = 0;
    Form form = Form::partial_fractions;
    bool all_far =
        false; // every root farther than twice the line's length
    // simple poles z with P'(z), and double poles z0 with P = (x - z0)^2
    // (q0 + q1 (x - z0) + ...)
    std::complex<double> simple[D], dP[D];
    int n_simple = 0;
    std::complex<double> dbl[D], q0[D], q1[D];
    std::complex<double> dbl_a[D],
        dbl_b[D]; // the two roots each double pole stands for
    int n_double = 0;
    // the real roots inside the line and P' there (0 at an exact double
    // root, which the delta part skips)
    double cross[D], dP_cross[D];
    int n_cross = 0;

    double P_at(double x) const
    {
        double v = P[deg];
        for (int i = deg - 1; i >= 0; --i)
            v = v * x + P[i];
        return v;
    }
};

// P''(z) / 2 and P'''(z) / 6 of a[0..deg] at a complex z.
inline void complex_taylor(const double* a, int deg,
                           std::complex<double> z,
                           std::complex<double>& q2,
                           std::complex<double>& q3)
{
    std::complex<double> q[4] = {a[deg], 0.0, 0.0, 0.0};
    for (int i = deg - 1; i >= 0; --i) {
        q[3] = q[3] * z + q[2];
        q[2] = q[2] * z + q[1];
        q[1] = q[1] * z + q[0];
        q[0] = q[0] * z + a[i];
    }
    q2 = q[2];
    q3 = q[3];
}

// P(z) and P'(z) of a[0..deg] by Horner.
inline void horner(const double* a, int deg, std::complex<double> z,
                   std::complex<double>& v, std::complex<double>& dv)
{
    v = a[deg];
    dv = 0.0;
    for (int k = deg - 1; k >= 0; --k) {
        dv = dv * z + v;
        v = v * z + a[k];
    }
}

// Squared distance from z to the segment [lo, hi].
inline double distance2(std::complex<double> z, double lo, double hi)
{
    return std::norm(z - std::clamp(z.real(), lo, hi));
}
inline double distance(std::complex<double> z, double lo, double hi)
{
    return std::sqrt(distance2(z, lo, hi));
}

// Settles the roots z[i] with near[i] (n of P's roots; scale: the length
// they are measured against, the line's): close pairs near the axis from
// their local quadratic, then a root whose conjugate no other root matches
// is real. Newton on the accurate P then polishes the resolved pairs (the
// quadratic places them to ~ d^2), or, with polish_all, every root
// considered (as NearPoles needs: it subtracts the poles from N / P at the
// nodes, which a root at the iteration's stopping tolerance would not
// match). A root is kept only where it stays nearer its estimate than half
// the way to any other root: in a cluster two estimates could converge on
// one root.
template<int D>
void settle(const double* P, int deg, std::complex<double>* z, int n,
            const bool* near, double scale, bool polish_all)
{
    bool used[D] = {};
    for (int i = 0; i < n; ++i) {
        const double tol = 1e-5 * (scale + std::abs(z[i].real()) +
                                   std::abs(z[i].imag()));
        if (used[i] || !near[i] || std::abs(z[i].imag()) > tol)
            continue;
        int best = -1;
        double best_d2 = tol * tol;
        for (int j = i + 1; j < n; ++j) {
            const double d2 = std::norm(z[j] - z[i]);
            if (!used[j] && near[j] && std::abs(z[j].imag()) <= tol &&
                d2 < best_d2) {
                best = j;
                best_d2 = d2;
            }
        }
        if (best >= 0 &&
            accurate::resolve_close_pair(P, deg, z[i], z[best]))
            used[i] = used[best] = true;
    }
    for (int i = 0; i < n; ++i) {
        if (!near[i] || used[i] || z[i].imag() == 0.0)
            continue;
        const std::complex<double> target = std::conj(z[i]);
        const double im2 = z[i].imag() * z[i].imag();
        bool partner = false;
        for (int j = 0; j < n && !partner; ++j)
            partner = j != i && std::norm(z[j] - target) <= im2;
        if (!partner)
            z[i] = z[i].real();
    }
    std::complex<double> polished[D];
    bool moved = false;
    for (int i = 0; i < n; ++i) {
        polished[i] = z[i];
        if (near[i] && (used[i] || polish_all)) {
            accurate::polish(P, deg, polished[i]);
            moved = true;
        }
    }
    if (!moved)
        return;
    for (int i = 0; i < n; ++i) {
        if (polished[i] == z[i])
            continue;
        double gap2 = std::numeric_limits<double>::infinity();
        for (int j = 0; j < n; ++j)
            if (j != i)
                gap2 = std::min(gap2, std::norm(z[i] - z[j]));
        if (std::norm(polished[i] - z[i]) < 0.25 * gap2)
            z[i] = polished[i];
    }
}

// The rounding of P, given that of the energy, d: |P_W| d + d^2, from P(W +
// d) (for a pair of bands; pw: the ascending coefficients of P_W), or d
// alone (one band, no pw). d = 0: P is taken as exact.
struct Rounding
{
    double energy = 0.0;
    const double* pw = nullptr;
    int n_pw = 0;

    double at(double x) const
    {
        if (n_pw == 0)
            return energy;
        double v = 0.0;
        for (int k = n_pw; k-- > 0;)
            v = v * x + pw[k];
        return (std::abs(v) + energy) * energy;
    }
};

// Makes each pair of real roots that P's rounding cannot tell from a double
// root (P is tangent to 0 at both) one, on an end of [lo, hi] if it cannot
// be told from it either: apart, the two have residues of order 1 / (their
// distance), and next to an end these do not cancel. Only pairs ten times
// closer than any other root: in a larger cluster (two bands of a block
// touching W together) the two may belong to different bands.
template<int D>
void join_tangent_roots(const double* P, int deg,
                        std::complex<double>* z, int n,
                        const bool* near, double lo, double hi,
                        const Rounding& rounding)
{
    auto tangent = [&](double x, double d2) {
        std::complex<double> v, dv;
        horner(P, deg, x, v, dv);
        return line::tangent(dv.real(), d2, rounding.at(x));
    };
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            if (!near[i] || !near[j] || z[i].imag() != 0.0 ||
                z[j].imag() != 0.0)
                continue;
            double x = 0.5 * (z[i].real() + z[j].real());
            bool alone = true;
            for (int k = 0; k < n; ++k)
                alone = alone && (k == i || k == j ||
                                  std::norm(z[k] - x) >
                                      100.0 * std::norm(z[i] - x));
            if (!alone)
                continue;
            double d2 = 0.0; // P''(x)
            for (int k = deg; k >= 2; --k)
                d2 = d2 * x + k * (k - 1) * P[k];
            if (!tangent(z[i].real(), d2) || !tangent(z[j].real(), d2))
                continue;
            for (double end : {lo, hi})
                if (line::tangent(d2 * (x - end), d2, rounding.at(x)))
                    x = end;
            z[i] = z[j] = x;
        }
}

// What poles() does beyond the crossings: settle the roots (unless the
// caller has), and group them into poles for the PV part (not needed for
// the delta part alone).
struct Work
{
    bool settle = true;
    bool group = true;
    Rounding rounding = {}; // of P, for join_tangent_roots
};

// The poles of P on [lo, hi] from its n roots z (settled in place, so the
// caller's warm start keeps the settled values). With partial fractions,
// P is taken at its effective degree n (the roots are those of P with
// negligible leading coefficients trimmed).
template<int D>
Poles<D> poles(const double* P, int deg, std::complex<double>* z, int n,
               double lo, double hi, Ends ends = Ends::closed,
               Form form = Form::partial_fractions, Work work = {})
{
    Poles<D> p;
    p.lo = lo;
    p.hi = hi;
    p.P = P;
    p.form = form;
    p.deg = form == Form::partial_fractions ? n : deg;
    const double span = hi - lo, span2 = span * span;
    bool near[D];
    p.all_far = true;
    for (int i = 0; i < n; ++i) {
        const double d2 = distance2(z[i], lo, hi);
        near[i] = d2 < span2;
        p.all_far = p.all_far && d2 > 4.0 * span2;
    }
    if (work.settle)
        settle<D>(P, p.deg, z, n, near, span, form == Form::near_poles);
    if (work.rounding.energy > 0.0)
        join_tangent_roots<D>(P, p.deg, z, n, near, lo, hi,
                              work.rounding);

    // each root's squared distance to its nearest neighbor; a root closer
    // than 1e-3 of the scale to another is in a cluster, where P' is small
    // and is taken in double-double
    double nn2[D];
    for (int i = 0; i < n; ++i)
        nn2[i] = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            const double d2 = std::norm(z[i] - z[j]);
            nn2[i] = std::min(nn2[i], d2);
            nn2[j] = std::min(nn2[j], d2);
        }
    auto clustered = [&](int i) {
        return nn2[i] < 1e-6 * (span2 + std::norm(z[i]));
    };

    // the real crossings inside, each on its own (two close real roots
    // are two crossings of a grazing line; an exact double root, none: a
    // tangency, which rounding may also split into two roots that
    // coincide to the grouping's exact-coincidence test below, each with
    // a P' at rounding level)
    auto coincides = [&](int i) {
        const double s = span + std::abs(z[i]);
        for (int j = 0; j < n; ++j)
            if (j != i && z[j].imag() == 0.0 &&
                std::norm(z[j] - z[i]) <= 1e-24 * s * s)
                return true;
        return false;
    };
    for (int i = 0; i < n; ++i) {
        if (!near[i] || z[i].imag() != 0.0 || coincides(i))
            continue;
        const double x = z[i].real();
        const double slack =
            ends == Ends::closed ? line::INTERVAL_EPS * span : 0.0;
        if (x < lo - slack || x > hi + slack ||
            (ends == Ends::half_open && x == hi) ||
            (ends == Ends::half_open_backwards && x == lo))
            continue;
        const double xc = std::clamp(x, lo, hi);
        double dP;
        if (clustered(i)) {
            double t[5];
            accurate::taylor(P, p.deg, xc, t);
            dP = t[1];
        }
        else {
            std::complex<double> v, dv;
            horner(P, p.deg, xc, v, dv);
            dP = dv.real();
        }
        p.cross[p.n_cross] = xc;
        p.dP_cross[p.n_cross++] = dP;
    }
    if (!work.group || (form == Form::partial_fractions && p.all_far))
        return p; // the delta part only, or the 16-point rule on N / P

    // group the poles: merge the closest pair while it is an exact
    // coincidence, or two real roots closer than cbrt(eps) times their
    // distance to every other pole and to the line's ends (merging costs
    // ~ (d / D)^2, keeping them ~ eps D / d; a conjugate pair costs
    // nothing kept apart)
    int idx[D], m = 0;
    for (int i = 0; i < n; ++i)
        if (form == Form::partial_fractions || near[i])
            idx[m++] = i;
    bool merged[D] = {};
    static const double cbrt_eps2 =
        std::pow(std::numeric_limits<double>::epsilon(), 2.0 / 3.0);
    for (;;) {
        int a = -1, b = -1;
        double d2 = std::numeric_limits<double>::infinity();
        for (int u = 0; u < m; ++u)
            for (int v = u + 1; v < m; ++v) {
                if (merged[idx[u]] || merged[idx[v]])
                    continue;
                const double duv = std::norm(z[idx[u]] - z[idx[v]]);
                if (duv < d2) {
                    d2 = duv;
                    a = idx[u];
                    b = idx[v];
                }
            }
        if (a < 0)
            break;
        const std::complex<double> z0 = 0.5 * (z[a] + z[b]);
        const double s = span + std::abs(z0);
        const bool exact = d2 <= 1e-24 * s * s;
        const bool real_pair = z[a].imag() == 0.0 && z[b].imag() == 0.0;
        if (!exact && !real_pair)
            break;
        if (!exact) {
            double D2 =
                std::min(std::norm(z0 - lo), std::norm(z0 - hi));
            for (int u = 0; u < m; ++u)
                if (idx[u] != a && idx[u] != b)
                    D2 = std::min(D2, std::norm(z[idx[u]] - z0));
            if (!(d2 < cbrt_eps2 * D2))
                break;
        }
        merged[a] = merged[b] = true;
        p.dbl[p.n_double] = z0;
        p.dbl_a[p.n_double] = z[a];
        p.dbl_b[p.n_double] = z[b];
        if (z0.imag() == 0.0) {
            double t[5];
            accurate::taylor(P, p.deg, z0.real(), t);
            p.q0[p.n_double] = t[2];
            p.q1[p.n_double] = t[3];
        }
        else // a repeated complex root: rare, in double precision
            complex_taylor(P, p.deg, z0, p.q0[p.n_double],
                           p.q1[p.n_double]);
        ++p.n_double;
    }
    for (int u = 0; u < m; ++u) {
        const int i = idx[u];
        if (merged[i])
            continue;
        std::complex<double> v, dv;
        if (clustered(i))
            accurate::horner(P, p.deg, z[i], v, dv);
        else
            horner(P, p.deg, z[i], v, dv);
        p.simple[p.n_simple] = z[i];
        p.dP[p.n_simple++] = dv;
    }
    return p;
}

// P's Bernstein coefficients on [0, 1] (degree m) into c and bounds of
// their rounding into e: b_j = sum_{i <= j} C(j, i) / C(m, i) a_i, each a
// combination of the a_i with weights <= 1, its rounding within (j + 2)
// eps times the sum of the terms' sizes (four times that kept).
inline void bernstein01_bounded(const double* P, int m, double* c,
                                double* e)
{
    constexpr double EPS = std::numeric_limits<double>::epsilon();
    for (int j = 0; j <= m; ++j) {
        double b = 0.0, size = 0.0, cj = 1.0, cm = 1.0;
        for (int i = 0; i <= j; ++i) {
            b += cj / cm * P[i];
            size += cj / cm * std::abs(P[i]);
            cj = cj * (j - i) / (i + 1);
            cm = cm * (m - i) / (i + 1);
        }
        c[j] = b;
        e[j] = 4.0 * (j + 2) * EPS * size;
    }
}

// Whether P (degree m >= 1) may have a root at an end of [0, 1] or within
// INTERVAL_EPS past it, which poles() counts as a crossing (clamped).
inline bool root_near_end(const double* P, int m)
{
    for (double x : {0.0, 1.0}) {
        std::complex<double> v, dv;
        horner(P, m, std::complex<double>(x), v, dv);
        if (std::abs(v.real()) <=
            4.0 * line::INTERVAL_EPS * std::abs(dv.real()))
            return true;
    }
    return false;
}

// Whether P (degree deg <= D) provably has no crossing that poles() could
// count: no root near an end, and its Bernstein coefficients on [0, 1]
// all of one sign beyond their rounding bounds (real_crossings' first
// test, without the search).
template<int D> bool no_crossings(const double* P, int deg)
{
    while (deg > 0 && P[deg] == 0.0)
        --deg;
    if (deg <= 0)
        return deg == 0 && P[0] != 0.0;
    if (root_near_end(P, deg))
        return false;
    double c[D + 1], e[D + 1];
    bernstein01_bounded(P, deg, c, e);
    for (int j = 0; j <= deg; ++j)
        if (!(std::abs(c[j]) > e[j]) || (c[j] > 0.0) != (c[0] > 0.0))
            return false;
    return true;
}

// The real crossings of P (degree deg <= D) on [0, 1] without its complex
// roots, for the delta part and N alone: P's Bernstein coefficients,
// split by de Casteljau until each piece has, by Descartes' rule, no
// root or exactly one (sign changes counted with every coefficient within
// rounding of 0 taken either way, so that a piece is settled only when
// that holds for the exact coefficients too); each single root refined by
// Newton kept inside its bracket, and P' taken there as poles() does.
// Returns false, with nothing found, where poles() might decide otherwise
// or need its more careful arithmetic: a root at or within INTERVAL_EPS
// past an end (which it counts, clamped), two roots closer than its
// cluster scale (1e-3, where it takes P' in double-double), or a piece
// still undecided after 24 splits (roots too close to isolate). The
// caller then takes poles() on all the roots. P' is taken in double
// precision, where poles() would use double-double next to a complex root
// within its cluster scale: a difference at rounding.
template<int D>
bool real_crossings(const double* P, int deg, Poles<D>& p)
{
    p = Poles<D>{};
    p.P = P;
    p.deg = deg;
    while (deg > 0 && P[deg] == 0.0)
        --deg;
    if (deg <= 0)
        return deg == 0 && P[0] != 0.0;
    if (deg > D) // beyond the pieces' arrays: for poles()
        return false;
    // the ends: a root there or just past them is for poles()
    if (root_near_end(P, deg))
        return false;
    struct Piece
    {
        double c[D + 1], e[D + 1]; // coefficients, rounding bounds
        double lo, hi;
        int depth;
    };
    constexpr int MAX_DEPTH = 24;
    constexpr double SPLIT = 0.4627;
    Piece stack[MAX_DEPTH + 2];
    int top = 0;
    // each split's convex combinations add 3 eps of their size to the
    // rounding bounds
    constexpr double EPS = std::numeric_limits<double>::epsilon();
    {
        Piece& root = stack[top++];
        bernstein01_bounded(P, deg, root.c, root.e);
        root.lo = 0.0;
        root.hi = 1.0;
        root.depth = 0;
    }
    double roots[D];
    int n = 0;
    while (top > 0) {
        const Piece piece = stack[--top];
        // the most sign changes over the signs the coefficients could
        // have: k indefinite ones between definite signs s1 and s2 give
        // at most k + 1 changes, of the parity of s1 != s2; before the
        // first or after the last definite one, at most k
        int v_max = 0, last = 0, k = 0; // last: the last definite sign
        for (int j = 0; j <= deg; ++j) {
            const double b = piece.c[j];
            if (std::abs(b) <= piece.e[j]) {
                ++k;
                continue;
            }
            const int s = b > 0.0 ? 1 : -1;
            if (last == 0)
                v_max += k;
            else
                v_max += (s != last) == (k % 2 == 0) ? k + 1 : k;
            last = s;
            k = 0;
        }
        v_max += k;
        const double c0 = piece.c[0], cm = piece.c[deg];
        if (v_max == 0)
            continue;
        if (v_max == 1 && std::abs(c0) > piece.e[0] &&
            std::abs(cm) > piece.e[deg] && (c0 > 0.0) != (cm > 0.0)) {
            // one root, bracketed: Newton, bisecting when a step leaves
            // the bracket or does not halve it
            double a = piece.lo, b = piece.hi;
            const bool rising = cm > 0.0;
            double x = 0.5 * (a + b), dx_old = b - a;
            for (int it = 0; it < 200; ++it) {
                std::complex<double> v, dv;
                horner(P, deg, std::complex<double>(x), v, dv);
                const double f = v.real(), df = dv.real();
                if (f == 0.0)
                    break;
                if ((f > 0.0) == rising)
                    b = x;
                else
                    a = x;
                double xn = df != 0.0 ? x - f / df : a - 1.0;
                if (!(xn > a && xn < b) ||
                    std::abs(xn - x) > 0.5 * dx_old)
                    xn = 0.5 * (a + b);
                dx_old = std::abs(xn - x);
                if (xn == x ||
                    b - a <=
                        4.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(x)))
                    break;
                x = xn;
            }
            if (n == D)
                return false;
            roots[n++] = x;
            continue;
        }
        if (piece.depth == MAX_DEPTH)
            return false;
        // split by de Casteljau at SPLIT of the piece: not at its middle,
        // so that a root at a dyadic point (the middle of a line, common
        // by symmetry) is not left on a split, undecided at every depth
        Piece left, right;
        double w[D + 1], we[D + 1];
        std::copy(piece.c, piece.c + deg + 1, w);
        std::copy(piece.e, piece.e + deg + 1, we);
        left.c[0] = w[0];
        left.e[0] = we[0];
        right.c[deg] = w[deg];
        right.e[deg] = we[deg];
        for (int k = 1; k <= deg; ++k) {
            for (int j = 0; j + k <= deg; ++j) {
                w[j] = (1.0 - SPLIT) * w[j] + SPLIT * w[j + 1];
                we[j] = (1.0 - SPLIT) * we[j] + SPLIT * we[j + 1] +
                        3.0 * EPS * std::abs(w[j]);
            }
            left.c[k] = w[0];
            left.e[k] = we[0];
            right.c[deg - k] = w[deg - k];
            right.e[deg - k] = we[deg - k];
        }
        const double mid = piece.lo + SPLIT * (piece.hi - piece.lo);
        left.lo = piece.lo;
        left.hi = right.lo = mid;
        right.hi = piece.hi;
        left.depth = right.depth = piece.depth + 1;
        stack[top++] = right; // the left first: ascending roots
        stack[top++] = left;
    }
    for (int i = 0; i + 1 < n; ++i)
        if (roots[i + 1] - roots[i] <
            1e-3 * std::sqrt(1.0 + roots[i] * roots[i]))
            return false;
    for (int i = 0; i < n; ++i) {
        std::complex<double> v, dv;
        horner(P, deg, std::complex<double>(roots[i]), v, dv);
        p.cross[p.n_cross] = roots[i];
        p.dP_cross[p.n_cross++] = dv.real();
    }
    return true;
}

// Storage for n values per row: fixed (at most K) for K > 0, on the heap
// for K = 0 (a number of numerators known only at run time).
template<int K, int ROWS> class Table
{
public:
    explicit Table(int n) : n_(n)
    {
        if constexpr (K == 0)
            data_.assign(static_cast<std::size_t>(ROWS) * n,
                         std::complex<double>(0.0));
    }
    std::complex<double>* row(int r)
    {
        return data_.data() + static_cast<std::size_t>(r) * stride();
    }
    const std::complex<double>* row(int r) const
    {
        return data_.data() + static_cast<std::size_t>(r) * stride();
    }

private:
    int stride() const
    {
        return K == 0 ? n_ : K;
    }
    int n_;
    std::conditional_t<K == 0, std::vector<std::complex<double>>,
                       std::array<std::complex<double>, ROWS * K>>
        data_;
};

// The coefficients of a double pole's terms a / (x - z0)^2 + b / (x - z0)
// in N / ((x - z0)^2 (q0 + q1 (x - z0))): a = N(z0) / q0,
// b = N'(z0) / q0 - N(z0) q1 / q0^2.
inline void double_pole(std::complex<double> q0,
                        std::complex<double> q1, std::complex<double> N,
                        std::complex<double> dN,
                        std::complex<double>& a,
                        std::complex<double>& b)
{
    if (q0 == 0.0) {
        a = b = 0.0;
        return;
    }
    a = N / q0;
    b = dN / q0 - N * q1 / (q0 * q0);
}

// J1 at the simple poles on a line: on a PhaseLine from the poles'
// kappa-independent parts, prepared on the first call (the classes below
// evaluate them on lines of one [lo, hi] at many kappa).
template<int D> class PreparedPoles
{
public:
    template<class Line>
    std::complex<double> J1(const Line& line, const Poles<D>& p,
                            int s) const
    {
        if constexpr (std::is_same_v<Line, PhaseLine>) {
            if (pole_.empty()) {
                pole_.reserve(p.n_simple);
                for (int i = 0; i < p.n_simple; ++i)
                    pole_.push_back(line.prepare(p.simple[i]));
            }
            return line.J1(pole_[s]);
        }
        else
            return line.J1(p.simple[s]);
    }

private:
    // (allocated on the first PhaseLine: lines without a phase pay nothing)
    mutable std::vector<PhasePole> pole_;
};

// PV int N_k e^{i kappa x} / P dx with every root a pole (Form::
// partial_fractions). Num: polynomial numerators, num.count(), num.degree()
// (the largest), num.coeff(k, e) (complex, ascending). n = num.count()
// <= K, or any for K = 0.
template<int D, int K> class PartialFractions
{
public:
    template<class Num>
    PartialFractions(const Poles<D>& p, const Num& num)
        : p_(p),
          n_(num.count()),
          dn_(num.degree()),
          res_(n_),
          a_(n_),
          b_(n_),
          quot_(n_),
          rest_(n_)
    {
        if (p.all_far) {
            // no pole near the line: N / P by the line's 16-point rule
            const line::GaussRule01& g = line::gauss_rule01(4);
            const double span = p.hi - p.lo;
            for (int j = 0; j < 16; ++j) {
                const double x = p.lo + span * g.x[j];
                w_[j] = span * g.w[j];
                const double Px = p.P_at(x);
                std::complex<double>* r = rest_.row(j);
                for (int k = 0; k < n_; ++k)
                    r[k] = Px != 0.0 ? eval(num, k, x) / Px
                                     : std::complex<double>(0.0);
            }
            return;
        }
        // real numerators: a conjugate pair's terms are conjugate on a
        // phase-free line, one of them gives both (twice its real part)
        real_ = true;
        for (int k = 0; k < n_ && real_; ++k)
            for (int e = 0; e <= dn_ && real_; ++e)
                real_ = num.coeff(k, e).imag() == 0.0;
        for (int s = 0; s < p.n_simple; ++s) {
            partner_[s] = -1;
            if (real_ && p.simple[s].imag() != 0.0)
                for (int t = 0; t < p.n_simple; ++t)
                    if (t != s &&
                        p.simple[t] == std::conj(p.simple[s])) {
                        partner_[s] = t;
                        break;
                    }
            std::complex<double>* r = res_.row(s);
            for (int k = 0; k < n_; ++k)
                r[k] = p.dP[s] != 0.0
                           ? eval(num, k, p.simple[s]) / p.dP[s]
                           : std::complex<double>(0.0);
        }
        for (int d = 0; d < p.n_double; ++d) {
            std::complex<double>*a = a_.row(d), *b = b_.row(d);
            for (int k = 0; k < n_; ++k)
                double_pole(p.q0[d], p.q1[d], eval(num, k, p.dbl[d]),
                            derivative(num, k, p.dbl[d]), a[k], b[k]);
        }
        // N = q P + rem where N's degree reaches P's: the quotient q is
        // integrated exactly, rem / P has the same poles' terms as N / P
        qdeg_ = dn_ - p.deg;
        if (qdeg_ >= 0 && p.deg >= 0)
            for (int k = 0; k < n_; ++k) {
                std::complex<double> rem[32];
                for (int e = 0; e <= dn_; ++e)
                    rem[e] = num.coeff(k, e);
                for (int e = dn_; e >= p.deg; --e) {
                    const std::complex<double> qe = rem[e] / p.P[p.deg];
                    quot_.row(e - p.deg)[k] = qe;
                    for (int i = 0; i <= p.deg; ++i)
                        rem[e - p.deg + i] -= qe * p.P[i];
                }
            }
    }

    // into out[k] (overwritten); line on the poles' [lo, hi]
    template<class Line>
    void pv(const Line& line, std::complex<double>* out) const
    {
        for (int k = 0; k < n_; ++k)
            out[k] = 0.0;
        if (p_.all_far) {
            for (int j = 0; j < 16; ++j) {
                const std::complex<double> f =
                    w_[j] * node_phase(line, j);
                const std::complex<double>* r = rest_.row(j);
                for (int k = 0; k < n_; ++k)
                    out[k] += f * r[k];
            }
            return;
        }
        for (int s = 0; s < p_.n_simple; ++s) {
            const std::complex<double>* r = res_.row(s);
            if constexpr (std::is_same_v<Line, PlainLine>) {
                if (partner_[s] >= 0) {
                    if (partner_[s] < s)
                        continue; // done with its partner
                    const std::complex<double> J =
                        line.J1(p_.simple[s]);
                    for (int k = 0; k < n_; ++k)
                        out[k] += 2.0 * (r[k] * J).real();
                    continue;
                }
            }
            const std::complex<double> J = prepared_.J1(line, p_, s);
            for (int k = 0; k < n_; ++k)
                out[k] += r[k] * J;
        }
        for (int d = 0; d < p_.n_double; ++d) {
            const std::complex<double> J1 = line.J1(p_.dbl[d]),
                                       J2 = line.J2(p_.dbl[d]);
            const std::complex<double>*a = a_.row(d), *b = b_.row(d);
            for (int k = 0; k < n_; ++k)
                out[k] += a[k] * J2 + b[k] * J1;
        }
        if (qdeg_ >= 0)
            for (int k = 0; k < n_; ++k) {
                std::complex<double> q[32];
                for (int e = 0; e <= qdeg_; ++e)
                    q[e] = quot_.row(e)[k];
                out[k] += line_poly(line, q, qdeg_);
            }
    }

private:
    template<class Num>
    static std::complex<double> eval(const Num& num, int k,
                                     std::complex<double> x)
    {
        std::complex<double> v = num.coeff(k, num.degree());
        for (int e = num.degree() - 1; e >= 0; --e)
            v = v * x + num.coeff(k, e);
        return v;
    }
    template<class Num>
    static std::complex<double> derivative(const Num& num, int k,
                                           std::complex<double> x)
    {
        std::complex<double> v = 0.0;
        for (int e = num.degree(); e >= 1; --e)
            v = v * x + double(e) * num.coeff(k, e);
        return v;
    }

    const Poles<D>& p_;
    int n_, dn_, qdeg_ = -1;
    bool real_ = false;
    int partner_[D];
    Table<K, D> res_, a_, b_;
    Table<K, 32> quot_; // row e: the quotients' coefficients of x^e
    Table<K, 16> rest_;
    double w_[16];
    PreparedPoles<D> prepared_;
};

// No values at the nodes from the caller (NearPoles' default).
struct NoNodeValues
{
};

// PV int N_k e^{i kappa x} / P dx with the poles near the line in closed
// form and the rest, smooth on the line, by its 16-point rule (Form::
// near_poles). Num: num(x, out) writes the n numerators at a complex x;
// dnum(x, out) their derivatives (needed at double poles only);
// at_node(j, out), if given, the numerators at the rule's node j (a caller
// with them tabulated). n <= K, or any n for K = 0.
template<int D, int K> class NearPoles
{
public:
    template<class Num, class DNum, class AtNode = NoNodeValues>
    NearPoles(const Poles<D>& p, const Num& num, const DNum& dnum,
              int n = K, const AtNode& at_node = {})
        : p_(p), n_(n), res_(n), a_(n), b_(n), rest_(n), v_(n), dv_(n)
    {
        std::complex<double>* v = v_.row(0);
        std::complex<double>* dv = dv_.row(0);
        for (int s = 0; s < p.n_simple; ++s) {
            num(p.simple[s], v);
            std::complex<double>* r = res_.row(s);
            for (int k = 0; k < n_; ++k)
                r[k] = p.dP[s] != 0.0 ? v[k] / p.dP[s]
                                      : std::complex<double>(0.0);
        }
        for (int d = 0; d < p.n_double; ++d) {
            num(p.dbl[d], v);
            dnum(p.dbl[d], dv);
            std::complex<double>*a = a_.row(d), *b = b_.row(d);
            for (int k = 0; k < n_; ++k)
                double_pole(p.q0[d], p.q1[d], v[k], dv[k], a[k], b[k]);
        }
        // next to a near pole P is small and its plain evaluation loses
        // ~ eps |P|_bound / |P| relative, which the subtraction of the pole
        // terms would amplify: there P in double-double
        const line::GaussRule01& g = line::gauss_rule01(4);
        const double span = p.hi - p.lo;
        for (int j = 0; j < 16; ++j) {
            const double x = p.lo + span * g.x[j];
            w_[j] = span * g.w[j];
            if constexpr (std::is_same_v<AtNode, NoNodeValues>)
                num(x, v);
            else
                at_node(j, v);
            bool close = false;
            for (int s = 0; s < p.n_simple && !close; ++s)
                close = std::abs(x - p.simple[s]) < 0.1 * span;
            for (int d = 0; d < p.n_double && !close; ++d)
                close = std::abs(x - p.dbl[d]) < 0.1 * span;
            // the merged model of P: each merged pair (x - z_a)(x - z_b)
            // replaced by its (x - z0)^2, whose integral is taken exactly;
            // the difference, ~ (d / D)^2, is dropped, not integrated
            const double Pr =
                close ? accurate::value(p.P, p.deg, x) : p.P_at(x);
            std::complex<double>* rest = rest_.row(j);
            if (p.n_double == 0) {
                const double inv = Pr != 0.0 ? 1.0 / Pr : 0.0;
                for (int k = 0; k < n_; ++k)
                    rest[k] = v[k] * inv;
            }
            else {
                std::complex<double> Px = Pr;
                for (int d = 0; d < p.n_double; ++d) {
                    const std::complex<double> pa =
                        (x - p.dbl_a[d]) * (x - p.dbl_b[d]);
                    if (pa != 0.0)
                        Px *= (x - p.dbl[d]) * (x - p.dbl[d]) / pa;
                }
                for (int k = 0; k < n_; ++k)
                    rest[k] = Px != 0.0 ? v[k] / Px
                                        : std::complex<double>(0.0);
            }
            for (int s = 0; s < p.n_simple; ++s) {
                const std::complex<double> inv =
                    1.0 / (x - p.simple[s]);
                const std::complex<double>* r = res_.row(s);
                for (int k = 0; k < n_; ++k)
                    rest[k] -= r[k] * inv;
            }
            for (int d = 0; d < p.n_double; ++d) {
                const std::complex<double> inv = 1.0 / (x - p.dbl[d]);
                const std::complex<double>*a = a_.row(d),
                      *b = b_.row(d);
                for (int k = 0; k < n_; ++k)
                    rest[k] -= (a[k] * inv + b[k]) * inv;
            }
        }
    }

    // into out[k] (overwritten); line on the poles' [lo, hi]
    template<class Line>
    void pv(const Line& line, std::complex<double>* out) const
    {
        for (int k = 0; k < n_; ++k)
            out[k] = 0.0;
        for (int s = 0; s < p_.n_simple; ++s) {
            const std::complex<double> J = prepared_.J1(line, p_, s);
            const std::complex<double>* r = res_.row(s);
            for (int k = 0; k < n_; ++k)
                out[k] += r[k] * J;
        }
        for (int d = 0; d < p_.n_double; ++d) {
            const std::complex<double> J1 = line.J1(p_.dbl[d]),
                                       J2 = line.J2(p_.dbl[d]);
            const std::complex<double>*a = a_.row(d), *b = b_.row(d);
            for (int k = 0; k < n_; ++k)
                out[k] += a[k] * J2 + b[k] * J1;
        }
        for (int j = 0; j < 16; ++j) {
            const std::complex<double> f = w_[j] * node_phase(line, j);
            const std::complex<double>* rest = rest_.row(j);
            for (int k = 0; k < n_; ++k)
                out[k] += f * rest[k];
        }
    }

private:
    const Poles<D>& p_;
    int n_;
    Table<K, D> res_, a_, b_;
    Table<K, 16> rest_;
    Table<K, 1> v_, dv_;
    double w_[16];
    PreparedPoles<D> prepared_;
};

// The delta part: sum over the crossings x of N_k(x) s(x) e^{i kappa x}
// / |P'(x)| into out[k] (added to), k < n (n <= K, any for K = 0).
// num(x, out) writes the numerators at x, sign(x) gives s.
template<int D, int K, class Line, class Num, class Sign>
void delta(const Poles<D>& p, const Line& line, const Num& num,
           const Sign& sign, std::complex<double>* out, int n = K)
{
    Table<K, 1> buf(n);
    std::complex<double>* v = buf.row(0);
    for (int c = 0; c < p.n_cross; ++c) {
        if (p.dP_cross[c] == 0.0)
            continue;
        const double x = p.cross[c];
        const double s = sign(x);
        if (s == 0.0)
            continue;
        num(x, v);
        const std::complex<double> f =
            line.phase(x) * (s / std::abs(p.dP_cross[c]));
        for (int k = 0; k < n; ++k)
            out[k] += f * v[k];
    }
}

// K polynomial numerators with complex coefficients (ascending, degree
// <= DN), for PartialFractions (count, degree, coeff) and as a callable
// for delta and NearPoles.
template<int K, int DN> struct PolyNumerators
{
    std::complex<double> c[K][DN + 1];
    int count() const
    {
        return K;
    }
    int degree() const
    {
        return DN;
    }
    std::complex<double> coeff(int k, int e) const
    {
        return c[k][e];
    }
    void operator()(std::complex<double> x,
                    std::complex<double>* out) const
    {
        for (int k = 0; k < K; ++k) {
            std::complex<double> v = c[k][DN];
            for (int e = DN - 1; e >= 0; --e)
                v = v * x + c[k][e];
            out[k] = v;
        }
    }
};

// The values and the derivatives of polynomial numerators (count, degree,
// coeff, as PartialFractions takes them) as NearPoles' callables.
template<class Num> auto poly_values(const Num& num)
{
    return [&num](std::complex<double> x, std::complex<double>* out) {
        for (int k = 0; k < num.count(); ++k) {
            std::complex<double> v = num.coeff(k, num.degree());
            for (int e = num.degree() - 1; e >= 0; --e)
                v = v * x + num.coeff(k, e);
            out[k] = v;
        }
    };
}
template<class Num> auto poly_derivatives(const Num& num)
{
    return [&num](std::complex<double> x, std::complex<double>* out) {
        for (int k = 0; k < num.count(); ++k) {
            std::complex<double> v = 0.0;
            for (int e = num.degree(); e >= 1; --e)
                v = v * x + double(e) * num.coeff(k, e);
            out[k] = v;
        }
    };
}

// line::interior_real_roots with the roots settled as in poles (a close
// pair near the axis from its local quadratic, a root without a conjugate
// partner on the axis): which roots count as real, and where, then depends
// on P only, not on the warm start, so that a breakpoint at a near-tangency
// does not come and go with the energies computed before.
template<int D>
void interior_real_roots_settled(const double P[D + 1], double x0,
                                 double s, line::RootCache<D>& cache,
                                 std::vector<double>& out)
{
    const int n = line::roots_of<D>(P, cache);
    const Poles<D> p =
        poles<D>(P, D, cache.z, n, 0.0, 1.0, Ends::closed,
                 Form::near_poles, Work{true, false});
    for (int i = 0; i < p.n_cross; ++i)
        if (p.cross[i] > line::BREAKPOINT_EPS &&
            p.cross[i] < 1.0 - line::BREAKPOINT_EPS)
            out.push_back(x0 + s * p.cross[i]);
}

} // namespace tres_serols::rational
