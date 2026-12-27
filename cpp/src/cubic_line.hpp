// The integrals of one band along a line where it is a cubic polynomial
// A(x) = A0 + A1 x + A2 x^2 + A3 x^3, from the roots of A(x) - W: the
// principal value of int dx / (W - A(x)) by partial fractions (with a
// close pair of roots merged into a double root) and its first moment,
// also against a phase e^{i kappa x} (PhaseLine), the delta-function
// terms sum 1/|A'(x_r)| over the real roots, and the far-line rule for
// energies outside the line's range. Shared by the per-band quadrature
// (quadrature.cpp, along certified lines inside 3D leaves) and the 1D
// engine (bands_1d.cpp, along whole segments).
#pragma once

#include "cardano.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "rational_line.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace tres_serols
{
namespace cubic_line
{

inline std::complex<double> safe_diff(std::complex<double> x,
                                      std::complex<double> y,
                                      double eps = 1e-30)
{
    std::complex<double> dd = x - y;
    return std::abs(dd) < eps ? dd + eps : dd;
}

inline std::complex<double> clog(std::complex<double> z, double lo_k,
                                 double hi_k, double eps = 1e-12)
{
    std::complex<double> zh = z - hi_k, zl = z - lo_k;
    if (std::abs(zh) < eps)
        zh = eps;
    if (std::abs(zl) < eps)
        zl = eps;
    return std::log(zh / zl);
}

// The line's crossing of W in [lo_k, hi_k], into r; false if there is
// none. On a certified leaf A - W is monotonic along the line, so it
// crosses exactly when A - W changes sign between the ends, and once
// (a crossing at an end counts). Whether the roots are real does not
// decide it, in either direction: a real crossing next to a second real
// root just outside the leaf comes out of the solver as a pair ~sqrt(eps)
// off the axis, and a conjugate pair just off the axis next to a tangency
// is no crossing. The position: the root nearest the bracket, polished by
// Newton safeguarded by bisection inside it.
inline bool line_crossing(const double A[4], double W, double lo_k,
                          double hi_k,
                          const std::array<std::complex<double>, 3>& z,
                          double& r)
{
    auto f = [&](double x) {
        return A[0] - W + x * (A[1] + x * (A[2] + x * A[3]));
    };
    const double fa = f(lo_k), fb = f(hi_k);
    if (fa == 0.0) {
        r = lo_k;
        return true;
    }
    if (fb == 0.0) {
        r = hi_k;
        return true;
    }
    if ((fa < 0.0) == (fb < 0.0))
        return false;
    double lo = lo_k, hi = hi_k,
           best = std::numeric_limits<double>::infinity();
    r = 0.5 * (lo_k + hi_k);
    for (const std::complex<double>& zi : z) {
        const double x = std::clamp(zi.real(), lo_k, hi_k);
        const double d = std::abs(zi - std::complex<double>(x));
        if (d < best) {
            best = d;
            r = x;
        }
    }
    for (int it = 0; it < 100; ++it) {
        const double fr = f(r);
        if (fr == 0.0)
            break;
        ((fr < 0.0) == (fa < 0.0) ? lo : hi) = r;
        const double d = A[1] + r * (2.0 * A[2] + 3.0 * r * A[3]);
        double next = d != 0.0 ? r - fr / d : 0.5 * (lo + hi);
        if (!(next > lo && next < hi))
            next = 0.5 * (lo + hi);
        if (std::abs(next - r) <= 4e-16 * (std::abs(r) + hi_k - lo_k)) {
            r = next;
            break;
        }
        r = next;
    }
    return true;
}

// 1 / |A'(r)| at a crossing r of W in [0, 1]; 0 if the line is tangent
// there, i.e. if |A'| is below what the rounding of A - W leaves of it: at a
// distance d from an extremum A' = A'' d and A - W = A'' d^2 / 2.
inline double inverse_slope(const double A[4], double W, double r)
{
    const double slope =
                     std::abs(A[1] + r * (2.0 * A[2] + 3.0 * r * A[3])),
                 curvature = std::abs(2.0 * A[2] + 6.0 * r * A[3]);
    const double rounding =
        4.0 * std::numeric_limits<double>::epsilon() *
        (std::abs(W) + std::abs(A[0]) + std::abs(A[1]) +
         std::abs(A[2]) + std::abs(A[3]));
    return slope * slope > 2.0 * curvature * rounding ? 1.0 / slope
                                                      : 0.0;
}

// 1 / |dW/d(axis)| at the line's crossing (line_crossing), 0 if none: the
// exact surface-integral form of int delta(W - f(xi)) dxi along the safe
// axis; d1 its first moment, r / |dW/d(axis)|.
inline void dos_moments(const double A[4], double W, double lo_k,
                        double hi_k,
                        const std::array<std::complex<double>, 3>& z,
                        double& d0, double& d1)
{
    d0 = d1 = 0.0;
    double r;
    if (!line_crossing(A, W, lo_k, hi_k, z, r))
        return;
    d0 = inverse_slope(A, W, r);
    d1 = r * d0;
}

// --- lines of any degree ---------------------------------------------
//
// A patch can be exactly quadratic, linear or constant along a line (A3 = 0,
// or nearly: then Cardano's formula divides by ~0 and loses every digit).
// The roots of A(x) - W are then those of the lower degree, solved exactly,
// and the integrals below take the degree into account; the missing roots
// are placed at infinity on the imaginary axis, where every consumer's
// filter (real, inside the line) ignores them.

// The roots of A3 x^3 + A2 x^2 + A1 x + A0: n of them (3, 2, 1, or 0 for a
// constant), A - W = lead * prod (x - z_r) over r < n.
struct LineRoots
{
    std::array<std::complex<double>, 3> z;
    int n;
    double lead;
};

inline LineRoots line_roots(double A3, double A2, double A1, double A0)
{
    // Cardano's formula unless the cubic coefficient is negligible next to
    // the others: then the third root lies beyond 1e10 of the line's scale
    constexpr double TOL = 1e-10;
    const std::complex<double> far(
        0.0, std::numeric_limits<double>::infinity());
    const double scale =
        std::max({std::abs(A2), std::abs(A1), std::abs(A0)});
    if (std::abs(A3) > TOL * scale) {
        LineRoots r{cardano_roots(A3, A2, A1, A0), 3, A3};
        // Cardano's formula loses accuracy as two roots approach each other
        // (a pair 2e-4 apart already costs ~ 2e-8 of the PV, one 2e-8
        // apart most of it): then the roots are settled as the kernel
        // settles a line's poles (rational::settle); the test, on every
        // line, without square roots (1 + |A2 / A3| bounds the roots'
        // scale)
        const double s = 1.0 + std::abs(A2 / A3), t = 1e-4 * s * s;
        if (std::norm(r.z[0] - r.z[1]) < t ||
            std::norm(r.z[0] - r.z[2]) < t ||
            std::norm(r.z[1] - r.z[2]) < t) {
            const double P[4] = {A0, A1, A2, A3};
            const bool near[3] = {true, true, true};
            rational::settle<3>(P, 3, r.z.data(), 3, near, 1.0, true);
        }
        return r;
    }
    if (std::abs(A2) > TOL * std::max(std::abs(A1), std::abs(A0))) {
        // a x^2 + b x + c, without cancellation
        const double a = A2, b = A1, c = A0;
        const double disc = b * b - 4.0 * a * c;
        if (disc < 0.0) {
            const double re = -b / (2.0 * a),
                         im = std::sqrt(-disc) / (2.0 * std::abs(a));
            return {{std::complex<double>(re, im),
                     std::complex<double>(re, -im), far},
                    2,
                    a};
        }
        const double q =
            -0.5 * (b + (b >= 0.0 ? 1.0 : -1.0) * std::sqrt(disc));
        if (q == 0.0) // b = c = 0: a double root at 0
            return {{std::complex<double>(0.0),
                     std::complex<double>(0.0), far},
                    2,
                    a};
        return {{std::complex<double>(q / a),
                 std::complex<double>(c / q), far},
                2,
                a};
    }
    if (A1 != 0.0 && std::abs(A1) > TOL * std::abs(A0))
        return {{std::complex<double>(-A0 / A1), far, far}, 1, A1};
    return {{far, far, far}, 0, A0};
}

// --- the PV moments from the roots -----------------------------------

// The closest pair of three roots, a and b, and the other one, c.
struct ClosestPair
{
    std::complex<double> a, b, c;

    explicit ClosestPair(const std::array<std::complex<double>, 3>& z)
        : a(z[1]), b(z[2]), c(z[0])
    {
        const double d01 = std::abs(z[0] - z[1]),
                     d02 = std::abs(z[0] - z[2]),
                     d12 = std::abs(z[1] - z[2]);
        if (d01 <= d02 && d01 <= d12) {
            a = z[0];
            b = z[1];
            c = z[2];
        }
        else if (d02 < d01 && d02 <= d12) {
            a = z[0];
            b = z[2];
            c = z[1];
        }
    }
    std::complex<double> center() const
    {
        return 0.5 * (a + b);
    }
};

// Whether two roots coincide to the accuracy they are known to.
inline bool coincide(std::complex<double> a, std::complex<double> b)
{
    return std::abs(a - b) < 1e-9 * (1.0 + std::abs(a));
}

// Whether the closest pair of three roots is to be merged into a double
// root at its center. Merging a pair of separation d costs ~ (d / D)^2
// relative, D the distance from its center to the interval's ends and the
// third root. Keeping it separate costs nothing for a conjugate pair (its
// two terms are conjugate: their sum is twice a real part, with no
// cancellation), but ~ eps D / d for two real roots, whose terms of size
// 1 / (d D) cancel to a result of size 1 / D^2. So: merge coinciding
// roots, where the separate poles break down, and a real pair below the
// crossover of the two errors, d = cbrt(eps) D, where both are ~
// eps^(2/3). A close conjugate pair next to an end of the interval (a line
// grazing the isosurface where it meets a leaf face, e.g. on a mirror
// plane) is not merged: its 1/sqrt behavior there needs the two poles.
inline bool to_merge(const ClosestPair& p, double lo, double hi)
{
    const std::complex<double> z0 = p.center(), sep = p.a - p.b;
    if (coincide(p.a, p.b))
        return true;
    if (std::abs(sep.imag()) > std::abs(sep.real()))
        return false;
    const double D = std::min(
        {std::abs(z0 - lo), std::abs(z0 - hi), std::abs(z0 - p.c)});
    static const double cbrt_eps =
        std::cbrt(std::numeric_limits<double>::epsilon());
    return std::abs(sep) < cbrt_eps * D;
}

// The integrals of the partial fractions without a phase: PlainLine's, with
// the logarithm of a root at an end cut off (clog).
struct CutoffLine : rational::PlainLine
{
    using PlainLine::PlainLine;
    std::complex<double> J1(std::complex<double> z) const
    {
        return clog(z, lo(), hi());
    }
};

// The PV moments m0 and (if with_m1) m1 = PV int {1, x} e^{i kappa x} dx /
// (W - A(x)) over the line (CutoffLine: kappa = 0; PhaseLine), from the
// partial fractions of 1 / prod (x - z_r), each integrated by the line's J1
// and J2 (int e^{i kappa x} / (x - z)^k dx). Two roots merged into a double
// one, z0, give, with D = z0 - zc,
//   1 / ((x - z0)^2 (x - zc)) = 1 / (D (x - z0)^2)
//                               + (1 / (x - zc) - 1 / (x - z0)) / D^2.
template<class Line>
void pv_moments(const LineRoots& r, const Line& line, bool with_m1,
                std::complex<double>& m0, std::complex<double>& m1)
{
    m0 = m1 = 0.0;
    if (r.lead == 0.0)
        return; // W on a flat band: no principal value
    const auto& z = r.z;
    const double one[1] = {1.0}, x[2] = {0.0, 1.0};
    if (r.n == 0) {
        m0 = line.poly(one, 0);
        m1 = line.poly(x, 1);
    }
    else if (r.n == 1) {
        m0 = line.J1(z[0]);
        m1 = line.poly(one, 0) + z[0] * m0;
    }
    else if (r.n == 2 && coincide(z[0], z[1])) {
        const std::complex<double> z0 = 0.5 * (z[0] + z[1]);
        m0 = line.J2(z0);
        if (with_m1)
            m1 = line.J1(z0) + z0 * m0;
    }
    else if (r.n == 2) {
        const std::complex<double> d = z[0] - z[1], j0 = line.J1(z[0]),
                                   j1 = line.J1(z[1]);
        m0 = (j0 - j1) / d;
        m1 = (z[0] * j0 - z[1] * j1) / d;
    }
    else if (const ClosestPair p(z);
             to_merge(p, line.lo(), line.hi())) {
        const std::complex<double> z0 = p.center(),
                                   D = safe_diff(z0, p.c),
                                   j0 = line.J1(z0), jc = line.J1(p.c);
        m0 = line.J2(z0) / D - (j0 - jc) / (D * D);
        m1 = z0 * m0 + (j0 - jc) / D;
    }
    else
        for (int k = 0; k < 3; ++k) {
            const std::complex<double>&u = z[k == 0 ? 1 : 0],
                  &v = z[k == 2 ? 1 : 2];
            const std::complex<double> j = line.J1(z[k]),
                                       den = safe_diff(z[k], u) *
                                             safe_diff(z[k], v);
            m0 += j / den;
            if (with_m1)
                m1 += z[k] * j / den;
        }
    m0 *= -1.0 / r.lead;
    m1 *= -1.0 / r.lead;
}

// Without a phase: Re PV int_lo^hi {1, x} dx / (W - A(x)).
inline std::array<double, 2> pv_moments(const LineRoots& r, double lo,
                                        double hi)
{
    std::complex<double> m0, m1;
    pv_moments(r, CutoffLine(lo, hi), true, m0, m1);
    return {m0.real(), m1.real()};
}

// The first of them alone.
inline double pv_integral(const LineRoots& r, double lo, double hi)
{
    std::complex<double> m0, m1;
    pv_moments(r, CutoffLine(lo, hi), false, m0, m1);
    return m0.real();
}

// A line's contribution at energies W outside the band's range along it,
// without roots: g = 0, N is 0 or the line, and Re G = span int_0^1 dt /
// (W - B(t)) (B: the band along the line, t in [0, 1]) by n-point
// Gauss-Legendre with a rigorous error bound, as for the pairs
// (pair_quadrature.cpp): with B's range [c - R, c + R] on [0, 1]
// (Bernstein), on the Bernstein ellipse E_r |B - c| <= R r^3, so the pole
// stays outside while R r^3 < |W - c| = G, and |1 / (W - B)| <= 1 / (G - R
// r^3) there. The rule's error must stay below 1e-15 of the integral,
// which exceeds 1 / (the largest distance from W to the range).
class FarLine
{
public:
    FarLine(const double A[4], double lo_k, double span,
            bool enabled = true)
        : enabled_(enabled)
    {
        line::restrict_cubic(A, lo_k, span, B_);
        const auto r = line::bernstein_range01(B_, 3);
        lo_ = r[0];
        hi_ = r[1];
        c_ = 0.5 * (lo_ + hi_);
        R_ = 0.5 * (hi_ - lo_);
    }

    bool add(double W, double span, double node_w, double& vol,
             double& regf, bool want_re_g)
    {
        if (!enabled_ || within(W))
            return false;
        if (!want_re_g) { // g = 0 and N a step: no rule needed
            if (W > hi_)
                vol += node_w * span;
            return true;
        }
        const int rule = pick_rule(W);
        if (rule < 0)
            return false;
        const std::vector<double>& b = values(rule);
        const line::GaussRule01& g = line::gauss_rule01(rule);
        double sum = 0.0;
        for (std::size_t i = 0; i < g.x.size(); ++i)
            sum += g.w[i] / (W - b[i]);
        regf += node_w * span * sum;
        if (W > hi_)
            vol += node_w * span;
        return true;
    }

    // The corner weights' version: whether the rule applies at W (the
    // same decision as add), and with want_re_g its two Gauss sums,
    // s0 = int_0^1 dt / (W - B(t)) and s1 = int_0^1 t dt / (W - B(t)).
    bool moments(double W, bool want_re_g, double& s0, double& s1)
    {
        s0 = s1 = 0.0;
        if (!enabled_ || within(W))
            return false;
        if (!want_re_g)
            return true;
        const int rule = pick_rule(W);
        if (rule < 0)
            return false;
        const std::vector<double>& b = values(rule);
        const line::GaussRule01& g = line::gauss_rule01(rule);
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const double f = g.w[i] / (W - b[i]);
            s0 += f;
            s1 += f * g.x[i];
        }
        return true;
    }

    // moments with the phase factor e^{i kappa x}, x = lo_k + span t:
    // s_p = int_0^1 t^p e^{i kappa x} dt / (W - B(t)) (the entire factor
    // grows by at most e^{|kappa| span (r - 1/r)/4} on the rule's ellipse,
    // a modest factor for |kappa| span <= pi)
    bool moments_phase(double W, double kappa, double lo_k, double span,
                       bool want_re_g, std::complex<double>& s0,
                       std::complex<double>& s1)
    {
        s0 = s1 = 0.0;
        if (!enabled_ || within(W))
            return false;
        if (!want_re_g)
            return true;
        const int rule = pick_rule(W);
        if (rule < 0)
            return false;
        const std::vector<double>& b = values(rule);
        const line::GaussRule01& g = line::gauss_rule01(rule);
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const std::complex<double> f =
                g.w[i] / (W - b[i]) *
                std::polar(1.0, kappa * (lo_k + span * g.x[i]));
            s0 += f;
            s1 += f * g.x[i];
        }
        return true;
    }

private:
    bool enabled_ = true; // false: never applies (tests)
    // Whether W is within the line's range, or within rounding of it: an
    // energy equal to the value at an end, up to rounding, must reach the
    // crossings (segment_1d::crossings puts such a root on the end), or
    // the node's crossing is counted by neither of the lines it ends.
    bool within(double W) const
    {
        const double tol = 1e-12 * (std::abs(lo_) + std::abs(hi_));
        return W >= lo_ - tol && W <= hi_ + tol;
    }
    // The smallest Gauss rule within tolerance at W (outside the range),
    // or -1 if none is.
    int pick_rule(double W) const
    {
        const double G = std::abs(W - c_);
        const double tol =
            1e-15 / std::max(std::abs(W - lo_), std::abs(W - hi_));
        int rule = -1;
        if (R_ <= 0.0)
            rule = 0; // constant along the line
        else {
            const double ratio =
                G / R_; // pole outside E_r for r^3 < ratio
            double n_needed = std::numeric_limits<double>::infinity();
            for (double frac : {0.25, 0.5, 0.8}) {
                const double r3 = frac * ratio;
                if (!(r3 > 1.01))
                    continue;
                const double log_r = std::log(r3) / 3.0;
                const double r2 = std::exp(2.0 * log_r);
                const double M = 1.0 / (G - R_ * r3);
                const double c = (32.0 / 15.0) * M / (r2 - 1.0);
                n_needed = std::min(n_needed,
                                    std::log(std::max(c / tol, 1.0)) /
                                        (2.0 * log_r));
            }
            for (int k = 0; k < line::N_GAUSS_RULES; ++k)
                if (line::GAUSS_RULE_SIZES[k] >= n_needed) {
                    rule = k;
                    break;
                }
        }
        return rule;
    }

    // B at the nodes of a rule, computed once per line.
    const std::vector<double>& values(int rule)
    {
        const line::GaussRule01& g = line::gauss_rule01(rule);
        std::vector<double>& b = at_[rule];
        if (b.empty()) {
            b.resize(g.x.size());
            for (std::size_t i = 0; i < g.x.size(); ++i)
                b[i] = line::eval_real(B_, 3, g.x[i]);
        }
        return b;
    }

    double B_[4], lo_, hi_, c_, R_;
    std::array<std::vector<double>, line::N_GAUSS_RULES> at_;
};

} // namespace cubic_line
} // namespace tres_serols
