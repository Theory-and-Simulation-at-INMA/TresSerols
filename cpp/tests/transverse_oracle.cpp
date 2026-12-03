// An independent reference for the certified leaves' transverse
// quadrature, for analysis (not a test, not part of the library).
//
// For every certified leaf of each patch it integrates N, g and Re G with
// exact line integrals along the certified axis (its own polynomial
// evaluation, root finder and partial fractions, in long double, and in
// quadruple precision for lines whose roots nearly coincide) and an
// error-controlled transverse rule: breakpoints only where the integrand
// is singular (the face cubics' real crossings on the inner lines; the
// edge crossings, the turning points and the extrema of the faces'
// stationary values on the outer axis), plain breakpoints spaced
// geometrically toward nearby singular points off the segment (complex
// crossings, real ones past an end), and panels of two 15-point
// Gauss-Kronrod rules, whose difference from one rule on the whole panel
// is the error estimate, bisected until the leaf is within tolerance.
// Next to it, the library's cube_scan on that leaf alone. From the library
// it uses only the leaf decomposition.
//
//   tres_serols_oracle input output [tolerance] [max panels]
//
// With TRES_SEROLS_ORACLE_LOG set, a line per patch on stderr as it
// finishes: its leaves, lines and time.
//
// input: the number of patches, then per patch "id depth n_energies", its
// 64 coefficients (c[16 i + 4 j + k] of x^i y^j z^k) and its energies.
// output: per certified leaf and energy, "id leaf axis volume range W" and
// N, g, Re G of the library and of the oracle, the oracle's error
// estimate (relative to the leaf's scales), its number of lines and the
// number of non-finite line values (0 unless the cap in adapt failed).

#include "bernstein_bridge.hpp"
#include "quadrature.hpp"

#include <Eigen/Dense>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <queue>
#include <string>
#include <vector>

using namespace tres_serols;

namespace
{

using Cubic = std::array<long double, 4>; // ascending

// 15-point Gauss-Kronrod on [-1, 1] (QUADPACK's qk15)
constexpr int NK = 15;
constexpr long double XK[NK] = {-0.991455371120812639206854697526329L,
                                -0.949107912342758524526189684047851L,
                                -0.864864423359769072789712788640926L,
                                -0.741531185599394439863864773280788L,
                                -0.586087235467691130294144845693013L,
                                -0.405845151377397166906606412076961L,
                                -0.207784955007898467600689403773245L,
                                0.0L,
                                0.207784955007898467600689403773245L,
                                0.405845151377397166906606412076961L,
                                0.586087235467691130294144845693013L,
                                0.741531185599394439863864773280788L,
                                0.864864423359769072789712788640926L,
                                0.949107912342758524526189684047851L,
                                0.991455371120812639206854697526329L};
constexpr long double WK[NK] = {0.022935322010529224963732008058970L,
                                0.063092092629978553290700663189204L,
                                0.104790010322250183839876322541518L,
                                0.140653259715525918745189590510238L,
                                0.169004726639267902826583426598550L,
                                0.190350578064785409913256402421014L,
                                0.204432940075298892414161999234649L,
                                0.209482141084727828012999174891714L,
                                0.204432940075298892414161999234649L,
                                0.190350578064785409913256402421014L,
                                0.169004726639267902826583426598550L,
                                0.140653259715525918745189590510238L,
                                0.104790010322250183839876322541518L,
                                0.063092092629978553290700663189204L,
                                0.022935322010529224963732008058970L};

constexpr long double REACH =
    0.25L; // complex crossings this close mark a panel

long double value(const Cubic& p, long double x)
{
    return p[0] + x * (p[1] + x * (p[2] + x * p[3]));
}

std::complex<long double> value(const Cubic& p,
                                std::complex<long double> x)
{
    return p[0] + x * (p[1] + x * (p[2] + x * p[3]));
}

long double deriv(const Cubic& p, long double x)
{
    return p[1] + x * (2 * p[2] + 3 * x * p[3]);
}

std::complex<long double> deriv(const Cubic& p,
                                std::complex<long double> x)
{
    return p[1] + x * (2.0L * p[2] + 3.0L * x * p[3]);
}

int degree(const Cubic& p)
{
    long double scale = 0;
    for (long double v : p)
        scale = std::max(scale, std::abs(v));
    int d = 3;
    while (d > 0 && std::abs(p[d]) <= 1e-14L * scale)
        --d;
    return d;
}

// All roots, from the companion matrix, polished by Newton.
std::vector<std::complex<long double>> roots(const Cubic& p)
{
    const int d = degree(p);
    if (d == 0)
        return {};
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(d, d);
    for (int i = 0; i < d; ++i)
        C(0, i) = double(-p[d - 1 - i] / p[d]);
    for (int i = 1; i < d; ++i)
        C(i, i - 1) = 1.0;
    const Eigen::VectorXcd ev = C.eigenvalues();
    std::vector<std::complex<long double>> out;
    for (int i = 0; i < d; ++i) {
        std::complex<long double> z(ev[i].real(), ev[i].imag());
        for (int it = 0; it < 8; ++it) {
            const std::complex<long double> dp = deriv(p, z);
            if (std::abs(dp) == 0)
                break;
            const std::complex<long double> step = value(p, z) / dp;
            if (!(std::abs(step) < 1e-3L * (1 + std::abs(z))))
                break; // a near-multiple root: keep the eigenvalue
            z -= step;
        }
        out.push_back(z);
    }
    return out;
}

std::vector<long double> real_roots_in(const Cubic& p, long double lo,
                                       long double hi, bool strict)
{
    std::vector<long double> out;
    const long double tol = 1e-12L * std::max<long double>(1, hi - lo);
    for (const std::complex<long double>& z : roots(p))
        if (std::abs(z.imag()) < tol) {
            const long double x = z.real();
            if (strict ? (x > lo && x < hi)
                       : (x >= lo - tol && x <= hi + tol))
                out.push_back(std::clamp(x, lo, hi));
        }
    std::sort(out.begin(), out.end());
    return out;
}

struct Q
{
    long double n = 0, g = 0, r = 0;
    Q& operator+=(const Q& o)
    {
        n += o.n;
        g += o.g;
        r += o.r;
        return *this;
    }
};
Q operator*(long double w, const Q& q)
{
    return {w * q.n, w * q.g, w * q.r};
}

// The line integrals on the line with cubic A (ascending, in the certified
// coordinate) over [ya, yb]: N the length where E < W, g = 1 / |E'| at the
// crossing, Re G = PV int dy / (W - E). With two roots closer than 1e-7 of
// the line (ill) the partial fractions cancel; line_integrals_quad redoes
// the line.
Q line_integrals(Cubic p, long double W, long double ya, long double yb,
                 bool& ill)
{
    ill = false;
    p[0] -= W;
    const long double span = yb - ya, fa = value(p, ya),
                      fb = value(p, yb);
    Q q;
    bool crossing = false;
    long double r = 0;
    if (fa < 0 && fb < 0)
        q.n = span;
    else if ((fa < 0) != (fb < 0)) {
        crossing = true;
        long double lo = ya, hi = yb;
        r = (lo + hi) / 2;
        for (int it = 0; it < 200; ++it) {
            const long double f = value(p, r);
            ((f < 0) == (fa < 0) ? lo : hi) = r;
            const long double d = deriv(p, r);
            long double nr = d != 0 ? r - f / d : (lo + hi) / 2;
            if (!(nr > lo && nr < hi))
                nr = (lo + hi) / 2;
            if (std::abs(nr - r) <= 1e-19L * (1 + std::abs(r))) {
                r = nr;
                break;
            }
            r = nr;
        }
        q.n = fa < 0 ? r - ya : yb - r;
        q.g = 1 / std::abs(deriv(p, r));
    }
    const int d = degree(p);
    if (d == 0) {
        q.r = -span / p[0];
        return q;
    }
    const std::vector<std::complex<long double>> z = roots(p);
    long double sep = HUGE_VALL;
    for (std::size_t i = 0; i < z.size(); ++i)
        for (std::size_t j = i + 1; j < z.size(); ++j)
            sep = std::min(sep, std::abs(z[i] - z[j]));
    if (sep < 1e-7L * span) {
        ill = true; // the partial fractions cancel: line_integrals_quad
        return q;
    }
    const long double tiny = 1e-18L * span;
    long double s = 0;
    for (const std::complex<long double>& zk : z) {
        if (crossing && std::abs(zk - std::complex<long double>(r)) <
                            1e-9L * span) {
            s += std::log(std::max(std::abs(yb - r), tiny) /
                          std::max(std::abs(ya - r), tiny)) /
                 deriv(p, r);
        }
        else if (std::abs(zk.imag()) < 1e-15L * span) {
            const long double x = zk.real();
            s += std::log(std::max(std::abs(yb - x), tiny) /
                          std::max(std::abs(ya - x), tiny)) /
                 deriv(p, x);
        }
        else
            s += ((std::log(std::complex<long double>(yb) - zk) -
                   std::log(std::complex<long double>(ya) - zk)) /
                  deriv(p, zk))
                     .real();
    }
    q.r = -s;
    return q;
}

// --- nearly coincident roots in quadruple precision ------------------
//
// Next to a double root (a mirror face, where dE/dy = 0 on the whole face,
// makes every line along the face crossing curve one) the line integrals
// are large but determined by the patch's coefficients, which are exact
// doubles: the line's cubic, its roots and its partial fractions in 113-bit
// binary floating point (34 digits; Boost.Multiprecision's pure C++
// cpp_bin_float_quad) resolve roots down to ~1e-15 apart.

using Quad = boost::multiprecision::cpp_bin_float_quad;
using ComplexQuad = boost::multiprecision::cpp_complex_quad;
using CubicQ = std::array<Quad, 4>;

Quad value_q(const CubicQ& p, const Quad& x)
{
    return p[0] + x * (p[1] + x * (p[2] + x * p[3]));
}

ComplexQuad value_q(const CubicQ& p, const ComplexQuad& x)
{
    return ComplexQuad(p[0]) +
           x * (ComplexQuad(p[1]) +
                x * (ComplexQuad(p[2]) + x * ComplexQuad(p[3])));
}

Quad deriv_q(const CubicQ& p, const Quad& x)
{
    return p[1] + x * (2 * p[2] + 3 * x * p[3]);
}

ComplexQuad deriv_q(const CubicQ& p, const ComplexQuad& x)
{
    return ComplexQuad(p[1]) +
           x * (ComplexQuad(2 * p[2]) + x * ComplexQuad(3 * p[3]));
}

// the cubic along axis d through q (q[d] ignored), in quad
CubicQ along_q(const double c[64], int d, const long double q[3])
{
    CubicQ A{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) {
                const int e[3] = {i, j, k};
                Quad t = c[16 * i + 4 * j + k];
                for (int m = 0; m < 3; ++m)
                    if (m != d)
                        for (int r = 0; r < e[m]; ++r)
                            t *= Quad(q[m]);
                A[e[d]] += t;
            }
    return A;
}

Q line_integrals_quad(CubicQ p, const Quad& W, const Quad& ya,
                      const Quad& yb)
{
    using boost::multiprecision::abs;
    using boost::multiprecision::log;
    p[0] -= W;
    const Quad span = yb - ya, fa = value_q(p, ya), fb = value_q(p, yb);
    Q out;
    bool crossing = false;
    Quad r = 0;
    if (fa < 0 && fb < 0)
        out.n = static_cast<long double>(span);
    else if ((fa < 0) != (fb < 0)) {
        crossing = true;
        Quad lo = ya, hi = yb;
        r = (lo + hi) / 2;
        for (int it = 0; it < 400; ++it) {
            const Quad f = value_q(p, r);
            if ((f < 0) == (fa < 0))
                lo = r;
            else
                hi = r;
            const Quad dv = deriv_q(p, r);
            Quad nr = dv != 0 ? Quad(r - f / dv) : Quad((lo + hi) / 2);
            if (!(nr > lo && nr < hi))
                nr = (lo + hi) / 2;
            if (abs(nr - r) <= Quad(1e-33) * (1 + abs(r))) {
                r = nr;
                break;
            }
            r = nr;
        }
        out.n = static_cast<long double>(fa < 0 ? Quad(r - ya)
                                                : Quad(yb - r));
        out.g = static_cast<long double>(1 / abs(deriv_q(p, r)));
    }
    // the roots: the double-precision ones, polished by Newton in quad
    Cubic pl;
    for (int k = 0; k < 4; ++k)
        pl[k] = static_cast<long double>(p[k]);
    std::vector<ComplexQuad> z;
    for (const std::complex<long double>& z0 : roots(pl)) {
        ComplexQuad zq(Quad(z0.real()), Quad(z0.imag()));
        for (int it = 0; it < 400; ++it) {
            const ComplexQuad dv = deriv_q(p, zq);
            if (abs(dv) == 0)
                break;
            const ComplexQuad step = value_q(p, zq) / dv;
            zq -= step;
            if (abs(step) <= Quad(1e-33) * (1 + abs(zq)))
                break;
        }
        z.push_back(zq);
    }
    // PV int dy / (W - E) = -sum_k [ln(y - z_k)]_ya^yb / p'(z_k)
    const Quad tiny = Quad(1e-33) * span;
    auto log_ratio = [&](const Quad& x) {
        const Quad b = abs(yb - x), a = abs(ya - x);
        return Quad(log((b > tiny ? b : tiny) / (a > tiny ? a : tiny)));
    };
    Quad s = 0;
    for (const ComplexQuad& zk : z) {
        if (crossing && abs(zk - ComplexQuad(r)) < Quad(1e-20) * span)
            s += log_ratio(r) / deriv_q(p, r);
        else if (abs(zk.imag()) < Quad(1e-30) * span) {
            const Quad x = zk.real();
            s += log_ratio(x) / deriv_q(p, x);
        }
        else
            s += ((log(ComplexQuad(yb) - zk) -
                   log(ComplexQuad(ya) - zk)) /
                  deriv_q(p, zk))
                     .real();
    }
    out.r = static_cast<long double>(-s);
    return out;
}

// --- the transverse rule ---------------------------------------------

struct Panel
{
    long double end, L, sign;
    int k;
    long double t0, t1;
    Q value;
    std::array<long double, 3> err;
};

// The 15-point Kronrod rule on [t0, t1] after x = end + sign L t^k.
template<class F>
Q kronrod(long double end, long double L, long double sign, int k,
          long double t0, long double t1, const F& f)
{
    Q kq;
    for (int i = 0; i < NK; ++i) {
        const long double t = t0 + (t1 - t0) * (XK[i] + 1) / 2;
        const long double x =
            end + sign * L * std::pow(t, static_cast<long double>(k));
        const long double jac =
            (t1 - t0) / 2 * L * k *
            std::pow(t, static_cast<long double>(k - 1));
        kq += (WK[i] * jac) * f(x);
    }
    return kq;
}

// A panel's value is the Kronrod rule on its two halves, its error the
// difference from the rule on the whole: a peak near the panel (a
// singular point just past its end) that the rule and its embedded Gauss
// rule both miss, sampling only its tail, shows up against the halves,
// which resolve it better (an estimate from a rule and its embedded rule
// alone, such as QUADPACK's |K15 - G7|, misses such a peak).
template<class F>
Panel make_panel(long double end, long double L, long double sign,
                 int k, long double t0, long double t1, const F& f)
{
    Panel p{end, L, sign, k, t0, t1, {}, {}};
    const long double m = (t0 + t1) / 2;
    const Q whole = kronrod(end, L, sign, k, t0, t1, f);
    p.value = kronrod(end, L, sign, k, t0, m, f);
    p.value += kronrod(end, L, sign, k, m, t1, f);
    p.err = {std::abs(p.value.n - whole.n),
             std::abs(p.value.g - whole.g),
             std::abs(p.value.r - whole.r)};
    return p;
}

// [a, b] with substitutions of power ka at a, kb at b (0: none)
template<class F>
std::vector<Panel> segment_panels(long double a, long double b, int ka,
                                  int kb, const F& f)
{
    if (ka && kb) {
        const long double m = (a + b) / 2;
        return {make_panel(a, m - a, 1, ka, 0, 1, f),
                make_panel(b, b - m, -1, kb, 0, 1, f)};
    }
    if (ka)
        return {make_panel(a, b - a, 1, ka, 0, 1, f)};
    if (kb)
        return {make_panel(b, b - a, -1, kb, 0, 1, f)};
    return {make_panel(a, b - a, 1, 1, 0, 1, f)};
}

// Bisect the panels with the largest normalized errors until the sum of
// the refinable ones is within tol. A panel whose nearest node would come
// within 1e-11 of its end (relative to the coordinates) is final: next to
// a singular point (a double root at a line's end, where the line's PV
// integral diverges) the lines' values depend on E - W at the end, which
// the rounding of their coefficients (1e-16) does not determine closer
// than that. Its error estimate is accepted, reported in the total, and
// does not hold up the others. Returns the integral and the total
// estimate, the final panels' included.
template<class F>
std::pair<Q, long double> adapt(std::vector<Panel> panels,
                                const long double scale[3],
                                long double tol, int max_panels,
                                const F& f)
{
    auto norm = [&](const Panel& p) {
        return std::max({p.err[0] / scale[0], p.err[1] / scale[1],
                         p.err[2] / scale[2]});
    };
    using Item = std::pair<long double, std::size_t>;
    std::priority_queue<Item> heap;
    std::vector<Panel> all = std::move(panels);
    std::vector<bool> live(all.size(), true);
    long double total = 0, accepted = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        heap.push({norm(all[i]), i});
        total += norm(all[i]);
    }
    int count = int(all.size());
    while (!heap.empty() && total > tol && count < max_panels) {
        const auto [e, i] = heap.top();
        heap.pop();
        const Panel p = all[i];
        const long double half = (p.t1 - p.t0) / 2;
        const long double t_near = p.t0 + half * (XK[0] + 1) / 2;
        if (p.L * std::pow(t_near, static_cast<long double>(p.k)) <
            1e-11L * (std::abs(p.end) + p.L)) {
            total -= e;
            accepted += e;
            continue;
        }
        live[i] = false;
        total -= e;
        const long double m = p.t0 + half;
        for (const auto& [u0, u1] :
             {std::pair{p.t0, m}, std::pair{m, p.t1}}) {
            all.push_back(
                make_panel(p.end, p.L, p.sign, p.k, u0, u1, f));
            live.push_back(true);
            heap.push({norm(all.back()), all.size() - 1});
            total += norm(all.back());
            ++count;
        }
    }
    Q sum;
    for (std::size_t i = 0; i < all.size(); ++i)
        if (live[i])
            sum += all[i].value;
    return {sum, total + accepted};
}

// The ends (kind 0), real crossings of W (kind k_real) and real parts of
// complex crossings near [lo, hi] (kind 0) of the cubics.
std::vector<std::pair<long double, int>> breakpoints(
    const std::vector<Cubic>& cubics, long double lo, long double hi,
    long double W, int k_real)
{
    std::map<long double, int> bp{{lo, 0}, {hi, 0}};
    const long double reach = REACH * (hi - lo);
    for (Cubic q : cubics) {
        q[0] -= W;
        for (const std::complex<long double>& z : roots(q)) {
            const long double x = z.real();
            if (x > lo && x < hi &&
                std::abs(z.imag()) < 1e-12L * (hi - lo)) {
                bp[x] = std::max(bp[x], k_real);
                continue;
            }
            // a singular point off the segment (complex, or real past an
            // end) at distance d from its nearest point x0: plain
            // breakpoints at x0 +- d 2^k, so that the panels shrink
            // toward it down to its own scale (where the error estimate
            // sees it; from much larger panels both rules can miss it)
            const long double x0 = std::clamp(x, lo, hi),
                              d = std::abs(
                                  z - std::complex<long double>(x0));
            if (!(d < reach) || d <= 1e-12L * (hi - lo))
                continue;
            if (x0 > lo && x0 < hi)
                bp.emplace(x0, 0);
            for (long double step = d; step < hi - lo; step *= 2)
                for (long double y : {x0 - step, x0 + step})
                    if (y > lo && y < hi)
                        bp.emplace(y, 0);
        }
    }
    std::vector<std::pair<long double, int>> out;
    for (const auto& [x, k] : bp) {
        if (!out.empty() && x - out.back().first < 1e-12L * (hi - lo))
            out.back().second = std::max(out.back().second, k);
        else
            out.push_back({x, k});
    }
    out.back().first = hi;
    return out;
}

class OracleLeaf
{
public:
    OracleLeaf(const double c[64], const Leaf& leaf, long double tol,
               int max_panels)
        : c_(c), tol_(tol), max_panels_(max_panels)
    {
        a_ = leaf.axis;
        int oa, ob;
        if (a_ == 0) {
            oa = 1;
            ob = 2;
        }
        else if (a_ == 1) {
            oa = 0;
            ob = 2;
        }
        else {
            oa = 0;
            ob = 1;
        }
        inner_ = leaf.transverse_inner_local_axis == 0 ? oa : ob;
        outer_ = leaf.transverse_inner_local_axis == 0 ? ob : oa;
        for (int d = 0; d < 3; ++d) {
            lo_[d] = leaf.lo[d];
            hi_[d] = leaf.hi[d];
        }
        volume_ =
            (hi_[0] - lo_[0]) * (hi_[1] - lo_[1]) * (hi_[2] - lo_[2]);
        long double emin = HUGE_VALL, emax = -HUGE_VALL;
        for (int i = 0; i <= 4; ++i)
            for (int j = 0; j <= 4; ++j)
                for (int k = 0; k <= 4; ++k) {
                    const long double q[3] = {
                        lo_[0] + (hi_[0] - lo_[0]) * i / 4,
                        lo_[1] + (hi_[1] - lo_[1]) * j / 4,
                        lo_[2] + (hi_[2] - lo_[2]) * k / 4};
                    const long double e = value(along(a_, q), q[a_]);
                    emin = std::min(emin, e);
                    emax = std::max(emax, e);
                }
        range_ = std::max<long double>(emax - emin, 1e-300L);
        scale_[0] = volume_;
        scale_[1] = scale_[2] = volume_ / range_;
    }

    long double volume() const
    {
        return volume_;
    }
    long double range() const
    {
        return range_;
    }

    // N, g, Re G at W; the error estimate (normalized) and the line count
    Q integrate(long double W, long double& err, long& lines, long& bad)
    {
        lines_ = 0;
        bad_ = 0;
        const long double olo = lo_[outer_], ohi = hi_[outer_];
        std::vector<Cubic> edges;
        for (int f = 0; f < 2; ++f)
            for (long double iv : {lo_[inner_], hi_[inner_]})
                edges.push_back(edge_cubic(f, iv));
        std::map<long double, int> bp;
        for (const auto& [x, k] : breakpoints(edges, olo, ohi, W, 2))
            bp[x] = std::max(bp[x], k);
        for (long double t : stationary_extrema())
            if (t > olo && t < ohi)
                bp.emplace(t, 0);
        for (long double t : turning_points(W))
            bp[t] = 2;
        std::vector<std::pair<long double, int>> v(bp.begin(),
                                                   bp.end());
        auto f = [&](long double o) { return inner_integral(o, W); };
        std::vector<Panel> panels;
        for (std::size_t i = 0; i + 1 < v.size(); ++i)
            if (v[i + 1].first - v[i].first > 1e-14L * (ohi - olo))
                for (Panel& p :
                     segment_panels(v[i].first, v[i + 1].first,
                                    v[i].second, v[i + 1].second, f))
                    panels.push_back(p);
        const auto [q, e] = adapt(panels, scale_, tol_, max_panels_, f);
        err = e;
        lines = lines_;
        bad = bad_;
        return q;
    }

private:
    // the cubic along axis d through the point q (q[d] ignored)
    Cubic along(int d, const long double q[3]) const
    {
        Cubic A{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) {
                    const int e[3] = {i, j, k};
                    long double t = c_[16 * i + 4 * j + k];
                    for (int m = 0; m < 3; ++m)
                        if (m != d)
                            t *= std::pow(
                                q[m], static_cast<long double>(e[m]));
                    A[e[d]] += t;
                }
        return A;
    }

    // face f (0: lo, 1: hi along the certified axis) along the inner axis at
    // outer o, and along the outer axis at inner iv
    Cubic face_cubic(int f, long double o) const
    {
        long double q[3];
        q[a_] = f ? hi_[a_] : lo_[a_];
        q[outer_] = o;
        q[inner_] = 0;
        return along(inner_, q);
    }
    Cubic edge_cubic(int f, long double iv) const
    {
        long double q[3];
        q[a_] = f ? hi_[a_] : lo_[a_];
        q[inner_] = iv;
        q[outer_] = 0;
        return along(outer_, q);
    }

    Q line_at(long double o, long double i, long double W)
    {
        ++lines_;
        long double q[3];
        q[outer_] = o;
        q[inner_] = i;
        q[a_] = 0;
        bool ill;
        Q v = line_integrals(along(a_, q), W, lo_[a_], hi_[a_], ill);
        if (ill)
            v = line_integrals_quad(along_q(c_, a_, q), Quad(W),
                                    Quad(lo_[a_]), Quad(hi_[a_]));
        // (a non-finite value would mean an exact double root on a node,
        // and is counted)
        for (long double x : {v.n, v.g, v.r})
            if (!std::isfinite(x))
                ++bad_;
        return v;
    }

    Q inner_integral(long double o, long double W)
    {
        const std::vector<Cubic> faces{face_cubic(0, o),
                                       face_cubic(1, o)};
        const auto bp =
            breakpoints(faces, lo_[inner_], hi_[inner_], W, 4);
        auto f = [&](long double i) { return line_at(o, i, W); };
        std::vector<Panel> panels;
        for (std::size_t k = 0; k + 1 < bp.size(); ++k)
            for (Panel& p :
                 segment_panels(bp[k].first, bp[k + 1].first,
                                bp[k].second, bp[k + 1].second, f))
                panels.push_back(p);
        const long double L = hi_[outer_] - lo_[outer_];
        const long double scale[3] = {scale_[0] / L, scale_[1] / L,
                                      scale_[2] / L};
        return adapt(panels, scale, tol_ / 10, max_panels_, f).first;
    }

    // face f's stationary points along the inner axis at outer o, inside:
    // (position, value)
    std::vector<std::pair<long double, long double>> stationary(
        int f, long double o) const
    {
        const Cubic q = face_cubic(f, o);
        const Cubic d{q[1], 2 * q[2], 3 * q[3], 0};
        std::vector<std::pair<long double, long double>> out;
        for (long double r :
             real_roots_in(d, lo_[inner_], hi_[inner_], true))
            out.push_back({r, value(q, r)});
        return out;
    }

    std::vector<long double> turning_points(long double W) const
    {
        std::vector<long double> out;
        const int n = 64;
        const long double olo = lo_[outer_], ohi = hi_[outer_];
        for (int f = 0; f < 2; ++f) {
            std::vector<
                std::vector<std::pair<long double, long double>>>
                vals;
            for (int j = 0; j <= n; ++j)
                vals.push_back(
                    stationary(f, olo + (ohi - olo) * j / n));
            for (int j = 0; j < n; ++j) {
                const auto &va = vals[j], &vb = vals[j + 1];
                if (va.size() != vb.size())
                    continue;
                for (std::size_t k = 0; k < va.size(); ++k) {
                    if (!((va[k].second - W) * (vb[k].second - W) < 0))
                        continue;
                    long double a = olo + (ohi - olo) * j / n,
                                b = olo + (ohi - olo) * (j + 1) / n;
                    for (int it = 0; it < 80; ++it) {
                        const long double m = (a + b) / 2;
                        const auto sm = stationary(f, m);
                        if (sm.size() != va.size())
                            break;
                        ((va[k].second - W) * (sm[k].second - W) < 0
                             ? b
                             : a) = m;
                    }
                    out.push_back((a + b) / 2);
                }
            }
        }
        return out;
    }

    const std::vector<long double>& stationary_extrema()
    {
        if (extrema_done_)
            return extrema_;
        extrema_done_ = true;
        const int n = 64;
        const long double olo = lo_[outer_], ohi = hi_[outer_];
        for (int f = 0; f < 2; ++f) {
            std::vector<
                std::vector<std::pair<long double, long double>>>
                vals;
            for (int j = 0; j <= n; ++j)
                vals.push_back(
                    stationary(f, olo + (ohi - olo) * j / n));
            for (int j = 1; j < n; ++j) {
                const auto &l = vals[j - 1], &m = vals[j],
                           &r = vals[j + 1];
                if (l.size() != m.size() || m.size() != r.size())
                    continue;
                for (std::size_t k = 0; k < m.size(); ++k) {
                    if ((m[k].second - l[k].second) *
                            (r[k].second - m[k].second) >
                        0)
                        continue;
                    const long double sgn =
                        m[k].second < l[k].second ? 1 : -1;
                    long double a = olo + (ohi - olo) * (j - 1) / n,
                                b = olo + (ohi - olo) * (j + 1) / n;
                    const long double gr = 0.6180339887498948482L;
                    for (int it = 0; it < 100; ++it) {
                        const long double c1 = b - gr * (b - a),
                                          c2 = a + gr * (b - a);
                        const auto s1 = stationary(f, c1),
                                   s2 = stationary(f, c2);
                        if (s1.size() != m.size() ||
                            s2.size() != m.size())
                            break;
                        (sgn * s1[k].second < sgn * s2[k].second ? b
                                                                 : a) =
                            sgn * s1[k].second < sgn * s2[k].second
                                ? c2
                                : c1;
                    }
                    extrema_.push_back((a + b) / 2);
                }
            }
        }
        return extrema_;
    }

    const double* c_;
    long double tol_;
    int max_panels_;
    int a_, inner_, outer_;
    long double lo_[3], hi_[3], volume_, range_, scale_[3];
    long lines_ = 0, bad_ = 0;
    std::vector<long double> extrema_;
    bool extrema_done_ = false;
};

struct Patch
{
    long id;
    int depth;
    std::array<double, 64> c;
    std::vector<double> W;
};

} // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        fmt::print(stderr,
                   "usage: {} input output [tolerance] [max panels]\n",
                   argv[0]);
        return 1;
    }
    const long double tol = argc > 3 ? std::stold(argv[3]) : 1e-6L;
    const int max_panels = argc > 4 ? std::stoi(argv[4]) : 4000;
    std::ifstream in(argv[1]);
    long n_patches;
    in >> n_patches;
    std::vector<Patch> patches(n_patches);
    for (Patch& p : patches) {
        std::size_t n_e;
        in >> p.id >> p.depth >> n_e;
        for (double& v : p.c)
            in >> v;
        p.W.resize(n_e);
        for (double& v : p.W)
            in >> v;
    }
    std::vector<std::string> lines(patches.size());
    const bool log = std::getenv("TRES_SEROLS_ORACLE_LOG") != nullptr;
#pragma omp parallel for schedule(dynamic)
    for (long pi = 0; pi < n_patches; ++pi) {
        const auto start = std::chrono::steady_clock::now();
        long patch_lines = 0;
        const Patch& p = patches[pi];
        const std::vector<Leaf> leaves =
            build_leaf_decomposition(p.c.data(), p.depth);
        std::string out;
        for (std::size_t li = 0; li < leaves.size(); ++li) {
            const Leaf& leaf = leaves[li];
            if (leaf.axis < 0)
                continue;
            const std::size_t n = p.W.size();
            std::vector<double> vol(n), reg(n), dos(n);
            cube_scan(p.c.data(), {leaf}, p.W, vol, reg, dos);
            OracleLeaf oracle(p.c.data(), leaf, tol, max_panels);
            for (std::size_t w = 0; w < n; ++w) {
                long double err;
                long count, bad;
                const Q q = oracle.integrate(p.W[w], err, count, bad);
                patch_lines += count;
                out += fmt::format(
                    "{} {} {} {:.17g} {:.17g} {:.17g} {:.17g} {:.17g} "
                    "{:.17g} {:.17g} {:.17g} {:.17g} {:.3g} {} {}\n",
                    p.id, li, leaf.axis, double(oracle.volume()),
                    double(oracle.range()), p.W[w], vol[w], dos[w],
                    reg[w], double(q.n), double(q.g), double(q.r),
                    double(err), count, bad);
            }
        }
        lines[pi] = out;
        if (log)
            fmt::print(stderr,
                       "patch {}: {} leaves, {} lines, {:.1f} s\n",
                       p.id, leaves.size(), patch_lines,
                       std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count());
    }
    std::FILE* fp = std::fopen(argv[2], "w");
    for (const std::string& s : lines)
        fmt::print(fp, "{}", s);
    std::fclose(fp);
    return 0;
}
