// The moments of one band along a line against the phase of a supercell
// Green's function, for the projected quantities in one and two
// dimensions: with the band a polynomial A(x),
//   d_p = int_lo^hi x^p e^{i kappa x} delta(W - A(x)) dx,
//   v_p = PV int_lo^hi x^p e^{i kappa x} dx / (W - A(x)),   p <= 5,
// the delta part from the real roots of A - W inside [lo, hi], the PV part
// from the partial fractions of x^p / (A - W), each pole integrated
// exactly against the phase (PhaseLine::J1; a close pair merged into a
// double root, PhaseLine::J2), or by the line's 16-point rule when every
// pole is far from it.
#pragma once

#include "phase_line.hpp"
#include "poly_roots.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

namespace tres_serols::phase_moments
{

using Cx = std::complex<double>;

// the largest degree of A and the largest power p
constexpr int MAX_DEGREE = 8;
constexpr int MAX_POWER = 5;

using Values = std::array<Cx, MAX_POWER + 1>;

// A - W and its roots, shared by the lines (intervals, phases) along which
// A is integrated.
struct Roots
{
    double P[MAX_DEGREE + 1] = {}; // A - W, ascending
    int degree = 0;                // A's nominal degree
    int n = 0;                     // the effective degree
    Cx z[MAX_DEGREE];
    bool zero = false; // A - W identically zero

    Roots(const double* A, int degree_, double W) : degree(degree_)
    {
        for (int k = 0; k <= degree; ++k)
            P[k] = A[k];
        P[0] -= W;
        n = poly_roots(P, degree, z);
        zero = n == 0 && P[0] == 0.0;
    }
};

namespace detail
{

inline Cx nonzero(Cx d)
{
    return std::abs(d) < 1e-300 ? Cx(1e-300) : d;
}

// The index pair of the closest roots to merge into a double root (the
// criterion of cubic_line::merge_closest: their separation negligible
// next to the distance to the other poles and the line's ends, or so
// small that separate poles would cancel to noise), or {-1, -1}.
inline std::array<int, 2> merged_pair(const Cx* z, int n, double lo,
                                      double hi)
{
    if (n < 2)
        return {-1, -1};
    int a = 0, b = 1;
    double d = std::abs(z[0] - z[1]);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (std::abs(z[i] - z[j]) < d) {
                d = std::abs(z[i] - z[j]);
                a = i;
                b = j;
            }
    const Cx z0 = 0.5 * (z[a] + z[b]);
    double D = std::min(std::abs(z0 - lo), std::abs(z0 - hi));
    for (int k = 0; k < n; ++k)
        if (k != a && k != b)
            D = std::min(D, std::abs(z0 - z[k]));
    if (d < 1e-9 * (1.0 + std::abs(z0)) || (d < 1e-3 && d < 1e-3 * D))
        return {a, b};
    return {-1, -1};
}

// int_lo^hi q(x) e^{i kappa x} dx for a real polynomial q
inline Cx poly(const PhaseLine& line, const double* q, int degree)
{
    return line.poly(q, degree);
}

} // namespace detail

// The moments p = 0 ... max_p (<= MAX_POWER) of A along `line`: delta
// (d) and, with want_re_g, PV (v).
inline void moments(const Roots& r, const PhaseLine& line, int max_p,
                    bool want_re_g, Values& d, Values& v)
{
    d.fill(0.0);
    v.fill(0.0);
    const double lo = line.lo(), hi = line.hi(), span = hi - lo;
    if (r.zero)
        return;
    if (r.n == 0) {
        // A constant (and not W): no crossings, PV x^p / (W - A)
        if (want_re_g)
            for (int p = 0; p <= max_p; ++p) {
                double q[MAX_POWER + 1] = {};
                q[p] = 1.0;
                v[p] = detail::poly(line, q, p) / -r.P[0];
            }
        return;
    }
    const int n = r.n;
    const Cx* z = r.z;
    const double lead = r.P[n];
    // every pole farther than twice the line's length from it: no
    // crossings, and the 16-point rule integrates x^p / (W - A) to
    // rounding (the Bernstein ellipse through the nearest pole has rho >
    // 7)
    bool far = true;
    for (int i = 0; i < n && far; ++i) {
        const double re = z[i].real();
        const double dist =
            (re >= lo && re <= hi)
                ? std::abs(z[i].imag())
                : std::min(std::abs(z[i] - lo), std::abs(z[i] - hi));
        far = dist > 2.0 * span;
    }
    if (far) {
        if (!want_re_g)
            return;
        const double* x = line.nodes();
        const double* w = line.weights();
        for (int j = 0; j < 16; ++j) {
            double a = 0.0;
            for (int k = r.degree; k >= 0; --k)
                a = a * x[j] + r.P[k];
            Cx e = -w[j] / a * line.node_phases()[j];
            for (int p = 0; p <= max_p; ++p) {
                v[p] += e;
                e *= x[j];
            }
        }
        return;
    }
    // the delta part: the crossings inside, 1 / |A'|
    for (int i = 0; i < n; ++i) {
        if (!(std::abs(z[i].imag()) < 1e-9 * (1.0 + std::abs(z[i])) &&
              z[i].real() >= lo && z[i].real() < hi))
            continue;
        const double x = z[i].real();
        double dA = 0.0;
        for (int k = n; k >= 1; --k)
            dA = dA * x + k * r.P[k];
        if (!(std::abs(dA) > 1e-300))
            continue;
        Cx e = line.phase(x) / std::abs(dA);
        for (int p = 0; p <= max_p; ++p) {
            d[p] += e;
            e *= x;
        }
    }
    if (!want_re_g)
        return;
    // the PV part, 1 / (W - A) = -1 / P: x^p = q P + rem (division when
    // p >= n), rem / P by partial fractions
    const std::array<int, 2> pair = detail::merged_pair(z, n, lo, hi);
    for (int p = 0; p <= max_p; ++p) {
        double rem[MAX_DEGREE + MAX_POWER + 1] = {};
        rem[p] = 1.0;
        double q[MAX_POWER + 1] = {};
        int q_degree = -1;
        if (p >= n) {
            q_degree = p - n;
            for (int e = p; e >= n; --e) {
                const double qe = rem[e] / lead;
                q[e - n] = qe;
                for (int i = 0; i <= n; ++i)
                    rem[e - n + i] -= qe * r.P[i];
            }
        }
        // the remainder's degree is below n
        auto num = [&](Cx x) {
            Cx s = 0.0;
            for (int e = n - 1; e >= 0; --e)
                s = s * x + rem[e];
            return s;
        };
        auto dnum = [&](Cx x) {
            Cx s = 0.0;
            for (int e = n - 1; e >= 1; --e)
                s = s * x + double(e) * rem[e];
            return s;
        };
        Cx s = 0.0;
        if (pair[0] < 0) {
            for (int i = 0; i < n; ++i) {
                Cx den = lead;
                for (int k = 0; k < n; ++k)
                    if (k != i)
                        den *= detail::nonzero(z[i] - z[k]);
                s += num(z[i]) / den * line.J1(z[i]);
            }
        }
        else {
            // N / (lead (x - z0)^2 Q), Q the other roots' product:
            //   a / (x - z0)^2 + b / (x - z0) + sum_c c_c / (x - z_c),
            //   a = N(z0) / Q(z0), b = (N / Q)'(z0),
            //   c_c = N(z_c) / ((z_c - z0)^2 Q_c'(z_c))
            Cx z0 = 0.5 * (z[pair[0]] + z[pair[1]]);
            if (std::abs(z0.imag()) < 1e-6) // a conjugate pair
                z0 = z0.real();
            Cx Q = 1.0, dQ_over_Q = 0.0;
            for (int k = 0; k < n; ++k)
                if (k != pair[0] && k != pair[1]) {
                    const Cx dk = detail::nonzero(z0 - z[k]);
                    Q *= dk;
                    dQ_over_Q += 1.0 / dk;
                }
            const Cx N0 = num(z0);
            s += N0 / Q * line.J2(z0) +
                 (dnum(z0) - N0 * dQ_over_Q) / Q * line.J1(z0);
            for (int c = 0; c < n; ++c) {
                if (c == pair[0] || c == pair[1])
                    continue;
                Cx den = detail::nonzero(z[c] - z0);
                den *= den;
                for (int k = 0; k < n; ++k)
                    if (k != c && k != pair[0] && k != pair[1])
                        den *= detail::nonzero(z[c] - z[k]);
                s += num(z[c]) / den * line.J1(z[c]);
            }
            s /= lead;
        }
        if (q_degree >= 0)
            s += detail::poly(line, q, q_degree);
        v[p] = -s;
    }
}

// --- rational integrands, for blocks of bands ---------------------------
//
// A block H(x) of bands along a line (x in [lo, hi]): with P(x) = det(W -
// H(x)) (real) and P_W = dP/dW = Tr adj(W - H), a numerator N(x) = Tr[A
// adj(W - H(x))] (a polynomial, complex coefficients) gives
//   delta part: int N e^{i kappa x} K = sum over the real roots x* of P
//               inside of N(x*) e^{i kappa x*} sgn(P_W(x*)) / |P'(x*)|,
//               (at a simple crossing of band b, N / P_W = <b|A|b> and P' =
//               -lambda_b' P_W: the sum over bands of <b|A|b> delta(W -
//               lambda_b));
//   PV part:    PV int N e^{i kappa x} / P dx, by partial fractions.

// P and its roots (degree <= POLY_ROOTS_MAX_DEGREE).
struct BlockRoots
{
    std::vector<double> P; // ascending
    int n = 0;             // the effective degree
    std::vector<Cx> z;

    explicit BlockRoots(std::vector<double> P_) : P(std::move(P_))
    {
        z.assign(std::max<std::size_t>(P.size(), 1), 0.0);
        n = P.size() > 1
                ? poly_roots(P.data(), int(P.size()) - 1, z.data())
                : 0;
    }
    double value(double x) const
    {
        double v = 0.0;
        for (std::size_t k = P.size(); k-- > 0;)
            v = v * x + P[k];
        return v;
    }
    double derivative(double x) const
    {
        double v = 0.0;
        for (int k = n; k >= 1; --k)
            v = v * x + k * P[k];
        return v;
    }
};

// A complex polynomial, ascending.
using CPoly = std::vector<Cx>;

inline Cx eval(const CPoly& p, Cx x)
{
    Cx v = 0.0;
    for (std::size_t k = p.size(); k-- > 0;)
        v = v * x + p[k];
    return v;
}

inline double eval_real(const std::vector<double>& p, double x)
{
    double v = 0.0;
    for (std::size_t k = p.size(); k-- > 0;)
        v = v * x + p[k];
    return v;
}

// The real roots of P inside [lo, hi) (a crossing at lo belongs to this
// line), ascending.
inline std::vector<double> crossings(const BlockRoots& r, double lo,
                                     double hi)
{
    std::vector<double> out;
    for (int i = 0; i < r.n; ++i)
        if (std::abs(r.z[i].imag()) < 1e-9 * (1.0 + std::abs(r.z[i])) &&
            r.z[i].real() >= lo && r.z[i].real() < hi)
            out.push_back(r.z[i].real());
    std::sort(out.begin(), out.end());
    return out;
}

// The delta and (with want_re_g) PV parts of each numerator along `line`.
inline void block_moments(const BlockRoots& r,
                          const std::vector<CPoly>& num,
                          const std::vector<double>& PW,
                          const PhaseLine& line, bool want_re_g,
                          std::vector<Cx>& d, std::vector<Cx>& v)
{
    const std::size_t nn = num.size();
    d.assign(nn, 0.0);
    v.assign(nn, 0.0);
    const double lo = line.lo(), hi = line.hi(), span = hi - lo;
    const int n = r.n;
    if (n == 0) {
        // P constant: no crossings
        if (want_re_g && r.P[0] != 0.0)
            for (std::size_t k = 0; k < nn; ++k) {
                std::vector<double> re(num[k].size()),
                    im(num[k].size());
                for (std::size_t e = 0; e < num[k].size(); ++e) {
                    re[e] = num[k][e].real();
                    im[e] = num[k][e].imag();
                }
                const int deg = int(num[k].size()) - 1;
                v[k] = (line.poly(re.data(), deg) +
                        Cx(0.0, 1.0) * line.poly(im.data(), deg)) /
                       r.P[0];
            }
        return;
    }
    const double lead = r.P[n];
    bool far = true;
    for (int i = 0; i < n && far; ++i) {
        const double re = r.z[i].real();
        const double dist = (re >= lo && re <= hi)
                                ? std::abs(r.z[i].imag())
                                : std::min(std::abs(r.z[i] - lo),
                                           std::abs(r.z[i] - hi));
        far = dist > 2.0 * span;
    }
    if (far) {
        if (!want_re_g)
            return;
        const double* x = line.nodes();
        const double* w = line.weights();
        for (int j = 0; j < 16; ++j) {
            const Cx f = w[j] / r.value(x[j]) * line.node_phases()[j];
            for (std::size_t k = 0; k < nn; ++k)
                v[k] += f * eval(num[k], x[j]);
        }
        return;
    }
    for (double x : crossings(r, lo, hi)) {
        const double dP = r.derivative(x);
        if (!(std::abs(dP) > 1e-300))
            continue;
        const double s = eval_real(PW, x);
        const Cx f = line.phase(x) *
                     (s > 0.0   ? 1.0
                      : s < 0.0 ? -1.0
                                : 0.0) /
                     std::abs(dP);
        for (std::size_t k = 0; k < nn; ++k)
            d[k] += f * eval(num[k], x);
    }
    if (!want_re_g)
        return;
    const std::array<int, 2> pair =
        detail::merged_pair(r.z.data(), n, lo, hi);
    for (std::size_t k = 0; k < nn; ++k) {
        // N = q P + rem, rem of degree < n
        CPoly rem = num[k];
        CPoly q;
        if (int(rem.size()) > n) {
            q.assign(rem.size() - n, 0.0);
            for (int e = int(rem.size()) - 1; e >= n; --e) {
                const Cx qe = rem[e] / lead;
                q[e - n] = qe;
                for (int i = 0; i <= n; ++i)
                    rem[e - n + i] -= qe * r.P[i];
            }
            rem.resize(n);
        }
        auto dnum = [&](Cx x) {
            Cx s = 0.0;
            for (std::size_t e = rem.size(); e-- > 1;)
                s = s * x + double(e) * rem[e];
            return s;
        };
        Cx s = 0.0;
        if (pair[0] < 0) {
            for (int i = 0; i < n; ++i) {
                Cx den = lead;
                for (int j = 0; j < n; ++j)
                    if (j != i)
                        den *= detail::nonzero(r.z[i] - r.z[j]);
                s += eval(rem, r.z[i]) / den * line.J1(r.z[i]);
            }
        }
        else {
            Cx z0 = 0.5 * (r.z[pair[0]] + r.z[pair[1]]);
            if (std::abs(z0.imag()) < 1e-6)
                z0 = z0.real();
            Cx Q = 1.0, dQ_over_Q = 0.0;
            for (int j = 0; j < n; ++j)
                if (j != pair[0] && j != pair[1]) {
                    const Cx dj = detail::nonzero(z0 - r.z[j]);
                    Q *= dj;
                    dQ_over_Q += 1.0 / dj;
                }
            const Cx N0 = eval(rem, z0);
            Cx t = N0 / Q * line.J2(z0) +
                   (dnum(z0) - N0 * dQ_over_Q) / Q * line.J1(z0);
            for (int c = 0; c < n; ++c) {
                if (c == pair[0] || c == pair[1])
                    continue;
                Cx den = detail::nonzero(r.z[c] - z0);
                den *= den;
                for (int j = 0; j < n; ++j)
                    if (j != c && j != pair[0] && j != pair[1])
                        den *= detail::nonzero(r.z[c] - r.z[j]);
                t += eval(rem, r.z[c]) / den * line.J1(r.z[c]);
            }
            s = t / lead;
        }
        if (!q.empty()) {
            std::vector<double> re(q.size()), im(q.size());
            for (std::size_t e = 0; e < q.size(); ++e) {
                re[e] = q[e].real();
                im[e] = q[e].imag();
            }
            const int deg = int(q.size()) - 1;
            s += line.poly(re.data(), deg) +
                 Cx(0.0, 1.0) * line.poly(im.data(), deg);
        }
        v[k] = s;
    }
}

} // namespace tres_serols::phase_moments
