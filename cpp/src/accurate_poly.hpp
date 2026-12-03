// Polynomials evaluated in double-double arithmetic, and the root
// refinements built on them. poly_roots stops at the rounding level of
// evaluating P (a backward-stable root), so where P' is small (a line
// grazing the isosurface: two real roots close together, or a close
// complex pair) the roots are only good to eps |P|_bound / |P'|, and both
// their values and whether they count as real would depend on the guesses
// the iteration started from (the previous line's roots). Evaluating P
// and its derivatives in double-double removes that dependence.
#pragma once

#include <cmath>
#include <complex>

namespace tres_serols::accurate
{

// double-double: hi + lo, |lo| <= ulp(hi) / 2. The error-free sum is
// Knuth's (The Art of Computer Programming, vol. 2, sec. 4.2.2) and the
// error-free product Dekker's (Numer. Math. 18, 224 (1971)), here by a
// fused multiply-add; the names two_sum and quick_two_sum, and the
// double-double sum below, follow Hida, Li and Bailey's QD library
// (Proc. 15th IEEE Symp. Computer Arithmetic, 155 (2001)).
struct DD
{
    double hi, lo;
};

inline DD two_sum(double a, double b)
{
    const double s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

inline DD quick_two_sum(double a, double b)
{
    const double s = a + b;
    return {s, b - (s - a)};
}

inline DD add(DD a, DD b)
{
    const DD s = two_sum(a.hi, b.hi);
    return quick_two_sum(s.hi, s.lo + a.lo + b.lo);
}

inline DD mul(DD a, double b)
{
    const double p = a.hi * b;
    return quick_two_sum(p, std::fma(a.hi, b, -p) + a.lo * b);
}

inline DD neg(DD a)
{
    return {-a.hi, -a.lo};
}

// P(z) and P'(z) of a[0..deg] (real, ascending), rounded to double.
inline void horner(const double* a, int deg, std::complex<double> z,
                   std::complex<double>& p, std::complex<double>& dp)
{
    const double x = z.real(), y = z.imag();
    DD pr{a[deg], 0.0}, pi{0.0, 0.0}, dr{0.0, 0.0}, di{0.0, 0.0};
    for (int i = deg - 1; i >= 0; --i) {
        // dp = dp z + p, p = p z + a_i
        const DD ndr = add(add(mul(dr, x), neg(mul(di, y))), pr);
        const DD ndi = add(add(mul(dr, y), mul(di, x)), pi);
        const DD npr =
            add(add(mul(pr, x), neg(mul(pi, y))), DD{a[i], 0.0});
        const DD npi = add(mul(pr, y), mul(pi, x));
        dr = ndr;
        di = ndi;
        pr = npr;
        pi = npi;
    }
    p = std::complex<double>(pr.hi + pr.lo, pi.hi + pi.lo);
    dp = std::complex<double>(dr.hi + dr.lo, di.hi + di.lo);
}

// P(x) of a[0..deg] at a real x, rounded to double.
inline double value(const double* a, int deg, double x)
{
    DD q{a[deg], 0.0};
    for (int i = deg - 1; i >= 0; --i)
        q = add(mul(q, x), DD{a[i], 0.0});
    return q.hi + q.lo;
}

// The Taylor coefficients t[k] = P^(k)(x) / k!, k < 5, of a[0..deg] at a
// real x, rounded to double.
inline void taylor(const double* a, int deg, double x, double t[5])
{
    DD q[5] = {
        {a[deg], 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    for (int i = deg - 1; i >= 0; --i) {
        for (int k = 4; k >= 1; --k)
            q[k] = add(mul(q[k], x), q[k - 1]);
        q[0] = add(mul(q[0], x), DD{a[i], 0.0});
    }
    for (int k = 0; k < 5; ++k)
        t[k] = q[k].hi + q[k].lo;
}

// A close pair near the real axis (two real roots, or a conjugate pair, a
// few 1e-6 apart) from the local quadratic: the critical point x_c of P
// between them (P'(x_c) = 0), where P(x_c) / P''(x_c) decides: two real
// roots x_c +- sqrt(q) or a pair x_c +- i sqrt(-q), q = -2 P / P''. Below
// sqrt(eps) the iteration cannot tell the two apart; this does. False
// (roots left alone) if the quadratic does not describe P there: the
// pair too wide, or the cubic and quartic terms not negligible at it (a
// cluster of more than two roots).
inline bool resolve_close_pair(const double* a, int deg,
                               std::complex<double>& z1,
                               std::complex<double>& z2)
{
    double x = 0.5 * (z1.real() + z2.real());
    const double scale = 1.0 + std::abs(x);
    double t[5];
    for (int it = 0; it < 8; ++it) {
        taylor(a, deg, x, t);
        if (!(std::abs(t[2]) > 0.0))
            return false;
        const double step = t[1] / (2.0 * t[2]);
        x -= step;
        if (std::abs(step) <= 1e-16 * scale)
            break;
    }
    taylor(a, deg, x, t);
    if (!(std::abs(t[2]) > 0.0))
        return false;
    const double q = -t[0] / t[2];
    const double s = std::sqrt(std::abs(q));
    if (!(s < 1e-4 * scale) ||
        !(std::abs(t[3]) * s + std::abs(t[4]) * s * s <
          0.1 * std::abs(t[2])))
        return false;
    if (q >= 0.0) {
        z1 = x - s;
        z2 = x + s;
    }
    else {
        z1 = std::complex<double>(x, s);
        z2 = std::complex<double>(x, -s);
    }
    return true;
}

// Newton steps on P (in double-double) from z, real if z is; z is left
// alone where the step is not that of a simple root nearby.
inline void polish(const double* a, int deg, std::complex<double>& z)
{
    for (int it = 0; it < 4; ++it) {
        std::complex<double> p, dp;
        horner(a, deg, z, p, dp);
        if (p == 0.0 || dp == 0.0)
            return;
        std::complex<double> step = p / dp;
        if (z.imag() == 0.0)
            step = step.real();
        if (!std::isfinite(step.real()) ||
            !std::isfinite(step.imag()) ||
            std::abs(step) > 1e-6 * (1.0 + std::abs(z)))
            return;
        z -= step;
        if (std::abs(step) <= 1e-16 * std::abs(z))
            return;
    }
}

} // namespace tres_serols::accurate
