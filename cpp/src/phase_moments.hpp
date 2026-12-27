// The moments of one band along a line against the phase of a supercell
// Green's function, for the projected quantities in one and two
// dimensions: with the band a polynomial A(x),
//   d_p = int_lo^hi x^p e^{i kappa x} delta(W - A(x)) dx,
//   v_p = PV int_lo^hi x^p e^{i kappa x} dx / (W - A(x)),   p <= 6,
// both by the shared kernel for rational integrands along a line
// (rational_line.hpp), the crossings on [lo, hi) (consecutive segments of
// a path share their ends).
#pragma once

#include "phase_line.hpp"
#include "poly_roots.hpp"
#include "rational_line.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

namespace tres_serols::phase_moments
{

// the largest degree of A and the largest power p
constexpr int MAX_DEGREE = 8;
constexpr int MAX_POWER = 6;

using Values = std::array<std::complex<double>, MAX_POWER + 1>;

// A - W and its roots, shared by the lines (intervals, phases) along which
// A is integrated. `transverse` is for the lines of a rule across them,
// where the tangent ones have no weight (segment_1d::integrals).
struct Roots
{
    double P[MAX_DEGREE + 1] = {}; // A - W, ascending
    int degree = 0;                // A's nominal degree
    int n = 0;                     // the effective degree
    std::complex<double> z[MAX_DEGREE];
    bool zero = false; // A - W identically zero
    double rounding = 0.0;

    Roots(const double* A, int degree_, double W,
          bool transverse = false)
        : degree(degree_)
    {
        if (transverse) {
            double size = std::abs(W);
            for (int k = 0; k <= degree; ++k)
                size += std::abs(A[k]);
            rounding = line::energy_rounding(size);
        }
        for (int k = 0; k <= degree; ++k)
            P[k] = A[k];
        P[0] -= W;
        n = poly_roots(P, degree, z);
        zero = n == 0 && P[0] == 0.0;
    }
};

namespace detail
{

// x^p, p < n, as the kernel's polynomial numerators
struct Powers
{
    int n;
    int count() const
    {
        return n;
    }
    int degree() const
    {
        return n - 1;
    }
    std::complex<double> coeff(int k, int e) const
    {
        return k == e ? 1.0 : 0.0;
    }
    void operator()(std::complex<double> x,
                    std::complex<double>* out) const
    {
        std::complex<double> e = 1.0;
        for (int p = 0; p < n; ++p) {
            out[p] = e;
            e *= x;
        }
    }
};

} // namespace detail

// The moments p = 0 ... max_p (<= MAX_POWER) of A along `line`: delta
// (d) and, with want_re_g, PV (v).
inline void moments(const Roots& r, const PhaseLine& line, int max_p,
                    bool want_re_g, Values& d, Values& v)
{
    d.fill(0.0);
    v.fill(0.0);
    if (r.zero)
        return;
    std::complex<double> z[MAX_DEGREE];
    std::copy(r.z, r.z + r.n, z);
    const auto poles = rational::poles<MAX_DEGREE>(
        r.P, r.degree, z, r.n, line.lo(), line.hi(),
        rational::Ends::half_open, rational::Form::partial_fractions,
        {true, want_re_g, {r.rounding}});
    const int np = max_p + 1;
    const detail::Powers num{np};
    // delta(W - A) = delta(P) / ... : 1 / |A'| at each crossing
    rational::delta<MAX_DEGREE, MAX_POWER + 1>(
        poles, line, num, [](double) { return 1.0; }, d.data(), np);
    if (!want_re_g)
        return;
    // 1 / (W - A) = -1 / P
    const rational::PartialFractions<MAX_DEGREE, MAX_POWER + 1> f(poles,
                                                                  num);
    f.pv(line, v.data());
    for (int p = 0; p < np; ++p)
        v[p] = -v[p];
}

// --- rational integrands, for blocks of bands ------------------------
//
// A block H(x) of bands along a line (x in [lo, hi]): with P(x) = det(W -
// H(x)) (real) and P_W = dP/dW = Tr adj(W - H), a numerator N(x) = Tr[A
// adj(W - H(x))] (a polynomial, complex coefficients) gives
//   delta part: int N e^{i kappa x} K = sum over the real roots x* of P
//               inside of N(x*) e^{i kappa x*} sgn(P_W(x*)) / |P'(x*)|,
//               (at a simple crossing of band b, N / P_W = <b|A|b> and P' =
//               -lambda_b' P_W: the sum over bands of <b|A|b> delta(W -
//               lambda_b));
//   PV part:    PV int N e^{i kappa x} / P dx, the poles near the line
//               in closed form, the rest by the line's 16-point rule
//               (rational::NearPoles).

// P and its roots (degree <= POLY_ROOTS_MAX_DEGREE); with P_W and the
// rounding of the block's energies, for the lines of a rule across them.
// `ends`: which crossings on an end of a line belong to it.
struct BlockRoots
{
    std::vector<double> P; // ascending
    int n = 0;             // the effective degree
    std::vector<std::complex<double>> z;
    std::vector<double> PW;
    double rounding;
    rational::Ends ends;

    explicit BlockRoots(
        std::vector<double> P_, std::vector<double> PW_ = {},
        double rounding_ = 0.0,
        rational::Ends ends_ = rational::Ends::half_open)
        : P(std::move(P_)),
          PW(std::move(PW_)),
          rounding(rounding_),
          ends(ends_)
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
        double t[5];
        accurate::taylor(P.data(), int(P.size()) - 1, x, t);
        return t[1];
    }
    // the kernel's poles from lo to hi (the roots settled in a copy)
    rational::Poles<POLY_ROOTS_MAX_DEGREE> poles(
        double lo, double hi, bool group = true) const
    {
        std::vector<std::complex<double>> zz(z.begin(), z.begin() + n);
        return rational::poles<POLY_ROOTS_MAX_DEGREE>(
            P.data(), int(P.size()) - 1, zz.data(), n, lo, hi, ends,
            rational::Form::near_poles,
            {true, group, {rounding, PW.data(), int(PW.size())}});
    }
};

// A complex polynomial, ascending.
using CPoly = std::vector<std::complex<double>>;

inline std::complex<double> eval(const CPoly& p, std::complex<double> x)
{
    std::complex<double> v = 0.0;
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

// The real roots of P from lo to hi (one on an end: as r.ends says),
// ascending, settled (rational::poles).
inline std::vector<double> crossings(const BlockRoots& r, double lo,
                                     double hi)
{
    if (r.n == 0)
        return {};
    const auto p = r.poles(lo, hi, false);
    std::vector<double> out(p.cross, p.cross + p.n_cross);
    std::sort(out.begin(), out.end());
    return out;
}

// The delta and (with want_re_g) PV parts of each numerator along `line`.
inline void block_moments(const BlockRoots& r,
                          const std::vector<CPoly>& num,
                          const std::vector<double>& PW,
                          const PhaseLine& line, bool want_re_g,
                          std::vector<std::complex<double>>& d,
                          std::vector<std::complex<double>>& v)
{
    const int nn = static_cast<int>(num.size());
    d.assign(nn, 0.0);
    v.assign(nn, 0.0);
    if (r.P.empty())
        return;
    const auto poles = r.poles(line.lo(), line.hi(), want_re_g);
    // the numerators as the kernel's polynomial numerators
    struct Numerators
    {
        const std::vector<CPoly>& num;
        int deg;
        int count() const
        {
            return int(num.size());
        }
        int degree() const
        {
            return deg;
        }
        std::complex<double> coeff(int k, int e) const
        {
            return e < int(num[k].size()) ? num[k][e]
                                          : std::complex<double>(0.0);
        }
        void operator()(std::complex<double> x,
                        std::complex<double>* out) const
        {
            for (std::size_t k = 0; k < num.size(); ++k)
                out[k] = eval(num[k], x);
        }
    };
    int deg = 0;
    for (const CPoly& q : num)
        deg = std::max(deg, int(q.size()) - 1);
    const Numerators N{num, deg};
    auto sign = [&](double x) {
        const double s = eval_real(PW, x);
        return s > 0.0 ? 1.0 : (s < 0.0 ? -1.0 : 0.0);
    };
    rational::delta<POLY_ROOTS_MAX_DEGREE, 0>(poles, line, N, sign,
                                              d.data(), nn);
    if (!want_re_g)
        return;
    const rational::NearPoles<POLY_ROOTS_MAX_DEGREE, 0> f(
        poles, rational::poly_values(N), rational::poly_derivatives(N),
        nn);
    f.pv(line, v.data());
}

} // namespace tres_serols::phase_moments
