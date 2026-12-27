// Integrals along a line against the phase factor e^{i kappa x} of a
// supercell Green's function, shared by the per-band, pair and 3x3
// quadratures: the pole integrals int e^{i kappa x} / (x - z)^k dx (k = 1, 2)
// the partial fractions need, and polynomial moments.
#pragma once

#include "line_tools.hpp"

#include <algorithm>
#include <cmath>
#include <complex>

namespace tres_serols
{

// e^w - 1, without cancellation for small |w|.
inline std::complex<double> expm1c(std::complex<double> w)
{
    const double a = w.real(), b = w.imag();
    const double s = std::sin(0.5 * b);
    return {std::expm1(a) * std::cos(b) - 2.0 * s * s,
            std::exp(a) * std::sin(b)};
}

// (e^w - 1 - w) / w^2, by its series for small |w|.
inline std::complex<double> phi2(std::complex<double> w)
{
    if (std::abs(w) < 0.1) {
        std::complex<double> term = 0.5, sum = 0.5; // w^k / (k + 2)!
        for (int k = 1; k < 10; ++k) {
            term *= w / double(k + 2);
            sum += term;
        }
        return sum;
    }
    return (expm1c(w) - w) / (w * w);
}

// 1 / (z0 - hi) - 1 / (z0 - lo) = int_lo^hi dx / (x - z0)^2 for a double
// root z0; at an end, to the 1e-9 within which merge_closest takes two
// roots for one, its finite part: without that end's term. Such lines are
// those next to an extremum of the band at a corner of the cube when W is
// its value there: they fill a sliver ~ sqrt(eps) wide, whose share of the
// integral is negligible, while the term, ~ 1 / eps or 1 / 0 as rounding
// decides, is not.
inline std::complex<double> double_pole_integral(
    std::complex<double> z0, double lo, double hi)
{
    const std::complex<double> zh = z0 - hi, zl = z0 - lo;
    constexpr double AT_END = 1e-9;
    return (std::abs(zh) > AT_END ? 1.0 / zh : 0.0) -
           (std::abs(zl) > AT_END ? 1.0 / zl : 0.0);
}

// What J1 needs of a pole z on a line [lo, hi] that does not depend on
// kappa (PhaseLine::prepare): J1 at many kappa then costs one exponential
// and a 16-term sum per kappa instead of 16 divisions.
struct PhasePole
{
    std::complex<double> z;
    bool far = false;
    std::complex<double> log1 = 0.0;
    std::complex<double> inv_d[16]; // 1 / (x_j - z)
    // sum_j w_j (x_j - z)^m, m = 0 .. 13 (the series of (e^w - 1) / w)
    std::complex<double> moment[14];
    double d_max = 0.0; // max_j |x_j - z|
};

// int_lo^hi e^{i kappa x} / (x - z)^k dx for k = 1, 2. A pole near the
// line is split off exactly,
//   e^{i kappa x} / (x - z) = e^{i kappa z} / (x - z)
//                             + e^{i kappa z} (e^{i kappa (x - z)} - 1)/(x - z),
// whose second term is entire (16-point Gauss-Legendre; |kappa| span <= pi
// in practice); a root treated as real and inside the line (|Im z| <
// 1e-6, the root finders' criterion) takes the principal value of the
// first term (log |.|, no +-i pi). A pole farther than twice the line's
// length needs no splitting. kappa = 0 gives the phase-free integrals.
class PhaseLine
{
public:
    PhaseLine(double lo, double hi, double kappa)
        : lo_(lo), hi_(hi), kappa_(kappa)
    {
        const line::GaussRule01& g = line::gauss_rule01(4); // 16 points
        for (int j = 0; j < 16; ++j) {
            x_[j] = lo + (hi - lo) * g.x[j];
            w_[j] = (hi - lo) * g.w[j];
            ex_[j] = std::polar(1.0, kappa * x_[j]);
        }
    }

    double kappa() const
    {
        return kappa_;
    }
    double lo() const
    {
        return lo_;
    }
    double hi() const
    {
        return hi_;
    }

    // the line's 16-point Gauss-Legendre rule (gauss_rule01(4) mapped to
    // [lo, hi]) and e^{i kappa x} at its nodes
    const double* nodes() const
    {
        return x_;
    }
    const double* weights() const
    {
        return w_;
    }
    const std::complex<double>* node_phases() const
    {
        return ex_;
    }

    bool real_inside(std::complex<double> z) const
    {
        return std::abs(z.imag()) < 1e-6 && z.real() > lo_ &&
               z.real() < hi_;
    }

    // e^{i kappa x}
    std::complex<double> phase(double x) const
    {
        return std::polar(1.0, kappa_ * x);
    }

    std::complex<double> J1(std::complex<double> z) const
    {
        if (far(z)) {
            std::complex<double> s = 0.0;
            for (int j = 0; j < 16; ++j)
                s += w_[j] * ex_[j] / (x_[j] - z);
            return s;
        }
        if (kappa_ == 0.0)
            return log1(z);
        // (e^{i kappa d} - 1) / d, d = x_j - z: by its series for small
        // |kappa d|, otherwise from the nodes' phases (no cancellation
        // to speak of there)
        const std::complex<double> ik(0.0, kappa_);
        const std::complex<double> back = std::exp(-ik * z);
        std::complex<double> rest = 0.0;
        for (int j = 0; j < 16; ++j) {
            const std::complex<double> d = x_[j] - z, w = ik * d;
            std::complex<double> q; // (e^w - 1) / w
            if (std::norm(w) < 0.25) {
                q = 1.0;
                for (int k = 14; k >= 2; --k)
                    q = 1.0 + q * w / double(k);
            }
            else
                q = (ex_[j] * back - 1.0) / w;
            rest += w_[j] * ik * q;
        }
        return (1.0 / back) * (log1(z) + rest);
    }

    // z's kappa-independent part on this line's [lo, hi]
    PhasePole prepare(std::complex<double> z) const
    {
        PhasePole p;
        p.z = z;
        p.far = far(z);
        if (!p.far)
            p.log1 = log1(z);
        for (int m = 0; m < 14; ++m)
            p.moment[m] = 0.0;
        for (int j = 0; j < 16; ++j) {
            const std::complex<double> d = x_[j] - z;
            p.inv_d[j] = 1.0 / d;
            p.d_max = std::max(p.d_max, std::abs(d));
            std::complex<double> dm = w_[j];
            for (int m = 0; m < 14; ++m) {
                p.moment[m] += dm;
                dm *= d;
            }
        }
        return p;
    }

    // J1(p.z), p prepared on a line with this one's [lo, hi]: the same
    // terms as J1(z), the series per node when all of them take it summed
    // over the nodes first
    std::complex<double> J1(const PhasePole& p) const
    {
        if (p.far) {
            std::complex<double> s = 0.0;
            for (int j = 0; j < 16; ++j)
                s += w_[j] * ex_[j] * p.inv_d[j];
            return s;
        }
        if (kappa_ == 0.0)
            return p.log1;
        const std::complex<double> ik(0.0, kappa_);
        const std::complex<double> phase = std::exp(ik * p.z);
        std::complex<double> rest = 0.0;
        if (std::abs(kappa_) * p.d_max < 0.5) {
            // sum_m (i kappa)^(m + 1) / (m + 1)! moment[m]
            std::complex<double> f = ik;
            for (int m = 0; m < 14; ++m) {
                rest += f * p.moment[m];
                f *= ik / double(m + 2);
            }
        }
        else {
            const std::complex<double> back = 1.0 / phase;
            for (int j = 0; j < 16; ++j) {
                const std::complex<double> d = x_[j] - p.z, w = ik * d;
                if (std::norm(w) < 0.25) {
                    std::complex<double> q = 1.0;
                    for (int k = 14; k >= 2; --k)
                        q = 1.0 + q * w / double(k);
                    rest += w_[j] * ik * q;
                }
                else // (e^w - 1) / d
                    rest += w_[j] * (ex_[j] * back - 1.0) * p.inv_d[j];
            }
        }
        return phase * (p.log1 + rest);
    }

    std::complex<double> J2(std::complex<double> z) const
    {
        if (far(z)) {
            std::complex<double> s = 0.0;
            for (int j = 0; j < 16; ++j) {
                const std::complex<double> d = x_[j] - z;
                s += w_[j] * ex_[j] / (d * d);
            }
            return s;
        }
        const std::complex<double> inv2 =
            double_pole_integral(z, lo_, hi_);
        if (kappa_ == 0.0)
            return inv2;
        const std::complex<double> ik(0.0, kappa_);
        std::complex<double> rest = 0.0;
        for (int j = 0; j < 16; ++j)
            rest += w_[j] * phi2(ik * (x_[j] - z));
        return std::exp(ik * z) *
               (inv2 + ik * log1(z) + ik * ik * rest);
    }

    // int_lo^hi q(x) e^{i kappa x} dx for a polynomial q (ascending
    // coefficients, degree <= 15: exact up to the phase's own rule error)
    std::complex<double> poly(const double* q, int degree) const
    {
        std::complex<double> s = 0.0;
        for (int j = 0; j < 16; ++j) {
            double v = 0.0;
            for (int k = degree; k >= 0; --k)
                v = v * x_[j] + q[k];
            s += w_[j] * v * ex_[j];
        }
        return s;
    }

private:
    bool far(std::complex<double> z) const
    {
        const double re = z.real(), span = hi_ - lo_;
        const double dist =
            (re >= lo_ && re <= hi_)
                ? std::abs(z.imag())
                : std::min(std::abs(z - lo_), std::abs(z - hi_));
        return dist > 2.0 * span;
    }
    // int dx / (x - z): the principal value for a real root inside, the
    // finite part for one on an end, the principal log otherwise (the line
    // never crosses the cut)
    std::complex<double> log1(std::complex<double> z) const
    {
        if (real_inside(z)) {
            const double r = z.real();
            return std::log((hi_ - r) / (r - lo_));
        }
        if (z.imag() == 0.0) {
            const double a = std::abs(z.real() - hi_),
                         b = std::abs(z.real() - lo_);
            return (a > 0.0 ? std::log(a) : 0.0) -
                   (b > 0.0 ? std::log(b) : 0.0);
        }
        return std::log((z - hi_) / (z - lo_));
    }

    double lo_, hi_, kappa_;
    double x_[16], w_[16];
    std::complex<double> ex_[16];
};

} // namespace tres_serols
