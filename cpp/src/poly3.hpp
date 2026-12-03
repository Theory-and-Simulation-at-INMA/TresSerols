// Minimal dense trivariate polynomial in the power basis, of arbitrary
// per-axis degree: just the operations the band-pair certification needs
// (products, derivatives, restriction to a sub-box, conversion to the
// Bernstein basis for a sign test). See pair_quadrature.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

namespace tres_serols
{

class Poly3
{
public:
    Poly3() : deg_{0, 0, 0}, c_(1, 0.0)
    {
    }
    Poly3(int d0, int d1, int d2)
        : deg_{d0, d1, d2}, c_(size_for(d0, d1, d2), 0.0)
    {
    }

    // From 64 tricubic power-basis coefficients, numpy (4,4,4) C layout.
    static Poly3 from_tricubic(const double coeffs[64])
    {
        Poly3 p(3, 3, 3);
        std::copy(coeffs, coeffs + 64, p.c_.begin());
        return p;
    }

    int deg(int axis) const
    {
        return deg_[axis];
    }
    const std::vector<double>& coeffs() const
    {
        return c_;
    }

    double& at(int i, int j, int k)
    {
        return c_[index(i, j, k)];
    }
    double at(int i, int j, int k) const
    {
        return c_[index(i, j, k)];
    }

    Poly3 operator*(const Poly3& o) const
    {
        Poly3 r(deg_[0] + o.deg_[0], deg_[1] + o.deg_[1],
                deg_[2] + o.deg_[2]);
        for (int i = 0; i <= deg_[0]; ++i)
            for (int j = 0; j <= deg_[1]; ++j)
                for (int k = 0; k <= deg_[2]; ++k) {
                    const double a = at(i, j, k);
                    if (a == 0.0)
                        continue;
                    for (int p = 0; p <= o.deg_[0]; ++p)
                        for (int q = 0; q <= o.deg_[1]; ++q)
                            for (int s = 0; s <= o.deg_[2]; ++s)
                                r.at(i + p, j + q, k + s) +=
                                    a * o.at(p, q, s);
                }
        return r;
    }

    // this + factor * o (degrees padded to the larger of the two).
    Poly3 axpy(double factor, const Poly3& o) const
    {
        Poly3 r(std::max(deg_[0], o.deg_[0]),
                std::max(deg_[1], o.deg_[1]),
                std::max(deg_[2], o.deg_[2]));
        for (int i = 0; i <= deg_[0]; ++i)
            for (int j = 0; j <= deg_[1]; ++j)
                for (int k = 0; k <= deg_[2]; ++k)
                    r.at(i, j, k) += at(i, j, k);
        for (int i = 0; i <= o.deg_[0]; ++i)
            for (int j = 0; j <= o.deg_[1]; ++j)
                for (int k = 0; k <= o.deg_[2]; ++k)
                    r.at(i, j, k) += factor * o.at(i, j, k);
        return r;
    }

    Poly3 derivative(int axis) const
    {
        std::array<int, 3> d = deg_;
        d[axis] = std::max(0, d[axis] - 1);
        Poly3 r(d[0], d[1], d[2]);
        if (deg_[axis] == 0)
            return r;
        for (int i = 0; i <= deg_[0]; ++i)
            for (int j = 0; j <= deg_[1]; ++j)
                for (int k = 0; k <= deg_[2]; ++k) {
                    const int e = (axis == 0) ? i : (axis == 1) ? j : k;
                    if (e == 0)
                        continue;
                    const int ri = (axis == 0) ? i - 1 : i;
                    const int rj = (axis == 1) ? j - 1 : j;
                    const int rk = (axis == 2) ? k - 1 : k;
                    r.at(ri, rj, rk) += e * at(i, j, k);
                }
        return r;
    }

    // The same polynomial re-expressed in local coordinates t in [0,1]^3 of
    // the box [lo,hi]: x_a = lo_a + (hi_a - lo_a) * t_a.
    Poly3 restricted(const double lo[3], const double hi[3]) const
    {
        Poly3 r = *this;
        for (int axis = 0; axis < 3; ++axis)
            r.transform_fibers(
                axis, [&](const double* a, int n, double* out) {
                    affine_substitute(a, n, lo[axis],
                                      hi[axis] - lo[axis], out);
                });
        return r;
    }

    // Bernstein coefficients on [0,1]^3 (same layout as coeffs()).
    std::vector<double> bernstein() const
    {
        Poly3 r = *this;
        for (int axis = 0; axis < 3; ++axis)
            r.transform_fibers(axis,
                               [](const double* a, int n, double* out) {
                                   power_to_bernstein(a, n, out);
                               });
        return r.c_;
    }

private:
    std::array<int, 3> deg_;
    std::vector<double> c_;

    static std::size_t size_for(int d0, int d1, int d2)
    {
        return static_cast<std::size_t>(d0 + 1) * (d1 + 1) * (d2 + 1);
    }
    std::size_t index(int i, int j, int k) const
    {
        return (static_cast<std::size_t>(i) * (deg_[1] + 1) + j) *
                   (deg_[2] + 1) +
               k;
    }

    static constexpr int MAX_DEG = 32;

    // Binomial coefficients C(n, k) for n, k <= MAX_DEG, computed once.
    static double binom(int n, int k)
    {
        static const auto table = [] {
            std::array<std::array<double, MAX_DEG + 1>, MAX_DEG + 1>
                t{};
            for (int i = 0; i <= MAX_DEG; ++i) {
                t[i][0] = 1.0;
                for (int j = 1; j <= i; ++j)
                    t[i][j] = t[i - 1][j - 1] +
                              (j <= i - 1 ? t[i - 1][j] : 0.0);
            }
            return t;
        }();
        return table[n][k];
    }

    // a(x) with x = x0 + s*t  ->  coefficients in t.
    static void affine_substitute(const double* a, int n, double x0,
                                  double s, double* out)
    {
        double x0_pow[MAX_DEG + 1], s_pow = 1.0;
        x0_pow[0] = 1.0;
        for (int i = 1; i <= n; ++i)
            x0_pow[i] = x0_pow[i - 1] * x0;
        for (int m = 0; m <= n; ++m) {
            double sum = 0.0;
            for (int i = m; i <= n; ++i)
                sum += a[i] * binom(i, m) * x0_pow[i - m];
            out[m] = sum * s_pow;
            s_pow *= s;
        }
    }

    // Power basis on [0,1] -> Bernstein basis of the same degree.
    static void power_to_bernstein(const double* a, int n, double* out)
    {
        for (int k = 0; k <= n; ++k) {
            double sum = 0.0;
            for (int i = 0; i <= k; ++i)
                sum += binom(k, i) / binom(n, i) * a[i];
            out[k] = sum;
        }
    }

    // Applies a 1D coefficient transform (same degree in and out) to every
    // fiber along `axis`.
    template<class F> void transform_fibers(int axis, F f)
    {
        const int n = deg_[axis];
        std::vector<double> in(n + 1), out(n + 1);
        const int d0 = deg_[0], d1 = deg_[1], d2 = deg_[2];
        const int lim0 = axis == 0 ? 0 : d0, lim1 = axis == 1 ? 0 : d1,
                  lim2 = axis == 2 ? 0 : d2;
        for (int i = 0; i <= lim0; ++i)
            for (int j = 0; j <= lim1; ++j)
                for (int k = 0; k <= lim2; ++k) {
                    for (int e = 0; e <= n; ++e)
                        in[e] = at(axis == 0 ? e : i, axis == 1 ? e : j,
                                   axis == 2 ? e : k);
                    f(in.data(), n, out.data());
                    for (int e = 0; e <= n; ++e)
                        at(axis == 0 ? e : i, axis == 1 ? e : j,
                           axis == 2 ? e : k) = out[e];
                }
    }
};

} // namespace tres_serols
