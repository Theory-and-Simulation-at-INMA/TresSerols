// Bernstein-basis primitives for tensor-product polynomials of degree 3 per
// axis (4 coefficients per axis, row-major): restriction to a sub-box by the
// de Casteljau algorithm and the Bernstein coefficients of a partial
// derivative. The operations and their order follow algoim's
// (github.com/algoim/algoim, bernstein.hpp), so results are identical.
//
// de_casteljau_left, de_casteljau_right, restrict_line and the derivative
// coefficients in derivative_range are adapted from algoim: Algoim
// Copyright (c) 2022, The Regents of the University of California,
// through Lawrence Berkeley National Laboratory (subject to receipt of
// any required approvals from the U.S. Dept. of Energy). All rights
// reserved. Used under algoim's license, reproduced in
// licenses/algoim-LICENSE (see NOTICE).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

namespace tres_serols::bernstein
{

constexpr int ORDER = 4; // coefficients per axis (degree 3)

namespace detail
{

// Coefficients relative to [0, tau] (in place, a line with a stride).
inline void de_casteljau_left(double* c, std::ptrdiff_t stride,
                              double tau)
{
    for (int i = 1; i < ORDER; ++i)
        for (int j = ORDER - 1; j >= i; --j) {
            c[j * stride] *= tau;
            c[j * stride] += c[(j - 1) * stride] * (1.0 - tau);
        }
}

// Coefficients relative to [tau, 1].
inline void de_casteljau_right(double* c, std::ptrdiff_t stride,
                               double tau)
{
    for (int i = 1; i < ORDER; ++i)
        for (int j = 0; j < ORDER - i; ++j) {
            c[j * stride] *= (1.0 - tau);
            c[j * stride] += c[(j + 1) * stride] * tau;
        }
}

// Coefficients relative to [a, b] (a > b reverses the interval).
inline void restrict_line(double* c, std::ptrdiff_t stride, double a,
                          double b)
{
    if (b < a) {
        restrict_line(c, stride, b, a);
        for (int i = 0; i < ORDER / 2; ++i)
            std::swap(c[i * stride], c[(ORDER - 1 - i) * stride]);
        return;
    }
    if (std::abs(b) >= std::abs(a - 1.0)) {
        de_casteljau_left(c, stride, b);
        de_casteljau_right(c, stride, a / b);
    }
    else {
        de_casteljau_right(c, stride, a);
        de_casteljau_left(c, stride, (b - a) / (1.0 - a));
    }
}

template<int Dim> constexpr std::array<std::ptrdiff_t, Dim> strides()
{
    std::array<std::ptrdiff_t, Dim> s{};
    std::ptrdiff_t v = 1;
    for (int a = Dim - 1; a >= 0; --a) {
        s[a] = v;
        v *= ORDER;
    }
    return s;
}

template<int Dim> constexpr std::size_t size()
{
    std::size_t n = 1;
    for (int a = 0; a < Dim; ++a)
        n *= ORDER;
    return n;
}

// Visit the start index of every line along `axis`.
template<int Dim, typename F> void for_each_line(int axis, F&& f)
{
    constexpr auto s = strides<Dim>();
    constexpr std::size_t n = size<Dim>();
    for (std::size_t start = 0; start < n; ++start)
        if ((start / s[axis]) % ORDER == 0)
            f(static_cast<std::ptrdiff_t>(start), s[axis]);
}

} // namespace detail

template<int Dim>
using Coefficients = std::array<double, detail::size<Dim>()>;

// The coefficients of the same polynomial relative to the box [lo, hi]
// (axes restricted in order 0, 1, ...).
template<int Dim>
Coefficients<Dim> restrict_to_box(const Coefficients<Dim>& c,
                                  const std::array<double, Dim>& lo,
                                  const std::array<double, Dim>& hi)
{
    Coefficients<Dim> out = c;
    for (int axis = 0; axis < Dim; ++axis)
        detail::for_each_line<Dim>(
            axis, [&](std::ptrdiff_t start, std::ptrdiff_t stride) {
                detail::restrict_line(out.data() + start, stride,
                                      lo[axis], hi[axis]);
            });
    return out;
}

// Smallest and largest Bernstein coefficient of the derivative along `axis`
// (degree 2 along it): they bound the derivative over the box.
template<int Dim>
std::pair<double, double> derivative_range(const Coefficients<Dim>& c,
                                           int axis)
{
    double lo = 0.0, hi = 0.0;
    bool first = true;
    detail::for_each_line<Dim>(
        axis, [&](std::ptrdiff_t start, std::ptrdiff_t stride) {
            for (int i = 0; i < ORDER - 1; ++i) {
                double d = c[start + (i + 1) * stride];
                d -= c[start + i * stride];
                d *= ORDER - 1;
                if (first) {
                    lo = hi = d;
                    first = false;
                }
                else {
                    lo = std::min(lo, d);
                    hi = std::max(hi, d);
                }
            }
        });
    return {lo, hi};
}

} // namespace tres_serols::bernstein
