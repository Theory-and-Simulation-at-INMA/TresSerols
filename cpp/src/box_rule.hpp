// Tensor Gauss-Legendre rules over a box for integrands with poles off the
// box (energies far from a patch's range), shared by the band, pair and
// acoustic-block scans: the tricubic patches' values on the rule's grid
// and the smallest rule within a tolerance, from a rigorous error bound.
//
// The bound: on the polyellipse E_r^3 (the box mapped to [0, 1]^3, foci 0
// and 1 along each axis) |t| + |1 - t| <= a = (r + 1/r) / 2, so a tricubic
// deviates from the centre of its Bernstein range by at most its half-range
// times a^9. If the integrand stays below M(r) there, the tensor rule's
// error is at most three times the one-dimensional bound (32/15) M r^{-2n}
// / (r^2 - 1), times the box's volume.
#pragma once

#include "line_tools.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace tres_serols::box
{

using C = std::complex<double>;

// The phase of a supercell Green's function's corner weights, per R
// (theta[r] = 2 pi R / N per axis): e^{-i theta.b_c} per corner; per axis,
// the distinct theta[a] (and each R's index among them) and the largest
// |theta[a]|.
struct PhaseTables
{
    const std::vector<std::array<double, 3>>& theta;
    std::vector<std::array<C, 8>> back;
    std::array<std::vector<double>, 3> values;
    std::array<std::vector<int>, 3> index;
    std::array<double, 3> max_abs{};

    explicit PhaseTables(
        const std::vector<std::array<double, 3>>& theta_)
        : theta(theta_)
    {
        back.reserve(theta.size());
        for (const auto& th : theta) {
            std::array<C, 8> b8;
            for (int c = 0; c < 8; ++c)
                b8[c] = std::polar(1.0, -(th[0] * (c >> 2) +
                                          th[1] * ((c >> 1) & 1) +
                                          th[2] * (c & 1)));
            back.push_back(b8);
            for (int a = 0; a < 3; ++a) {
                std::vector<double>& v = values[a];
                const auto it = std::find(v.begin(), v.end(), th[a]);
                index[a].push_back(int(it - v.begin()));
                if (it == v.end())
                    v.push_back(th[a]);
                max_abs[a] = std::max(max_abs[a], std::abs(th[a]));
            }
        }
    }
};

// The estimated cost of one PhaseContraction::add (complex multiply-adds):
// the contractions along the last two axes, then one sum per (R, c).
inline double contraction_cost(int rule, const PhaseTables& t)
{
    const double n = line::GAUSS_RULE_SIZES[rule];
    const double m1 = 2.0 * double(t.values[1].size()),
                 m2 = 2.0 * double(t.values[2].size());
    return n * n * n * m2 + n * n * m1 * m2 +
           8.0 * n * double(t.theta.size());
}

// The leaves' estimated cost per energy on the same scale (36 lines per
// leaf, each spread over 8 corners and every R), against which a far rule
// of the whole cube is taken only when cheaper.
inline double leaves_cost(std::size_t n_leaves, const PhaseTables& t)
{
    return 36.0 * double(n_leaves) * 8.0 * double(t.theta.size());
}

// The corner weights of an integrand f given at a box's tensor nodes of
// a rule: per (R, corner c), e^{-i theta.b_c} sum_ijk w_i w_j w_k phi_c(x)
// e^{i theta.x} f(x) (times the box's volume), contracted axis by axis:
// per axis the nodes times the trilinear factor and the phase of each
// distinct theta[a], along the last axis, then the middle one, then summed
// along the first for each (R, c).
class PhaseContraction
{
public:
    PhaseContraction(const PhaseTables& t,
                     const std::array<double, 3>& lo,
                     const std::array<double, 3>& hi, int rule)
        : t_(t)
    {
        const line::GaussRule01& g = line::gauss_rule01(rule);
        n_ = g.x.size();
        for (int a = 0; a < 3; ++a) {
            // basis[a][i m_a + b K_a + k] = s_a w_i phi_b(x_i)
            // e^{i theta_k x_i}
            const std::size_t K = t.values[a].size();
            m_[a] = 2 * K;
            basis_[a].resize(n_ * m_[a]);
            const double s = hi[a] - lo[a];
            for (std::size_t i = 0; i < n_; ++i) {
                const double x = lo[a] + s * g.x[i];
                for (int b = 0; b < 2; ++b)
                    for (std::size_t k = 0; k < K; ++k)
                        basis_[a][i * m_[a] + b * K + k] =
                            s * g.w[i] * (b ? x : 1.0 - x) *
                            std::polar(1.0, t.values[a][k] * x);
            }
        }
        along2_.resize(n_ * n_ * m_[2]);
        along1_.resize(n_ * m_[1] * m_[2]);
    }

    // f[(i n + j) n + k] (real or complex); out[(r 8 + c) stride] +=
    template<class F> void add(const F* f, C* out, std::size_t stride)
    {
        const std::size_t n = n_;
        const std::array<std::size_t, 3>& m = m_;
        // along2[(i n + j) m2 + q] = sum_k f[ijk] basis2[k, q]
        std::fill(along2_.begin(), along2_.end(), C(0.0));
        for (std::size_t ij = 0; ij < n * n; ++ij) {
            C* o = &along2_[ij * m[2]];
            for (std::size_t k = 0; k < n; ++k) {
                const F v = f[ij * n + k];
                const C* b = &basis_[2][k * m[2]];
                for (std::size_t q = 0; q < m[2]; ++q)
                    o[q] += v * b[q];
            }
        }
        // along1[(i m1 + p) m2 + q] = sum_j basis1[j, p]
        // along2[(i n + j) m2 + q]
        std::fill(along1_.begin(), along1_.end(), C(0.0));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const C* src = &along2_[(i * n + j) * m[2]];
                for (std::size_t p = 0; p < m[1]; ++p) {
                    const C b = basis_[1][j * m[1] + p];
                    C* o = &along1_[(i * m[1] + p) * m[2]];
                    for (std::size_t q = 0; q < m[2]; ++q)
                        o[q] += b * src[q];
                }
            }
        for (std::size_t r = 0; r < t_.theta.size(); ++r)
            for (int cc = 0; cc < 8; ++cc) {
                const std::size_t i0 =
                    (cc >> 2) * t_.values[0].size() + t_.index[0][r];
                const std::size_t i1 =
                    ((cc >> 1) & 1) * t_.values[1].size() +
                    t_.index[1][r];
                const std::size_t i2 =
                    (cc & 1) * t_.values[2].size() + t_.index[2][r];
                C sum = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += basis_[0][i * m[0] + i0] *
                           along1_[(i * m[1] + i1) * m[2] + i2];
                out[(r * 8 + cc) * stride] += t_.back[r][cc] * sum;
            }
    }

private:
    const PhaseTables& t_;
    std::size_t n_;
    std::array<std::size_t, 3> m_;
    std::array<std::vector<C>, 3> basis_;
    std::vector<C> along2_, along1_;
};

// the largest rule of the boxes: 32 nodes per axis
constexpr int MAX_RULE = 6;

// The tricubic c (64 power-basis coefficients, c[i*16 + j*4 + k]) on the
// box's tensor grid of the rule, [(i n + j) n + k].
inline void values(const double c[64], const std::array<double, 3>& lo,
                   const std::array<double, 3>& hi, int rule,
                   std::vector<double>& out)
{
    const line::GaussRule01& g = line::gauss_rule01(rule);
    const std::size_t n = g.x.size();
    out.resize(n * n * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = lo[0] + (hi[0] - lo[0]) * g.x[i];
        double cx[16]; // contracted along the first axis
        for (int q = 0; q < 16; ++q)
            cx[q] = ((c[48 + q] * x + c[32 + q]) * x + c[16 + q]) * x +
                    c[q];
        for (std::size_t j = 0; j < n; ++j) {
            const double y = lo[1] + (hi[1] - lo[1]) * g.x[j];
            double cy[4];
            for (int s = 0; s < 4; ++s)
                cy[s] =
                    ((cx[12 + s] * y + cx[8 + s]) * y + cx[4 + s]) * y +
                    cx[s];
            for (std::size_t k = 0; k < n; ++k) {
                const double z = lo[2] + (hi[2] - lo[2]) * g.x[k];
                out[(i * n + j) * n + k] =
                    ((cy[3] * z + cy[2]) * z + cy[1]) * z + cy[0];
            }
        }
    }
}

// The rule's tensor weights, [(i n + j) n + k].
inline void weights(int rule, std::vector<double>& out)
{
    const line::GaussRule01& g = line::gauss_rule01(rule);
    const std::size_t n = g.x.size();
    out.resize(n * n * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t k = 0; k < n; ++k)
                out[(i * n + j) * n + k] = g.w[i] * g.w[j] * g.w[k];
}

// The largest rule worth taking for a cube instead of its leaves at one
// energy on the scalar paths: one with no more nodes than the leaves'
// lines would evaluate (36 lines per leaf, about 8 nodes each, on the far
// lines' rule), n^3 <= 288 n_leaves.
inline int max_rule_for_lines(std::size_t n_leaves)
{
    int k = 0;
    while (k < MAX_RULE &&
           std::pow(double(line::GAUSS_RULE_SIZES[k + 1]), 3) <=
               288.0 * double(n_leaves))
        ++k;
    return k;
}

// The smallest rule (an index of line::GAUSS_RULE_SIZES, up to MAX_RULE)
// for an integrand with |f| <= scale / (G - reach a^9) on E_r^3 (the poles
// at least G from the centre matrix's spectrum, which they leave by at
// most reach a^9), whose error must stay below tol (times the volume);
// -1 if none is within it. For the corner weights of the whole cube
// (corners, max_theta), the integrand also carries a trilinear factor of
// each axis, at most 1 + (a - 1) / 2 + (r - 1/r) / 4 on E_r, and the
// phase, at most e^{sum_a |theta_a| (r - 1/r) / 4} (as quadrature.cpp's
// box_far_rule).
inline int rule_for(double G, double reach, double scale, double tol,
                    bool corners = false,
                    const std::array<double, 3>& max_theta = {})
{
    double n_needed = 1e300;
    for (double r : {1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0,
                     12.0, 16.0, 32.0}) {
        const double a = 0.5 * (r + 1.0 / r), im = 0.25 * (r - 1.0 / r);
        const double far = reach * std::pow(a, 9);
        if (!(far < 0.95 * G))
            break; // and for every larger r
        double M = scale / (G - far);
        for (int ax = 0; ax < 3; ++ax)
            M *= (corners ? 1.0 + 0.5 * (a - 1.0) + im : 1.0) *
                 std::exp(max_theta[ax] * im);
        const double bound = 3.0 * (32.0 / 15.0) * M / (r * r - 1.0);
        n_needed =
            std::min(n_needed, std::log(std::max(bound / tol, 1.0)) /
                                   (2.0 * std::log(r)));
    }
    for (int k = 0; k <= MAX_RULE; ++k)
        if (line::GAUSS_RULE_SIZES[k] >= n_needed)
            return k;
    return -1;
}

} // namespace tres_serols::box
