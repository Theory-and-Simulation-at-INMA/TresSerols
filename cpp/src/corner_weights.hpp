// Trilinear corner weights of a block of M bands (projected quantities),
// shared by the pair (M = 2) and 3x3 (M = 3) quadratures. A projected
// quantity's numerator is Tr[A~ adj(W - H)], linear in the K entries (or
// real components) n_k(t) of adj(W - H) along a line; per cube corner c,
// lattice vector R and energy, the weights are the moments
//   m_c[k] = e^{-i theta.b_c} int phi_c(x) e^{i theta.x} n_k K dx,
// K = delta(P) sgn(P_W) (the delta part) or PV 1/P (the PV part), theta =
// 2 pi R / N. Along a line (axis a, x = a_lo + a_span t) the corner
// function is the transverse factors times x or 1 - x, the phase is the
// transverse phase times e^{i kappa x}, kappa = theta[a]: a line needs the
// moments int {1, x} e^{i kappa x} n_k K dt per distinct kappa.
#pragma once

#include "line_tools.hpp"
#include "phase_line.hpp"
#include "rational_line.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <vector>

namespace tres_serols::corner
{

using Cx = std::complex<double>;

// per kappa, per numerator k, the moments with x^0 and x^1
template<int K>
using Moments = std::vector<std::array<std::array<Cx, 2>, K>>;

// The R of a scan, grouped by their phase along a leaf's reduction axis.
struct Phases
{
    int axis, outer, inner;
    double a_lo, a_span;
    const std::vector<std::array<double, 3>>& theta;
    std::vector<double> kappas;          // distinct theta[axis]
    std::vector<int> kappa_of;           // per R
    std::vector<PhaseLine> lines;        // per kappa, in t on [0, 1]
    std::vector<std::array<Cx, 8>> back; // e^{-i theta.b_c} per R

    Phases(int axis_, int outer_, int inner_, double a_lo_,
           double a_span_,
           const std::vector<std::array<double, 3>>& theta_)
        : axis(axis_),
          outer(outer_),
          inner(inner_),
          a_lo(a_lo_),
          a_span(a_span_),
          theta(theta_)
    {
        for (const auto& th : theta) {
            int k = -1;
            for (std::size_t i = 0; i < kappas.size(); ++i)
                if (kappas[i] == th[axis])
                    k = int(i);
            if (k < 0) {
                k = int(kappas.size());
                kappas.push_back(th[axis]);
                // e^{i kappa x} = e^{i kappa a_lo} e^{i kappa a_span t}
                lines.emplace_back(0.0, 1.0, th[axis] * a_span);
            }
            kappa_of.push_back(k);
            std::array<Cx, 8> b8;
            for (int c = 0; c < 8; ++c)
                b8[c] = std::polar(1.0, -(th[0] * (c >> 2) +
                                          th[1] * ((c >> 1) & 1) +
                                          th[2] * (c & 1)));
            back.push_back(b8);
        }
    }

    // e^{i kappa a_lo} for kappa index kk
    Cx start(std::size_t kk) const
    {
        return std::polar(1.0, kappas[kk] * a_lo);
    }

    // m[kappa][k][p] of a line at transverse (u, w) -> out[((r * 8 + c)
    // * K + k) n_e + idx]
    template<int K>
    void spread(std::vector<Cx>& out, std::size_t n_e, std::size_t idx,
                double node_w, double u, double wv,
                const Moments<K>& m) const
    {
        for (std::size_t r = 0; r < theta.size(); ++r) {
            const auto& mk = m[kappa_of[r]];
            const Cx tau = std::polar(1.0, theta[r][outer] * u +
                                               theta[r][inner] * wv);
            for (int c = 0; c < 8; ++c) {
                const int b[3] = {c >> 2, (c >> 1) & 1, c & 1};
                const double t_o = b[outer] ? u : 1.0 - u;
                const double t_i = b[inner] ? wv : 1.0 - wv;
                const Cx f = node_w * t_o * t_i * tau * back[r][c];
                for (int k = 0; k < K; ++k) {
                    const Cx tk =
                        b[axis] ? mk[k][1] : mk[k][0] - mk[k][1];
                    out[((r * 8 + c) * K + k) * n_e + idx] += f * tk;
                }
            }
        }
    }
};

// The line moments of K numerators n_k(t) (complex coefficients, degree
// <= DN, ascending) over P (degree DP; n roots z, settled in place): the
// delta part from the real roots inside [0, 1] with sgn(P_W(t)) (P_W of
// degree <= DW), the PV part by the shared kernel (rational_line.hpp).
// `span` is the line's length (the dt -> dx factor).
template<int DP, int DN, int DW, int K>
void line_moments(const double* P, int n, Cx* z, const double* PW,
                  const Cx (&num)[K][DN + 1], double span,
                  const Phases& ph, bool want_re_g, Moments<K>& md,
                  Moments<K>& mp)
{
    const std::size_t nk = ph.kappas.size();
    md.assign(nk, {});
    mp.assign(nk, {});
    // n_k x^p, x = a_lo + a_span t, as numerator 2 k + p (degree DN + 1)
    constexpr int D1 = DN + 1;
    rational::PolyNumerators<2 * K, D1> N{};
    for (int k = 0; k < K; ++k)
        for (int e = 0; e <= DN; ++e) {
            N.c[2 * k][e] = num[k][e];
            N.c[2 * k + 1][e] += ph.a_lo * num[k][e];
            N.c[2 * k + 1][e + 1] += ph.a_span * num[k][e];
        }
    const auto poles = rational::poles<DP>(
        P, DP, z, n, 0.0, 1.0, rational::Ends::closed,
        rational::Form::partial_fractions, {true, want_re_g});
    auto sign = [&](double t) {
        const double pw = line::eval_real(PW, DW, t);
        return pw > 0.0 ? 1.0 : (pw < 0.0 ? -1.0 : 0.0);
    };
    Cx v[2 * K];
    for (std::size_t kk = 0; kk < nk; ++kk) {
        std::fill(v, v + 2 * K, Cx(0.0));
        rational::delta<DP, 2 * K>(poles, ph.lines[kk], N, sign, v);
        const Cx f = span * ph.start(kk);
        for (int k = 0; k < K; ++k)
            for (int p = 0; p < 2; ++p)
                md[kk][k][p] = f * v[2 * k + p];
    }
    if (!want_re_g)
        return;
    const rational::PartialFractions<DP, 2 * K> f(poles, N);
    for (std::size_t kk = 0; kk < nk; ++kk) {
        f.pv(ph.lines[kk], v);
        const Cx g = span * ph.start(kk);
        for (int k = 0; k < K; ++k)
            for (int p = 0; p < 2; ++p)
                mp[kk][k][p] = g * v[2 * k + p];
    }
}

// The far-line rule's moments: n_k / P at the rule's nodes t_i (weights
// w_i), num_at[k][i] = n_k(t_i), inv_P[i] = 1 / P(t_i).
template<int K>
void far_moments(const std::vector<double>& t,
                 const std::vector<double>& w,
                 const std::vector<double>& inv_P,
                 const std::vector<std::array<Cx, K>>& num_at,
                 double span, const Phases& ph, Moments<K>& mp)
{
    const std::size_t nk = ph.kappas.size();
    mp.assign(nk, {});
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double x = ph.a_lo + ph.a_span * t[i];
        for (std::size_t kk = 0; kk < nk; ++kk) {
            const Cx e = w[i] * span * inv_P[i] *
                         std::polar(1.0, ph.kappas[kk] * x);
            for (int k = 0; k < K; ++k) {
                mp[kk][k][0] += num_at[i][k] * e;
                mp[kk][k][1] += num_at[i][k] * x * e;
            }
        }
    }
}

} // namespace tres_serols::corner
