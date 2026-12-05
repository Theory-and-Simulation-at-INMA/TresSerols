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

// per kappa, per numerator k, the moments with x^0 and x^1
template<int K>
using Moments =
    std::vector<std::array<std::array<std::complex<double>, 2>, K>>;

// The R of a scan, grouped by their phase along a leaf's reduction axis.
struct Phases
{
    int axis, outer, inner;
    double a_lo, a_span;
    const std::vector<std::array<double, 3>>& theta;
    std::vector<double> kappas;   // distinct theta[axis]
    std::vector<int> kappa_of;    // per R
    std::vector<PhaseLine> lines; // per kappa, in t on [0, 1]
    // the distinct theta[outer] and theta[inner], and their index per R
    std::vector<double> outer_values, inner_values;
    std::vector<int> outer_of, inner_of;
    const std::vector<std::array<std::complex<double>, 8>>&
        back; // corner_backs(theta)

    Phases(
        int axis_, int outer_, int inner_, double a_lo_, double a_span_,
        const std::vector<std::array<double, 3>>& theta_,
        const std::vector<std::array<std::complex<double>, 8>>& back_)
        : axis(axis_),
          outer(outer_),
          inner(inner_),
          a_lo(a_lo_),
          a_span(a_span_),
          theta(theta_),
          back(back_)
    {
        auto index = [](std::vector<double>& values, double v) {
            for (std::size_t i = 0; i < values.size(); ++i)
                if (values[i] == v)
                    return int(i);
            values.push_back(v);
            return int(values.size()) - 1;
        };
        for (const auto& th : theta) {
            const std::size_t before = kappas.size();
            kappa_of.push_back(index(kappas, th[axis]));
            // e^{i kappa x} = e^{i kappa a_lo} e^{i kappa a_span t}
            if (kappas.size() > before)
                lines.emplace_back(0.0, 1.0, th[axis] * a_span);
            outer_of.push_back(index(outer_values, th[outer]));
            inner_of.push_back(index(inner_values, th[inner]));
        }
    }

    // e^{i kappa a_lo} for kappa index kk
    std::complex<double> start(std::size_t kk) const
    {
        return std::polar(1.0, kappas[kk] * a_lo);
    }
};

// e^{-i theta.b_c} per R and corner c (b_c the corner's offset in the cube)
inline std::vector<std::array<std::complex<double>, 8>> corner_backs(
    const std::vector<std::array<double, 3>>& theta)
{
    std::vector<std::array<std::complex<double>, 8>> out;
    out.reserve(theta.size());
    for (const auto& th : theta) {
        std::array<std::complex<double>, 8> b8;
        for (int c = 0; c < 8; ++c)
            b8[c] = std::polar(1.0, -(th[0] * (c >> 2) +
                                      th[1] * ((c >> 1) & 1) +
                                      th[2] * (c & 1)));
        out.push_back(b8);
    }
    return out;
}

// The lines' moments m[kappa][k][p] spread over the R and the corners,
//   out[((r 8 + c) K + k) n_e + w] += sum over lines of node_w
//       phi_c(u, wv) e^{i (theta_r[outer] u + theta_r[inner] wv)}
//       e^{-i theta_r.b_c} (m[kappa_r][k][1] or m[...][0] - m[...][1]),
// phi_c the corner's transverse factor (u or 1 - u, wv or 1 - wv; u along
// Phases::outer, wv along Phases::inner). The phase factors per axis, so
// the sum is taken in three stages: per line, over the distinct theta of
// the axis the lines vary along; per group of lines sharing their
// coordinate on the other axis, over the R; per energy, into `out`. The
// lines come grouped by u, or by wv after group_by(inner); a new group or
// energy flushes the stages before, finish() the rest.
template<int K> class Spread
{
public:
    Spread(std::vector<std::complex<double>>& out, std::size_t n_e)
        : out_(&out), n_e_(n_e)
    {
    }

    // a new leaf (after finish() on the previous one), lines grouped by u
    void begin(const Phases& ph)
    {
        ph_ = &ph;
        nk_ = ph.kappas.size();
        A_.assign(ph.theta.size() * 8 * K, std::complex<double>(0.0));
        have_B_ = have_A_ = false;
        roles(false);
    }

    // the lines grouped by their coordinate along `axis` (Phases::outer
    // or Phases::inner), before the leaf's first line
    void group_by(int axis)
    {
        roles(axis == ph_->inner);
    }

    void add(std::size_t w, double node_w, double u, double wv,
             const Moments<K>& m)
    {
        const double xg = by_inner_ ? wv : u, xs = by_inner_ ? u : wv;
        if (have_B_ && (w != w_ || xg != xg_))
            flush_group();
        if (have_A_ && w != w_)
            flush_energy();
        w_ = w;
        xg_ = xg;
        const std::vector<double>& sv = *s_values_;
        for (std::size_t i = 0; i < ns_; ++i)
            es_[i] = std::polar(1.0, sv[i] * xs);
        for (std::size_t i = 0; i < ns_; ++i)
            for (int bs = 0; bs < 2; ++bs) {
                const std::complex<double> g =
                    node_w * (bs ? xs : 1.0 - xs) * es_[i];
                std::complex<double>* b =
                    &B_[(i * 2 + bs) * nk_ * 2 * K];
                for (std::size_t kk = 0; kk < nk_; ++kk)
                    for (int k = 0; k < K; ++k) {
                        const std::complex<double> m1 = m[kk][k][1];
                        b[(kk * 2 + 0) * K + k] +=
                            g * (m[kk][k][0] - m1);
                        b[(kk * 2 + 1) * K + k] += g * m1;
                    }
            }
        have_B_ = true;
    }

    void finish()
    {
        if (have_B_)
            flush_group();
        if (have_A_)
            flush_energy();
    }

private:
    // g: the grouping axis, s: the one the lines vary along
    void roles(bool by_inner)
    {
        const Phases& ph = *ph_;
        by_inner_ = by_inner;
        g_axis_ = by_inner ? ph.inner : ph.outer;
        s_axis_ = by_inner ? ph.outer : ph.inner;
        g_values_ = by_inner ? &ph.inner_values : &ph.outer_values;
        s_values_ = by_inner ? &ph.outer_values : &ph.inner_values;
        g_of_ = by_inner ? &ph.inner_of : &ph.outer_of;
        s_of_ = by_inner ? &ph.outer_of : &ph.inner_of;
        ns_ = s_values_->size();
        B_.assign(ns_ * 2 * nk_ * 2 * K, std::complex<double>(0.0));
        eg_.resize(g_values_->size());
        es_.resize(ns_);
    }

    void flush_group()
    {
        const Phases& ph = *ph_;
        for (std::size_t i = 0; i < eg_.size(); ++i)
            eg_[i] = std::polar(1.0, (*g_values_)[i] * xg_);
        int bg[8], bs[8], ba[8];
        for (int c = 0; c < 8; ++c) {
            const int b[3] = {c >> 2, (c >> 1) & 1, c & 1};
            bg[c] = b[g_axis_];
            bs[c] = b[s_axis_];
            ba[c] = b[ph.axis];
        }
        for (std::size_t r = 0; r < ph.theta.size(); ++r) {
            const std::complex<double> e = eg_[(*g_of_)[r]];
            const std::complex<double> h[2] = {(1.0 - xg_) * e,
                                               xg_ * e};
            const std::size_t i = (*s_of_)[r], kk = ph.kappa_of[r];
            std::complex<double>* a = &A_[r * 8 * K];
            for (int c = 0; c < 8; ++c) {
                const std::complex<double>* b =
                    &B_[((i * 2 + bs[c]) * nk_ + kk) * 2 * K +
                        ba[c] * K];
                for (int k = 0; k < K; ++k)
                    a[c * K + k] += h[bg[c]] * b[k];
            }
        }
        std::fill(B_.begin(), B_.end(), std::complex<double>(0.0));
        have_B_ = false;
        have_A_ = true;
    }

    void flush_energy()
    {
        const Phases& ph = *ph_;
        std::vector<std::complex<double>>& out = *out_;
        for (std::size_t r = 0; r < ph.theta.size(); ++r)
            for (int c = 0; c < 8; ++c) {
                const std::complex<double> back = ph.back[r][c];
                const std::complex<double>* a = &A_[(r * 8 + c) * K];
                std::complex<double>* o =
                    &out[((r * 8 + c) * K) * n_e_ + w_];
                for (int k = 0; k < K; ++k)
                    o[k * n_e_] += back * a[k];
            }
        std::fill(A_.begin(), A_.end(), std::complex<double>(0.0));
        have_A_ = false;
    }

    std::vector<std::complex<double>>* out_;
    std::size_t n_e_;
    const Phases* ph_ = nullptr;
    bool by_inner_ = false;
    int g_axis_ = 0, s_axis_ = 0;
    const std::vector<double>*g_values_ = nullptr, *s_values_ = nullptr;
    const std::vector<int>*g_of_ = nullptr, *s_of_ = nullptr;
    std::size_t nk_ = 0, ns_ = 0;
    std::vector<std::complex<double>>
        B_; // [((s-value i 2 + bs) nk + kappa) 2 + ba] K + k
    std::vector<std::complex<double>> A_; // [(r 8 + c) K + k]
    std::vector<std::complex<double>> eg_, es_;
    std::size_t w_ = 0;
    double xg_ = 0.0;
    bool have_B_ = false, have_A_ = false;
};

// The line moments of K numerators n_k(t) (complex coefficients, degree
// <= DN, ascending) over P (degree DP; n roots z, settled in place): the
// delta part from the real roots inside [0, 1] with sgn(P_W(t)) (P_W of
// degree <= DW), the PV part by the shared kernel (rational_line.hpp).
// `span` is the line's length (the dt -> dx factor).
template<int DP, int DN, int DW, int K>
void line_moments(const double* P, int n, std::complex<double>* z,
                  const double* PW,
                  const std::complex<double> (&num)[K][DN + 1],
                  double span, const Phases& ph, bool want_re_g,
                  Moments<K>& md, Moments<K>& mp)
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
        rational::Form::near_poles, {true, want_re_g});
    auto sign = [&](double t) {
        const double pw = line::eval_real(PW, DW, t);
        return pw > 0.0 ? 1.0 : (pw < 0.0 ? -1.0 : 0.0);
    };
    std::complex<double> v[2 * K];
    for (std::size_t kk = 0; kk < nk; ++kk) {
        std::fill(v, v + 2 * K, std::complex<double>(0.0));
        rational::delta<DP, 2 * K>(poles, ph.lines[kk], N, sign, v);
        const std::complex<double> f = span * ph.start(kk);
        for (int k = 0; k < K; ++k)
            for (int p = 0; p < 2; ++p)
                md[kk][k][p] = f * v[2 * k + p];
    }
    if (!want_re_g)
        return;
    const rational::NearPoles<DP, 2 * K> f(
        poles, rational::poly_values(N), rational::poly_derivatives(N));
    for (std::size_t kk = 0; kk < nk; ++kk) {
        f.pv(ph.lines[kk], v);
        const std::complex<double> g = span * ph.start(kk);
        for (int k = 0; k < K; ++k)
            for (int p = 0; p < 2; ++p)
                mp[kk][k][p] = g * v[2 * k + p];
    }
}

// The far-line rule's moments: n_k / P at the rule's nodes t_i (weights
// w_i), num_at[i][k] = n_k(t_i), inv_P[i] = 1 / P(t_i).
template<int K>
void far_moments(
    const std::vector<double>& t, const std::vector<double>& w,
    const std::vector<double>& inv_P,
    const std::vector<std::array<std::complex<double>, K>>& num_at,
    double span, const Phases& ph, Moments<K>& mp)
{
    const std::size_t nk = ph.kappas.size();
    mp.assign(nk, {});
    for (std::size_t i = 0; i < t.size(); ++i) {
        const double x = ph.a_lo + ph.a_span * t[i];
        for (std::size_t kk = 0; kk < nk; ++kk) {
            const std::complex<double> e =
                w[i] * span * inv_P[i] *
                std::polar(1.0, ph.kappas[kk] * x);
            for (int k = 0; k < K; ++k) {
                mp[kk][k][0] += num_at[i][k] * e;
                mp[kk][k][1] += num_at[i][k] * x * e;
            }
        }
    }
}

} // namespace tres_serols::corner
