#include "pair_quadrature.hpp"

#include "line_tools.hpp"
#include "box_rule.hpp"
#include "corner_weights.hpp"
#include "phase_line.hpp"
#include "rational_line.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

namespace
{

using namespace line;

// S, v and |v|^2 along one line, in the line-local t in [0,1]: s and the
// v_c are cubic, d (= |v|^2, a sum of three squared cubics) has degree 6.
struct LineData
{
    double s[4];
    double v[3][4];
    double d[7];
};

// S and v along coordinate `axis` of the patch, other coordinates at p[],
// restricted to x = x0 + span * t.
LineData line_data(const PairPatch& patch, int axis, const double p[3],
                   double x0, double span)
{
    LineData L;
    patch_on_line(patch.S, axis, p, x0, span, L.s);
    for (double& x : L.d)
        x = 0.0;
    for (int c = 0; c < 3; ++c) {
        patch_on_line(patch.V[c], axis, p, x0, span, L.v[c]);
        add_product(L.v[c], 3, L.v[c], 3, 1.0, L.d);
    }
    return L;
}

// The lines along `axis` (restricted to x0 + span * t) through a leaf, as
// polynomials in the two other coordinates u (axis ua) and w (axis wa): the
// t^e coefficient of component c (S, vx, vy, vz) is
// sum_jk G[c][e][j][k] u^j w^k. Built once per leaf, so that a line costs
// a bicubic evaluation per coefficient instead of a contraction of the
// patch and a re-expansion at every node and energy.
class LineFamily
{
public:
    LineFamily(const PairPatch& patch, int axis, int ua, int wa,
               double x0, double span)
    {
        const double* comp[4] = {patch.S, patch.V[0], patch.V[1],
                                 patch.V[2]};
        // restriction x = x0 + span t of a cubic A: B_e = sum_m R[e][m] A_m
        const double x02 = x0 * x0, s2 = span * span;
        const double R[4][4] = {
            {1.0, x0, x02, x02 * x0},
            {0.0, span, 2.0 * x0 * span, 3.0 * x02 * span},
            {0.0, 0.0, s2, 3.0 * x0 * s2},
            {0.0, 0.0, 0.0, s2 * span}};
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) {
                    double A[4];
                    for (int m = 0; m < 4; ++m) {
                        int idx[3];
                        idx[axis] = m;
                        idx[ua] = j;
                        idx[wa] = k;
                        A[m] =
                            comp[c][idx[0] * 16 + idx[1] * 4 + idx[2]];
                    }
                    for (int e = 0; e < 4; ++e) {
                        double b = 0.0;
                        for (int m = e; m < 4; ++m)
                            b += R[e][m] * A[m];
                        G_[c][e][j][k] = b;
                    }
                }
    }

    // The line at (u, w).
    LineData at(double u, double w) const
    {
        const double up[4] = {1.0, u, u * u, u * u * u};
        const double wp[4] = {1.0, w, w * w, w * w * w};
        double coef[4][4];
        for (int c = 0; c < 4; ++c)
            for (int e = 0; e < 4; ++e) {
                double b = 0.0;
                for (int j = 0; j < 4; ++j) {
                    const double* g = G_[c][e][j];
                    b += up[j] * (g[0] + w * g[1] + wp[2] * g[2] +
                                  wp[3] * g[3]);
                }
                coef[c][e] = b;
            }
        return assemble(coef);
    }

    // The one-parameter family at fixed w (e.g. the lines on a face).
    class AtW
    {
    public:
        AtW(const LineFamily& f, double w)
        {
            const double wp[4] = {1.0, w, w * w, w * w * w};
            for (int c = 0; c < 4; ++c)
                for (int e = 0; e < 4; ++e)
                    for (int j = 0; j < 4; ++j) {
                        const double* g = f.G_[c][e][j];
                        H_[c][e][j] = g[0] + wp[1] * g[1] +
                                      wp[2] * g[2] + wp[3] * g[3];
                    }
        }
        LineData at(double u) const
        {
            double coef[4][4];
            for (int c = 0; c < 4; ++c)
                for (int e = 0; e < 4; ++e) {
                    const double* h = H_[c][e];
                    coef[c][e] =
                        h[0] + u * (h[1] + u * (h[2] + u * h[3]));
                }
            return assemble(coef);
        }

    private:
        double H_[4][4][4];
    };

private:
    // S's coefficients and |v|^2 from the four components' cubics
    static LineData assemble(const double coef[4][4])
    {
        LineData L;
        for (int e = 0; e < 4; ++e) {
            L.s[e] = coef[0][e];
            for (int c = 0; c < 3; ++c)
                L.v[c][e] = coef[c + 1][e];
        }
        for (double& x : L.d)
            x = 0.0;
        for (int c = 1; c < 4; ++c)
            add_product(coef[c], 3, coef[c], 3, 1.0, L.d);
        return L;
    }

    double G_[4][4][4][4];
};

// P(t) = a(t)^2 - d(t) / 4, a = W - s / 2, degree 6: from a, so that P's
// small coefficients survive next to the pair's own energy (expanded,
// W^2 and s^2 / 4 would cancel).
void pair_polynomial(const LineData& L, double W, double P[7])
{
    const double a[4] = {W - 0.5 * L.s[0], -0.5 * L.s[1], -0.5 * L.s[2],
                         -0.5 * L.s[3]};
    for (int i = 0; i < 7; ++i)
        P[i] = -0.25 * L.d[i];
    add_product(a, 3, a, 3, 1.0, P);
}

using RootCache6 = RootCache<6>;
// Line integral along the leaf's reduction axis at one transverse node.
void accumulate_line(const LineData& L, double W, double span,
                     double node_w, RootCache6& cache, double& vol,
                     double& regf, double& dos, PairScanStats* st,
                     bool want_re_g)
{
    double P[7];
    pair_polynomial(L, W, P);
    // Tr (W - H_eff)^-1 = (2W - s(t)) / P(t)
    const double Nm[4] = {2.0 * W - L.s[0], -L.s[1], -L.s[2], -L.s[3]};

    const int n = roots_of<6>(P, cache);
    const auto poles = rational::poles<6>(
        P, 6, cache.z, n, 0.0, 1.0, rational::Ends::closed,
        rational::Form::partial_fractions, {true, want_re_g});
    rational::PolyNumerators<1, 3> num{};
    for (int e = 0; e < 4; ++e)
        num.c[0][e] = Nm[e];
    const rational::PlainLine unit(0.0, 1.0);

    // Re G: PV int_0^1 N / P
    if (want_re_g) {
        const rational::PartialFractions<6, 1> f(poles, num);
        C v[1];
        f.pv(unit, v);
        regf += node_w * span * v[0].real();
    }

    // g: |N| / |P'| at the crossings (N = P_W)
    C d[1] = {0.0};
    rational::delta<6, 1>(
        poles, unit, num,
        [&](double t) {
            const double v = eval_real(Nm, 3, t);
            return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
        },
        d);
    dos += node_w * span * d[0].real();

    // N: the states below W between consecutive crossings
    double cross[6];
    std::copy(poles.cross, poles.cross + poles.n_cross, cross);
    std::sort(cross, cross + poles.n_cross);
    double prev = 0.0, counted = 0.0;
    for (int i = 0; i <= poles.n_cross; ++i) {
        const double next = (i < poles.n_cross) ? cross[i] : 1.0;
        if (next > prev) {
            const double mid = 0.5 * (prev + next);
            // P < 0: W between the sheets (1 state below W);
            // P > 0: both sheets below W (2) if W > S/2, none (0) otherwise.
            const int count =
                (eval_real(P, 6, mid) < 0.0)
                    ? 1
                    : (eval_real(Nm, 3, mid) > 0.0 ? 2 : 0);
            counted += count * (next - prev);
        }
        prev = next;
    }
    vol += node_w * span * counted;
}


// A line's contribution at energies W outside the range of both sheets
// along it, without roots. There g = 0, N is 0 or 2 (times the line), and
// Re G is the integral over [0, 1] of the analytic
//     f(t) = (2W - s) / P = 4 (2W - s) / ((2W - s)^2 - d),
// done by n-point Gauss-Legendre with a rigorous error bound. With s's
// range [c - R, c + R] and d <= D on [0, 1] (Bernstein bounds), on the
// Bernstein ellipse E_rho of [0, 1] |s - c| <= R rho^3 and |d| <= D rho^6,
// so P has no zero there while rho^3 (R + sqrt(D)) < |2W - c|, and
//     |f| <= M = 4 (G + R rho^3) / ((G - R rho^3)^2 - D rho^6),
// G = |2W - c|; the Gauss error is at most (32/15) M rho^-2n / (rho^2 - 1)
// (Trefethen's bound for [-1, 1], halved for [0, 1]). The smallest n with
// an error below 1e-15 of the integral (which exceeds 4 / (G + R), f being
// single-signed) is used; otherwise the root-based line integral.
class FarLine
{
public:
    explicit FarLine(const LineData& L, bool enabled = true) : L_(L)
    {
        enabled_ = enabled;
        const auto s = bernstein_range01(L.s, 3);
        const auto d = bernstein_range01(L.d, 6);
        c_ = 0.5 * (s[0] + s[1]);
        R_ = 0.5 * (s[1] - s[0]);
        D_ = std::max(d[1], 0.0);
        sqrt_D_ = std::sqrt(D_);
        lo_ = 0.5 * (s[0] - sqrt_D_);
        hi_ = 0.5 * (s[1] + sqrt_D_);
    }

    // Adds the line's N and Re G at W (weights as in accumulate_line) if
    // the rule applies; returns whether it did.
    bool add(double W, double span, double node_w, double& vol,
             double& regf, bool want_re_g)
    {
        if (!enabled_ || (W >= lo_ && W <= hi_))
            return false;
        if (!want_re_g) { // g = 0 and N a step: no rule needed
            if (W > hi_)
                vol += node_w * span * 2.0;
            return true;
        }
        const int rule = pick_rule(W);
        if (rule < 0)
            return false;
        const GaussRule01& g = gauss_rule01(rule);
        const Nodes& at = nodes(rule);
        double sum = 0.0;
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const double q = 2.0 * W - at.s[i];
            sum += g.w[i] * 4.0 * q / (q * q - at.d[i]);
        }
        regf += node_w * span * sum;
        if (W > hi_)
            vol += node_w * span * 2.0;
        return true;
    }

    // The corner weights' version: whether the rule applies at W (the
    // same decision as add); with want_re_g, the rule's nodes (t, weight,
    // s, v, d) for the caller's Gauss sums.
    struct Nodes
    {
        std::vector<double> s, d;
        std::array<std::vector<double>, 3> v;
    };
    bool applies(double W, bool want_re_g, int& rule)
    {
        rule = -1;
        if (!enabled_ || (W >= lo_ && W <= hi_))
            return false;
        if (!want_re_g)
            return true;
        rule = pick_rule(W);
        return rule >= 0;
    }
    const Nodes& nodes(int rule)
    {
        const GaussRule01& g = gauss_rule01(rule);
        Nodes& n = at_[rule];
        if (n.s.empty()) {
            n.s.resize(g.x.size());
            n.d.resize(g.x.size());
            for (std::size_t i = 0; i < g.x.size(); ++i) {
                n.s[i] = eval_real(L_.s, 3, g.x[i]);
                n.d[i] = eval_real(L_.d, 6, g.x[i]);
            }
        }
        if (n.v[0].empty())
            for (int c = 0; c < 3; ++c) {
                n.v[c].resize(g.x.size());
                for (std::size_t i = 0; i < g.x.size(); ++i)
                    n.v[c][i] = eval_real(L_.v[c], 3, g.x[i]);
            }
        return n;
    }

private:
    bool enabled_ = true; // false: never applies (tests)
    int pick_rule(double W) const
    {
        const double G = std::abs(2.0 * W - c_);
        const double K = R_ + sqrt_D_;
        const double tol = 1e-15 * 4.0 / (G + R_);
        int rule = -1;
        if (K <= 0.0)
            rule = 0; // f is constant
        else {
            const double r = G / K; // poles outside E_rho for rho^3 < r
            // n needed on E_rho: rho^(2n) >= c / tol, i.e.
            // n >= ln(c / tol) / (2 ln rho), ln rho = ln(rho^3) / 3
            double n_needed = 1e300;
            for (double frac : {0.25, 0.5, 0.8}) {
                const double rho3 = frac * r;
                if (!(rho3 > 1.01))
                    continue;
                const double log_rho = std::log(rho3) / 3.0;
                const double rho2 = std::exp(2.0 * log_rho);
                const double A = G - R_ * rho3;
                const double denom = A * A - D_ * rho3 * rho3;
                if (!(A > 0.0 && denom > 0.0))
                    continue;
                const double M = 4.0 * (G + R_ * rho3) / denom;
                const double c = (32.0 / 15.0) * M / (rho2 - 1.0);
                n_needed = std::min(n_needed,
                                    std::log(std::max(c / tol, 1.0)) /
                                        (2.0 * log_rho));
            }
            for (int k = 0; k < N_GAUSS_RULES; ++k)
                if (GAUSS_RULE_SIZES[k] >= n_needed) {
                    rule = k;
                    break;
                }
        }
        return rule;
    }

    LineData L_;
    double c_, R_, D_, sqrt_D_, lo_, hi_;
    std::array<Nodes, N_GAUSS_RULES> at_;
};

// N, Re G and g of the pair, per energy.
struct PairTotalSink
{
    std::vector<double>& vol;
    std::vector<double>& regf;
    std::vector<double>& dos;
    PairScanStats* st;
    bool want_re_g;

    void skip(std::size_t w, bool above, double leaf_volume)
    {
        if (above)
            vol[w] += 2.0 * leaf_volume;
    }
    bool far(std::size_t w, FarLine& f, double W, double span,
             double node_w, double, double)
    {
        return f.add(W, span, node_w, vol[w], regf[w], want_re_g);
    }
    void line(std::size_t w, const LineData& L, double W, double span,
              double node_w, RootCache6& cache, double, double)
    {
        accumulate_line(L, W, span, node_w, cache, vol[w], regf[w],
                        dos[w], st, want_re_g);
    }
};

// The pair's trilinear corner weights, as for the per-band engine
// (quadrature.hpp's cube_scan_phase_corners), now 2x2: with the numerator
// Tr[A adj(W - H)] of a projected quantity and adj(W - H) = (W - S/2) 1 +
// (1/2) v.sigma, corner c gets the four moments
//   m_c[k] = e^{-i theta.b_c} int phi_c e^{i theta.x} n_k K,
//   n_0 = W - S/2, n_j = v_j,
// with K = delta(P) sgn(2W - S) (delta) or 1/P (PV), so that the corner's
// share of int Tr[A~ adj] K is Tr[A~_c C_c], C_c = m_c[0] 1 + (1/2)
// sum_j m_c[j] sigma_j. Layout [((r * 8 + c) * 4 + k) n_e + w].
struct PairCornerSink
{
    corner::Phases ph;
    std::size_t n_e;
    std::vector<corner::Cx>& pv;
    std::vector<corner::Cx>& delta;
    bool want_re_g;
    corner::Moments<4> md, mp;

    void skip(std::size_t, bool, double)
    {
    }

    bool far(std::size_t w, FarLine& f, double W, double span,
             double node_w, double u, double wv)
    {
        int rule;
        if (!f.applies(W, want_re_g, rule))
            return false;
        if (!want_re_g)
            return true;
        const GaussRule01& g = gauss_rule01(rule);
        const FarLine::Nodes& at = f.nodes(rule);
        std::vector<double> inv_P(g.x.size());
        std::vector<std::array<corner::Cx, 4>> num(g.x.size());
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const double q = 2.0 * W - at.s[i];
            inv_P[i] = 4.0 / (q * q - at.d[i]);
            num[i] = {0.5 * q, at.v[0][i], at.v[1][i], at.v[2][i]};
        }
        corner::far_moments<4>(g.x, g.w, inv_P, num, span, ph, mp);
        ph.spread<4>(pv, n_e, w, node_w, u, wv, mp);
        return true;
    }

    void line(std::size_t w, const LineData& L, double W, double span,
              double node_w, RootCache6& cache, double u, double wv)
    {
        double P[7];
        pair_polynomial(L, W, P);
        const int n = roots_of<6>(P, cache);
        // n_0 = W - s/2, n_j = v_j; P_W = 2W - s
        corner::Cx num[4][4];
        num[0][0] = W - 0.5 * L.s[0];
        for (int e = 1; e < 4; ++e)
            num[0][e] = -0.5 * L.s[e];
        for (int j = 0; j < 3; ++j)
            for (int e = 0; e < 4; ++e)
                num[j + 1][e] = L.v[j][e];
        const double PW[4] = {2.0 * W - L.s[0], -L.s[1], -L.s[2],
                              -L.s[3]};
        corner::line_moments<6, 3, 3, 4>(P, n, cache.z, PW, num, span,
                                         ph, want_re_g, md, mp);
        ph.spread<4>(delta, n_e, w, node_w, u, wv, md);
        if (want_re_g)
            ph.spread<4>(pv, n_e, w, node_w, u, wv, mp);
    }
};

// The velocity-weighted DOS: at each real root t of P on a line, the
// point x (t along the leaf's axis, (u, wv) across), its weight node_w span
// |P_W| / |P'| (as the DOS), and the sheet's gradient there. Far lines have
// no root.
struct PairVelocitySink
{
    const PairPatch& patch;
    int axis, outer, inner;
    double a_lo;
    std::size_t n_e;
    std::vector<double>& tensor;
    std::vector<double>& dos;

    void skip(std::size_t, bool, double)
    {
    }

    bool far(std::size_t, FarLine& f, double W, double, double, double,
             double)
    {
        int rule;
        return f.applies(W, false, rule);
    }

    void line(std::size_t w, const LineData& L, double W, double span,
              double node_w, RootCache6& cache, double u, double wv)
    {
        static constexpr int A_[6] = {0, 1, 2, 1, 0, 0};
        static constexpr int B_[6] = {0, 1, 2, 2, 2, 1};
        double P[7];
        pair_polynomial(L, W, P);
        const int n = roots_of<6>(P, cache);
        const auto poles = rational::poles<6>(
            P, 6, cache.z, n, 0.0, 1.0, rational::Ends::closed,
            rational::Form::partial_fractions, {true, false});
        for (int c = 0; c < poles.n_cross; ++c) {
            const double t = poles.cross[c], dPt = poles.dP_cross[c];
            const double pw = 2.0 * W - eval_real(L.s, 3, t);
            if (dPt == 0.0 || pw == 0.0)
                continue;
            const double weight =
                node_w * span * std::abs(pw) / std::abs(dPt);
            std::array<double, 3> x;
            x[axis] = a_lo + span * t;
            x[outer] = u;
            x[inner] = wv;
            std::array<double, 3> g = patch_gradient(patch.S, x);
            for (int c = 0; c < 3; ++c) {
                double vc;
                const std::array<double, 3> gv =
                    patch_gradient(patch.V[c], x, &vc);
                for (int a = 0; a < 3; ++a)
                    g[a] += vc * gv[a] / pw;
            }
            for (int a = 0; a < 3; ++a)
                g[a] *= 0.5;
            for (int q = 0; q < 6; ++q)
                tensor[q * n_e + w] += weight * g[A_[q]] * g[B_[q]];
            dos[w] += weight;
        }
    }
};

template<class Sink>
void leaf_contribution(const PairPatch& patch, const PairLeaf& leaf,
                       const std::vector<double>& W_query, Sink& sink,
                       PairScanStats* st, bool want_re_g, bool far_rule)
{
    const bool counted = st != nullptr;
    const int axis = leaf.axis;
    int outer, inner;
    other_axes(axis, outer, inner);
    const double a_lo = leaf.lo[axis],
                 a_span = leaf.hi[axis] - leaf.lo[axis];
    const double o_lo = leaf.lo[outer], o_hi = leaf.hi[outer],
                 o_span = o_hi - o_lo;
    const double i_lo = leaf.lo[inner], i_hi = leaf.hi[inner],
                 i_span = i_hi - i_lo;
    const double faces[2] = {leaf.lo[axis], leaf.hi[axis]};
    const double inner_edges[2] = {i_lo, i_hi};

    // W-independent: S and |v|^2 along the outer axis on the leaf's four
    // (face, inner-edge) lines.
    LineData edges[4];
    for (int f = 0; f < 2; ++f)
        for (int e = 0; e < 2; ++e) {
            double p[3];
            p[axis] = faces[f];
            p[inner] = inner_edges[e];
            p[outer] = 0.0;
            edges[2 * f + e] = line_data(patch, outer, p, o_lo, o_span);
        }
    // W-independent: the lines along the reduction axis, by (outer, inner),
    // and the lines along the inner axis on the two faces, by outer
    const LineFamily along_axis(patch, axis, outer, inner, a_lo,
                                a_span);
    const LineFamily along_inner(patch, inner, outer, axis, i_lo,
                                 i_span);
    const LineFamily::AtW face_lines[2] = {{along_inner, faces[0]},
                                           {along_inner, faces[1]}};

    // Energies with no transverse breakpoint (most of them: every energy
    // the leaf's sheets do not reach) use the same Gauss nodes -- one
    // segment per transverse axis -- so the same lines: keep those lines,
    // and a root cache per line and per face line, warm-started from the
    // same line at the previous energy.
    double pxo[6], pwo[6], pxi[6], pwi[6];
    gauss_legendre_interval(o_lo, o_hi, pxo, pwo);
    gauss_legendre_interval(i_lo, i_hi, pxi, pwi);
    LineData plain_lines[36];
    for (int io = 0; io < 6; ++io)
        for (int ii = 0; ii < 6; ++ii)
            plain_lines[6 * io + ii] = along_axis.at(pxo[io], pxi[ii]);
    RootCache6 plain_line_cache[36], plain_face_cache[6][2];
    // the far-line rule for the fixed lines
    std::vector<FarLine> far_lines;
    far_lines.reserve(36);
    for (const LineData& L : plain_lines)
        far_lines.emplace_back(L, far_rule);

    // one line integral, counted
    auto line = [&](const LineData& L, double W, double weight,
                    RootCache6& cache, std::size_t w_idx, double u,
                    double wv) {
        if (counted)
            ++st->n_lines;
        sink.line(w_idx, L, W, a_span, weight, cache, u, wv);
    };

    std::vector<double> obp;
    obp.reserve(32);
    // per outer node: its position, weight and inner breakpoints
    std::vector<double> xo_all, wo_all;
    std::vector<std::vector<double>> ibp_all;
    RootCache6 edge_cache[4], face_cache[2], line_cache;
    // Energies outside both sheets' range on the leaf have no breakpoint
    // (P has no real zero on the leaf): on the DOS path they need no lines
    // (g = 0, N is 0 or twice the leaf's volume), on the Green's path only
    // the plain ones. The range, from the patches' Bernstein bounds on the
    // leaf: [(S_min - v)/2, (S_max + v)/2], v = |v|_max.
    double leaf_lo = 0.0, leaf_hi = -1.0;
    {
        auto range = [&](const double* c) {
            const std::vector<double> b =
                Poly3::from_tricubic(c)
                    .restricted(leaf.lo.data(), leaf.hi.data())
                    .bernstein();
            const auto [mn, mx] =
                std::minmax_element(b.begin(), b.end());
            return std::array<double, 2>{*mn, *mx};
        };
        const auto s = range(patch.S);
        double v2 = 0.0;
        for (int c = 0; c < 3; ++c) {
            const auto r = range(patch.V[c]);
            v2 += std::max(r[0] * r[0], r[1] * r[1]);
        }
        leaf_lo = 0.5 * (s[0] - std::sqrt(v2));
        leaf_hi = 0.5 * (s[1] + std::sqrt(v2));
    }
    const double leaf_volume = a_span * o_span * i_span;
    for (std::size_t w_idx = 0; w_idx < W_query.size(); ++w_idx) {
        const double W = W_query[w_idx];
        if (!want_re_g && (W < leaf_lo || W > leaf_hi)) {
            sink.skip(w_idx, W > leaf_hi, leaf_volume);
            continue;
        }
        const bool outside = W < leaf_lo || W > leaf_hi;
        double P[7];

        // Outer breakpoints: where P = 0 crosses the leaf's inner edges on
        // either face -- exactly where the inner-axis breakpoint set changes.
        obp.clear();
        for (int e = 0; e < 4 && !outside; ++e) {
            pair_polynomial(edges[e], W, P);
            rational::interior_real_roots_settled<6>(
                P, o_lo, o_span, edge_cache[e], obp);
        }
        if (outside)
            obp = {o_lo, o_hi};
        else
            finish_breakpoints(obp, o_lo, o_hi);
        const bool one_outer = obp.size() == 2;

        // Inner breakpoints: where P = 0 crosses either face, along the
        // inner axis at each outer node.
        const std::size_t n_nodes = 6 * (obp.size() - 1);
        xo_all.resize(n_nodes);
        wo_all.resize(n_nodes);
        if (ibp_all.size() < n_nodes)
            ibp_all.resize(n_nodes);
        bool plain = one_outer;
        for (std::size_t oseg = 0; oseg + 1 < obp.size() && !outside;
             ++oseg) {
            gauss_legendre_interval(obp[oseg], obp[oseg + 1],
                                    &xo_all[6 * oseg],
                                    &wo_all[6 * oseg]);
            for (int io = 0; io < 6; ++io) {
                const std::size_t node = 6 * oseg + io;
                std::vector<double>& ibp = ibp_all[node];
                ibp.clear();
                for (int f = 0; f < 2; ++f) {
                    pair_polynomial(face_lines[f].at(xo_all[node]), W,
                                    P);
                    rational::interior_real_roots_settled<6>(
                        P, i_lo, i_span,
                        one_outer ? plain_face_cache[io][f]
                                  : face_cache[f],
                        ibp);
                }
                finish_breakpoints(ibp, i_lo, i_hi);
                plain = plain && ibp.size() == 2;
            }
        }
        if (plain) {
            for (int k = 0; k < 36; ++k) {
                const double weight = pwo[k / 6] * pwi[k % 6];
                if (sink.far(w_idx, far_lines[k], W, a_span, weight,
                             pxo[k / 6], pxi[k % 6])) {
                    if (counted)
                        ++st->n_far_lines;
                    continue;
                }
                line(plain_lines[k], W, weight, plain_line_cache[k],
                     w_idx, pxo[k / 6], pxi[k % 6]);
            }
        }
        else {
            for (std::size_t node = 0; node < n_nodes; ++node) {
                const std::vector<double>& ibp = ibp_all[node];
                for (std::size_t iseg = 0; iseg + 1 < ibp.size();
                     ++iseg) {
                    double xi[6], wi[6];
                    gauss_legendre_interval(ibp[iseg], ibp[iseg + 1],
                                            xi, wi);
                    for (int ii = 0; ii < 6; ++ii) {
                        const LineData L =
                            along_axis.at(xo_all[node], xi[ii]);
                        const double weight = wo_all[node] * wi[ii];
                        // without Re G, a line outside both sheets' range
                        // (its Bernstein bounds) needs no roots: g = 0, N
                        // a step (about a fifth of these lines)
                        if (!want_re_g) {
                            FarLine f(L, far_rule);
                            if (sink.far(w_idx, f, W, a_span, weight,
                                         xo_all[node], xi[ii])) {
                                if (counted)
                                    ++st->n_far_lines;
                                continue;
                            }
                        }
                        line(L, W, weight, line_cache, w_idx,
                             xo_all[node], xi[ii]);
                    }
                }
            }
        }
        if (counted) {
            ++st->n_leaf_energies;
            st->n_leaf_energies_without_breakpoints += plain;
        }
    }
}

// Certification polynomials for "both sheets (S -/+ |v|)/2 strictly
// monotone along axis a", i.e. |d_a S| > |d_a |v||. Two polynomial tests,
// either of which suffices:
//   Q_a = (d_a S)^2 |v|^2 - (d_a |v|^2)^2 / 4 > 0   -- the exact condition
//         (times |v|^2); certifiable wherever |v| stays away from 0, but it
//         vanishes identically where the bands touch.
//   R_a = (d_a S)^2 - |d_a v|^2 > 0                  -- sufficient, since
//         |d_a |v|| <= |d_a v|; certifiable right through the degeneracy
//         set, but pessimistic where the frame rotates v.
struct PairCertifier
{
    std::array<Poly3, 3> Q, R;

    explicit PairCertifier(const PairPatch& patch)
    {
        const Poly3 S = Poly3::from_tricubic(patch.S);
        std::array<Poly3, 3> V;
        for (int c = 0; c < 3; ++c)
            V[c] = Poly3::from_tricubic(patch.V[c]);
        Poly3 D = V[0] * V[0];
        D = D.axpy(1.0, V[1] * V[1]).axpy(1.0, V[2] * V[2]);
        for (int a = 0; a < 3; ++a) {
            const Poly3 dS = S.derivative(a);
            const Poly3 dS2 = dS * dS;
            Poly3 r = dS2;
            for (int c = 0; c < 3; ++c) {
                const Poly3 dv = V[c].derivative(a);
                r = r.axpy(-1.0, dv * dv);
            }
            R[a] = r;
            const Poly3 dD = D.derivative(a);
            Q[a] = (dS2 * D).axpy(-0.25, dD * dD);
        }
    }

    // Best normalized Bernstein margin of Q_a or R_a on the box: > 0
    // certifies axis a.
    double margin(int a, const double lo[3], const double hi[3]) const
    {
        const double mr = bernstein_margin(R[a], lo, hi);
        if (mr > 0.0)
            return mr;
        return std::max(mr, bernstein_margin(Q[a], lo, hi));
    }

    // Normalized Bernstein margin of -Q_a: > 0 means |v| > 0 and
    // |d_a |v|| > |d_a S|, both sheets strictly monotone along a in
    // opposite directions -- also fold-free. Where the sheets come close,
    // though, one leaf's nodes over a whole cube do not resolve Re G, so
    // it does not stop a cube from being divided (see decompose).
    double opposite_margin(int a, const double lo[3],
                           const double hi[3]) const
    {
        return bernstein_margin(Q[a].axpy(-2.0, Q[a]), lo, hi);
    }
};

void decompose(const PairCertifier& cert,
               const std::array<double, 3>& lo,
               const std::array<double, 3>& hi, int depth,
               int max_depth, std::vector<PairLeaf>& out)
{
    int best_axis = 0;
    double best = -1e300;
    for (int a = 0; a < 3; ++a) {
        const double m = cert.margin(a, lo.data(), hi.data());
        if (m > best) {
            best = m;
            best_axis = a;
        }
    }
    if (best > 0.0) {
        out.push_back({lo, hi, best_axis, true});
        return;
    }
    // Below the cube level, sheets monotone in opposite directions also
    // certify (and stop) a leaf; at the depth limit they pick its axis.
    // Taken at the cube level too, they cost Re G accuracy (silicon (2,3)
    // and BAs (3,4) at depth 1, against depth 3).
    if (depth >= 1) {
        int opp_axis = best_axis;
        double opp = -1e300;
        for (int a = 0; a < 3; ++a) {
            const double m =
                cert.opposite_margin(a, lo.data(), hi.data());
            if (m > opp) {
                opp = m;
                opp_axis = a;
            }
        }
        if (depth >= max_depth || opp > 0.0) {
            out.push_back(
                {lo, hi, opp > 0.0 ? opp_axis : best_axis, opp > 0.0});
            return;
        }
    }
    else if (depth >= max_depth) {
        out.push_back({lo, hi, best_axis, false});
        return;
    }
    std::array<double, 3> mid;
    for (int d = 0; d < 3; ++d)
        mid[d] = 0.5 * (lo[d] + hi[d]);
    for (int oct = 0; oct < 8; ++oct) {
        std::array<double, 3> clo, chi;
        for (int d = 0; d < 3; ++d) {
            const bool upper = (oct >> d) & 1;
            clo[d] = upper ? mid[d] : lo[d];
            chi[d] = upper ? hi[d] : mid[d];
        }
        decompose(cert, clo, chi, depth + 1, max_depth, out);
    }
}

} // namespace

std::vector<PairLeaf> build_pair_leaf_decomposition(
    const PairPatch& patch, int max_depth)
{
    const PairCertifier cert(patch);
    std::vector<PairLeaf> leaves;
    decompose(cert, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, 0, max_depth,
              leaves);
    return leaves;
}

void pair_cube_scan(const PairPatch& patch,
                    const std::vector<PairLeaf>& leaves,
                    const std::vector<double>& W_query,
                    std::vector<double>& vol, std::vector<double>& regf,
                    std::vector<double>& dos, PairScanStats* stats,
                    bool want_re_g, bool far_rule)
{
    PairTotalSink sink{vol, regf, dos, stats, want_re_g};
    for (const PairLeaf& leaf : leaves)
        leaf_contribution(patch, leaf, W_query, sink, stats, want_re_g,
                          far_rule);
}

void pair_cube_scan_phase_corners(
    const PairPatch& patch, const std::vector<PairLeaf>& leaves,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g,
    bool far_rule)
{
    for (const PairLeaf& leaf : leaves) {
        int outer, inner;
        other_axes(leaf.axis, outer, inner);
        PairCornerSink sink{
            corner::Phases(leaf.axis, outer, inner, leaf.lo[leaf.axis],
                           leaf.hi[leaf.axis] - leaf.lo[leaf.axis],
                           theta),
            W_query.size(),
            pv,
            delta,
            want_re_g,
            {},
            {}};
        leaf_contribution(patch, leaf, W_query, sink, nullptr,
                          want_re_g, far_rule);
    }
}

void scan_pair_cubes(const double* S_coeffs, const double* V_coeffs,
                     long long n_cubes, const double* W_query_ptr,
                     int n_W, int max_depth, int num_threads,
                     double* N_out, double* ReG_out, double* dos_out,
                     PairScanStats* stats,
                     const unsigned char* cube_mask, bool want_re_g,
                     bool far_rule)
{
    std::vector<PairPatch> patches;
    for (long long cube = 0; cube < n_cubes; ++cube)
        if (!cube_mask || cube_mask[cube]) {
            const double* v =
                V_coeffs + static_cast<std::size_t>(cube) * 3 * 64;
            patches.push_back(
                {S_coeffs + static_cast<std::size_t>(cube) * 64,
                 {v, v + 64, v + 128}});
        }
    scan_pair_patches(patches, W_query_ptr, n_W, max_depth, num_threads,
                      N_out, ReG_out, dos_out, stats, want_re_g,
                      far_rule);
}

namespace
{

// The cube's far-rule enclosure: the centre matrix S/2 + v.sigma/2 of the
// components' Bernstein ranges, its eigenvalues l0 <= l1, how far the
// sheets reach from them (Bauer-Fike: half the half-ranges' sum, times
// a^9 off the real cube) and the sheets' range [lo, hi].
struct PairEnclosure
{
    double l0, l1, reach, lo, hi;
};

PairEnclosure pair_enclosure(const PairPatch& patch)
{
    const double* comps[4] = {patch.S, patch.V[0], patch.V[1],
                              patch.V[2]};
    double centre[4], half[4];
    for (int q = 0; q < 4; ++q) {
        const std::vector<double> b =
            Poly3::from_tricubic(comps[q]).bernstein();
        const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
        centre[q] = 0.5 * (*mn + *mx);
        half[q] = 0.5 * (*mx - *mn);
    }
    const double vn =
        std::sqrt(centre[1] * centre[1] + centre[2] * centre[2] +
                  centre[3] * centre[3]);
    PairEnclosure e;
    e.l0 = 0.5 * (centre[0] - vn);
    e.l1 = 0.5 * (centre[0] + vn);
    e.reach = 0.5 * (half[0] + half[1] + half[2] + half[3]);
    e.lo = e.l0 - e.reach;
    e.hi = e.l1 + e.reach;
    return e;
}

// The rule for W (-1: none, or W within the sheets' range).
int pair_far_rule(const PairEnclosure& e, double W,
                  bool corners = false,
                  const std::array<double, 3>& max_theta = {})
{
    if (W >= e.lo && W <= e.hi)
        return -1;
    const double G = std::min(std::abs(W - e.l0), std::abs(W - e.l1));
    const double tol =
        1e-15 * 2.0 / std::max(std::abs(W - e.lo), std::abs(W - e.hi));
    return box::rule_for(G, e.reach, 2.0, tol, corners, max_theta);
}

} // namespace

void pair_far_energies(const PairPatch& patch,
                       const std::vector<double>& W_query,
                       std::vector<double>& vol,
                       std::vector<double>& regf,
                       std::vector<std::size_t>& near, int max_rule)
{
    near.clear();
    const PairEnclosure enc = pair_enclosure(patch);
    const double* comps[4] = {patch.S, patch.V[0], patch.V[1],
                              patch.V[2]};
    const double hi = enc.hi;
    thread_local std::vector<int> rule_of;
    rule_of.assign(W_query.size(), -1);
    std::array<bool, box::MAX_RULE + 1> used{};
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        int rule = pair_far_rule(enc, W);
        if (rule > max_rule)
            rule = -1; // the leaves are the cheaper
        if (rule < 0) {
            near.push_back(w);
            continue;
        }
        rule_of[w] = rule;
        used[rule] = true;
        if (W > hi)
            vol[w] += 2.0; // both sheets below W
    }
    thread_local std::array<std::vector<double>, 4> at;
    thread_local std::vector<double> weights;
    for (int rule = 0; rule <= box::MAX_RULE; ++rule) {
        if (!used[rule])
            continue;
        for (int q = 0; q < 4; ++q)
            box::values(comps[q], {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                        rule, at[q]);
        box::weights(rule, weights);
        for (std::size_t w = 0; w < W_query.size(); ++w) {
            if (rule_of[w] != rule)
                continue;
            const double W = W_query[w];
            double sum = 0.0;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                // Tr (W - H)^-1 = (2W - S) / ((W - S/2)^2 - |v|^2 / 4)
                const double S = at[0][i];
                const double v2 = at[1][i] * at[1][i] +
                                  at[2][i] * at[2][i] +
                                  at[3][i] * at[3][i];
                const double d = W - 0.5 * S;
                sum += weights[i] * (2.0 * W - S) / (d * d - 0.25 * v2);
            }
            regf[w] += sum;
        }
    }
}

void pair_far_phase_corners(
    const PairPatch& patch, const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta, double max_cost,
    std::vector<std::complex<double>>& pv,
    std::vector<std::size_t>& near)
{
    const std::size_t n_e = W_query.size();
    near.clear();
    // the energies far from the cube's sheets: delta = 0, and the pv
    // moments of n_k / P (n_0 = W - S/2, n_j = v_j) by the tensor rule
    const PairEnclosure enc = pair_enclosure(patch);
    const box::PhaseTables tables(theta);
    std::vector<int> rule_of(n_e, -1);
    std::array<bool, box::MAX_RULE + 1> used{};
    for (std::size_t w = 0; w < n_e; ++w) {
        rule_of[w] =
            pair_far_rule(enc, W_query[w], true, tables.max_abs);
        if (rule_of[w] >= 0 &&
            !(box::contraction_cost(rule_of[w], tables) < max_cost))
            rule_of[w] = -1; // above the cap
        if (rule_of[w] < 0)
            near.push_back(w);
        else
            used[rule_of[w]] = true;
    }
    const double* comps[4] = {patch.S, patch.V[0], patch.V[1],
                              patch.V[2]};
    std::array<std::vector<double>, 4> at, f;
    for (int rule = 0; rule <= box::MAX_RULE; ++rule) {
        if (!used[rule])
            continue;
        box::PhaseContraction contraction(tables, {0.0, 0.0, 0.0},
                                          {1.0, 1.0, 1.0}, rule);
        for (int q = 0; q < 4; ++q)
            box::values(comps[q], {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                        rule, at[q]);
        const std::size_t n = at[0].size();
        for (auto& v : f)
            v.resize(n);
        for (std::size_t w = 0; w < n_e; ++w) {
            if (rule_of[w] != rule)
                continue;
            const double W = W_query[w];
            for (std::size_t i = 0; i < n; ++i) {
                const double d = W - 0.5 * at[0][i];
                const double P = d * d - 0.25 * (at[1][i] * at[1][i] +
                                                 at[2][i] * at[2][i] +
                                                 at[3][i] * at[3][i]);
                f[0][i] = d / P;
                for (int j = 1; j < 4; ++j)
                    f[j][i] = at[j][i] / P;
            }
            for (int k = 0; k < 4; ++k)
                contraction.add(f[k].data(), pv.data() + k * n_e + w,
                                4 * n_e);
        }
    }
}

void pair_cube_phase_corners(
    const PairPatch& patch, int max_depth,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g)
{
    using C = std::complex<double>;
    const std::size_t n_e = W_query.size();
    const std::vector<PairLeaf> leaves =
        build_pair_leaf_decomposition(patch, max_depth);
    std::vector<std::size_t> near;
    if (!want_re_g)
        for (std::size_t w = 0; w < n_e; ++w)
            near.push_back(w);
    else
        pair_far_phase_corners(
            patch, W_query, theta,
            box::leaves_cost(leaves.size(), box::PhaseTables(theta)),
            pv, near);
    if (near.empty())
        return;
    if (near.size() == n_e) {
        pair_cube_scan_phase_corners(patch, leaves, W_query, theta, pv,
                                     delta, want_re_g);
        return;
    }
    // the near energies on their own, then back into [row n_e + w]
    const std::size_t m = near.size(), rows = pv.size() / n_e;
    std::vector<double> e_near(m);
    for (std::size_t i = 0; i < m; ++i)
        e_near[i] = W_query[near[i]];
    std::vector<C> pv_near(rows * m, 0.0), delta_near(rows * m, 0.0);
    pair_cube_scan_phase_corners(patch, leaves, e_near, theta, pv_near,
                                 delta_near, true);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t i = 0; i < m; ++i) {
            pv[row * n_e + near[i]] += pv_near[row * m + i];
            delta[row * n_e + near[i]] += delta_near[row * m + i];
        }
}

void scan_pair_patches(const std::vector<PairPatch>& patches,
                       const double* W_query_ptr, int n_W,
                       int max_depth, int num_threads, double* N_out,
                       double* ReG_out, double* dos_out,
                       PairScanStats* stats, bool want_re_g,
                       bool far_rule)
{
    const std::size_t nw = static_cast<std::size_t>(n_W);
    std::fill(N_out, N_out + nw, 0.0);
    std::fill(ReG_out, ReG_out + nw, 0.0);
    std::fill(dos_out, dos_out + nw, 0.0);
    const std::vector<double> W_query(W_query_ptr, W_query_ptr + n_W);

#ifdef _OPENMP
    const int nthreads =
        num_threads > 0 ? num_threads : omp_get_max_threads();
#else
    const int nthreads = 1;
    (void)num_threads;
#endif

    std::vector<std::vector<double>> t_N(nthreads,
                                         std::vector<double>(nw, 0.0));
    std::vector<std::vector<double>> t_ReG(
        nthreads, std::vector<double>(nw, 0.0));
    std::vector<std::vector<double>> t_dos(
        nthreads, std::vector<double>(nw, 0.0));
    std::vector<PairScanStats> t_stats(nthreads);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        std::vector<std::size_t> near;
        std::vector<double> e_near, v_near, r_near, g_near;
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (long long s = 0;
             s < static_cast<long long>(patches.size()); ++s) {
            const PairPatch& patch =
                patches[static_cast<std::size_t>(s)];
            PairScanStats& st = t_stats[tid];
            const std::vector<PairLeaf> leaves =
                build_pair_leaf_decomposition(patch, max_depth);
            st.n_leaves += static_cast<long long>(leaves.size());
            for (const PairLeaf& l : leaves)
                if (!l.certified) {
                    ++st.n_uncertified;
                    st.uncertified_volume += (l.hi[0] - l.lo[0]) *
                                             (l.hi[1] - l.lo[1]) *
                                             (l.hi[2] - l.lo[2]);
                }
            if (!(want_re_g && far_rule)) {
                pair_cube_scan(patch, leaves, W_query, t_N[tid],
                               t_ReG[tid], t_dos[tid], &st, want_re_g,
                               far_rule);
                continue;
            }
            // the energies far from the whole cube by one tensor rule;
            // only the others go through the leaves
            pair_far_energies(patch, W_query, t_N[tid], t_ReG[tid],
                              near,
                              box::max_rule_for_lines(leaves.size()));
            if (near.empty())
                continue;
            e_near.resize(near.size());
            for (std::size_t i = 0; i < near.size(); ++i)
                e_near[i] = W_query[near[i]];
            v_near.assign(near.size(), 0.0);
            r_near.assign(near.size(), 0.0);
            g_near.assign(near.size(), 0.0);
            pair_cube_scan(patch, leaves, e_near, v_near, r_near,
                           g_near, &st, true, true);
            for (std::size_t i = 0; i < near.size(); ++i) {
                t_N[tid][near[i]] += v_near[i];
                t_ReG[tid][near[i]] += r_near[i];
                t_dos[tid][near[i]] += g_near[i];
            }
        }
    }

    for (int t = 0; t < nthreads; ++t) {
        for (std::size_t i = 0; i < nw; ++i) {
            N_out[i] += t_N[t][i];
            ReG_out[i] += t_ReG[t][i];
            dos_out[i] += t_dos[t][i];
        }
        if (stats) {
            stats->n_leaves += t_stats[t].n_leaves;
            stats->n_uncertified += t_stats[t].n_uncertified;
            stats->uncertified_volume += t_stats[t].uncertified_volume;
            stats->n_lines += t_stats[t].n_lines;
            const PairScanStats& s = t_stats[t];
            stats->n_far_lines += s.n_far_lines;
            stats->n_leaf_energies += s.n_leaf_energies;
            stats->n_leaf_energies_without_breakpoints +=
                s.n_leaf_energies_without_breakpoints;
        }
    }
}

void scan_pair_velocity(const std::vector<PairPatch>& patches,
                        const double* W_query_ptr, int n_W,
                        int max_depth, int num_threads,
                        double* tensor_out, double* dos_out)
{
    const std::size_t nw = static_cast<std::size_t>(n_W);
    const std::vector<double> W_query(W_query_ptr, W_query_ptr + n_W);
    std::vector<double> tensor(6 * nw, 0.0), dos(nw, 0.0);
#ifdef _OPENMP
    const int nthreads =
        num_threads > 0 ? num_threads : omp_get_max_threads();
#pragma omp parallel num_threads(nthreads)
#else
    (void)num_threads;
#endif
    {
        std::vector<double> t_tensor(6 * nw, 0.0), t_dos(nw, 0.0);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (long long p = 0;
             p < static_cast<long long>(patches.size()); ++p) {
            const PairPatch& patch =
                patches[static_cast<std::size_t>(p)];
            for (const PairLeaf& leaf :
                 build_pair_leaf_decomposition(patch, max_depth)) {
                int outer, inner;
                other_axes(leaf.axis, outer, inner);
                PairVelocitySink sink{
                    patch, leaf.axis, outer, inner, leaf.lo[leaf.axis],
                    nw,    t_tensor,  t_dos};
                leaf_contribution(patch, leaf, W_query, sink, nullptr,
                                  false, true);
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (std::size_t k = 0; k < tensor.size(); ++k)
                tensor[k] += t_tensor[k];
            for (std::size_t k = 0; k < nw; ++k)
                dos[k] += t_dos[k];
        }
    }
    std::copy(tensor.begin(), tensor.end(), tensor_out);
    std::copy(dos.begin(), dos.end(), dos_out);
}

} // namespace tres_serols
