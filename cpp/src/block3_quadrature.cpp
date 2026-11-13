#include "block3_quadrature.hpp"

#include "box_rule.hpp"
#include "corner_weights.hpp"
#include "poly3.hpp"
#include "rational_line.hpp"
#include "line_tools.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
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

// Invariants of H along one line, in the line-local t in [0,1]: c1 = Tr H
// (cubic), c2 = sum of principal 2x2 minors (degree 6), c3 = det H (degree 9).
struct LineData3
{
    double c1[4];
    double c2[7];
    double c3[10];
    double h[BLOCK3_COMPONENTS][4]; // the components' cubics
};

// The invariants along coordinate `axis` of the patch, other coordinates at
// p[], restricted to x = x0 + span * t.
LineData3 line_data(const Block3Patch& patch, int axis,
                    const double p[3], double x0, double span)
{
    double h[BLOCK3_COMPONENTS][4];
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        patch_on_line(patch.H[c], axis, p, x0, span, h[c]);
    const double *a = h[0], *b = h[1], *c = h[2];
    const double *x1 = h[3], *y1 = h[4], *x2 = h[5], *y2 = h[6],
                 *x3 = h[7], *y3 = h[8];

    LineData3 L{};
    std::copy(&h[0][0], &h[0][0] + 4 * BLOCK3_COMPONENTS, &L.h[0][0]);
    for (int i = 0; i < 4; ++i)
        L.c1[i] = a[i] + b[i] + c[i];

    // |H12|^2, |H13|^2, |H23|^2 and the principal minors
    double n12[7] = {}, n13[7] = {}, n23[7] = {};
    add_product(x1, 3, x1, 3, 1.0, n12);
    add_product(y1, 3, y1, 3, 1.0, n12);
    add_product(x2, 3, x2, 3, 1.0, n13);
    add_product(y2, 3, y2, 3, 1.0, n13);
    add_product(x3, 3, x3, 3, 1.0, n23);
    add_product(y3, 3, y3, 3, 1.0, n23);
    add_product(a, 3, b, 3, 1.0, L.c2);
    add_product(a, 3, c, 3, 1.0, L.c2);
    add_product(b, 3, c, 3, 1.0, L.c2);
    for (int i = 0; i < 7; ++i)
        L.c2[i] -= n12[i] + n13[i] + n23[i];

    // det H = abc + 2 Re(H12 H23 conj(H13)) - a|H23|^2 - b|H13|^2 - c|H12|^2,
    // Re(H12 H23 conj(H13)) = (x1 x3 - y1 y3) x2 + (x1 y3 + y1 x3) y2.
    double ab[7] = {}, re[7] = {}, im[7] = {};
    add_product(a, 3, b, 3, 1.0, ab);
    add_product(x1, 3, x3, 3, 1.0, re);
    add_product(y1, 3, y3, 3, -1.0, re);
    add_product(x1, 3, y3, 3, 1.0, im);
    add_product(y1, 3, x3, 3, 1.0, im);
    add_product(ab, 6, c, 3, 1.0, L.c3);
    add_product(re, 6, x2, 3, 2.0, L.c3);
    add_product(im, 6, y2, 3, 2.0, L.c3);
    add_product(n23, 6, a, 3, -1.0, L.c3);
    add_product(n13, 6, b, 3, -1.0, L.c3);
    add_product(n12, 6, c, 3, -1.0, L.c3);
    return L;
}

// P(t) = W^3 - W^2 c1(t) + W c2(t) - c3(t), degree 9.
void block3_polynomial(const LineData3& L, double W, double P[10])
{
    for (int i = 0; i < 10; ++i)
        P[i] = -L.c3[i];
    for (int i = 0; i < 7; ++i)
        P[i] += W * L.c2[i];
    for (int i = 0; i < 4; ++i)
        P[i] -= W * W * L.c1[i];
    P[0] += W * W * W;
}

using RootCache9 = RootCache<9>;

// Line integral along the leaf's reduction axis at one transverse node.
void accumulate_line(const LineData3& L, double W, double span,
                     double node_w, RootCache9& cache, double& vol,
                     double& regf, double& dos, bool want_re_g)
{
    double P[10];
    block3_polynomial(L, W, P);
    // Tr (W - H)^-1 = P_W / P, P_W = 3W^2 - 2W c1 + c2 (degree 6); and
    // P_WW / 2 = 3W - c1, for counting the sheets below W.
    double PW[7];
    for (int i = 0; i < 7; ++i)
        PW[i] = L.c2[i];
    for (int i = 0; i < 4; ++i)
        PW[i] -= 2.0 * W * L.c1[i];
    PW[0] += 3.0 * W * W;
    const double Q2[4] = {3.0 * W - L.c1[0], -L.c1[1], -L.c1[2],
                          -L.c1[3]};

    const int n = roots_of<9>(P, cache);
    const auto poles = rational::poles<9>(
        P, 9, cache.z, n, 0.0, 1.0, rational::Ends::closed,
        rational::Form::partial_fractions, {true, want_re_g});
    rational::PolyNumerators<1, 6> num{};
    for (int e = 0; e < 7; ++e)
        num.c[0][e] = PW[e];
    const rational::PlainLine unit(0.0, 1.0);

    // Re G: PV int_0^1 P_W / P
    if (want_re_g) {
        const rational::PartialFractions<9, 1> f(poles, num);
        C v[1];
        f.pv(unit, v);
        regf += node_w * span * v[0].real();
    }

    // g: |P_W| / |P'| at the crossings
    C d[1] = {0.0};
    rational::delta<9, 1>(
        poles, unit, num,
        [&](double t) {
            const double v = eval_real(PW, 6, t);
            return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
        },
        d);
    dos += node_w * span * d[0].real();

    // N: the sheets below W between consecutive crossings
    double cross[9];
    std::copy(poles.cross, poles.cross + poles.n_cross, cross);
    std::sort(cross, cross + poles.n_cross);
    double prev = 0.0, counted = 0.0;
    for (int i = 0; i <= poles.n_cross; ++i) {
        const double next = (i < poles.n_cross) ? cross[i] : 1.0;
        if (next > prev) {
            // P(W + x) = x^3 + (P_WW/2) x^2 + P_W x + P has the roots
            // x = W_n - W, all real, so by Descartes' rule (exact for
            // real-rooted polynomials) its sign changes count the sheets
            // above W.
            const double mid = 0.5 * (prev + next);
            const double seq[4] = {1.0, eval_real(Q2, 3, mid),
                                   eval_real(PW, 6, mid),
                                   eval_real(P, 9, mid)};
            int above = 0;
            double last = seq[0];
            for (int k = 1; k < 4; ++k)
                if (seq[k] != 0.0) {
                    if ((seq[k] > 0.0) != (last > 0.0))
                        ++above;
                    last = seq[k];
                }
            counted += (3 - above) * (next - prev);
        }
        prev = next;
    }
    vol += node_w * span * counted;
}


// A line's contribution at energies W outside the range of all three
// sheets along it, without roots: g = 0, N is 0 or 3 (times the line), and
// Re G is the integral over [0, 1] of the analytic P_W / P = sum_i
// 1 / (W - mu_i), by n-point Gauss-Legendre with a rigorous error bound
// (as for the pairs, see pair_quadrature.cpp). Write H(t) = H0 + E(t), H0
// the Hermitian matrix of the components' centres on [0, 1]; on the
// Bernstein ellipse E_rho each component deviates from its centre by at
// most its half-range times rho^3, so ||E|| <= F rho^3 (F: the Frobenius
// norm of the half-ranges), and by Bauer-Fike (H0 is normal) every
// eigenvalue of H(z) is within F rho^3 of H0's. With delta the distance
// from W to H0's eigenvalues, P has no zero in E_rho while F rho^3 <
// delta, and there |P_W / P| <= M = 3 / (delta - F rho^3). On [0, 1] the
// sheets lie within F of H0's eigenvalues, where the integrand is
// single-signed with magnitude above 3 / (the largest distance to that
// range): the rule's error must stay below 1e-15 of that.
class FarLine3
{
public:
    explicit FarLine3(const LineData3& L, bool enabled = true) : L_(L)
    {
        enabled_ = enabled;
        double centre[BLOCK3_COMPONENTS], half[BLOCK3_COMPONENTS];
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
            const auto r = bernstein_range01(L.h[c], 3);
            centre[c] = 0.5 * (r[0] + r[1]);
            half[c] = 0.5 * (r[1] - r[0]);
        }
        double f2 = 0.0;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
            f2 += (c < 3 ? 1.0 : 2.0) * half[c] * half[c];
        F_ = std::sqrt(f2);
        using Cd = std::complex<double>;
        Eigen::Matrix3cd H0;
        H0 << centre[0], Cd(centre[3], centre[4]),
            Cd(centre[5], centre[6]), Cd(centre[3], -centre[4]),
            centre[1], Cd(centre[7], centre[8]),
            Cd(centre[5], -centre[6]), Cd(centre[7], -centre[8]),
            centre[2];
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> es(
            H0, Eigen::EigenvaluesOnly);
        const Eigen::Vector3d e = es.eigenvalues();
        // a margin for the eigenvalues' rounding
        const double margin =
            1e-12 * (e.cwiseAbs().maxCoeff() + F_ + 1e-300);
        e_lo_ = e.minCoeff() - margin;
        e_hi_ = e.maxCoeff() + margin;
        lo_ = e_lo_ - F_;
        hi_ = e_hi_ + F_;
    }

    bool add(double W, double span, double node_w, double& vol,
             double& regf, bool want_re_g)
    {
        if (!enabled_ || (W >= lo_ && W <= hi_))
            return false;
        if (!want_re_g) { // g = 0 and N a step: no rule needed
            if (W > hi_)
                vol += node_w * span * 3.0;
            return true;
        }
        const int rule = pick_rule(W);
        if (rule < 0)
            return false;
        const GaussRule01& g = gauss_rule01(rule);
        const Nodes& at = nodes(rule);
        double sum = 0.0;
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const double PW = (3.0 * W - 2.0 * at.c1[i]) * W + at.c2[i];
            const double P =
                ((W - at.c1[i]) * W + at.c2[i]) * W - at.c3[i];
            sum += g.w[i] * PW / P;
        }
        regf += node_w * span * sum;
        if (W > hi_)
            vol += node_w * span * 3.0;
        return true;
    }

    // The corner weights' version: whether the rule applies at W (the
    // same decision as add), and the rule's nodes for the caller's sums.
    struct Nodes
    {
        std::vector<double> c1, c2, c3;
        std::array<std::vector<double>, BLOCK3_COMPONENTS> h;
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
        if (n.c1.empty()) {
            n.c1.resize(g.x.size());
            n.c2.resize(g.x.size());
            n.c3.resize(g.x.size());
            for (std::size_t i = 0; i < g.x.size(); ++i) {
                n.c1[i] = eval_real(L_.c1, 3, g.x[i]);
                n.c2[i] = eval_real(L_.c2, 6, g.x[i]);
                n.c3[i] = eval_real(L_.c3, 9, g.x[i]);
            }
        }
        if (n.h[0].empty())
            for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
                n.h[c].resize(g.x.size());
                for (std::size_t i = 0; i < g.x.size(); ++i)
                    n.h[c][i] = eval_real(L_.h[c], 3, g.x[i]);
            }
        return n;
    }

private:
    bool enabled_ = true; // false: never applies (tests)
    int pick_rule(double W) const
    {
        const double delta = W > hi_ ? W - e_hi_ : e_lo_ - W;
        const double tol =
            1e-15 * 3.0 /
            std::max(std::abs(W - lo_), std::abs(W - hi_));
        int rule = -1;
        if (F_ <= 0.0)
            rule = 0; // H is constant along the line
        else {
            const double r =
                delta / F_; // poles outside E_rho, rho^3 < r
            double n_needed = 1e300;
            for (double frac : {0.25, 0.5, 0.8}) {
                const double rho3 = frac * r;
                if (!(rho3 > 1.01))
                    continue;
                const double log_rho = std::log(rho3) / 3.0;
                const double rho2 = std::exp(2.0 * log_rho);
                const double M = 3.0 / (delta - F_ * rho3);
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

    LineData3 L_;
    double F_, e_lo_, e_hi_, lo_, hi_;
    std::array<Nodes, N_GAUSS_RULES> at_;
};

// The entries of adj(W - H) = W^2 1 + W (H - c1) + (H^2 - c1 H + c2), H
// the Hermitian block from its nine components h (H11, H22, H33, Re H12,
// Im H12, Re H13, Im H13, Re H23, Im H23), row-major 3x3, at one point
// (c1, c2: its invariants there).
inline void adjugate(double W, const double h[BLOCK3_COMPONENTS],
                     double c1, double c2, std::complex<double> out[9])
{
    using Cd = std::complex<double>;
    const Cd H[3][3] = {{h[0], Cd(h[3], h[4]), Cd(h[5], h[6])},
                        {Cd(h[3], -h[4]), h[1], Cd(h[7], h[8])},
                        {Cd(h[5], -h[6]), Cd(h[7], -h[8]), h[2]}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Cd h2 = 0.0;
            for (int k = 0; k < 3; ++k)
                h2 += H[i][k] * H[k][j];
            Cd a = h2 - c1 * H[i][j] + W * H[i][j];
            if (i == j)
                a += W * W - W * c1 + c2;
            out[3 * i + j] = a;
        }
}

// The same as polynomials in t along a line (degree 6): the entries'
// coefficients from the components' cubics.
void adjugate_poly(const LineData3& L, double W,
                   std::complex<double> out[9][7])
{
    using Cd = std::complex<double>;
    // H_ij(t) as complex cubics
    Cd H[3][3][4];
    for (int e = 0; e < 4; ++e) {
        H[0][0][e] = L.h[0][e];
        H[1][1][e] = L.h[1][e];
        H[2][2][e] = L.h[2][e];
        H[0][1][e] = Cd(L.h[3][e], L.h[4][e]);
        H[1][0][e] = Cd(L.h[3][e], -L.h[4][e]);
        H[0][2][e] = Cd(L.h[5][e], L.h[6][e]);
        H[2][0][e] = Cd(L.h[5][e], -L.h[6][e]);
        H[1][2][e] = Cd(L.h[7][e], L.h[8][e]);
        H[2][1][e] = Cd(L.h[7][e], -L.h[8][e]);
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Cd* a = out[3 * i + j];
            for (int e = 0; e < 7; ++e)
                a[e] = 0.0;
            // H^2
            for (int k = 0; k < 3; ++k)
                for (int p = 0; p < 4; ++p)
                    for (int q = 0; q < 4; ++q)
                        a[p + q] += H[i][k][p] * H[k][j][q];
            // - c1 H + W H
            for (int p = 0; p < 4; ++p) {
                a[p] += W * H[i][j][p];
                for (int q = 0; q < 4; ++q)
                    a[p + q] -= L.c1[q] * H[i][j][p];
            }
            if (i == j) {
                // W^2 - W c1 + c2
                a[0] += W * W;
                for (int p = 0; p < 4; ++p)
                    a[p] -= W * L.c1[p];
                for (int p = 0; p < 7; ++p)
                    a[p] += L.c2[p];
            }
        }
}

// N, Re G and g of the block, per energy.
struct Block3TotalSink
{
    std::vector<double>& vol;
    std::vector<double>& regf;
    std::vector<double>& dos;
    Block3ScanStats* st;
    bool want_re_g;

    void skip(std::size_t w, bool above, double leaf_volume)
    {
        if (above)
            vol[w] += 3.0 * leaf_volume;
    }
    bool far(std::size_t w, FarLine3& f, double W, double span,
             double node_w, double, double)
    {
        const bool done =
            f.add(W, span, node_w, vol[w], regf[w], want_re_g);
        if (done && st)
            ++st->n_far_lines;
        return done;
    }
    void line(std::size_t w, const LineData3& L, double W, double span,
              double node_w, RootCache9& cache, double, double)
    {
        accumulate_line(L, W, span, node_w, cache, vol[w], regf[w],
                        dos[w], want_re_g);
    }
};

// The 3x3 block's trilinear corner weights (corner_weights.hpp): the nine
// entries n_ij of adj(W - H), so that the corner's share of int Tr[A~
// adj(W - H)] K is sum_ij A~_ij C_c[ji], C_c[ij] = m_c[3 i + j]. Layout
// [((r * 8 + c) * 9 + 3 i + j) n_e + w].
struct Block3CornerSink
{
    corner::Phases ph;
    std::size_t n_e;
    std::vector<corner::Cx>& pv;
    std::vector<corner::Cx>& delta;
    bool want_re_g;
    corner::Moments<9> md, mp;

    void skip(std::size_t, bool, double)
    {
    }

    bool far(std::size_t w, FarLine3& f, double W, double span,
             double node_w, double u, double wv)
    {
        int rule;
        if (!f.applies(W, want_re_g, rule))
            return false;
        if (!want_re_g)
            return true;
        const GaussRule01& g = gauss_rule01(rule);
        const FarLine3::Nodes& at = f.nodes(rule);
        std::vector<double> inv_P(g.x.size());
        std::vector<std::array<corner::Cx, 9>> num(g.x.size());
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            inv_P[i] =
                1.0 / (((W - at.c1[i]) * W + at.c2[i]) * W - at.c3[i]);
            double h[BLOCK3_COMPONENTS];
            for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
                h[c] = at.h[c][i];
            adjugate(W, h, at.c1[i], at.c2[i], num[i].data());
        }
        corner::far_moments<9>(g.x, g.w, inv_P, num, span, ph, mp);
        ph.spread<9>(pv, n_e, w, node_w, u, wv, mp);
        return true;
    }

    void line(std::size_t w, const LineData3& L, double W, double span,
              double node_w, RootCache9& cache, double u, double wv)
    {
        double P[10];
        block3_polynomial(L, W, P);
        const int n = roots_of<9>(P, cache);
        corner::Cx num[9][7];
        adjugate_poly(L, W, num);
        double PW[7];
        for (int i = 0; i < 7; ++i)
            PW[i] = L.c2[i];
        for (int i = 0; i < 4; ++i)
            PW[i] -= 2.0 * W * L.c1[i];
        PW[0] += 3.0 * W * W;
        corner::line_moments<9, 6, 6, 9>(P, n, cache.z, PW, num, span,
                                         ph, want_re_g, md, mp);
        ph.spread<9>(delta, n_e, w, node_w, u, wv, md);
        if (want_re_g)
            ph.spread<9>(pv, n_e, w, node_w, u, wv, mp);
    }
};

// The velocity-weighted DOS, as the pair's PairVelocitySink: at each real
// root of P on a line, the weight node_w span |P_W| / |P'| (as the DOS) and
// the gradient v^H (grad H) v of the sheet at W there.
struct Block3VelocitySink
{
    const Block3Patch& patch;
    int axis, outer, inner;
    double a_lo;
    std::size_t n_e;
    std::vector<double>& tensor;
    std::vector<double>& dos;

    void skip(std::size_t, bool, double)
    {
    }

    bool far(std::size_t, FarLine3& f, double W, double, double, double,
             double)
    {
        int rule;
        return f.applies(W, false, rule);
    }

    static Eigen::Matrix3cd hermitian(const double c[BLOCK3_COMPONENTS])
    {
        Eigen::Matrix3cd h;
        h.diagonal() << c[0], c[1], c[2];
        h(0, 1) = C(c[3], c[4]);
        h(0, 2) = C(c[5], c[6]);
        h(1, 2) = C(c[7], c[8]);
        h(1, 0) = std::conj(h(0, 1));
        h(2, 0) = std::conj(h(0, 2));
        h(2, 1) = std::conj(h(1, 2));
        return h;
    }

    void line(std::size_t w, const LineData3& L, double W, double span,
              double node_w, RootCache9& cache, double u, double wv)
    {
        static constexpr int A_[6] = {0, 1, 2, 1, 0, 0};
        static constexpr int B_[6] = {0, 1, 2, 2, 2, 1};
        double P[10];
        block3_polynomial(L, W, P);
        const int n = roots_of<9>(P, cache);
        double PW[7];
        for (int i = 0; i < 7; ++i)
            PW[i] = L.c2[i];
        for (int i = 0; i < 4; ++i)
            PW[i] -= 2.0 * W * L.c1[i];
        PW[0] += 3.0 * W * W;
        const auto poles = rational::poles<9>(
            P, 9, cache.z, n, 0.0, 1.0, rational::Ends::closed,
            rational::Form::partial_fractions, {true, false});
        for (int c = 0; c < poles.n_cross; ++c) {
            const double t = poles.cross[c], dPt = poles.dP_cross[c];
            if (dPt == 0.0)
                continue;
            const double weight = node_w * span *
                                  std::abs(eval_real(PW, 6, t)) /
                                  std::abs(dPt);
            std::array<double, 3> x;
            x[axis] = a_lo + span * t;
            x[outer] = u;
            x[inner] = wv;
            double value[BLOCK3_COMPONENTS], grad[3][BLOCK3_COMPONENTS];
            for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
                const std::array<double, 3> g =
                    patch_gradient(patch.H[c], x, &value[c]);
                for (int a = 0; a < 3; ++a)
                    grad[a][c] = g[a];
            }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> eig(
                hermitian(value));
            int sheet = 0;
            for (int k = 1; k < 3; ++k)
                if (std::abs(eig.eigenvalues()[k] - W) <
                    std::abs(eig.eigenvalues()[sheet] - W))
                    sheet = k;
            const Eigen::Vector3cd v = eig.eigenvectors().col(sheet);
            double g[3];
            for (int a = 0; a < 3; ++a)
                g[a] =
                    (v.adjoint() * hermitian(grad[a]) * v).real()(0, 0);
            for (int q = 0; q < 6; ++q)
                tensor[q * n_e + w] += weight * g[A_[q]] * g[B_[q]];
            dos[w] += weight;
        }
    }
};

template<class Sink>
void leaf_contribution(const Block3Patch& patch, const Block3Leaf& leaf,
                       const std::vector<double>& W_query, Sink& sink,
                       bool want_re_g, bool far_rule)
{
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

    // W-independent: the invariants along the outer axis on the leaf's four
    // (face, inner-edge) lines.
    LineData3 edges[4];
    for (int f = 0; f < 2; ++f)
        for (int e = 0; e < 2; ++e) {
            double p[3];
            p[axis] = faces[f];
            p[inner] = inner_edges[e];
            p[outer] = 0.0;
            edges[2 * f + e] = line_data(patch, outer, p, o_lo, o_span);
        }

    // Energies with no transverse breakpoint (most of them) use the same
    // Gauss nodes, so the same lines: keep those lines, and a root cache
    // per line and per face line, warm-started from the same line at the
    // previous energy (as in pair_quadrature.cpp).
    double pxo[6], pwo[6], pxi[6], pwi[6];
    gauss_legendre_interval(o_lo, o_hi, pxo, pwo);
    gauss_legendre_interval(i_lo, i_hi, pxi, pwi);
    std::vector<LineData3> plain_lines(36), plain_faces(12);
    for (int io = 0; io < 6; ++io) {
        for (int ii = 0; ii < 6; ++ii) {
            double p[3];
            p[axis] = 0.0;
            p[outer] = pxo[io];
            p[inner] = pxi[ii];
            plain_lines[6 * io + ii] =
                line_data(patch, axis, p, a_lo, a_span);
        }
        for (int f = 0; f < 2; ++f) {
            double p[3];
            p[axis] = faces[f];
            p[outer] = pxo[io];
            p[inner] = 0.0;
            plain_faces[2 * io + f] =
                line_data(patch, inner, p, i_lo, i_span);
        }
    }
    std::vector<RootCache9> plain_line_cache(36), plain_face_cache(12);
    std::vector<FarLine3> far_lines;
    far_lines.reserve(36);
    for (const LineData3& L : plain_lines)
        far_lines.emplace_back(L, far_rule);

    std::vector<double> obp;
    obp.reserve(48);
    std::vector<double> xo_all, wo_all;
    std::vector<std::vector<double>> ibp_all;
    RootCache9 edge_cache[4], face_cache[2], line_cache;
    // DOS path: energies outside all three sheets' range on the leaf need no
    // lines: g = 0, N is 0 or three times the leaf's volume. The range, by
    // Gershgorin from the components' Bernstein bounds on the leaf.
    double leaf_lo = 0.0, leaf_hi = -1.0;
    if (!want_re_g) {
        std::array<std::array<double, 2>, BLOCK3_COMPONENTS> r;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
            const std::vector<double> b =
                Poly3::from_tricubic(patch.H[c])
                    .restricted(leaf.lo.data(), leaf.hi.data())
                    .bernstein();
            const auto [mn, mx] =
                std::minmax_element(b.begin(), b.end());
            r[c] = {*mn, *mx};
        }
        auto amax = [&](int c) {
            return std::max(std::abs(r[c][0]), std::abs(r[c][1]));
        };
        auto modulus = [&](int re) {
            return std::hypot(amax(re), amax(re + 1));
        };
        const double m12 = modulus(3), m13 = modulus(5),
                     m23 = modulus(7);
        const double radius[3] = {m12 + m13, m12 + m23, m13 + m23};
        leaf_lo = 1e300;
        leaf_hi = -1e300;
        for (int i = 0; i < 3; ++i) {
            leaf_lo = std::min(leaf_lo, r[i][0] - radius[i]);
            leaf_hi = std::max(leaf_hi, r[i][1] + radius[i]);
        }
    }
    const double leaf_volume = a_span * o_span * i_span;
    for (std::size_t w_idx = 0; w_idx < W_query.size(); ++w_idx) {
        const double W = W_query[w_idx];
        if (!want_re_g && (W < leaf_lo || W > leaf_hi)) {
            sink.skip(w_idx, W > leaf_hi, leaf_volume);
            continue;
        }
        double P[10];

        // Outer breakpoints: where P = 0 crosses the leaf's inner edges on
        // either face -- exactly where the inner-axis breakpoint set changes.
        obp.clear();
        for (int e = 0; e < 4; ++e) {
            block3_polynomial(edges[e], W, P);
            rational::interior_real_roots_settled<9>(
                P, o_lo, o_span, edge_cache[e], obp);
        }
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
        for (std::size_t oseg = 0; oseg + 1 < obp.size(); ++oseg) {
            gauss_legendre_interval(obp[oseg], obp[oseg + 1],
                                    &xo_all[6 * oseg],
                                    &wo_all[6 * oseg]);
            for (int io = 0; io < 6; ++io) {
                const std::size_t node = 6 * oseg + io;
                std::vector<double>& ibp = ibp_all[node];
                ibp.clear();
                for (int f = 0; f < 2; ++f) {
                    if (one_outer) {
                        block3_polynomial(plain_faces[2 * io + f], W,
                                          P);
                        rational::interior_real_roots_settled<9>(
                            P, i_lo, i_span,
                            plain_face_cache[2 * io + f], ibp);
                    }
                    else {
                        double p[3];
                        p[axis] = faces[f];
                        p[outer] = xo_all[node];
                        p[inner] = 0.0;
                        block3_polynomial(
                            line_data(patch, inner, p, i_lo, i_span), W,
                            P);
                        rational::interior_real_roots_settled<9>(
                            P, i_lo, i_span, face_cache[f], ibp);
                    }
                }
                finish_breakpoints(ibp, i_lo, i_hi);
                plain = plain && ibp.size() == 2;
            }
        }

        if (plain) {
            for (int k = 0; k < 36; ++k) {
                const double weight = pwo[k / 6] * pwi[k % 6];
                if (sink.far(w_idx, far_lines[k], W, a_span, weight,
                             pxo[k / 6], pxi[k % 6]))
                    continue;
                sink.line(w_idx, plain_lines[k], W, a_span, weight,
                          plain_line_cache[k], pxo[k / 6], pxi[k % 6]);
            }
            continue;
        }
        for (std::size_t node = 0; node < n_nodes; ++node) {
            const std::vector<double>& ibp = ibp_all[node];
            for (std::size_t iseg = 0; iseg + 1 < ibp.size(); ++iseg) {
                double xi[6], wi[6];
                gauss_legendre_interval(ibp[iseg], ibp[iseg + 1], xi,
                                        wi);
                for (int ii = 0; ii < 6; ++ii) {
                    double p[3];
                    p[axis] = 0.0;
                    p[outer] = xo_all[node];
                    p[inner] = xi[ii];
                    sink.line(w_idx,
                              line_data(patch, axis, p, a_lo, a_span),
                              W, a_span, wo_all[node] * wi[ii],
                              line_cache, xo_all[node], xi[ii]);
                }
            }
        }
    }
}

// Certification of axis a: all three sheets are strictly monotone along a
// wherever d_a H is definite, since d_a W_n = e_n^H (d_a H) e_n lies between
// the smallest and largest eigenvalue of d_a H. By Sylvester's criterion
// d_a H is positive definite iff its leading principal minors m1, m2, m3 are
// all > 0, and negative definite iff -m1 > 0, m2 > 0, -m3 > 0; each minor is
// a polynomial on the cube, and a positive Bernstein margin proves its sign.
// (For a 2x2 block this reduces to pair_quadrature's R_a test.)
struct Block3Certifier
{
    std::array<Poly3, 3> m1, m2, m3;

    explicit Block3Certifier(const Block3Patch& patch)
    {
        std::array<Poly3, BLOCK3_COMPONENTS> H;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
            H[c] = Poly3::from_tricubic(patch.H[c]);
        for (int a = 0; a < 3; ++a) {
            std::array<Poly3, BLOCK3_COMPONENTS> d;
            for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
                d[c] = H[c].derivative(a);
            const Poly3 &A = d[0], &B = d[1], &Cc = d[2];
            const Poly3 &x1 = d[3], &y1 = d[4], &x2 = d[5], &y2 = d[6],
                        &x3 = d[7], &y3 = d[8];
            const Poly3 n12 = (x1 * x1).axpy(1.0, y1 * y1);
            const Poly3 n13 = (x2 * x2).axpy(1.0, y2 * y2);
            const Poly3 n23 = (x3 * x3).axpy(1.0, y3 * y3);
            const Poly3 AB = A * B;
            m1[a] = A;
            m2[a] = AB.axpy(-1.0, n12);
            const Poly3 re = (x1 * x3).axpy(-1.0, y1 * y3);
            const Poly3 im = (x1 * y3).axpy(1.0, y1 * x3);
            m3[a] = (AB * Cc)
                        .axpy(2.0, re * x2)
                        .axpy(2.0, im * y2)
                        .axpy(-1.0, n23 * A)
                        .axpy(-1.0, n13 * B)
                        .axpy(-1.0, n12 * Cc);
        }
    }

    // > 0 certifies axis a on the box; otherwise a (negative) score used to
    // pick the best axis of a leaf that stays uncertified.
    double margin(int a, const double lo[3], const double hi[3]) const
    {
        const Poly3 zero;
        const double pos1 = bernstein_margin(m1[a], lo, hi);
        const double neg1 =
            bernstein_margin(zero.axpy(-1.0, m1[a]), lo, hi);
        if (pos1 <= 0.0 && neg1 <= 0.0)
            return std::max(pos1, neg1);
        const bool positive = pos1 > 0.0;
        const double mm2 = bernstein_margin(m2[a], lo, hi);
        if (mm2 <= 0.0)
            return mm2;
        const double mm3 = bernstein_margin(
            positive ? m3[a] : zero.axpy(-1.0, m3[a]), lo, hi);
        return std::min({positive ? pos1 : neg1, mm2, mm3});
    }
};

void decompose(const Block3Certifier& cert,
               const std::array<double, 3>& lo,
               const std::array<double, 3>& hi, int depth,
               int max_depth, std::vector<Block3Leaf>& out)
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
    if (depth >= max_depth) {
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

std::vector<Block3Leaf> build_block3_leaf_decomposition(
    const Block3Patch& patch, int max_depth)
{
    const Block3Certifier cert(patch);
    std::vector<Block3Leaf> leaves;
    decompose(cert, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, 0, max_depth,
              leaves);
    return leaves;
}

void block3_cube_scan(const Block3Patch& patch,
                      const std::vector<Block3Leaf>& leaves,
                      const std::vector<double>& W_query,
                      std::vector<double>& vol,
                      std::vector<double>& regf,
                      std::vector<double>& dos, Block3ScanStats* stats,
                      bool want_re_g, bool far_rule)
{
    Block3TotalSink sink{vol, regf, dos, stats, want_re_g};
    for (const Block3Leaf& leaf : leaves)
        leaf_contribution(patch, leaf, W_query, sink, want_re_g,
                          far_rule);
}

void block3_cube_scan_phase_corners(
    const Block3Patch& patch, const std::vector<Block3Leaf>& leaves,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g,
    bool far_rule)
{
    for (const Block3Leaf& leaf : leaves) {
        int outer, inner;
        other_axes(leaf.axis, outer, inner);
        Block3CornerSink sink{
            corner::Phases(leaf.axis, outer, inner, leaf.lo[leaf.axis],
                           leaf.hi[leaf.axis] - leaf.lo[leaf.axis],
                           theta),
            W_query.size(),
            pv,
            delta,
            want_re_g,
            {},
            {}};
        leaf_contribution(patch, leaf, W_query, sink, want_re_g,
                          far_rule);
    }
}

void scan_block3_cubes(const double* H_coeffs, int n_cubes,
                       const double* W_query_ptr, int n_W,
                       int max_depth, int num_threads, double* N_out,
                       double* ReG_out, double* dos_out,
                       Block3ScanStats* stats, bool want_re_g,
                       bool far_rule)
{
    std::vector<Block3Patch> patches(static_cast<std::size_t>(n_cubes));
    for (int cube = 0; cube < n_cubes; ++cube)
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
            patches[cube].H[c] =
                H_coeffs +
                (static_cast<std::size_t>(cube) * BLOCK3_COMPONENTS +
                 c) *
                    64;
    scan_block3_patches(patches, W_query_ptr, n_W, max_depth,
                        num_threads, N_out, ReG_out, dos_out, stats,
                        want_re_g, far_rule);
}

void scan_block3_patches(const std::vector<Block3Patch>& patches,
                         const double* W_query_ptr, int n_W,
                         int max_depth, int num_threads, double* N_out,
                         double* ReG_out, double* dos_out,
                         Block3ScanStats* stats, bool want_re_g,
                         bool far_rule)
{
    const long long n_cubes = static_cast<long long>(patches.size());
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
    std::vector<Block3ScanStats> t_stats(nthreads);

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
        for (long long cube = 0; cube < n_cubes; ++cube) {
            const Block3Patch& patch =
                patches[static_cast<std::size_t>(cube)];
            const std::vector<Block3Leaf> leaves =
                build_block3_leaf_decomposition(patch, max_depth);
            Block3ScanStats& st = t_stats[tid];
            st.n_leaves += static_cast<long long>(leaves.size());
            for (const Block3Leaf& l : leaves)
                if (!l.certified) {
                    ++st.n_uncertified;
                    st.uncertified_volume += (l.hi[0] - l.lo[0]) *
                                             (l.hi[1] - l.lo[1]) *
                                             (l.hi[2] - l.lo[2]);
                }
            if (!(want_re_g && far_rule)) {
                block3_cube_scan(patch, leaves, W_query, t_N[tid],
                                 t_ReG[tid], t_dos[tid], &st, want_re_g,
                                 far_rule);
                continue;
            }
            // the energies far from the whole cube by one tensor rule;
            // only the others go through the leaves
            block3_far_energies(patch, W_query, t_N[tid], t_ReG[tid],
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
            block3_cube_scan(patch, leaves, e_near, v_near, r_near,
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
            stats->n_far_lines += t_stats[t].n_far_lines;
        }
    }
}

namespace
{

// The cube's far-rule enclosure: the centre matrix of the components'
// Bernstein ranges, its spectrum, how far the sheets reach from it (the
// deviation's Frobenius norm, an entry H_ij = x + i y deviating by at most
// |dx| + |dy|; times a^9 off the real cube) and the sheets' range.
struct Block3Enclosure
{
    Eigen::Vector3d e;
    double reach, lo, hi;
};

Block3Enclosure block3_enclosure(const Block3Patch& patch)
{
    double centre[BLOCK3_COMPONENTS], half[BLOCK3_COMPONENTS];
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
        const std::vector<double> b =
            Poly3::from_tricubic(patch.H[c]).bernstein();
        const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
        centre[c] = 0.5 * (*mn + *mx);
        half[c] = 0.5 * (*mx - *mn);
    }
    using Cd = std::complex<double>;
    Eigen::Matrix3cd H0;
    H0 << centre[0], Cd(centre[3], centre[4]), Cd(centre[5], centre[6]),
        Cd(centre[3], -centre[4]), centre[1], Cd(centre[7], centre[8]),
        Cd(centre[5], -centre[6]), Cd(centre[7], -centre[8]), centre[2];
    Block3Enclosure enc;
    enc.e = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd>(
                H0, Eigen::EigenvaluesOnly)
                .eigenvalues();
    double f2 =
        half[0] * half[0] + half[1] * half[1] + half[2] * half[2];
    for (int k = 3; k < BLOCK3_COMPONENTS; k += 2)
        f2 += 2.0 * (half[k] + half[k + 1]) * (half[k] + half[k + 1]);
    enc.reach = std::sqrt(f2);
    enc.lo = enc.e.minCoeff() - enc.reach;
    enc.hi = enc.e.maxCoeff() + enc.reach;
    return enc;
}

// The rule for W (-1: none, or W within the sheets' range).
int block3_far_rule(const Block3Enclosure& enc, double W,
                    bool corners = false,
                    const std::array<double, 3>& max_theta = {})
{
    if (W >= enc.lo && W <= enc.hi)
        return -1;
    const double G = (enc.e.array() - W).abs().minCoeff();
    const double tol =
        1e-15 * 3.0 /
        std::max(std::abs(W - enc.lo), std::abs(W - enc.hi));
    return box::rule_for(G, enc.reach, 3.0, tol, corners, max_theta);
}

} // namespace

void block3_far_energies(const Block3Patch& patch,
                         const std::vector<double>& W_query,
                         std::vector<double>& vol,
                         std::vector<double>& regf,
                         std::vector<std::size_t>& near, int max_rule)
{
    near.clear();
    const Block3Enclosure enc = block3_enclosure(patch);
    const double hi = enc.hi;
    thread_local std::vector<int> rule_of;
    rule_of.assign(W_query.size(), -1);
    std::array<bool, box::MAX_RULE + 1> used{};
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        int rule = block3_far_rule(enc, W);
        if (rule > max_rule)
            rule = -1; // the leaves are the cheaper
        if (rule < 0) {
            near.push_back(w);
            continue;
        }
        rule_of[w] = rule;
        used[rule] = true;
        if (W > hi)
            vol[w] += 3.0; // the three sheets below W
    }
    thread_local std::array<std::vector<double>, BLOCK3_COMPONENTS> at;
    thread_local std::vector<double> weights, c1, c2, c3;
    for (int rule = 0; rule <= box::MAX_RULE; ++rule) {
        if (!used[rule])
            continue;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
            box::values(patch.H[c], {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                        rule, at[c]);
        box::weights(rule, weights);
        // the invariants at the nodes (as gamma_quadrature's invariants)
        const std::size_t n = weights.size();
        c1.resize(n);
        c2.resize(n);
        c3.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double a = at[0][i], b = at[1][i], c = at[2][i];
            const double x1 = at[3][i], y1 = at[4][i], x2 = at[5][i],
                         y2 = at[6][i], x3 = at[7][i], y3 = at[8][i];
            const double n12 = x1 * x1 + y1 * y1,
                         n13 = x2 * x2 + y2 * y2,
                         n23 = x3 * x3 + y3 * y3;
            const double re = x1 * x3 - y1 * y3, im = x1 * y3 + y1 * x3;
            c1[i] = a + b + c;
            c2[i] = a * b + a * c + b * c - n12 - n13 - n23;
            c3[i] = a * b * c + 2.0 * (re * x2 + im * y2) - n23 * a -
                    n13 * b - n12 * c;
        }
        for (std::size_t w = 0; w < W_query.size(); ++w) {
            if (rule_of[w] != rule)
                continue;
            const double W = W_query[w];
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                // Tr (W - H)^-1 = P_W / P
                const double P = ((W - c1[i]) * W + c2[i]) * W - c3[i];
                const double PW = (3.0 * W - 2.0 * c1[i]) * W + c2[i];
                sum += weights[i] * PW / P;
            }
            regf[w] += sum;
        }
    }
}

void block3_far_phase_corners(
    const Block3Patch& patch, const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta, double max_cost,
    std::vector<std::complex<double>>& pv,
    std::vector<std::size_t>& near)
{
    using Cd = std::complex<double>;
    const std::size_t n_e = W_query.size();
    near.clear();
    // the energies far from the cube's sheets: delta = 0, and the pv
    // moments of adj(W - H)_ij / P by the tensor rule
    const Block3Enclosure enc = block3_enclosure(patch);
    const box::PhaseTables tables(theta);
    std::vector<int> rule_of(n_e, -1);
    std::array<bool, box::MAX_RULE + 1> used{};
    for (std::size_t w = 0; w < n_e; ++w) {
        rule_of[w] =
            block3_far_rule(enc, W_query[w], true, tables.max_abs);
        if (rule_of[w] >= 0 &&
            !(box::contraction_cost(rule_of[w], tables) < max_cost))
            rule_of[w] = -1; // above the cap
        if (rule_of[w] < 0)
            near.push_back(w);
        else
            used[rule_of[w]] = true;
    }
    std::array<std::vector<double>, BLOCK3_COMPONENTS> at;
    std::array<std::vector<Cd>, 9> f;
    for (int rule = 0; rule <= box::MAX_RULE; ++rule) {
        if (!used[rule])
            continue;
        box::PhaseContraction contraction(tables, {0.0, 0.0, 0.0},
                                          {1.0, 1.0, 1.0}, rule);
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
            box::values(patch.H[c], {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                        rule, at[c]);
        const std::size_t n = at[0].size();
        for (auto& v : f)
            v.resize(n);
        for (std::size_t w = 0; w < n_e; ++w) {
            if (rule_of[w] != rule)
                continue;
            const double W = W_query[w];
            for (std::size_t i = 0; i < n; ++i) {
                // M = W - H
                const Cd h01(at[3][i], at[4][i]),
                    h02(at[5][i], at[6][i]), h12(at[7][i], at[8][i]);
                const Cd m00 = W - at[0][i], m11 = W - at[1][i],
                         m22 = W - at[2][i];
                const Cd m01 = -h01, m02 = -h02, m12 = -h12;
                const Cd m10 = std::conj(m01), m20 = std::conj(m02),
                         m21 = std::conj(m12);
                const Cd adj[9] = {
                    m11 * m22 - m12 * m21, m02 * m21 - m01 * m22,
                    m01 * m12 - m02 * m11, m12 * m20 - m10 * m22,
                    m00 * m22 - m02 * m20, m02 * m10 - m00 * m12,
                    m10 * m21 - m11 * m20, m01 * m20 - m00 * m21,
                    m00 * m11 - m01 * m10};
                const double P =
                    (m00 * adj[0] + m01 * adj[3] + m02 * adj[6]).real();
                for (int k = 0; k < 9; ++k)
                    f[k][i] = adj[k] / P;
            }
            for (int k = 0; k < 9; ++k)
                contraction.add(f[k].data(), pv.data() + k * n_e + w,
                                9 * n_e);
        }
    }
}

void block3_cube_phase_corners(
    const Block3Patch& patch, int max_depth,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g)
{
    using Cd = std::complex<double>;
    const std::size_t n_e = W_query.size();
    const std::vector<Block3Leaf> leaves =
        build_block3_leaf_decomposition(patch, max_depth);
    std::vector<std::size_t> near;
    if (!want_re_g)
        for (std::size_t w = 0; w < n_e; ++w)
            near.push_back(w);
    else
        block3_far_phase_corners(
            patch, W_query, theta,
            box::leaves_cost(leaves.size(), box::PhaseTables(theta)),
            pv, near);
    if (near.empty())
        return;
    if (near.size() == n_e) {
        block3_cube_scan_phase_corners(patch, leaves, W_query, theta,
                                       pv, delta, want_re_g);
        return;
    }
    // the near energies on their own, then back into [row n_e + w]
    const std::size_t m = near.size(), rows = pv.size() / n_e;
    std::vector<double> e_near(m);
    for (std::size_t i = 0; i < m; ++i)
        e_near[i] = W_query[near[i]];
    std::vector<Cd> pv_near(rows * m, 0.0), delta_near(rows * m, 0.0);
    block3_cube_scan_phase_corners(patch, leaves, e_near, theta,
                                   pv_near, delta_near, true);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t i = 0; i < m; ++i) {
            pv[row * n_e + near[i]] += pv_near[row * m + i];
            delta[row * n_e + near[i]] += delta_near[row * m + i];
        }
}

void scan_block3_velocity(const std::vector<Block3Patch>& patches,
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
            const Block3Patch& patch =
                patches[static_cast<std::size_t>(p)];
            for (const Block3Leaf& leaf :
                 build_block3_leaf_decomposition(patch, max_depth)) {
                int outer, inner;
                other_axes(leaf.axis, outer, inner);
                Block3VelocitySink sink{
                    patch, leaf.axis, outer, inner, leaf.lo[leaf.axis],
                    nw,    t_tensor,  t_dos};
                leaf_contribution(patch, leaf, W_query, sink, false,
                                  true);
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
