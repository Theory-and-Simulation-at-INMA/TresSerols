#include "gamma_quadrature.hpp"

#include "block3_quadrature.hpp"
#include "accurate_poly.hpp"
#include "rational_line.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "phase_moments.hpp"
#include "threads.hpp"
#include "turning_curves.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

using boost::math::double_constants::pi;

namespace tres_serols
{

namespace
{

using line::GL6_W;
using line::GL6_X;
using Poly = std::vector<double>; // ascending powers

constexpr int MAX_P_DEGREE = POLY_ROOTS_MAX_DEGREE;

// 16-point Gauss-Legendre nodes and weights on [0, 1].
constexpr double GL16_X[16] = {
    0.0052995325041750, 0.0277124884633837, 0.0671843988060841,
    0.1222977958224985, 0.1910618777986781, 0.2709916111713863,
    0.3591982246103705, 0.4524937450811813, 0.5475062549188188,
    0.6408017753896295, 0.7290083888286137, 0.8089381222013219,
    0.8777022041775016, 0.9328156011939159, 0.9722875115366163,
    0.9947004674958250};
constexpr double GL16_W[16] = {
    0.0135762297058770, 0.0311267619693239, 0.0475792558412464,
    0.0623144856277669, 0.0747979944082884, 0.0845782596975013,
    0.0913017075224618, 0.0947253052275343, 0.0947253052275343,
    0.0913017075224618, 0.0845782596975013, 0.0747979944082884,
    0.0623144856277669, 0.0475792558412464, 0.0311267619693239,
    0.0135762297058770};

void add_product(const Poly& a, const Poly& b, double f, Poly& out)
{
    if (out.size() < a.size() + b.size() - 1)
        out.resize(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
            out[i + j] += f * a[i] * b[j];
}

void add_scaled(const Poly& a, double f, Poly& out)
{
    if (out.size() < a.size())
        out.resize(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        out[i] += f * a[i];
}

// p(x0 + h t) as a polynomial in t (p of degree n, out of size n + 1), by
// Horner in polynomial arithmetic in place: out = (...(p_n (x0 + h t) +
// p_{n-1}) (x0 + h t) + ...).
void affine_substitute_into(const double* p, int n, double x0, double h,
                            double* out)
{
    if (n < 0)
        return;
    out[0] = p[n];
    for (int i = n - 1; i >= 0; --i) {
        const int d = n - 1 - i; // the degree so far
        out[d + 1] = out[d] * h;
        for (int k = d; k >= 1; --k)
            out[k] = out[k] * x0 + out[k - 1] * h;
        out[0] = out[0] * x0 + p[i];
    }
}

// p(x0 + h t) as a polynomial in t.
Poly affine_substitute(const Poly& p, double x0, double h)
{
    Poly out(p.size(), 0.0);
    affine_substitute_into(p.data(), static_cast<int>(p.size()) - 1, x0,
                           h, out.data());
    return out;
}

double eval_real(const Poly& a, double t)
{
    double r = 0.0;
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i)
        r = r * t + a[i];
    return r;
}

std::complex<double> eval_complex(const Poly& a, std::complex<double> z)
{
    std::complex<double> r = 0.0;
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i)
        r = r * z + a[i];
    return r;
}

// Invariants of H along a line: c1 = Tr H, c2 = principal 2x2 minors, c3 = det H.
struct Invariants
{
    Poly c1, c2, c3;
};

Invariants invariants(const std::array<Poly, BLOCK3_COMPONENTS>& h)
{
    const Poly &a = h[0], &b = h[1], &c = h[2];
    const Poly &x1 = h[3], &y1 = h[4], &x2 = h[5], &y2 = h[6],
               &x3 = h[7], &y3 = h[8];
    Invariants L;
    add_scaled(a, 1.0, L.c1);
    add_scaled(b, 1.0, L.c1);
    add_scaled(c, 1.0, L.c1);
    Poly n12, n13, n23;
    add_product(x1, x1, 1.0, n12);
    add_product(y1, y1, 1.0, n12);
    add_product(x2, x2, 1.0, n13);
    add_product(y2, y2, 1.0, n13);
    add_product(x3, x3, 1.0, n23);
    add_product(y3, y3, 1.0, n23);
    add_product(a, b, 1.0, L.c2);
    add_product(a, c, 1.0, L.c2);
    add_product(b, c, 1.0, L.c2);
    add_scaled(n12, -1.0, L.c2);
    add_scaled(n13, -1.0, L.c2);
    add_scaled(n23, -1.0, L.c2);
    Poly ab, re, im;
    add_product(a, b, 1.0, ab);
    add_product(x1, x3, 1.0, re);
    add_product(y1, y3, -1.0, re);
    add_product(x1, y3, 1.0, im);
    add_product(y1, x3, 1.0, im);
    add_product(ab, c, 1.0, L.c3);
    add_product(re, x2, 2.0, L.c3);
    add_product(im, y2, 2.0, L.c3);
    add_product(n23, a, -1.0, L.c3);
    add_product(n13, b, -1.0, L.c3);
    add_product(n12, c, -1.0, L.c3);
    return L;
}

// P = W^3 - W^2 c1 + W c2 - c3, P_W = 3W^2 - 2W c1 + c2, Q2 = P_WW/2 = 3W - c1.
void characteristic(const Invariants& L, double W, Poly& P, Poly& PW,
                    Poly& Q2)
{
    P.assign(std::max({L.c1.size(), L.c2.size(), L.c3.size(),
                       std::size_t(1)}),
             0.0);
    for (std::size_t i = 0; i < L.c3.size(); ++i)
        P[i] -= L.c3[i];
    for (std::size_t i = 0; i < L.c2.size(); ++i)
        P[i] += W * L.c2[i];
    for (std::size_t i = 0; i < L.c1.size(); ++i)
        P[i] -= W * W * L.c1[i];
    P[0] += W * W * W;
    PW.assign(std::max({L.c1.size(), L.c2.size(), std::size_t(1)}),
              0.0);
    for (std::size_t i = 0; i < L.c2.size(); ++i)
        PW[i] += L.c2[i];
    for (std::size_t i = 0; i < L.c1.size(); ++i)
        PW[i] -= 2.0 * W * L.c1[i];
    PW[0] += 3.0 * W * W;
    Q2.assign(std::max(L.c1.size(), std::size_t(1)), 0.0);
    for (std::size_t i = 0; i < L.c1.size(); ++i)
        Q2[i] -= L.c1[i];
    Q2[0] += 3.0 * W;
}

struct RootCache
{
    std::complex<double> z[MAX_P_DEGREE];
    int n = 0;
};

// --- Roots that do not depend on the starting guesses ----------------
//
// poly_roots starts from the previous ray's roots and stops once P,
// evaluated in double precision, is down to its rounding error. Where
// two roots lie close together, what it returns then depends on where
// it started: the two estimates can move by about sqrt(eps), and a
// near-double root can come back either as two real roots or as a
// complex-conjugate pair. roots_of therefore hands the roots near
// [0, 1] (the panel's poles) to the shared kernel, rational::settle.
// There, each close pair near the real axis is replaced by the roots
// of P's local quadratic about the critical point x_c of P between
// them: two real roots if P(x_c) and P''(x_c) have opposite signs, a
// conjugate pair otherwise. A root whose complex conjugate is not
// among the others is then put on the real axis, and Newton steps on
// P, evaluated in double-double arithmetic, polish every root near
// [0, 1]. Neither the settled roots nor whether each counts as real
// depend on the starting guesses, and so neither depends on the order
// in which the rays are scanned.

int roots_of(const Poly& P, RootCache& cache)
{
    const int deg = static_cast<int>(P.size()) - 1;
    cache.n = poly_roots(P.data(), deg, cache.z, 1e-13, cache.n);
    bool near[MAX_P_DEGREE];
    for (int i = 0; i < cache.n; ++i)
        near[i] = rational::distance(cache.z[i], 0.0, 1.0) < 1.0;
    rational::settle<MAX_P_DEGREE>(P.data(), deg, cache.z, cache.n,
                                   near, 1.0, true);
    return cache.n;
}

// Real roots of P strictly inside (0, 1), appended as x0 + h t.
void interior_real_roots(const Poly& P, double x0, double h,
                         RootCache& cache, std::vector<double>& out)
{
    const int n = roots_of(P, cache);
    for (int i = 0; i < n; ++i)
        if (line::is_real(cache.z[i]) &&
            cache.z[i].real() > line::INTERVAL_EPS &&
            cache.z[i].real() < 1.0 - line::INTERVAL_EPS)
            out.push_back(x0 + h * cache.z[i].real());
}

// The model's nine components along the line x(s) = base + s * dir (index
// units), as polynomials in s. Every direction component is 0 or +-1 except
// possibly the ray direction, so the monomials are expanded in general.
std::array<Poly, BLOCK3_COMPONENTS> model_on_line(const GammaModel& m,
                                                  const double base[3],
                                                  const double dir[3])
{
    const int D = m.degree;
    const int n1 = D + 1;
    auto coef = [&](int c, const int e[3]) {
        return m
            .coeffs[((static_cast<std::size_t>(c) * n1 + e[0]) * n1 +
                     e[1]) *
                        n1 +
                    e[2]];
    };
    std::array<Poly, BLOCK3_COMPONENTS> out;
    for (auto& p : out)
        p.assign(D + 1, 0.0);
    int moving = 0, axis = -1;
    for (int a = 0; a < 3; ++a)
        if (dir[a] != 0.0) {
            ++moving;
            axis = a;
        }
    // a ray from Gamma: each monomial is d^e s^|e|
    if (base[0] == 0.0 && base[1] == 0.0 && base[2] == 0.0) {
        std::array<std::array<double, 32>, 3> dp;
        for (int a = 0; a < 3; ++a) {
            dp[a][0] = 1.0;
            for (int i = 1; i <= D; ++i)
                dp[a][i] = dp[a][i - 1] * dir[a];
        }
        int e[3];
        for (e[0] = 0; e[0] <= D; ++e[0])
            for (e[1] = 0; e[0] + e[1] <= D; ++e[1])
                for (e[2] = 0; e[0] + e[1] + e[2] <= D; ++e[2]) {
                    const int n = e[0] + e[1] + e[2];
                    if (n < 2)
                        continue;
                    const double d =
                        dp[0][e[0]] * dp[1][e[1]] * dp[2][e[2]];
                    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
                        out[c][n] += coef(c, e) * d;
                }
        return out;
    }
    // a line along one axis: the fixed coordinates collapse to one
    // coefficient per power of the moving one, then (b + d s)^k
    if (moving == 1) {
        int u, v;
        line::other_axes(axis, u, v);
        std::array<std::array<double, 32>, 3> bp;
        for (int a = 0; a < 3; ++a) {
            bp[a][0] = 1.0;
            for (int i = 1; i <= D; ++i)
                bp[a][i] = bp[a][i - 1] * base[a];
        }
        double q[BLOCK3_COMPONENTS][32] = {};
        int e[3];
        for (int k = 0; k <= D; ++k)
            for (int i = 0; i + k <= D; ++i)
                for (int j = 0; i + j + k <= D; ++j) {
                    if (i + j + k < 2)
                        continue;
                    e[axis] = k;
                    e[u] = i;
                    e[v] = j;
                    const double f = bp[u][i] * bp[v][j];
                    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
                        q[c][k] += coef(c, e) * f;
                }
        // (b + d s)^k = sum_r C(k, r) b^(k - r) d^r s^r
        const double b = base[axis], d = dir[axis];
        std::array<double, 32> dpow;
        dpow[0] = 1.0;
        for (int r = 1; r <= D; ++r)
            dpow[r] = dpow[r - 1] * d;
        for (int k = 0; k <= D; ++k) {
            double binom = 1.0; // C(k, r)
            for (int r = 0; r <= k; ++r) {
                const double t = binom * bp[axis][k - r] * dpow[r];
                for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
                    out[c][r] += q[c][k] * t;
                binom = binom * (k - r) / (r + 1);
            }
        }
        return out;
    }
    // (base_a + s dir_a)^i as polynomials in s, i = 0..D
    std::array<std::vector<Poly>, 3> pw;
    for (int a = 0; a < 3; ++a) {
        pw[a].resize(D + 1);
        pw[a][0] = {1.0};
        for (int i = 1; i <= D; ++i) {
            pw[a][i].assign(i + 1, 0.0);
            for (int k = 0; k < i; ++k) {
                pw[a][i][k] += pw[a][i - 1][k] * base[a];
                pw[a][i][k + 1] += pw[a][i - 1][k] * dir[a];
            }
        }
    }
    Poly ij;
    for (int i = 0; i <= D; ++i)
        for (int j = 0; i + j <= D; ++j) {
            ij.assign(i + j + 1, 0.0);
            add_product(pw[0][i], pw[1][j], 1.0, ij);
            for (int k = 0; i + j + k <= D; ++k) {
                if (i + j + k < 2)
                    continue;
                for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
                    const double coef =
                        m.coeffs[((static_cast<std::size_t>(c) * n1 +
                                   i) *
                                      n1 +
                                  j) *
                                     n1 +
                                 k];
                    if (coef == 0.0)
                        continue;
                    for (std::size_t p = 0; p < ij.size(); ++p)
                        for (std::size_t q = 0; q < pw[2][k].size();
                             ++q)
                            out[c][p + q] += coef * ij[p] * pw[2][k][q];
                }
            }
        }
    return out;
}

// PV int_0^1 Np/Pp dt on a panel from Pp's poles, by the shared kernel.
double panel_pv_integral(const rational::Poles<MAX_P_DEGREE>& poles,
                         const Poly& Np)
{
    auto value = [&](std::complex<double> x,
                     std::complex<double>* out) {
        out[0] = eval_complex(Np, x);
    };
    auto derivative = [&](std::complex<double> x,
                          std::complex<double>* out) {
        std::complex<double> s = 0.0;
        for (std::size_t e = Np.size(); e-- > 1;)
            s = s * x + double(e) * Np[e];
        out[0] = s;
    };
    // at the nodes (real): in real arithmetic
    const line::GaussRule01& g = line::gauss_rule01(4);
    auto at_node = [&](int j, std::complex<double>* out) {
        out[0] = eval_real(Np, g.x[j]);
    };
    const rational::NearPoles<MAX_P_DEGREE, 1> f(
        poles, value, derivative, 1, at_node);
    std::complex<double> v[1];
    f.pv(rational::PlainLine(0.0, 1.0), v);
    return v[0].real();
}

// One panel rho in [a, a + h] of a ray: N, Re G and g from the panel's
// Pp(t) = P(a + h t) and Np(t) = N(a + h t) (N = rho^2 P_W), with the ray's
// unrestricted P, P_W and Q2 = P_WW / 2 for counting the sheets.
void panel_contribution(const Poly& Pp, const Poly& Np, const Poly& P,
                        const Poly& PW, const Poly& Q2, double a,
                        double h, double node_w, RootCache& cache,
                        GammaScanStats& st, double& vol, double& regf,
                        double& dos, bool want_re_g)
{
    ++st.n_panels;
    // the DOS path needs only the real crossings
    rational::Poles<MAX_P_DEGREE> poles;
    if (want_re_g ||
        !rational::real_crossings<MAX_P_DEGREE>(
            Pp.data(), static_cast<int>(Pp.size()) - 1, poles)) {
        const int n = roots_of(Pp, cache);
        poles = rational::poles<MAX_P_DEGREE>(
            Pp.data(), static_cast<int>(Pp.size()) - 1, cache.z, n, 0.0,
            1.0, rational::Ends::closed, rational::Form::near_poles,
            {false, want_re_g});
    }
    // --- Re G: h * PV int_0^1 Np/Pp dt. At W = 0 exactly, the apex is a
    // root of Pp of high multiplicity (every block entry starts at rho^2,
    // so the low-order coefficients are exact zeros): the common power of t
    // is divided out of Np/Pp first. If Np vanishes to lower order than Pp
    // the integral diverges (a branch quadratic in every direction):
    // Re G(0) is then infinite.
    if (want_re_g) { // (the DOS path: no Re G)
        int mP = 0, mN = 0;
        while (mP < static_cast<int>(Pp.size()) && Pp[mP] == 0.0)
            ++mP;
        while (mN < static_cast<int>(Np.size()) && Np[mN] == 0.0)
            ++mN;
        if (mP == 0) {
            regf += node_w * h * panel_pv_integral(poles, Np);
        }
        else if (mP < static_cast<int>(Pp.size()) &&
                 mN < static_cast<int>(Np.size())) {
            if (mN < mP) {
                regf += (Np[mN] / Pp[mP] > 0.0 ? 1.0 : -1.0) *
                        std::numeric_limits<double>::infinity();
            }
            else {
                const Poly Pr(Pp.begin() + mP, Pp.end()),
                    Nr(Np.begin() + mP, Np.end());
                RootCache reduced;
                const int nr = roots_of(Pr, reduced);
                regf +=
                    node_w * h *
                    panel_pv_integral(
                        rational::poles<MAX_P_DEGREE>(
                            Pr.data(), static_cast<int>(Pr.size()) - 1,
                            reduced.z, nr, 0.0, 1.0,
                            rational::Ends::closed,
                            rational::Form::near_poles, {false, true}),
                        Nr);
            }
        }
    }
    // --- DOS and N from the real roots in [0, 1]
    for (int c = 0; c < poles.n_cross; ++c)
        if (poles.dP_cross[c] != 0.0)
            dos += node_w * h *
                   std::abs(eval_real(Np, poles.cross[c])) /
                   std::abs(poles.dP_cross[c]);
    double rr[MAX_P_DEGREE];
    const int n_real = poles.n_cross;
    std::copy(poles.cross, poles.cross + n_real, rr);
    std::sort(rr, rr + n_real);
    double prev = 0.0;
    for (int i = 0; i <= n_real; ++i) {
        const double next = (i < n_real) ? rr[i] : 1.0;
        if (next > prev) {
            const double rho_mid = a + h * 0.5 * (prev + next);
            const double seq[4] = {1.0, eval_real(Q2, rho_mid),
                                   eval_real(PW, rho_mid),
                                   eval_real(P, rho_mid)};
            int above = 0;
            double last = seq[0];
            for (int j = 1; j < 4; ++j)
                if (seq[j] != 0.0) {
                    if ((seq[j] > 0.0) != (last > 0.0))
                        ++above;
                    last = seq[j];
                }
            const double r1 = a + h * prev, r2 = a + h * next;
            vol += node_w * (3 - above) *
                   (r2 * r2 * r2 - r1 * r1 * r1) / 3.0;
        }
        prev = next;
    }
}

// --- Far runs of a ray -----------------------------------------------
// Along a ray at one W, a run of panels rho in [a, a + h] is far when W lies
// above or below all three sheets on it. For the Hermitian block that is
// exact algebra: W is above every eigenvalue iff P, P_W and Q2 = P_WW / 2
// are all positive at W, and below every eigenvalue iff P < 0, P_W > 0 and
// Q2 < 0 (the shifted cubic P(W + x) = P + P_W x + Q2 x^2 + x^3 has all
// its roots on one side of 0). On the run the three are polynomials in rho,
// so their Bernstein coefficients on [a, a + h] decide it.

// The power-to-Bernstein conversion on [0, 1] for degree m:
// b_j = sum_{i <= j} C(j, i) / C(m, i) a_i, the ratios tabulated once
// (row j at offset j (j + 1) / 2).
const std::vector<double>& bernstein_table(int m)
{
    static const std::array<std::vector<double>, 33> tables = [] {
        std::array<std::vector<double>, 33> t;
        for (int m = 0; m <= 32; ++m)
            for (int j = 0; j <= m; ++j) {
                double cj = 1.0, cm = 1.0;
                for (int i = 0; i <= j; ++i) {
                    t[m].push_back(cj / cm);
                    cj = cj * (j - i) / (i + 1);
                    cm = cm * (m - i) / (i + 1);
                }
            }
        return t;
    }();
    return tables[m];
}

// +1 if every Bernstein coefficient of a[0..m] on [0, 1] exceeds the
// margin (the polynomial is positive there), -1 if every one is below
// minus it, 0 otherwise; stops at the first coefficient that decides 0.
// The margin, 1e-12 of sum |a_i| (a bound on every coefficient), absorbs
// rounding.
int bernstein_sign(const double* a, int m)
{
    double scale = 0.0;
    for (int i = 0; i <= m; ++i)
        scale += std::abs(a[i]);
    const double margin = 1e-12 * scale;
    const int s = a[0] > margin ? 1 : (a[0] < -margin ? -1 : 0);
    if (s == 0)
        return 0;
    const double* t = bernstein_table(m).data();
    for (int j = 1; j <= m; ++j) {
        const double* row = t + j * (j + 1) / 2;
        double b = 0.0;
        for (int i = 0; i <= j; ++i)
            b += row[i] * a[i];
        if (!(s * b > margin))
            return 0;
    }
    return s;
}

// +1: W above the sheets on the run; -1: below; 0: neither shown.
int far_side(const Poly& P, const Poly& PW, const Poly& Q2, double a,
             double h)
{
    double q[33];
    auto sign = [&](const Poly& p) {
        const int m = static_cast<int>(p.size()) - 1;
        affine_substitute_into(p.data(), m, a, h, q);
        return bernstein_sign(q, m);
    };
    const int s = sign(Q2); // the cheapest first
    if (s == 0 || sign(PW) != 1)
        return 0;
    return sign(P) == s ? s : 0;
}

// Walks a ray's panels (between consecutive edges) at one W, in a fixed
// order. A panel across which P changes sign, or at whose edge it
// vanishes, holds a crossing and goes to crossing(k). Each run of panels
// between them is tested by far_side; a far run goes to far(k0, k1,
// side), which returns whether it took the run whole (it may refuse when
// no rule for Re G is accurate enough on all of it). Runs not shown far,
// or refused, are split at their middle edge, lower half first (the
// halves of a far run keep its side), down to single panels, which go to
// crossing(k).
template<class Crossing, class Far>
void walk_panels(const Poly& P, const Poly& PW, const Poly& Q2,
                 const std::vector<double>& edges, Crossing crossing,
                 Far far)
{
    struct Run
    {
        std::size_t k0, k1;
        int side; // known from a parent, or 0
    };
    std::vector<Run> stack;
    auto run = [&](std::size_t k0, std::size_t k1) {
        stack.push_back({k0, k1, 0});
        while (!stack.empty()) {
            const Run r = stack.back();
            stack.pop_back();
            const int side = r.side
                                 ? r.side
                                 : far_side(P, PW, Q2, edges[r.k0],
                                            edges[r.k1] - edges[r.k0]);
            if (side != 0 && far(r.k0, r.k1, side))
                continue;
            if (r.k1 - r.k0 == 1)
                crossing(r.k0);
            else {
                const std::size_t mid = (r.k0 + r.k1) / 2;
                stack.push_back({mid, r.k1, side});
                stack.push_back({r.k0, mid, side});
            }
        }
    };
    const std::size_t n_panels = edges.size() - 1;
    std::vector<signed char> sgn(n_panels + 1);
    for (std::size_t k = 0; k <= n_panels; ++k) {
        const double v = eval_real(P, edges[k]);
        sgn[k] = v > 0.0 ? 1 : (v < 0.0 ? -1 : 0);
    }
    std::size_t start = 0; // the current run of panels without a change
    for (std::size_t k = 0; k < n_panels; ++k)
        if (sgn[k] == 0 || sgn[k + 1] == 0 || sgn[k] != sgn[k + 1]) {
            if (start < k)
                run(start, k);
            crossing(k);
            start = k + 1;
        }
    if (start < n_panels)
        run(start, n_panels);
}

// Per ray: the Frobenius norms f_n of the block's coefficient of rho^n,
// for rigorous bounds on the eigenvalues off the real axis.
std::array<double, 32> coefficient_norms(
    const std::array<Poly, BLOCK3_COMPONENTS>& comps)
{
    std::array<double, 32> f{};
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        for (std::size_t n = 0; n < comps[c].size() && n < f.size();
             ++n)
            f[n] += (c < 3 ? 1.0 : 2.0) * comps[c][n] * comps[c][n];
    for (double& x : f)
        x = std::sqrt(x);
    return f;
}

// The largest (side = +1) or smallest (-1) eigenvalue of the block at a
// point from its invariants (trigonometric form of the cubic): an
// estimate, used only through a verified shift (far_rule_re_g).
double extreme_eigenvalue(double c1, double c2, double c3, int side)
{
    const double p = c1 / 3.0;
    const double Q = std::max((c1 * c1 - 3.0 * c2) / 9.0, 0.0);
    const double R =
        (2.0 * c1 * c1 * c1 - 9.0 * c1 * c2 + 27.0 * c3) / 54.0;
    if (Q <= 0.0)
        return p;
    const double sq = std::sqrt(Q);
    const double x = std::clamp(R / (Q * sq), -1.0, 1.0);
    const double theta = std::acos(x);
    // the roots p + 2 sq cos((theta + 2 pi k) / 3): k = 0 the largest,
    // k = 1 the smallest
    return side > 0 ? p + 2.0 * sq * std::cos(theta / 3.0)
                    : p + 2.0 * sq * std::cos((theta + 2.0 * pi) / 3.0);
}

// Re G over a far run [a, a + h] (W on side `side` of the sheets) by
// Gauss-Legendre, h int_0^1 rho^2 P_W / P dt, with a rigorous error bound
// as FarPanel's: on the Bernstein ellipse E_r of the run, the block
// deviates from its value at the center rho0 by at most
// F_r = sum_n f_n ((rho0 + R)^n - rho0^n) in Frobenius norm (|z - rho0| <=
// R = h (r + 1/r) / 4), so (Bauer-Fike, H(rho0) Hermitian) its eigenvalues
// stay within F_r of H(rho0)'s, and |P_W / P| <= 3 / (delta - F_r) with
// delta the distance from W to H(rho0)'s spectrum (a lower bound verified
// by the signs at the shifted W). The error must stay below 1e-15 of the
// run's integral, which exceeds (a^2 + a h + h^2 / 3) 3 / (|W| + the
// spectral bound). For projected moments (FarPanel::pick), the integrand
// also carries e^{i kappa rho} (|kappa| h <= kh) and up to rho^extra_pow:
// on E_r they grow by at most e^{kh (r - 1/r) / 4} and max(1,
// |rho|)^extra_pow, and |adj(W - H)_ij / P| <= ||(W - H)^-1|| stays
// within the trace's bound. Returns the Gauss-Legendre rule's index, or
// -1 when no rule is accurate enough.
int far_run_rule(const Invariants& inv, const std::array<double, 32>& f,
                 int degree, double W, int side, double a, double h,
                 double kh = 0.0, int extra_pow = 0)
{
    const double rho0 = a + 0.5 * h, b = a + h;
    const double c1 = eval_real(inv.c1, rho0),
                 c2 = eval_real(inv.c2, rho0),
                 c3 = eval_real(inv.c3, rho0);
    // delta: verified by the signs of P, P_W, Q2 at W - side * delta
    double delta = side * (W - extreme_eigenvalue(c1, c2, c3, side));
    bool shown = false;
    for (int tries = 0; tries < 4 && delta > 0.0; ++tries) {
        delta *= 0.99;
        const double w = W - side * delta;
        const double P = ((w - c1) * w + c2) * w - c3;
        const double PW = (3.0 * w - 2.0 * c1) * w + c2;
        const double Q2 = 3.0 * w - c1;
        const double scale = std::abs(w) * std::abs(w) * std::abs(w) +
                             std::abs(c1) * w * w + std::abs(c2 * w) +
                             std::abs(c3);
        const double m = 1e-12 * scale;
        if (side > 0
                ? (P > m && PW > 1e-12 * (3 * w * w + std::abs(c2)) &&
                   Q2 > 1e-12 * (3 * std::abs(w) + std::abs(c1)))
                : (P < -m && PW > 1e-12 * (3 * w * w + std::abs(c2)) &&
                   Q2 < -1e-12 * (3 * std::abs(w) + std::abs(c1)))) {
            shown = true;
            break;
        }
        delta *= 0.5;
    }
    if (!shown)
        return -1;
    double spectral = 0.0,
           bn = 1.0; // |eigenvalue| <= ||H||_F on the run
    for (int n = 0; n <= degree; ++n, bn *= b)
        spectral += f[n] * bn;
    const double lower =
        (a * a + a * h + h * h / 3.0) * 3.0 / (std::abs(W) + spectral);
    const double tol = 1e-15 * lower;
    double n_needed = std::numeric_limits<double>::infinity();
    for (double r : {1.05, 1.15, 1.3, 1.6, 2.0, 3.0, 5.0, 8.0}) {
        const double R = 0.25 * h * (r + 1.0 / r);
        double F = 0.0, zn = rho0 + R, cn = rho0;
        for (int n = 1; n <= degree; ++n, zn *= rho0 + R, cn *= rho0)
            F += f[n] * (zn - cn);
        if (!(F < 0.8 * delta))
            continue;
        const double rho = rho0 + R;
        double M = rho * rho * 3.0 / (delta - F);
        if (kh > 0.0)
            M *= std::exp(kh * (r - 1.0 / r) / 4.0);
        if (extra_pow > 0 && rho > 1.0)
            M *= std::pow(rho, extra_pow);
        const double c = (32.0 / 15.0) * M / (r * r - 1.0);
        n_needed = std::min(n_needed, std::log(std::max(c / tol, 1.0)) /
                                          (2.0 * std::log(r)));
    }
    for (int k = 0; k < line::N_GAUSS_RULES; ++k)
        if (line::GAUSS_RULE_SIZES[k] >= n_needed)
            return k;
    return -1;
}

// Adds Re G over a far run by far_run_rule's Gauss-Legendre rule;
// false when none is accurate enough.
bool far_rule_re_g(const Invariants& inv,
                   const std::array<double, 32>& f, int degree,
                   double W, int side, double a, double h,
                   double node_w, double& regf)
{
    const int rule = far_run_rule(inv, f, degree, W, side, a, h);
    if (rule < 0)
        return false;
    const line::GaussRule01& g = line::gauss_rule01(rule);
    double sum = 0.0;
    for (std::size_t i = 0; i < g.x.size(); ++i) {
        const double rho = a + h * g.x[i];
        const double e1 = eval_real(inv.c1, rho),
                     e2 = eval_real(inv.c2, rho),
                     e3 = eval_real(inv.c3, rho);
        const double PW = (3.0 * W - 2.0 * e1) * W + e2;
        const double P = ((W - e1) * W + e2) * W - e3;
        sum += g.w[i] * rho * rho * PW / P;
    }
    regf += node_w * h * sum;
    return true;
}

// Integrals along one ray (rho in [0, 1], Jacobian rho^2) at one W, the
// ray's components in `comps` and their invariants in `inv`. With
// far_rule the panels go through walk_panels: those that may hold a
// crossing by their roots, far runs at once; a ray meeting the isosurface
// in one panel then costs a few sign tests and one panel's roots.
void accumulate_ray(const std::array<Poly, BLOCK3_COMPONENTS>& comps,
                    const Invariants& inv, double W,
                    const std::vector<double>& edges, double node_w,
                    std::vector<RootCache>& caches, GammaScanStats& st,
                    double& vol, double& regf, double& dos,
                    bool want_re_g, bool far_rule)
{
    Poly P, PW, Q2;
    characteristic(inv, W, P, PW, Q2);
    Poly N; // rho^2 P_W
    add_product(PW, Poly{0.0, 0.0, 1.0}, 1.0, N);
    auto by_roots = [&](std::size_t k) {
        const double a = edges[k], h = edges[k + 1] - a;
        panel_contribution(affine_substitute(P, a, h),
                           affine_substitute(N, a, h), P, PW, Q2, a, h,
                           node_w, caches[k], st, vol, regf, dos,
                           want_re_g);
    };
    const std::size_t n_panels = edges.size() - 1;
    // at W = 0 the apex is a root of P: no run is far
    if (!far_rule || W == 0.0) {
        for (std::size_t k = 0; k < n_panels; ++k)
            by_roots(k);
        return;
    }
    int degree = 0;
    for (const Poly& c : comps)
        degree = std::max(degree, static_cast<int>(c.size()) - 1);
    std::array<double, 32> f{};
    if (want_re_g)
        f = coefficient_norms(comps);
    // a far run at once: N all of it or nothing, g = 0, Re G by
    // far_rule_re_g (if a rule is accurate enough)
    auto far = [&](std::size_t k0, std::size_t k1, int side) {
        const double a = edges[k0], h = edges[k1] - a;
        if (want_re_g &&
            !far_rule_re_g(inv, f, degree, W, side, a, h, node_w, regf))
            return false;
        if (side > 0) {
            const double b = a + h;
            vol += node_w * (b * b * b - a * a * a);
        }
        ++st.n_far_panels;
        return true;
    };
    walk_panels(P, PW, Q2, edges, by_roots, far);
}

// A ray at fixed base-face nodes, for the energies at which its pyramid
// has no breakpoint: the invariants restricted to each panel once, so that
// each energy combines them instead of re-expanding P and N.

// A panel's contribution at energies W outside the range of all three
// sheets on it, without roots (the far-line rule of block3_quadrature.cpp,
// for the model along a ray): g = 0, N is 0 or 3 (times the panel's
// volume), and Re G = h int_0^1 rho^2 P_W / P dt by n-point Gauss-Legendre
// with a rigorous error bound. The components are polynomials of degree m
// in t on the panel: on the Bernstein ellipse E_r of [0, 1] each deviates
// from its center by at most its half-range times r^m, so (Bauer-Fike, the
// center matrix H0 being Hermitian) the eigenvalues stay within F r^m of
// H0's (F: Frobenius norm of the half-ranges); with delta the distance from
// W to H0's eigenvalues, |P_W / P| <= 3 / (delta - F r^m) there, and
// |rho| <= a + h (1/2 + (r + 1/r) / 4). The rule's error must stay below
// 1e-15 of the panel's integral, which exceeds (a^2 + a h + h^2/3) times
// 3 / (the largest distance from W to the sheets' range).
class FarPanel
{
public:
    FarPanel(const std::array<Poly, BLOCK3_COMPONENTS>& comps, double a,
             double h, bool enabled = true)
        : a_(a), h_(h)
    {
        enabled_ = enabled;
        double center[BLOCK3_COMPONENTS], half[BLOCK3_COMPONENTS];
        m_ = 0;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
            const Poly p = affine_substitute(comps[c], a, h);
            m_ = std::max(m_, static_cast<int>(p.size()) - 1);
            const auto r = line::bernstein_range01(
                p.data(), static_cast<int>(p.size()) - 1);
            center[c] = 0.5 * (r[0] + r[1]);
            half[c] = 0.5 * (r[1] - r[0]);
        }
        double f2 = 0.0;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
            f2 += (c < 3 ? 1.0 : 2.0) * half[c] * half[c];
        F_ = std::sqrt(f2);
        Eigen::Matrix3cd H0;
        H0 << center[0], std::complex<double>(center[3], center[4]),
            std::complex<double>(center[5], center[6]),
            std::complex<double>(center[3], -center[4]), center[1],
            std::complex<double>(center[7], center[8]),
            std::complex<double>(center[5], -center[6]),
            std::complex<double>(center[7], -center[8]), center[2];
        const Eigen::Vector3d e =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd>(
                H0, Eigen::EigenvaluesOnly)
                .eigenvalues();
        const double margin =
            1e-12 * (e.cwiseAbs().maxCoeff() + F_ +
                     std::numeric_limits<double>::min());
        e_lo_ = e.minCoeff() - margin;
        e_hi_ = e.maxCoeff() + margin;
        lo_ = e_lo_ - F_;
        hi_ = e_hi_ + F_;
    }

    // q: the panel's c1, c2, c3 and rho^2 in t (FixedRay::panel)
    bool add(double W, const std::array<Poly, 6>& q, double node_w,
             double& vol, double& regf, bool want_re_g)
    {
        const int rule = pick(W, want_re_g);
        if (rule == NOT_FAR)
            return false;
        if (rule == NO_RULE) { // g = 0 and N a step: no rule needed
            if (W > hi_) {
                const double b = a_ + h_;
                vol += node_w * (b * b * b - a_ * a_ * a_);
            }
            return true;
        }
        const line::GaussRule01& g = line::gauss_rule01(rule);
        auto& at = at_[rule];
        if (at[0].empty())
            for (int j = 0; j < 4; ++j) {
                at[j].resize(g.x.size());
                for (std::size_t i = 0; i < g.x.size(); ++i)
                    at[j][i] = eval_real(q[j], g.x[i]);
            }
        double sum = 0.0;
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const double c1 = at[0][i], c2 = at[1][i], c3 = at[2][i];
            const double PW = (3.0 * W - 2.0 * c1) * W + c2;
            const double P = ((W - c1) * W + c2) * W - c3;
            sum += g.w[i] * at[3][i] * PW / P;
        }
        regf += node_w * h_ * sum;
        if (W > hi_) {
            const double b = a_ + h_;
            vol += node_w * (b * b * b - a_ * a_ * a_);
        }
        return true;
    }

    static constexpr int NOT_FAR = -2, NO_RULE = -1;

    // The rule for W: NOT_FAR (W within the sheets' range, or no rule
    // accurate enough), NO_RULE (far, and no Re G wanted) or the index of
    // the Gauss-Legendre rule. For projected moments, the integrand also
    // carries e^{i kappa rho} (|kappa| h <= kh) and up to rho^extra_pow:
    // on E_r they grow by at most e^{kh (r - 1/r) / 4} and max(1,
    // |rho|)^extra_pow; |adj(W - H)_ij / P| <= ||(W - H)^-1|| is within
    // the trace's bound.
    int pick(double W, bool want_re_g, double kh = 0.0,
             int extra_pow = 0) const
    {
        if (!enabled_ || (W >= lo_ && W <= hi_))
            return NOT_FAR;
        if (!want_re_g)
            return NO_RULE;
        const double delta = W > hi_ ? W - e_hi_ : e_lo_ - W;
        const double lower =
            (a_ * a_ + a_ * h_ + h_ * h_ / 3.0) * 3.0 /
            std::max(std::abs(W - lo_), std::abs(W - hi_));
        const double tol = 1e-15 * lower;
        int rule = -1;
        if (F_ <= 0.0 || m_ == 0)
            rule =
                line::N_GAUSS_RULES - 1; // rho^2 P_W / P a polynomial
        else {
            const double ratio =
                delta / F_; // poles outside E_r, r^m < ratio
            double n_needed = std::numeric_limits<double>::infinity();
            for (double frac : {0.25, 0.5, 0.8}) {
                const double rm = frac * ratio;
                if (!(rm > 1.01))
                    continue;
                const double log_r = std::log(rm) / m_;
                const double r = std::exp(log_r);
                const double rho =
                    a_ + h_ * (0.5 + 0.25 * (r + 1.0 / r));
                double M = rho * rho * 3.0 / (delta - F_ * rm);
                if (kh > 0.0)
                    M *= std::exp(kh * (r - 1.0 / r) / 4.0);
                if (extra_pow > 0 && rho > 1.0)
                    M *= std::pow(rho, extra_pow);
                const double c = (32.0 / 15.0) * M / (r * r - 1.0);
                n_needed = std::min(n_needed,
                                    std::log(std::max(c / tol, 1.0)) /
                                        (2.0 * log_r));
            }
            for (int k = 0; k < line::N_GAUSS_RULES; ++k)
                if (line::GAUSS_RULE_SIZES[k] >= n_needed) {
                    rule = k;
                    break;
                }
        }
        return rule < 0 ? NOT_FAR : rule;
    }

    double a() const
    {
        return a_;
    }
    double h() const
    {
        return h_;
    }

private:
    bool enabled_ = true; // false: never applies (tests)
    double a_, h_, F_ = 0.0, e_lo_ = 0.0, e_hi_ = 0.0, lo_ = 0.0,
                   hi_ = 0.0;
    int m_ = 0;
    // per rule: c1, c2, c3 and rho^2 at the nodes
    std::array<std::array<std::vector<double>, 4>, line::N_GAUSS_RULES>
        at_;
};

struct FixedRay
{
    Invariants inv;
    double weight;
    // per panel: c1, c2, c3 and rho^2, rho^2 c1, rho^2 c2 in t
    std::vector<std::array<Poly, 6>> panel;
    std::vector<FarPanel> far;
    std::vector<RootCache> caches;

    FixedRay(const std::array<Poly, BLOCK3_COMPONENTS>& comps, double w,
             const std::vector<double>& edges, bool far_rule)
        : inv(invariants(comps)), weight(w), caches(edges.size())
    {
        const Poly rho2{0.0, 0.0, 1.0};
        Poly r2c1, r2c2;
        add_product(inv.c1, rho2, 1.0, r2c1);
        add_product(inv.c2, rho2, 1.0, r2c2);
        for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
            const double a = edges[k], h = edges[k + 1] - a;
            panel.push_back({affine_substitute(inv.c1, a, h),
                             affine_substitute(inv.c2, a, h),
                             affine_substitute(inv.c3, a, h),
                             affine_substitute(rho2, a, h),
                             affine_substitute(r2c1, a, h),
                             affine_substitute(r2c2, a, h)});
            far.emplace_back(comps, a, h, far_rule);
        }
    }

    void add(double W, const std::vector<double>& edges,
             GammaScanStats& st, double& vol, double& regf, double& dos,
             bool want_re_g)
    {
        Poly P, PW, Q2;
        characteristic(inv, W, P, PW, Q2);
        Poly Pp, Np;
        for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
            const auto& q = panel[k];
            if (W != 0.0 &&
                far[k].add(W, q, weight, vol, regf, want_re_g)) {
                ++st.n_far_panels;
                continue;
            }
            // P = W^3 - W^2 c1 + W c2 - c3, N = rho^2 (3W^2 - 2W c1 + c2)
            Pp.assign(std::max({q[0].size(), q[1].size(), q[2].size()}),
                      0.0);
            for (std::size_t i = 0; i < q[2].size(); ++i)
                Pp[i] -= q[2][i];
            for (std::size_t i = 0; i < q[1].size(); ++i)
                Pp[i] += W * q[1][i];
            for (std::size_t i = 0; i < q[0].size(); ++i)
                Pp[i] -= W * W * q[0][i];
            Pp[0] += W * W * W;
            Np.assign(std::max({q[3].size(), q[4].size(), q[5].size()}),
                      0.0);
            for (std::size_t i = 0; i < q[5].size(); ++i)
                Np[i] += q[5][i];
            for (std::size_t i = 0; i < q[4].size(); ++i)
                Np[i] -= 2.0 * W * q[4][i];
            for (std::size_t i = 0; i < q[3].size(); ++i)
                Np[i] += 3.0 * W * W * q[3][i];
            const double a = edges[k], h = edges[k + 1] - a;
            // at W = 0 the apex is a root of high multiplicity: a poor
            // warm start for the next energy, so kept out of the caches
            RootCache at_zero;
            panel_contribution(Pp, Np, P, PW, Q2, a, h, weight,
                               W == 0.0 ? at_zero : caches[k], st, vol,
                               regf, dos, want_re_g);
        }
    }
};
// A block given as polynomials in one parameter: its eigenvalues at t and
// their derivatives along the parameter (Hellmann-Feynman).
struct Spectrum
{
    Eigen::Vector3d value, slope;
};

Spectrum block_spectrum(const std::array<Poly, BLOCK3_COMPONENTS>& p,
                        double t)
{
    std::array<double, BLOCK3_COMPONENTS> value{}, slope{};
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        for (int i = static_cast<int>(p[c].size()) - 1; i >= 0; --i) {
            slope[c] = slope[c] * t + value[c];
            value[c] = value[c] * t + p[c][i];
        }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> eig(
        block3_matrix(value.data()));
    const Eigen::Matrix3cd gradient = eig.eigenvectors().adjoint() *
                                      block3_matrix(slope.data()) *
                                      eig.eigenvectors();
    return {eig.eigenvalues(), gradient.diagonal().real()};
}

// The acoustic block restricted to a pyramid's base face, as polynomials
// in the two transverse coordinates. Stationary eigenvalues along the inner
// coordinate trace the missing interior folds of the face's level curves.
// Everything here is independent of the query energy and frame invariant.
class PyramidFace
{
public:
    PyramidFace(const GammaModel& model, const int sigma[3], int axis)
        : degree_(model.degree)
    {
        int outer, inner;
        line::other_axes(axis, outer, inner);
        const int n = degree_ + 1;
        for (auto& c : coeffs_)
            c.assign(n * n, 0.0);
        for (int i = 0; i <= degree_; ++i)
            for (int j = 0; i + j <= degree_; ++j)
                for (int k = 0; i + j + k <= degree_; ++k) {
                    const int power[3] = {i, j, k};
                    double sign = 1.0;
                    for (int a = 0; a < 3; ++a)
                        if (power[a] % 2)
                            sign *= sigma[a];
                    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
                        coeffs_[c][power[outer] * n + power[inner]] +=
                            sign *
                            model.coeffs[((c * n + i) * n + j) * n + k];
                }
    }

    void stationary_values(
        double outer, std::vector<double>& values,
        std::vector<double>* positions = nullptr) const
    {
        std::array<Poly, BLOCK3_COMPONENTS> inner;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
            inner[c].resize(degree_ + 1);
            for (int j = 0; j <= degree_; ++j) {
                double x = 0.0;
                for (int i = degree_; i >= 0; --i)
                    x = x * outer + coeffs_[c][i * (degree_ + 1) + j];
                inner[c][j] = x;
            }
        }
        const int n = std::max(32, 4 * degree_);
        std::vector<Spectrum> samples(n + 1);
        double scale = 0.0;
        for (int j = 0; j <= n; ++j) {
            samples[j] = block_spectrum(inner, double(j) / n);
            scale =
                std::max(scale, samples[j].value.cwiseAbs().maxCoeff());
        }
        const double tol =
            1e-12 * std::max(scale, std::numeric_limits<double>::min());
        values.clear();
        for (int band = 0; band < 3; ++band) {
            double variation = 0.0;
            for (const Spectrum& sample : samples)
                variation =
                    std::max(variation, std::abs(sample.slope[band]));
            // A sheet constant along the inner coordinate is already
            // covered by the face-edge crossings; do not trace a continuum
            // of identical stationary points.
            if (variation <= tol)
                continue;
            std::vector<double> roots;
            for (int j = 0; j <= n; ++j) {
                if (j > 0 && j < n &&
                    std::abs(samples[j].slope[band]) <= tol)
                    roots.push_back(double(j) / n);
                if (j == n || samples[j].slope[band] *
                                      samples[j + 1].slope[band] >=
                                  0.0)
                    continue;
                roots.push_back(line::bracketed_root(
                    [&](double t) {
                        return block_spectrum(inner, t).slope[band];
                    },
                    double(j) / n, double(j + 1) / n,
                    samples[j].slope[band], samples[j + 1].slope[band],
                    tol));
            }
            std::sort(roots.begin(), roots.end());
            roots.erase(std::unique(roots.begin(), roots.end(),
                                    [](double a, double b) {
                                        return b - a < 1e-10;
                                    }),
                        roots.end());
            for (double t : roots)
                if (t > line::INTERVAL_EPS &&
                    t < 1.0 - line::INTERVAL_EPS) {
                    values.push_back(
                        block_spectrum(inner, t).value[band]);
                    if (positions)
                        positions->push_back(t);
                }
        }
    }

private:
    int degree_;
    std::array<Poly, BLOCK3_COMPONENTS> coeffs_;
};

std::vector<line::TurningCurves> pyramid_turning(
    const GammaModel& model, const int* signs, int n_cubes)
{
    std::vector<line::TurningCurves> out;
    out.reserve(3 * n_cubes);
    for (int p = 0; p < 3 * n_cubes; ++p) {
        const PyramidFace face(model, signs + 3 * (p / 3), p % 3);
        out.emplace_back([face](double s, std::vector<double>& values) {
            face.stationary_values(s, values);
        });
    }
    return out;
}

// --- Radial folds ----------------------------------------------------
// Where a sheet is stationary along a ray from Gamma inside the pyramid,
// the ray is tangent to an isosurface there and two radial roots of P
// merge. Across the base face, the curve of such rays at energy W (a fold
// curve) separates rays with two more roots from rays without them, and
// the face integrand diverges as the inverse square root of the distance
// to it. Like the cut curves, the fold curves split the face quadrature
// (FoldTable below). Sheets monotonic along every ray (the usual case
// near Gamma) have none.

// The model along the rays of one pyramid: H(rho d(s, t)), d = (sigma_a,
// sigma_b s, sigma_c t) in the pyramid's axes, as polynomials in rho whose
// coefficients are polynomials in the base-face coordinates (s, t),
// expanded once.
class PyramidRays
{
public:
    enum class Along
    {
        none, // the components themselves
        s,    // their derivatives along s at fixed rho
        t     // and along t
    };

    PyramidRays(const GammaModel& m, const int sigma[3], int a)
        : n1_(m.degree + 1),
          q_(BLOCK3_COMPONENTS * n1_ * n1_ * n1_, 0.0)
    {
        int b, c;
        line::other_axes(a, b, c);
        for (int i = 0; i < n1_; ++i)
            for (int j = 0; i + j < n1_; ++j)
                for (int k = 0; i + j + k < n1_; ++k) {
                    if (i + j + k < 2) // the block vanishes at Gamma
                        continue;
                    const int power[3] = {i, j, k};
                    double sign = 1.0;
                    for (int x = 0; x < 3; ++x)
                        if (power[x] % 2)
                            sign *= sigma[x];
                    for (int e = 0; e < BLOCK3_COMPONENTS; ++e)
                        q_[index(e, i + j + k, power[b], power[c])] +=
                            sign *
                            m.coeffs[((static_cast<std::size_t>(e) *
                                           n1_ +
                                       i) *
                                          n1_ +
                                      j) *
                                         n1_ +
                                     k];
                }
    }

    // The components on the ray (s, t), as polynomials in rho.
    std::array<Poly, BLOCK3_COMPONENTS> on_ray(
        double s, double t, Along along = Along::none) const
    {
        std::vector<double> sp(n1_, 1.0), tp(n1_, 1.0), dsp(n1_, 0.0),
            dtp(n1_, 0.0);
        for (int i = 1; i < n1_; ++i) {
            sp[i] = sp[i - 1] * s;
            tp[i] = tp[i - 1] * t;
            dsp[i] = i * sp[i - 1];
            dtp[i] = i * tp[i - 1];
        }
        const std::vector<double>& sj = along == Along::s ? dsp : sp;
        const std::vector<double>& tk = along == Along::t ? dtp : tp;
        std::array<Poly, BLOCK3_COMPONENTS> out;
        for (int e = 0; e < BLOCK3_COMPONENTS; ++e) {
            out[e].assign(n1_, 0.0);
            for (int n = 2; n < n1_; ++n) {
                double v = 0.0;
                for (int j = 0; j <= n; ++j)
                    for (int k = 0; j + k <= n; ++k)
                        v += q_[index(e, n, j, k)] * sj[j] * tk[k];
                out[e][n] = v;
            }
        }
        return out;
    }

    // P(W, rho) = det(W - H) on the ray (s, t), in rho
    Poly characteristic(double s, double t, double W) const
    {
        Poly P, PW, Q2;
        tres_serols::characteristic(invariants(on_ray(s, t)), W, P, PW,
                                    Q2);
        return P;
    }

private:
    std::size_t index(int e, int n, int j, int k) const
    {
        return ((static_cast<std::size_t>(e) * n1_ + n) * n1_ + j) *
                   n1_ +
               k;
    }

    int n1_;
    std::vector<double> q_;
};

// Where the isosurface crosses the base face along t at s (the cut points).
void face_cuts(const GammaModel& m, const int sigma[3], int a, double s,
               double W, RootCache& cache, std::vector<double>& out)
{
    int b, c;
    line::other_axes(a, b, c);
    double base[3], dir[3];
    base[a] = sigma[a];
    base[b] = sigma[b] * s;
    base[c] = 0.0;
    dir[a] = 0.0;
    dir[b] = 0.0;
    dir[c] = sigma[c];
    Poly P, PW, Q2;
    characteristic(invariants(model_on_line(m, base, dir)), W, P, PW,
                   Q2);
    interior_real_roots(P, 0.0, 1.0, cache, out);
}

// Exact fold points at one energy, from P alone: a fold point is where the
// number of radial roots of P in (0, 1) changes along t other than at a
// cut, and satisfies P = dP/drho = 0.
class ExactFolds
{
public:
    ExactFolds(const PyramidRays& rays, double W) : rays_(rays), W_(W)
    {
    }

    // The fold points on the line s inside [l, r], appended to `out` (all
    // of them as far as N_SAMPLES samples between consecutive cut points
    // resolve; `cuts`: the line's cut points, sorted, with 0 and 1).
    // Returns their number; with `out` null they are not located.
    int search(double s, double l, double r,
               const std::vector<double>& cuts,
               std::vector<double>* out)
    {
        std::vector<double> ends{l};
        for (double c : cuts)
            if (c > l && c < r)
                ends.push_back(c);
        ends.push_back(r);
        int found = 0;
        for (std::size_t k = 0; k + 1 < ends.size(); ++k) {
            const double a = ends[k], b = ends[k + 1];
            const double margin = 1e-9 * (b - a);
            double t_prev = a + margin;
            int n_prev = count(s, t_prev);
            for (int j = 1; j <= N_SAMPLES; ++j) {
                const double t =
                    j < N_SAMPLES ? a + (b - a) * double(j) / N_SAMPLES
                                  : b - margin;
                const int n = count(s, t);
                if (n != n_prev) {
                    ++found;
                    if (out)
                        out->push_back(locate(s, t_prev, n_prev, t, n));
                }
                t_prev = t;
                n_prev = n;
            }
        }
        return found;
    }

    // Newton on P = dP/drho = 0 in (rho, t) at fixed s, from (rho, t);
    // false if it leaves [lo, hi] x (0, 1) or does not settle.
    bool newton(double s, double lo, double hi, double& t, double& rho)
    {
        const double h = 1e-6 * (1.0 + std::abs(t));
        for (int it = 0; it < 16; ++it) {
            double p, pr, prr, pp, ppr, ppp, pm, pmr, pmm;
            derivatives(rays_.characteristic(s, t, W_), rho, p, pr,
                        prr);
            derivatives(rays_.characteristic(s, t + h, W_), rho, pp,
                        ppr, ppp);
            derivatives(rays_.characteristic(s, t - h, W_), rho, pm,
                        pmr, pmm);
            const double pt = (pp - pm) / (2.0 * h),
                         prt = (ppr - pmr) / (2.0 * h);
            // [[pr, pt], [prr, prt]] (d rho, d t) = -(p, pr)
            const double det = pr * prt - pt * prr;
            if (!(std::abs(det) > 0.0))
                return false;
            const double dr = (-p * prt + pt * pr) / det;
            const double dt = (-pr * pr + prr * p) / det;
            rho += dr;
            t += dt;
            if (!(t >= lo && t <= hi && rho > 0.0 && rho < 1.0))
                return false;
            if (std::abs(dt) <= 4e-16 * (1.0 + std::abs(t)))
                return true;
        }
        return false;
    }

private:
    static constexpr int N_SAMPLES = 12;

    int count(double s, double t)
    {
        std::vector<double> roots;
        interior_real_roots(rays_.characteristic(s, t, W_), 0.0, 1.0,
                            cache_, roots);
        return static_cast<int>(roots.size());
    }

    // The fold point between t0 (n0 radial roots) and t1 (n1): bisection
    // on the count to a narrow bracket, then Newton from the closest pair
    // of roots on the side that has them; bisection to rounding if Newton
    // does not settle inside the bracket.
    double locate(double s, double t0, int n0, double t1, int n1)
    {
        double lo = t0, hi = t1;
        for (int it = 0; it < 12 && hi - lo > 1e-9; ++it) {
            const double mid = 0.5 * (lo + hi);
            (count(s, mid) == n0 ? lo : hi) = mid;
        }
        double t = n1 > n0 ? hi : lo, rho;
        if (pair_center(s, t, rho) && newton(s, lo, hi, t, rho))
            return t;
        while (hi - lo > 1e-15 * (1.0 + std::abs(lo))) {
            const double mid = 0.5 * (lo + hi);
            if (mid <= lo || mid >= hi)
                break;
            (count(s, mid) == n0 ? lo : hi) = mid;
        }
        return 0.5 * (lo + hi);
    }

    // The midpoint of the two closest radial roots on the ray (s, t).
    bool pair_center(double s, double t, double& rho)
    {
        std::vector<double> roots;
        interior_real_roots(rays_.characteristic(s, t, W_), 0.0, 1.0,
                            cache_, roots);
        std::sort(roots.begin(), roots.end());
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i + 1 < roots.size(); ++i)
            if (roots[i + 1] - roots[i] < best) {
                best = roots[i + 1] - roots[i];
                rho = 0.5 * (roots[i] + roots[i + 1]);
            }
        return std::isfinite(best);
    }

    static void derivatives(const Poly& P, double x, double& p,
                            double& dp, double& ddp)
    {
        p = dp = ddp = 0.0;
        for (int i = static_cast<int>(P.size()) - 1; i >= 0; --i) {
            ddp = ddp * x + 2.0 * dp;
            dp = dp * x + p;
            p = p * x + P[i];
        }
    }

    const PyramidRays& rays_;
    double W_;
    RootCache cache_;
};

// A sheet's radial stationary point on one ray: its position rho, kind (+1
// a maximum along the ray, -1 a minimum), value F, and the derivatives of F
// across the face. At a stationary point dF/ds = d lambda/ds at fixed rho,
// which is (Hellmann-Feynman) v^H (dH/ds) v, and likewise along t.
struct Stationary
{
    int band, kind;
    double rho, F, Fs, Ft;
};

double expectation(const Eigen::Vector3cd& v,
                   const std::array<Poly, BLOCK3_COMPONENTS>& p,
                   double x)
{
    std::array<double, BLOCK3_COMPONENTS> c{};
    for (int e = 0; e < BLOCK3_COMPONENTS; ++e)
        c[e] = eval_real(p[e], x);
    return (v.adjoint() * block3_matrix(c.data()) * v).real()(0, 0);
}

std::vector<Stationary> radial_stationary(const PyramidRays& rays,
                                          double s, double t, int n_rho)
{
    const auto comps = rays.on_ray(s, t);
    std::vector<Spectrum> samples(n_rho + 1);
    for (int j = 0; j <= n_rho; ++j)
        samples[j] = block_spectrum(comps, double(j) / n_rho);
    std::vector<Stationary> out;
    std::array<Poly, BLOCK3_COMPONENTS> ds, dt;
    for (int band = 0; band < 3; ++band) {
        double slope_scale = 0.0;
        for (const Spectrum& x : samples)
            slope_scale =
                std::max(slope_scale, std::abs(x.slope[band]));
        // the slope at rho = 0 vanishes with the bands
        for (int j = 1; j < n_rho; ++j) {
            if (samples[j].slope[band] * samples[j + 1].slope[band] >=
                0.0)
                continue;
            const bool rising = samples[j].slope[band] > 0.0;
            double lo = double(j) / n_rho, hi = double(j + 1) / n_rho;
            for (int it = 0; it < 60 && hi - lo > 1e-15; ++it) {
                const double mid = 0.5 * (lo + hi);
                ((block_spectrum(comps, mid).slope[band] > 0.0) ==
                         rising
                     ? lo
                     : hi) = mid;
            }
            const double x = 0.5 * (lo + hi);
            // a kink where sorted sheets cross flips the slope without a
            // stationary point (and is no fold of P)
            if (std::abs(block_spectrum(comps, x).slope[band]) >
                1e-6 * slope_scale)
                continue;
            std::array<double, BLOCK3_COMPONENTS> c{};
            for (int e = 0; e < BLOCK3_COMPONENTS; ++e)
                c[e] = eval_real(comps[e], x);
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> eig(
                block3_matrix(c.data()));
            if (ds.front().empty()) {
                ds = rays.on_ray(s, t, PyramidRays::Along::s);
                dt = rays.on_ray(s, t, PyramidRays::Along::t);
            }
            const Eigen::Vector3cd v = eig.eigenvectors().col(band);
            out.push_back(
                {band, rising ? 1 : -1, x, eig.eigenvalues()[band],
                 expectation(v, ds, x), expectation(v, dt, x)});
        }
    }
    std::sort(out.begin(), out.end(),
              [](const Stationary& p, const Stationary& q) {
                  return p.band != q.band ? p.band < q.band
                                          : p.rho < q.rho;
              });
    return out;
}

// The fold structure of one pyramid, tabulated once (independent of the
// energy) and contoured at each energy.
//
// The radial stationary points of the sheets are computed exactly on an
// (N + 1) x (N + 1) grid of rays over the base face. In a cell whose four
// corners carry the same stationary points (per sheet, the same number and
// kinds), each branch F of stationary values is interpolated by the C^1
// bicubic Hermite patch of its corner values and gradients; on a line s
// the patch is a cubic in t, whose roots at W start an exact Newton
// iteration for the fold point (inner breakpoints must be exact: the face
// integrand diverges there as the inverse square root). Cells where a
// branch is born, dies or leaves through rho = 1 (irregular), and cells
// where a branch only grazes W, are searched exactly from P instead.
//
// Outer breakpoints are where the number of fold points per line changes
// (a fold curve turning back along t, crossing the edges t = 0, 1, or
// meeting a cut curve): from the patches in regular cells, from exact
// counts in irregular ones. They need less accuracy: the outer integrand
// only has a power-3/2 kink there.
class FoldTable
{
public:
    FoldTable(const GammaModel& m, const int sigma[3], int a)
        : model_(m), a_(a), rays_(m, sigma, a)
    {
        std::copy(sigma, sigma + 3, sigma_.begin());
        const int n_rho = std::max(32, 4 * m.degree);
        std::vector<std::vector<Stationary>> grid((N + 1) * (N + 1));
        bool any = false;
        for (int i = 0; i <= N; ++i)
            for (int j = 0; j <= N; ++j) {
                grid[i * (N + 1) + j] = radial_stationary(
                    rays_, double(i) / N, double(j) / N, n_rho);
                any = any || !grid[i * (N + 1) + j].empty();
            }
        if (!any)
            return;
        const double h = 1.0 / N;
        cells_.resize(N * N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                Cell& cell = cells_[i * N + j];
                const std::vector<Stationary>* corner[4] = {
                    &grid[i * (N + 1) + j],
                    &grid[(i + 1) * (N + 1) + j],
                    &grid[i * (N + 1) + j + 1],
                    &grid[(i + 1) * (N + 1) + j + 1]};
                double grad = 0.0,
                       flo = std::numeric_limits<double>::max(),
                       fhi = -flo;
                for (const auto* c : corner)
                    for (const Stationary& p : *c) {
                        grad = std::max(grad, std::abs(p.Fs) +
                                                  std::abs(p.Ft));
                        flo = std::min(flo, p.F);
                        fhi = std::max(fhi, p.F);
                    }
                if (!(flo <= fhi))
                    continue; // no stationary point at any corner
                cell.irregular =
                    !(corner[0]->size() == corner[1]->size() &&
                      corner[0]->size() == corner[2]->size() &&
                      corner[0]->size() == corner[3]->size());
                for (std::size_t k = 0;
                     !cell.irregular && k < corner[0]->size(); ++k)
                    for (int q = 1; q < 4; ++q)
                        if ((*corner[q])[k].band !=
                                (*corner[0])[k].band ||
                            (*corner[q])[k].kind !=
                                (*corner[0])[k].kind)
                            cell.irregular = true;
                if (cell.irregular) {
                    // a branch may reach beyond its corner values inside
                    cell.lo = flo - h * grad;
                    cell.hi = fhi + h * grad;
                }
                else
                    for (std::size_t k = 0; k < corner[0]->size();
                         ++k) {
                        Branch br;
                        double g = 0.0;
                        br.lo = std::numeric_limits<double>::max();
                        br.hi = -br.lo;
                        for (int q = 0; q < 4; ++q) {
                            const Stationary& p = (*corner[q])[k];
                            br.F[q] = p.F;
                            br.Fs[q] = h * p.Fs;
                            br.Ft[q] = h * p.Ft;
                            br.rho[q] = p.rho;
                            br.lo = std::min(br.lo, p.F);
                            br.hi = std::max(br.hi, p.F);
                            g = std::max(g, std::abs(br.Fs[q]) +
                                                std::abs(br.Ft[q]));
                        }
                        // the patch's excursion beyond its corner values
                        // is below g / 2 (Hermite basis bounds)
                        br.lo -= 0.5 * g;
                        br.hi += 0.5 * g;
                        cell.lo = std::min(cell.lo, br.lo);
                        cell.hi = std::max(cell.hi, br.hi);
                        cell.branches.push_back(br);
                    }
                lo_ = std::min(lo_, cell.lo);
                hi_ = std::max(hi_, cell.hi);
            }
    }

    bool empty() const
    {
        return !(lo_ <= hi_);
    }
    bool contains(double W) const
    {
        return lo_ <= W && W <= hi_;
    }

    // The fold points on the base-face line at s, appended to `out`
    // (`cuts`: the line's cut points).
    void inner(double s, double W, std::vector<double> cuts,
               std::vector<double>& out) const
    {
        line::finish_breakpoints(cuts, 0.0, 1.0);
        ExactFolds exact(rays_, W);
        int i;
        double u;
        column(s, i, u);
        const double h = 1.0 / N;
        for (int j = 0; j < N; ++j) {
            const Cell& cell = cells_[i * N + j];
            if (!(cell.lo <= W && W <= cell.hi))
                continue;
            const double tl = j * h, tr = (j + 1) * h;
            if (cell.irregular) {
                exact.search(s, tl, tr, cuts, &out);
                continue;
            }
            bool exhaustive = false;
            for (const Branch& br : cell.branches) {
                if (!(br.lo <= W && W <= br.hi))
                    continue;
                double c[4];
                restrict(br, u, c);
                c[0] -= W;
                std::vector<double> v;
                cubic_roots(c, v, j == N - 1);
                if (v.empty() && grazes(c))
                    exhaustive = true;
                for (double x : v) {
                    double t = tl + x * h;
                    double rho = bilinear(br.rho, u, x);
                    if (exact.newton(s, std::max(0.0, tl - h),
                                     std::min(1.0, tr + h), t, rho))
                        out.push_back(t);
                    else
                        exhaustive = true;
                }
            }
            if (exhaustive)
                exact.search(s, tl, tr, cuts, &out);
        }
    }

    // The outer breakpoints at W, appended to `out`.
    void outer(double W, std::vector<double>& out) const
    {
        const double h = 1.0 / N;
        for (int i = 0; i < N; ++i) {
            bool active = false, irregular = false;
            for (int j = 0; j < N; ++j) {
                const Cell& cell = cells_[i * N + j];
                if (cell.lo <= W && W <= cell.hi) {
                    active = true;
                    irregular = irregular || cell.irregular;
                }
            }
            if (!active)
                continue;
            // the number of fold points on the line at u (column-local)
            auto total = [&](double u) {
                return fold_count(i, u, W, irregular);
            };
            const int K =
                irregular ? N_OUTER_IRREGULAR : N_OUTER_REGULAR;
            double u_prev = 0.0;
            int n_prev = total(u_prev);
            for (int k = 1; k <= K; ++k) {
                const double u = double(k) / K;
                const int n = total(u);
                if (n != n_prev) {
                    double lo = u_prev, hi = u;
                    while (hi - lo > 1e-12) {
                        const double mid = 0.5 * (lo + hi);
                        (total(mid) == n_prev ? lo : hi) = mid;
                    }
                    out.push_back((i + 0.5 * (lo + hi)) * h);
                }
                u_prev = u;
                n_prev = n;
            }
        }
    }

private:
    static constexpr int N = 24, N_OUTER_REGULAR = 16,
                         N_OUTER_IRREGULAR = 8;

    struct Branch
    {
        // corners (i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1); the
        // derivatives scaled to the cell's local coordinates
        double F[4], Fs[4], Ft[4], rho[4];
        double lo, hi;
    };

    struct Cell
    {
        bool irregular = false;
        double lo = std::numeric_limits<double>::max(),
               hi = -std::numeric_limits<double>::max();
        std::vector<Branch> branches;
    };

    static void column(double s, int& i, double& u)
    {
        i = std::clamp(static_cast<int>(s * N), 0, N - 1);
        u = s * N - i;
    }

    // The patch on the line u as a cubic in v (ascending coefficients).
    static void restrict(const Branch& br, double u, double c[4])
    {
        const double h0 = (2.0 * u - 3.0) * u * u + 1.0,
                     h1 = (3.0 - 2.0 * u) * u * u,
                     g0 = ((u - 2.0) * u + 1.0) * u,
                     g1 = (u - 1.0) * u * u;
        const double A0 = br.F[0] * h0 + br.F[1] * h1 + br.Fs[0] * g0 +
                          br.Fs[1] * g1,
                     A1 = br.F[2] * h0 + br.F[3] * h1 + br.Fs[2] * g0 +
                          br.Fs[3] * g1,
                     B0 = br.Ft[0] * h0 + br.Ft[1] * h1,
                     B1 = br.Ft[2] * h0 + br.Ft[3] * h1;
        c[0] = A0;
        c[1] = B0;
        c[2] = -3.0 * A0 + 3.0 * A1 - 2.0 * B0 - B1;
        c[3] = 2.0 * A0 - 2.0 * A1 + B0 + B1;
    }

    static double bilinear(const double f[4], double u, double v)
    {
        return (1.0 - v) * ((1.0 - u) * f[0] + u * f[1]) +
               v * ((1.0 - u) * f[2] + u * f[3]);
    }

    // The real roots of the cubic c in [0, 1) (in [0, 1] with `closed`).
    static void cubic_roots(const double c[4], std::vector<double>& out,
                            bool closed)
    {
        Poly p(c, c + 4);
        while (p.size() > 1 && p.back() == 0.0)
            p.pop_back();
        if (p.size() < 2)
            return;
        RootCache cache;
        const int n = roots_of(p, cache);
        for (int k = 0; k < n; ++k)
            if (line::is_real(cache.z[k])) {
                const double x = cache.z[k].real();
                if (x >= 0.0 && (closed ? x <= 1.0 : x < 1.0))
                    out.push_back(x);
            }
    }

    // Whether the cubic c (already shifted by W) comes close to 0 on [0, 1]
    // without crossing it: within 1e-3 of its variation there.
    static bool grazes(const double c[4])
    {
        double vmin = std::numeric_limits<double>::max(), vmax = -vmin,
               amin = vmin;
        for (int k = 0; k <= 16; ++k) {
            const double x = k / 16.0;
            const double y = ((c[3] * x + c[2]) * x + c[1]) * x + c[0];
            vmin = std::min(vmin, y);
            vmax = std::max(vmax, y);
            amin = std::min(amin, std::abs(y));
        }
        return vmin * vmax > 0.0 && amin < 1e-3 * (vmax - vmin + amin);
    }

    // The number of fold points on the line u of column i: from the
    // patches in regular cells (each cell's roots in [0, 1), the last one
    // closed), counted exactly in irregular cells (if any).
    int fold_count(int i, double u, double W, bool irregular) const
    {
        const double h = 1.0 / N, s = (i + u) * h;
        int n = 0;
        std::vector<double> cuts;
        std::optional<ExactFolds> exact;
        if (irregular) {
            RootCache cache;
            face_cuts(model_, sigma_.data(), a_, s, W, cache, cuts);
            line::finish_breakpoints(cuts, 0.0, 1.0);
            exact.emplace(rays_, W);
        }
        for (int j = 0; j < N; ++j) {
            const Cell& cell = cells_[i * N + j];
            if (!(cell.lo <= W && W <= cell.hi))
                continue;
            if (cell.irregular) {
                n +=
                    exact->search(s, j * h, (j + 1) * h, cuts, nullptr);
                continue;
            }
            for (const Branch& br : cell.branches) {
                if (!(br.lo <= W && W <= br.hi))
                    continue;
                double c[4];
                restrict(br, u, c);
                c[0] -= W;
                std::vector<double> v;
                cubic_roots(c, v, j == N - 1);
                n += static_cast<int>(v.size());
            }
        }
        return n;
    }

    GammaModel model_;
    std::array<int, 3> sigma_;
    int a_;
    PyramidRays rays_;
    std::vector<Cell> cells_;
    double lo_ = 1.0, hi_ = -1.0;
};

// The fold tables of the pyramids (null where no ray of the pyramid has a
// sheet stationary inside it), computed in parallel.
std::vector<std::unique_ptr<FoldTable>> pyramid_folds(
    const GammaModel& model, const int* signs, int n_cubes,
    int num_threads)
{
    std::vector<std::unique_ptr<FoldTable>> out(3 * n_cubes);
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for (int p = 0; p < 3 * n_cubes; ++p) {
        auto table = std::make_unique<FoldTable>(
            model, signs + 3 * (p / 3), p % 3);
        if (!table->empty())
            out[p] = std::move(table);
    }
    return out;
}

struct Ray
{
    std::array<double, 3> dir;
    double weight;
};

// Smoothstep regularizes square-root and logarithmic endpoints of a
// cut face interval. Use the higher-order rule only there; uncut faces
// retain the cached 6 x 6 rule.
void face_interval(double a, double b, bool cut, std::vector<double>& x,
                   std::vector<double>& w)
{
    const int n = cut ? 16 : 6;
    x.resize(n);
    w.resize(n);
    if (!cut) {
        line::gauss_legendre_interval(a, b, x.data(), w.data());
        return;
    }
    for (int i = 0; i < n; ++i) {
        const double t = GL16_X[i];
        x[i] = a + (b - a) * t * t * (3.0 - 2.0 * t);
        w[i] = GL16_W[i] * (b - a) * 6.0 * t * (1.0 - t);
    }
}

// The rays of one pyramid (apex at Gamma, base face x_a = sigma_a) at one
// W, appended to `rays`: Gauss-Legendre over the base face, split where the
// isosurface crosses it. Returns whether the pyramid has no breakpoint at W
// (then, with defer_plain, no rays are appended: the caller uses the fixed
// rays).
bool pyramid_rays(const GammaModel& m, const int sigma[3], int a,
                  const line::TurningCurves& turning,
                  const FoldTable* folds, double W, GammaScanStats& st,
                  bool defer_plain, std::vector<Ray>& rays)
{
    int b, c;
    line::other_axes(a, b, c);
    std::vector<double> sbp, tbp;
    RootCache edge_cache[2], face_cache;
    // outer breakpoints: the isosurface crossing the base face's edges t = 0, 1
    for (int e = 0; e < 2; ++e) {
        double base[3], dir[3];
        base[a] = sigma[a];
        base[b] = 0.0;
        base[c] = sigma[c] * static_cast<double>(e);
        dir[a] = 0.0;
        dir[b] = sigma[b];
        dir[c] = 0.0;
        Poly P, PW, Q2;
        characteristic(invariants(model_on_line(m, base, dir)), W, P,
                       PW, Q2);
        interior_real_roots(P, 0.0, 1.0, edge_cache[e], sbp);
    }
    // A closed contour can appear in the face interior before it reaches
    // any edge. Its inner stationary points are outer-axis breakpoints too.
    turning.breakpoints(W, sbp);
    // So are the fold curves' crossings of the edges and their turns.
    const bool fold = folds && folds->contains(W);
    if (fold)
        folds->outer(W, sbp);
    line::finish_breakpoints(sbp, 0.0, 1.0);
    // inner breakpoints at every outer node: the isosurface crossing the
    // base face along t
    std::vector<double> xs_all, ws_all;
    std::vector<std::vector<double>> tbp_all;
    const PyramidFace face(m, sigma, a);
    std::vector<double> stationary;
    bool plain = sbp.size() == 2;
    for (std::size_t si = 0; si + 1 < sbp.size(); ++si) {
        std::vector<double> xs, ws;
        face_interval(sbp[si], sbp[si + 1], sbp.size() > 2, xs, ws);
        for (std::size_t is = 0; is < xs.size(); ++is) {
            tbp.clear();
            double base[3], dir[3];
            base[a] = sigma[a];
            base[b] = sigma[b] * xs[is];
            base[c] = 0.0;
            dir[a] = 0.0;
            dir[b] = 0.0;
            dir[c] = sigma[c];
            Poly P, PW, Q2;
            characteristic(invariants(model_on_line(m, base, dir)), W,
                           P, PW, Q2);
            interior_real_roots(P, 0.0, 1.0, face_cache, tbp);
            if (fold)
                folds->inner(xs[is], W, tbp, tbp);
            // Just outside a closed contour the PV integrand has a sharp
            // but finite peak at its inner stationary point. Split there
            // too, so endpoint smoothing also resolves this near miss.
            if (sbp.size() > 2)
                face.stationary_values(xs[is], stationary, &tbp);
            line::finish_breakpoints(tbp, 0.0, 1.0);
            plain = plain && tbp.size() == 2;
            xs_all.push_back(xs[is]);
            ws_all.push_back(ws[is]);
            tbp_all.push_back(tbp);
        }
    }
    if (plain && defer_plain)
        return true;
    for (std::size_t node = 0; node < xs_all.size(); ++node) {
        const std::vector<double>& t_bp = tbp_all[node];
        for (std::size_t ti = 0; ti + 1 < t_bp.size(); ++ti) {
            std::vector<double> xt, wt;
            face_interval(t_bp[ti], t_bp[ti + 1], t_bp.size() > 2, xt,
                          wt);
            for (std::size_t it = 0; it < xt.size(); ++it) {
                Ray r;
                r.dir[a] = sigma[a];
                r.dir[b] = sigma[b] * xs_all[node];
                r.dir[c] = sigma[c] * xt[it];
                r.weight = ws_all[node] * wt[it];
                rays.push_back(r);
            }
        }
    }
    return false;
}

// One pyramid at one W (see pyramid_rays).
bool pyramid_contribution(const GammaModel& m, const int sigma[3],
                          int a, const line::TurningCurves& turning,
                          const FoldTable* folds, double W,
                          const std::vector<double>& edges,
                          std::vector<RootCache>& ray_caches,
                          double& vol, double& regf, double& dos,
                          long long& n_rays, GammaScanStats& st,
                          bool defer_plain, bool want_re_g,
                          bool far_rule)
{
    std::vector<Ray> rays;
    if (pyramid_rays(m, sigma, a, turning, folds, W, st, defer_plain,
                     rays))
        return true;
    const double base[3] = {0.0, 0.0, 0.0};
    for (const Ray& r : rays) {
        const auto comps = model_on_line(m, base, r.dir.data());
        accumulate_ray(comps, invariants(comps), W, edges, r.weight,
                       ray_caches, st, vol, regf, dos, want_re_g,
                       far_rule);
        ++n_rays;
    }
    return false;
}

// The rays of a pyramid at the fixed base-face Gauss nodes (6 x 6 over the
// whole face): the rays of every energy without breakpoints.
Ray fixed_ray_dir(const int sigma[3], int a, int ray)
{
    int b, c;
    line::other_axes(a, b, c);
    double x[6], w[6];
    line::gauss_legendre_interval(0.0, 1.0, x, w);
    const int is = ray / 6, it = ray % 6;
    Ray r;
    r.dir[a] = sigma[a];
    r.dir[b] = sigma[b] * x[is];
    r.dir[c] = sigma[c] * x[it];
    r.weight = w[is] * w[it];
    return r;
}

FixedRay fixed_ray(const GammaModel& m, const int sigma[3], int a,
                   int ray, const std::vector<double>& edges,
                   bool far_rule)
{
    const Ray r = fixed_ray_dir(sigma, a, ray);
    const double base[3] = {0.0, 0.0, 0.0};
    return FixedRay(model_on_line(m, base, r.dir.data()), r.weight,
                    edges, far_rule);
}

// --- Projected moments (scan_gamma_moments) --------------------------
//
// Along a ray x = rho d (Jacobian rho^2), the moments of a monomial x^beta
// are d^beta times the radial moments int rho^{2 + |beta|} e^{i kappa rho}
// adj(W - H)_e K drho, kappa = theta . d, for the nine entries e = 3 i + j
// and K = delta(P) sgn(P_W) or PV 1/P. Per panel (rho = a + h t), with
// adj = W^2 1 + W B + A0, B = H - c1, A0 = H B + c2 (polynomials in rho):
// the delta part from the real roots of P in [0, 1]; the PV part as in
// panel_pv_integral, the poles near the panel split off with residues
// N(z_i) / P'(z_i) against PhaseLine::J1 (the phase in closed form), the
// remainder smooth and integrated with the phase by 16-point
// Gauss-Legendre.

void add_cproduct(const phase_moments::CPoly& a,
                  const phase_moments::CPoly& b,
                  phase_moments::CPoly& out)
{
    if (out.size() < a.size() + b.size() - 1)
        out.resize(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
            out[i + j] += a[i] * b[j];
}

// B = H - c1 and A0 = H B + c2 along a line, entries e = 3 i + j.
void adjugate_parts(const std::array<Poly, BLOCK3_COMPONENTS>& h,
                    const Invariants& inv,
                    std::array<phase_moments::CPoly, 9>& B,
                    std::array<phase_moments::CPoly, 9>& A0)
{
    auto real = [](const Poly& p) {
        return phase_moments::CPoly(p.begin(), p.end());
    };
    auto cplx = [](const Poly& re, const Poly& im, double sign) {
        phase_moments::CPoly out(std::max(re.size(), im.size()), 0.0);
        for (std::size_t i = 0; i < re.size(); ++i)
            out[i] += re[i];
        for (std::size_t i = 0; i < im.size(); ++i)
            out[i] += std::complex<double>(0.0, sign * im[i]);
        return out;
    };
    std::array<phase_moments::CPoly, 9> H;
    H[0] = real(h[0]);
    H[4] = real(h[1]);
    H[8] = real(h[2]);
    H[1] = cplx(h[3], h[4], 1.0);
    H[3] = cplx(h[3], h[4], -1.0);
    H[2] = cplx(h[5], h[6], 1.0);
    H[6] = cplx(h[5], h[6], -1.0);
    H[5] = cplx(h[7], h[8], 1.0);
    H[7] = cplx(h[7], h[8], -1.0);
    for (int e = 0; e < 9; ++e) {
        B[e] = H[e];
        if (e % 4 == 0)
            for (std::size_t i = 0; i < inv.c1.size(); ++i) {
                if (B[e].size() <= i)
                    B[e].resize(i + 1, 0.0);
                B[e][i] -= inv.c1[i];
            }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            phase_moments::CPoly& out = A0[3 * i + j];
            out.assign(1, 0.0);
            for (int k = 0; k < 3; ++k)
                add_cproduct(H[3 * i + k], B[3 * k + j], out);
            if (i == j)
                for (std::size_t n = 0; n < inv.c2.size(); ++n) {
                    if (out.size() <= n)
                        out.resize(n + 1, 0.0);
                    out[n] += inv.c2[n];
                }
        }
}

// B = H - c1 and A0 = H B + c2 at a point rho (real, or complex for the
// residues: the components' analytic continuation, H_ji = Re - i Im)
template<class Z>
void block_parts(const std::array<Poly, BLOCK3_COMPONENTS>& comps,
                 Z rho, std::complex<double>* B,
                 std::complex<double>* A0, double* cs = nullptr)
{
    Z v[BLOCK3_COMPONENTS];
    for (int k = 0; k < BLOCK3_COMPONENTS; ++k) {
        Z r = 0.0;
        for (int i = static_cast<int>(comps[k].size()) - 1; i >= 0; --i)
            r = r * rho + comps[k][i];
        v[k] = r;
    }
    const std::complex<double> I(0.0, 1.0);
    std::complex<double> H[9] = {
        v[0], v[3] + I * v[4], v[5] + I * v[6], v[3] - I * v[4],
        v[1], v[7] + I * v[8], v[5] - I * v[6], v[7] - I * v[8],
        v[2]};
    const std::complex<double> c1 = H[0] + H[4] + H[8];
    const std::complex<double> c2 = H[0] * H[4] - H[1] * H[3] +
                                    H[0] * H[8] - H[2] * H[6] +
                                    H[4] * H[8] - H[5] * H[7];
    for (int e = 0; e < 9; ++e)
        B[e] = H[e] - (e % 4 == 0 ? c1 : std::complex<double>(0.0));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            std::complex<double> s =
                i == j ? c2 : std::complex<double>(0.0);
            for (int k = 0; k < 3; ++k)
                s += H[3 * i + k] * B[3 * k + j];
            A0[3 * i + j] = s;
        }
    if (cs) { // c1, c2 and c3 = det H = (H A0)_00 (Cayley-Hamilton)
        std::complex<double> c3 = 0.0;
        for (int k = 0; k < 3; ++k)
            c3 += H[k] * A0[3 * k];
        cs[0] = c1.real();
        cs[1] = c2.real();
        cs[2] = c3.real();
    }
}

// adj(W - H) from B and A0 at a point
inline void adjugate_at(double W, const std::complex<double>* B,
                        const std::complex<double>* A0,
                        std::complex<double>* adj)
{
    for (int e = 0; e < 9; ++e)
        adj[e] = W * B[e] + A0[e] + (e % 4 == 0 ? W * W : 0.0);
}

// A panel rho = a + h t of a ray: P's invariants in t, and B, A0 (from the
// ray's components, in rho) at the nodes of the PV part's 16-point rule
// and of the far-panel rules, evaluated on first use.
struct MomentPanel
{
    double a, h;
    Poly c1, c2, c3;                                  // in t
    const std::array<Poly, BLOCK3_COMPONENTS>* comps; // in rho
    struct Nodes
    {
        std::vector<std::array<std::complex<double>, 9>> B, A0;
        std::vector<std::array<double, 3>> c;
    };
    Nodes gl16; // at gauss_rule01(4) (PhaseLine's nodes)
    // at the far-panel rules' nodes
    std::array<Nodes, line::N_GAUSS_RULES> rule;

    MomentPanel(const Invariants& inv,
                const std::array<Poly, BLOCK3_COMPONENTS>& comps_,
                double a_, double h_)
        : a(a_),
          h(h_),
          c1(affine_substitute(inv.c1, a_, h_)),
          c2(affine_substitute(inv.c2, a_, h_)),
          c3(affine_substitute(inv.c3, a_, h_)),
          comps(&comps_)
    {
    }

    // adj(W - H) at t (real or complex)
    template<class Z>
    void adjugate(double W, Z t, std::complex<double>* adj) const
    {
        std::complex<double> B[9], A0[9];
        block_parts(*comps, a + h * t, B, A0);
        adjugate_at(W, B, A0, adj);
    }

    const Nodes& nodes(const double* t, std::size_t n, Nodes& out) const
    {
        if (out.c.empty()) {
            out.B.resize(n);
            out.A0.resize(n);
            out.c.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                block_parts(*comps, a + h * t[i], out.B[i].data(),
                            out.A0[i].data(), out.c[i].data());
            }
        }
        return out;
    }
    const Nodes& gauss16()
    {
        return nodes(line::gauss_rule01(4).x.data(), 16, gl16);
    }
    const Nodes& rule_nodes(int r)
    {
        const line::GaussRule01& g = line::gauss_rule01(r);
        return nodes(g.x.data(), g.x.size(), rule[r]);
    }
};

// The moments of one ray, accumulated per R, power p = 0 .. A and entry e
// at [(r (A + 1) + p) 9 + e].
struct MomentRay
{
    Ray ray;
    int A;
    std::vector<double> kappa; // theta_r . d
    double kappa_max = 0.0;
    // the distinct theta_r[a] per axis a, and their index per R
    std::array<std::vector<double>, 3> axis_theta;
    std::array<std::vector<int>, 3> axis_of;
    std::array<Poly, BLOCK3_COMPONENTS> comps; // in rho (the panels
                                               // point to them)
    Invariants inv;                            // in rho
    std::vector<MomentPanel> panels;
    std::vector<FarPanel> far; // empty: no far-panel rule
    std::vector<RootCache> caches;

    MomentRay(const MomentRay&) = delete;
    MomentRay& operator=(const MomentRay&) = delete;

    MomentRay(const GammaModel& m, const Ray& r,
              const std::vector<double>& edges, int A_,
              const std::vector<std::array<double, 3>>& theta,
              bool use_far)
        : ray(r), A(A_), caches(edges.size())
    {
        for (const auto& th : theta) {
            kappa.push_back(th[0] * r.dir[0] + th[1] * r.dir[1] +
                            th[2] * r.dir[2]);
            kappa_max = std::max(kappa_max, std::abs(kappa.back()));
            for (int ax = 0; ax < 3; ++ax) {
                std::vector<double>& v = axis_theta[ax];
                const auto it = std::find(v.begin(), v.end(), th[ax]);
                axis_of[ax].push_back(int(it - v.begin()));
                if (it == v.end())
                    v.push_back(th[ax]);
            }
        }
        const double base[3] = {0.0, 0.0, 0.0};
        comps = model_on_line(m, base, r.dir.data());
        inv = invariants(comps);
        panels.reserve(edges.size());
        for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
            const double a = edges[k], h = edges[k + 1] - a;
            panels.emplace_back(inv, comps, a, h);
            if (use_far)
                far.emplace_back(comps, a, h);
        }
    }

    void add(double W, bool want_re_g, GammaScanStats& st,
             std::complex<double>* md, std::complex<double>* mp)
    {
        for (std::size_t k = 0; k < panels.size(); ++k) {
            MomentPanel& pn = panels[k];
            if (!far.empty() && W != 0.0) {
                const int rule =
                    far[k].pick(W, want_re_g, kappa_max * pn.h, A + 2);
                if (rule != FarPanel::NOT_FAR) {
                    if (rule >= 0)
                        far_panel(pn, rule, W, mp);
                    ++st.n_far_panels;
                    continue;
                }
            }
            RootCache at_zero;
            panel(pn, W, W == 0.0 ? at_zero : caches[k], want_re_g, st,
                  md, mp);
        }
    }

    // As add, for a ray used at this one energy (the pyramids with
    // breakpoints): far runs as in accumulate_ray, without FarPanel's
    // per-panel enclosures, which only pay off over many energies. A far
    // run adds nothing to the delta moments; to the PV moments, each of
    // its panels by far_run_rule's rule (or by its roots when none is
    // accurate enough).
    void add_runs(double W, const std::vector<double>& edges,
                  bool want_re_g, GammaScanStats& st,
                  std::complex<double>* md, std::complex<double>* mp)
    {
        const std::size_t n_panels = panels.size();
        auto by_roots = [&](std::size_t k) {
            RootCache at_zero;
            panel(panels[k], W, W == 0.0 ? at_zero : caches[k],
                  want_re_g, st, md, mp);
        };
        if (W == 0.0) {
            for (std::size_t k = 0; k < n_panels; ++k)
                by_roots(k);
            return;
        }
        Poly P, PW, Q2;
        characteristic(inv, W, P, PW, Q2);
        int degree = 0;
        for (const Poly& c : comps)
            degree = std::max(degree, static_cast<int>(c.size()) - 1);
        std::array<double, 32> f{};
        if (want_re_g)
            f = coefficient_norms(comps);
        // a far run, panel by panel: each by far_run_rule's rule, or
        // by its roots where none is accurate enough
        auto far_panels = [&](std::size_t k0, std::size_t k1,
                              int side) {
            for (std::size_t k = k0; k < k1; ++k) {
                MomentPanel& pn = panels[k];
                if (!want_re_g) {
                    ++st.n_far_panels;
                    continue;
                }
                const int rule =
                    far_run_rule(inv, f, degree, W, side, pn.a, pn.h,
                                 kappa_max * pn.h, A + 2);
                if (rule < 0)
                    by_roots(k);
                else {
                    far_panel(pn, rule, W, mp);
                    ++st.n_far_panels;
                }
            }
            return true;
        };
        walk_panels(P, PW, Q2, edges, by_roots, far_panels);
    }

    // rho^{2 + p}, p = 0 .. A
    template<class Z> void powers(Z rho, Z* pw) const
    {
        pw[0] = rho * rho;
        for (int p = 1; p <= A; ++p)
            pw[p] = pw[p - 1] * rho;
    }

    // The panel by its Gauss rule: mp[r K + 9 p + k] += sum_i E_ri M_ik,
    // E_ri = e^{i kappa_r rho_i} (the product of the axes' factors),
    // M_ik = w_i h rho_i^{2+p} adj_k(rho_i) / P(rho_i): a matrix product.
    void far_panel(MomentPanel& pn, int rule, double W,
                   std::complex<double>* mp) const
    {
        const line::GaussRule01& g = line::gauss_rule01(rule);
        const MomentPanel::Nodes& n = pn.rule_nodes(rule);
        const int K = 9 * (A + 1);
        const Eigen::Index n_i = Eigen::Index(g.x.size()),
                           n_r = Eigen::Index(kappa.size());
        thread_local Eigen::MatrixXcd E, M;
        thread_local std::array<std::vector<std::complex<double>>, 3>
            factor;
        E.resize(n_r, n_i);
        M.resize(n_i, K);
        double pw[16];
        std::complex<double> adj[9];
        for (Eigen::Index i = 0; i < n_i; ++i) {
            const double rho = pn.a + pn.h * g.x[i];
            const auto& c = n.c[i];
            const double P = ((W - c[0]) * W + c[1]) * W - c[2];
            adjugate_at(W, n.B[i].data(), n.A0[i].data(), adj);
            powers(rho, pw);
            const double f = g.w[i] * pn.h / P;
            for (int p = 0; p <= A; ++p)
                for (int k = 0; k < 9; ++k)
                    M(i, 9 * p + k) = f * pw[p] * adj[k];
            for (int ax = 0; ax < 3; ++ax) {
                const std::vector<double>& v = axis_theta[ax];
                factor[ax].resize(v.size());
                for (std::size_t j = 0; j < v.size(); ++j)
                    factor[ax][j] =
                        std::polar(1.0, v[j] * ray.dir[ax] * rho);
            }
            for (Eigen::Index r = 0; r < n_r; ++r)
                E(r, i) = factor[0][axis_of[0][r]] *
                          factor[1][axis_of[1][r]] *
                          factor[2][axis_of[2][r]];
        }
        Eigen::Map<Eigen::Matrix<std::complex<double>, Eigen::Dynamic,
                                 Eigen::Dynamic, Eigen::RowMajor>>
            out(mp, n_r, K);
        out.noalias() += E * M;
    }

    void panel(MomentPanel& pn, double W, RootCache& cache,
               bool want_re_g, GammaScanStats& st,
               std::complex<double>* md, std::complex<double>* mp) const
    {
        ++st.n_panels;
        const int K = 9 * (A + 1);
        const double a = pn.a, h = pn.h;
        // P = W^3 - W^2 c1 + W c2 - c3, P_W = 3 W^2 - 2 W c1 + c2 in t
        Poly Pp(std::max({pn.c1.size(), pn.c2.size(), pn.c3.size()}),
                0.0),
            PW(std::max(pn.c1.size(), pn.c2.size()), 0.0);
        for (std::size_t i = 0; i < pn.c3.size(); ++i)
            Pp[i] -= pn.c3[i];
        for (std::size_t i = 0; i < pn.c2.size(); ++i) {
            Pp[i] += W * pn.c2[i];
            PW[i] += pn.c2[i];
        }
        for (std::size_t i = 0; i < pn.c1.size(); ++i) {
            Pp[i] -= W * W * pn.c1[i];
            PW[i] -= 2.0 * W * pn.c1[i];
        }
        Pp[0] += W * W * W;
        PW[0] += 3.0 * W * W;
        const int n = roots_of(Pp, cache);
        const int deg = static_cast<int>(Pp.size()) - 1;
        // N_{p,e}(t) = rho^{2 + p} adj_e(rho), rho = a + h t, divided by
        // t^m below when the apex is an m-fold root (W = 0)
        int mP = 0;
        while (mP <= deg && Pp[mP] == 0.0)
            ++mP;
        if (mP > deg)
            return; // P identically 0
        auto values = [&](std::complex<double> t,
                          std::complex<double>* out) {
            std::complex<double> adj[9], pw[16];
            pn.adjugate(W, t, adj);
            powers(std::complex<double>(a) + h * t, pw);
            const std::complex<double> shift =
                mP > 0 ? std::pow(t, -mP) : std::complex<double>(1.0);
            for (int p = 0; p <= A; ++p)
                for (int k = 0; k < 9; ++k)
                    out[9 * p + k] = pw[p] * adj[k] * shift;
        };

        // --- delta part: the real roots in [0, 1]
        {
            const auto poles = rational::poles<MAX_P_DEGREE>(
                Pp.data(), deg, cache.z, n, 0.0, 1.0,
                rational::Ends::closed, rational::Form::near_poles,
                {false, false});
            auto plain = [&](std::complex<double> t,
                             std::complex<double>* out) {
                std::complex<double> adj[9], pw[16];
                pn.adjugate(W, t, adj);
                powers(std::complex<double>(a) + h * t, pw);
                for (int p = 0; p <= A; ++p)
                    for (int k = 0; k < 9; ++k)
                        out[9 * p + k] = pw[p] * adj[k];
            };
            auto sign = [&](double t) {
                const double v = eval_real(PW, t);
                return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
            };
            thread_local std::vector<std::complex<double>> d;
            for (std::size_t r = 0; r < kappa.size(); ++r) {
                d.assign(K, 0.0);
                rational::delta<MAX_P_DEGREE, 0>(
                    poles, PhaseLine(0.0, 1.0, kappa[r] * h), plain,
                    sign, d.data(), K);
                const std::complex<double> start =
                    h * std::polar(1.0, kappa[r] * a);
                std::complex<double>* out = md + r * K;
                for (int k = 0; k < K; ++k)
                    out[k] += start * d[k];
            }
        }
        if (!want_re_g)
            return;

        // --- PV part. At W = 0 the apex is a root of multiplicity m
        // (panel 0, a = 0): Pp = t^m Pr, and N_{p,e} / Pp = (N_{p,e} / t^m)
        // / Pr, finite only where N_{p,e} vanishes to order m at least
        // (its order in t, that in rho, is 2 + p plus adj_e's)
        std::array<phase_moments::CPoly, 9> Bs, A0s;
        adjugate_parts(*pn.comps, invariants(*pn.comps), Bs, A0s);
        std::array<phase_moments::CPoly, 9>
            ae; // adj_e(rho) as polynomials in rho
        for (int e = 0; e < 9; ++e) {
            ae[e].assign(std::max(Bs[e].size(), A0s[e].size()), 0.0);
            for (std::size_t i = 0; i < Bs[e].size(); ++i)
                ae[e][i] += W * Bs[e][i];
            for (std::size_t i = 0; i < A0s[e].size(); ++i)
                ae[e][i] += A0s[e][i];
            if (e % 4 == 0)
                ae[e][0] += W * W;
        }
        thread_local std::vector<char> infinite;
        infinite.assign(K, 0);
        if (mP > 0)
            for (int e = 0; e < 9; ++e) {
                int ord = 0;
                while (ord < static_cast<int>(ae[e].size()) &&
                       ae[e][ord] == 0.0)
                    ++ord;
                if (ord == static_cast<int>(ae[e].size()))
                    continue; // identically 0
                for (int p = 0; p <= A; ++p)
                    if (2 + p + ord < mP) {
                        infinite[9 * p + e] = 1;
                        const double sg = ae[e][ord].real() / Pp[mP];
                        const double inf =
                            std::numeric_limits<double>::infinity();
                        for (std::size_t r = 0; r < kappa.size(); ++r)
                            mp[r * K + 9 * p + e] +=
                                sg > 0.0 ? inf : -inf;
                    }
            }
        // d/dt N_{p,e} / t^m (at double poles only): from the polynomials
        // in rho, d/dt = h d/drho
        auto derivatives = [&](std::complex<double> t,
                               std::complex<double>* out) {
            const std::complex<double> rho =
                std::complex<double>(a) + h * t;
            const std::complex<double> shift =
                mP > 0 ? std::pow(t, -mP) : std::complex<double>(1.0);
            for (int e = 0; e < 9; ++e) {
                std::complex<double> v = 0.0, dv = 0.0;
                for (std::size_t i = ae[e].size(); i-- > 0;) {
                    dv = dv * rho + v;
                    v = v * rho + ae[e][i];
                }
                std::complex<double> pw = rho * rho;
                for (int p = 0; p <= A; ++p) {
                    // (rho^{2+p} v)' = (2 + p) rho^{1+p} v + rho^{2+p} v'
                    const std::complex<double> dn =
                        h * (double(2 + p) * pw / rho * v + pw * dv);
                    const std::complex<double> nv = pw * v;
                    out[9 * p + e] =
                        mP > 0 ? (dn - double(mP) / t * nv) * shift
                               : dn;
                    pw *= rho;
                }
            }
        };
        RootCache reduced;
        const double* Pr = Pp.data() + mP;
        const int dr = deg - mP;
        std::complex<double>* zr = cache.z;
        int nr = n;
        if (mP > 0) {
            const Poly Prv(Pp.begin() + mP, Pp.end());
            nr = roots_of(Prv, reduced);
            zr = reduced.z;
        }
        const auto poles = rational::poles<MAX_P_DEGREE>(
            Pr, dr, zr, nr, 0.0, 1.0, rational::Ends::closed,
            rational::Form::near_poles, {false, true});
        const MomentPanel::Nodes& g16 = pn.gauss16();
        const line::GaussRule01& g16r = line::gauss_rule01(4);
        auto at_node = [&](int j, std::complex<double>* out) {
            const double t = g16r.x[j];
            std::complex<double> adj[9];
            adjugate_at(W, g16.B[j].data(), g16.A0[j].data(), adj);
            double pw[16];
            powers(a + h * t, pw);
            const double shift = mP > 0 ? std::pow(t, -mP) : 1.0;
            for (int p = 0; p <= A; ++p)
                for (int k = 0; k < 9; ++k)
                    out[9 * p + k] = pw[p] * shift * adj[k];
        };
        const rational::NearPoles<MAX_P_DEGREE, 0> f(
            poles, values, derivatives, K, at_node);
        thread_local std::vector<std::complex<double>> acc;
        acc.resize(K);
        for (std::size_t r = 0; r < kappa.size(); ++r) {
            f.pv(PhaseLine(0.0, 1.0, kappa[r] * h), acc.data());
            const std::complex<double> start =
                h * std::polar(1.0, kappa[r] * a);
            std::complex<double>* out = mp + r * K;
            for (int k = 0; k < K; ++k)
                if (!infinite[k])
                    out[k] += start * acc[k];
        }
    }
};

} // namespace

std::vector<std::array<int, 3>> gamma_moment_monomials(int degree)
{
    std::vector<std::array<int, 3>> out;
    for (int d = 0; d <= degree; ++d)
        for (int i = d; i >= 0; --i)
            for (int j = d - i; j >= 0; --j)
                out.push_back({i, j, d - i - j});
    return out;
}

void scan_gamma_moments(const GammaModel& model, const int* cube_signs,
                        int n_cubes, const double* W_query, int n_W,
                        int n_panels, int degree,
                        const std::vector<std::array<double, 3>>& theta,
                        int num_threads,
                        std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta,
                        GammaScanStats* stats, bool want_re_g,
                        bool far_rule)
{
    if (degree < 0 || degree > 12)
        throw std::invalid_argument(
            "scan_gamma_moments: degree must be in 0 .. 12");
    std::vector<double> edges{0.0};
    for (int k = n_panels; k >= 0; --k)
        edges.push_back(std::ldexp(1.0, -k));
    const int nthreads = thread_count(num_threads);
    const auto mons = gamma_moment_monomials(degree);
    const std::size_t n_R = theta.size(), n_mon = mons.size(),
                      nW = static_cast<std::size_t>(n_W);
    const std::size_t size = n_R * n_mon * 9 * nW;
    const int K = 9 * (degree + 1);
    pv.assign(size, 0.0);
    delta.assign(size, 0.0);
    const int n_pyr = 3 * n_cubes;
    const auto turning = pyramid_turning(model, cube_signs, n_cubes);
    const auto folds =
        pyramid_folds(model, cube_signs, n_cubes, nthreads);
    std::vector<GammaScanStats> t_stats(nthreads);
    long long rays = 0;

    // The rays' moments are computed in parallel, a batch of jobs at a
    // time, and added to the outputs in a fixed order (the jobs', then the
    // rays' within a job), in parallel over the outputs' (R, monomial)
    // pairs: the sums do not depend on the threads. The scan has two
    // steps: step 1 integrates the pyramids with breakpoints at each
    // energy, step 2 the plain ones (no breakpoints), whose rays do not
    // depend on the energy. A job is a chunk of a pyramid's rays at one
    // energy (step 1) or a fixed ray at a block of energies (step 2).
    // A job's rays' moments, either as records (step 2: record i at energy
    // w[i] of ray ray_of[i], its moments at md and mp + i n_R K,
    // [(r (A + 1) + p) 9 + e]; per ray, its weight times d^beta,
    // db[ray n_mon + b]) or, for a chunk of rays at one energy (step 1),
    // already spread over the monomials as the job's part of the outputs
    // at that energy (partial_d, partial_p [u 9 + e], u = r n_mon + b; a
    // chunk's rays' records would take more memory).
    const std::size_t per_record = n_R * std::size_t(K);
    struct JobMoments
    {
        std::vector<std::size_t> w, ray_of;
        std::vector<double> db;
        std::vector<std::complex<double>> md, mp;
        std::size_t partial_w = 0;
        std::vector<std::complex<double>> partial_d, partial_p;
    };
    auto add_ray = [&](const Ray& ray, JobMoments& out) {
        for (std::size_t b = 0; b < n_mon; ++b) {
            double db = ray.weight;
            for (int ax = 0; ax < 3; ++ax)
                for (int k = 0; k < mons[b][ax]; ++k)
                    db *= ray.dir[ax];
            out.db.push_back(db);
        }
        return out.db.size() / n_mon - 1;
    };
    std::vector<int> mon_degree(n_mon);
    for (std::size_t b = 0; b < n_mon; ++b)
        mon_degree[b] = mons[b][0] + mons[b][1] + mons[b][2];
    // Each thread takes a contiguous range of the (R, monomial) pairs
    // u = r n_mon + b and goes through the batch's records once, in their
    // order, adding each into its range: every output entry sees the
    // records in the same order, whatever the threads.
    auto add_in_order = [&](const std::vector<JobMoments>& batch) {
        const std::size_t n_units = n_R * n_mon;
#pragma omp parallel num_threads(nthreads)
        {
            const std::size_t t = std::size_t(thread_id()),
                              nt = std::size_t(team_size());
            const std::size_t u0 = n_units * t / nt,
                              u1 = n_units * (t + 1) / nt;
            for (const JobMoments& job : batch) {
                if (!job.partial_d.empty()) {
                    const std::size_t w = job.partial_w;
                    for (std::size_t u = u0; u < u1; ++u) {
                        std::complex<double>* d_out =
                            delta.data() + u * 9 * nW + w;
                        const std::complex<double>* sd =
                            job.partial_d.data() + u * 9;
                        for (int k = 0; k < 9; ++k)
                            d_out[k * nW] += sd[k];
                        if (job.partial_p.empty())
                            continue;
                        std::complex<double>* p_out =
                            pv.data() + u * 9 * nW + w;
                        const std::complex<double>* sp =
                            job.partial_p.data() + u * 9;
                        for (int k = 0; k < 9; ++k)
                            p_out[k * nW] += sp[k];
                    }
                    continue;
                }
                for (std::size_t i = 0; i < job.w.size(); ++i) {
                    const std::size_t w = job.w[i];
                    const double* db =
                        job.db.data() + job.ray_of[i] * n_mon;
                    const std::complex<double>* md =
                        job.md.data() + i * per_record;
                    const std::complex<double>* mp =
                        want_re_g ? job.mp.data() + i * per_record
                                  : nullptr;
                    for (std::size_t u = u0; u < u1; ++u) {
                        const std::size_t r = u / n_mon, b = u % n_mon;
                        const std::size_t src0 =
                            (r * (degree + 1) + mon_degree[b]) * 9;
                        std::complex<double>* d_out =
                            delta.data() + u * 9 * nW + w;
                        const std::complex<double>* sd = md + src0;
                        for (int k = 0; k < 9; ++k)
                            d_out[k * nW] += db[b] * sd[k];
                        if (!mp)
                            continue;
                        std::complex<double>* p_out =
                            pv.data() + u * 9 * nW + w;
                        const std::complex<double>* sp = mp + src0;
                        for (int k = 0; k < 9; ++k)
                            p_out[k * nW] += db[b] * sp[k];
                    }
                }
            }
        }
    };

    // 1. per energy and pyramid, the pyramids with breakpoints: their
    //    rays first, then the rays in chunks of RAY_CHUNK consecutive ones
    //    (one task each, so that a single energy inside the model's range
    //    keeps every thread busy); the plain ones are left to step 2,
    //    whose jobs are set up below with step 1's.
    std::vector<unsigned char> plain(nW * n_pyr);
    std::vector<std::vector<Ray>> lists(nW * n_pyr);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    for (int task = 0; task < n_W * n_pyr; ++task) {
        const int w = task / n_pyr, p = task % n_pyr;
        plain[task] =
            pyramid_rays(model, cube_signs + 3 * (p / 3), p % 3,
                         turning[p], folds[p].get(), W_query[w],
                         t_stats[thread_id()], true, lists[task]);
    }
    // the jobs: step 1's chunks of RAY_CHUNK consecutive rays of a pyramid
    // at one energy (the panels' roots warm-started from the previous,
    // neighboring ray, as in scan_gamma_cubes); step 2's fixed rays of a
    // pyramid, each at a block of the energies where the pyramid is plain
    // (one MomentRay for the block)
    struct Job
    {
        bool fixed;             // step 2
        std::size_t task;       // step 1: (w, p); step 2: (p, ray)
        std::size_t first, end; // rays (step 1), energies (step 2)
        std::size_t n_rays;
        std::size_t bytes; // of its JobMoments
    };
    constexpr std::size_t RAY_CHUNK = 64;
    const std::size_t per_ray = n_R * std::size_t(K) *
                                sizeof(std::complex<double>) *
                                (want_re_g ? 2 : 1);
    // a step-1 job's partial outputs, one energy
    const std::size_t per_partial = n_R * n_mon * 9;
    const std::size_t partial_bytes = per_partial *
                                      sizeof(std::complex<double>) *
                                      (want_re_g ? 2 : 1);
    // energies per step-2 job: its moments within about 8 MB (the job's
    // ray is set up once per block)
    const std::size_t energy_block = std::max<std::size_t>(
        1, (std::size_t(8) << 20) / std::max<std::size_t>(per_ray, 1));
    std::vector<Job> jobs;
    for (std::size_t task = 0; task < lists.size(); ++task)
        for (std::size_t i = 0; i < lists[task].size();
             i += RAY_CHUNK) {
            const std::size_t end =
                std::min(i + RAY_CHUNK, lists[task].size());
            jobs.push_back(
                {false, task, i, end, end - i, partial_bytes});
        }
    for (std::size_t task = 0; task < std::size_t(n_pyr) * 36; ++task) {
        const std::size_t p = task / 36;
        for (std::size_t w0 = 0; w0 < nW; w0 += energy_block) {
            const std::size_t w1 = std::min(w0 + energy_block, nW);
            std::size_t n = 0;
            for (std::size_t w = w0; w < w1; ++w)
                n += plain[w * n_pyr + p] ? 1 : 0;
            if (n > 0)
                jobs.push_back({true, task, w0, w1, n, n * per_ray});
        }
    }
    auto run = [&](const Job& job, JobMoments& out) {
        GammaScanStats& st = t_stats[thread_id()];
        // without Re G, the PV moments go to scratch
        thread_local std::vector<std::complex<double>> scratch;
        auto record = [&](std::size_t w, std::size_t ray,
                          std::complex<double>*& md,
                          std::complex<double>*& mp) {
            out.w.push_back(w);
            out.ray_of.push_back(ray);
            out.md.resize(out.md.size() + per_record,
                          std::complex<double>(0.0));
            md = out.md.data() + out.md.size() - per_record;
            if (want_re_g) {
                out.mp.resize(out.mp.size() + per_record,
                              std::complex<double>(0.0));
                mp = out.mp.data() + out.mp.size() - per_record;
            }
            else {
                scratch.assign(per_record, std::complex<double>(0.0));
                mp = scratch.data();
            }
        };
        std::complex<double>*md = nullptr, *mp = nullptr;
        if (!job.fixed) {
            // each ray's moments in a reused buffer, spread at once into
            // the job's partial outputs, the rays in their order
            const int w = int(job.task) / n_pyr;
            out.partial_w = std::size_t(w);
            out.partial_d.assign(per_partial,
                                 std::complex<double>(0.0));
            if (want_re_g)
                out.partial_p.assign(per_partial,
                                     std::complex<double>(0.0));
            thread_local std::vector<std::complex<double>> ray_d, ray_p;
            std::vector<RootCache> caches(edges.size());
            std::vector<double> db(n_mon);
            for (std::size_t i = job.first; i < job.end; ++i) {
                const Ray& r = lists[job.task][i];
                MomentRay mr(model, r, edges, degree, theta, false);
                ray_d.assign(per_record, std::complex<double>(0.0));
                ray_p.assign(per_record, std::complex<double>(0.0));
                std::swap(mr.caches, caches);
                if (far_rule)
                    mr.add_runs(W_query[w], edges, want_re_g, st,
                                ray_d.data(), ray_p.data());
                else
                    mr.add(W_query[w], want_re_g, st, ray_d.data(),
                           ray_p.data());
                std::swap(mr.caches, caches);
                for (std::size_t b = 0; b < n_mon; ++b) {
                    double x = r.weight;
                    for (int ax = 0; ax < 3; ++ax)
                        for (int k = 0; k < mons[b][ax]; ++k)
                            x *= r.dir[ax];
                    db[b] = x;
                }
                for (std::size_t rr = 0; rr < n_R; ++rr)
                    for (std::size_t b = 0; b < n_mon; ++b) {
                        const std::size_t src =
                            (rr * (degree + 1) + mon_degree[b]) * 9;
                        std::complex<double>* dd =
                            out.partial_d.data() + (rr * n_mon + b) * 9;
                        for (int k = 0; k < 9; ++k)
                            dd[k] += db[b] * ray_d[src + k];
                        if (!want_re_g)
                            continue;
                        std::complex<double>* dp =
                            out.partial_p.data() + (rr * n_mon + b) * 9;
                        for (int k = 0; k < 9; ++k)
                            dp[k] += db[b] * ray_p[src + k];
                    }
            }
            return;
        }
        out.md.reserve(job.n_rays * per_record);
        if (want_re_g)
            out.mp.reserve(job.n_rays * per_record);
        const int p = int(job.task / 36);
        const Ray r = fixed_ray_dir(cube_signs + 3 * (p / 3), p % 3,
                                    int(job.task % 36));
        MomentRay mr(model, r, edges, degree, theta, far_rule);
        const std::size_t ray = add_ray(r, out);
        for (std::size_t w = job.first; w < job.end; ++w) {
            if (!plain[w * n_pyr + p])
                continue;
            record(w, ray, md, mp);
            mr.add(W_query[w], want_re_g, st, md, mp);
        }
    };
    // batches of about 256 MB of moments, at least one job per thread (a
    // step-1 job holds its partial outputs at one energy)
    const std::size_t batch_bytes = std::size_t(256) << 20;
    for (std::size_t j0 = 0; j0 < jobs.size();) {
        std::size_t j1 = j0, n = 0;
        while (j1 < jobs.size() && (j1 - j0 < std::size_t(nthreads) ||
                                    n + jobs[j1].bytes <= batch_bytes))
            n += jobs[j1++].bytes;
        std::vector<JobMoments> batch(j1 - j0);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
        for (std::ptrdiff_t j = 0; j < std::ptrdiff_t(j1 - j0); ++j) {
            const Job& job = jobs[j0 + std::size_t(j)];
            run(job, batch[std::size_t(j)]);
            // rays traced at one energy each: a step-1 job's rays, a
            // step-2 job's records (its ray at each of its energies)
            rays += static_cast<long long>(
                job.fixed ? batch[std::size_t(j)].w.size()
                          : job.end - job.first);
        }
        add_in_order(batch);
        j0 = j1;
    }
    if (stats) {
        stats->n_rays += rays;
        for (const GammaScanStats& s : t_stats) {
            stats->n_panels += s.n_panels;
            stats->n_far_panels += s.n_far_panels;
        }
    }
}

void scan_gamma_cubes(const GammaModel& model, const int* cube_signs,
                      int n_cubes, const double* W_query, int n_W,
                      int n_panels, int num_threads, double* N_out,
                      double* ReG_out, double* dos_out,
                      GammaScanStats* stats, bool want_re_g,
                      bool far_rule)
{
    std::vector<double> edges{0.0};
    for (int k = n_panels; k >= 0; --k)
        edges.push_back(std::ldexp(1.0, -k));
    const int nthreads = thread_count(num_threads);
    const int n_pyr = 3 * n_cubes;
    const auto turning = pyramid_turning(model, cube_signs, n_cubes);
    const auto folds =
        pyramid_folds(model, cube_signs, n_cubes, nthreads);
    long long rays = 0;
    std::vector<GammaScanStats> t_stats(nthreads);
    const std::size_t nw = static_cast<std::size_t>(n_W);
    std::fill(N_out, N_out + nw, 0.0);
    std::fill(ReG_out, ReG_out + nw, 0.0);
    std::fill(dos_out, dos_out + nw, 0.0);
    // Every task writes its own slots, summed afterward in a fixed order:
    // the results do not depend on the threads or the schedule.

    // 1. per energy and pyramid (one task each: a single energy inside the
    //    model's range keeps every thread busy), the breakpoints; pyramids
    //    with some are integrated here, the others (plain) are left to 2.
    std::vector<unsigned char> plain(nw * n_pyr);
    std::vector<double> slot1(3 * nw * n_pyr, 0.0);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
    for (int task = 0; task < n_W * n_pyr; ++task) {
        const int w = task / n_pyr, p = task % n_pyr;
        // the panels' roots warm-started from the previous (neighboring)
        // ray of the pyramid
        std::vector<RootCache> caches(edges.size());
        double* s = slot1.data() + 3 * static_cast<std::size_t>(task);
        long long n_rays = 0;
        plain[task] = pyramid_contribution(
            model, cube_signs + 3 * (p / 3), p % 3, turning[p],
            folds[p].get(), W_query[w], edges, caches, s[0], s[1], s[2],
            n_rays, t_stats[thread_id()], true, want_re_g, far_rule);
        rays += n_rays;
    }
    for (std::size_t w = 0; w < nw; ++w)
        for (int p = 0; p < n_pyr; ++p) {
            const double* s = slot1.data() + 3 * (w * n_pyr + p);
            N_out[w] += s[0];
            ReG_out[w] += s[1];
            dos_out[w] += s[2];
        }

    // 2. the plain energies, ray by ray: each fixed ray built once, its
    //    panels' roots warm-started along the energy axis. The energies in
    //    blocks (bounded slots); the rays persist across the blocks, so the
    //    blocks do not change the warm starts.
    bool any_plain = false;
    for (unsigned char q : plain)
        any_plain = any_plain || q;
    const int n_tasks = n_pyr * 36;
    std::vector<std::optional<FixedRay>> fixed(any_plain ? n_tasks : 0);
    constexpr int BLOCK = 512;
    std::vector<double> slot2;
    for (int w0 = 0; any_plain && w0 < n_W; w0 += BLOCK) {
        const int bw = std::min(BLOCK, n_W - w0);
        slot2.assign(3 * static_cast<std::size_t>(n_tasks) * bw, 0.0);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
        for (int task = 0; task < n_tasks; ++task) {
            const int p = task / 36, ray = task % 36;
            GammaScanStats& st = t_stats[thread_id()];
            double* s =
                slot2.data() + 3 * static_cast<std::size_t>(task) * bw;
            for (int i = 0; i < bw; ++i) {
                const int w = w0 + i;
                if (!plain[static_cast<std::size_t>(w) * n_pyr + p])
                    continue;
                if (!fixed[task]) {
                    fixed[task].emplace(
                        fixed_ray(model, cube_signs + 3 * (p / 3),
                                  p % 3, ray, edges, far_rule));
                }
                fixed[task]->add(W_query[w], edges, st, s[3 * i],
                                 s[3 * i + 1], s[3 * i + 2], want_re_g);
                ++rays;
            }
        }
        for (int task = 0; task < n_tasks; ++task) {
            const double* s =
                slot2.data() + 3 * static_cast<std::size_t>(task) * bw;
            for (int i = 0; i < bw; ++i) {
                N_out[w0 + i] += s[3 * i];
                ReG_out[w0 + i] += s[3 * i + 1];
                dos_out[w0 + i] += s[3 * i + 2];
            }
        }
    }
    if (stats)
        stats->n_rays += rays;
    if (stats)
        for (const GammaScanStats& s : t_stats) {
            stats->n_panels += s.n_panels;
            stats->n_far_panels += s.n_far_panels;
        }
}

namespace
{

// The model's components and their gradients at the point y (model
// coordinates).
void model_value_gradient(const GammaModel& m, const double y[3],
                          double value[BLOCK3_COMPONENTS],
                          double grad[3][BLOCK3_COMPONENTS])
{
    const int n1 = m.degree + 1;
    std::vector<double> p[3], d[3];
    for (int a = 0; a < 3; ++a) {
        p[a].assign(n1, 1.0);
        d[a].assign(n1, 0.0);
        for (int i = 1; i < n1; ++i) {
            p[a][i] = p[a][i - 1] * y[a];
            d[a][i] = i * p[a][i - 1];
        }
    }
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
        value[c] = 0.0;
        for (int a = 0; a < 3; ++a)
            grad[a][c] = 0.0;
    }
    for (int i = 0; i < n1; ++i)
        for (int j = 0; i + j < n1; ++j)
            for (int k = 0; i + j + k < n1; ++k) {
                if (i + j + k < 2) // as model_on_line
                    continue;
                for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
                    const double coef =
                        m.coeffs[((static_cast<std::size_t>(c) * n1 +
                                   i) *
                                      n1 +
                                  j) *
                                     n1 +
                                 k];
                    if (coef == 0.0)
                        continue;
                    value[c] += coef * p[0][i] * p[1][j] * p[2][k];
                    grad[0][c] += coef * d[0][i] * p[1][j] * p[2][k];
                    grad[1][c] += coef * p[0][i] * d[1][j] * p[2][k];
                    grad[2][c] += coef * p[0][i] * p[1][j] * d[2][k];
                }
            }
}

// The panels of a ray that may hold a crossing at W, in order: those across
// which P changes sign, and those of the runs between that far_side cannot
// show far (split at their middle down to single panels). The others hold
// none (W is above or below every sheet on them).
void panels_with_crossings(const Poly& P, const Poly& PW,
                           const Poly& Q2,
                           const std::vector<double>& edges,
                           std::vector<std::size_t>& out)
{
    out.clear();
    walk_panels(
        P, PW, Q2, edges, [&](std::size_t k) { out.push_back(k); },
        [](std::size_t, std::size_t, int) { return true; });
}

// One ray of the velocity scan at one energy: per radial panel, the real
// roots of P with the DOS's weights (panel_contribution's g), and there the
// sheet's gradient.
void velocity_ray(const GammaModel& m, const Ray& ray, double W,
                  const std::vector<double>& edges,
                  std::vector<RootCache>& caches, double* tensor,
                  double& dos)
{
    static constexpr int A_[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int B_[6] = {0, 1, 2, 2, 2, 1};
    const double base[3] = {0.0, 0.0, 0.0};
    const Invariants inv =
        invariants(model_on_line(m, base, ray.dir.data()));
    Poly P, PW, Q2;
    characteristic(inv, W, P, PW, Q2);
    std::vector<std::size_t> todo;
    panels_with_crossings(P, PW, Q2, edges, todo);
    for (const std::size_t k : todo) {
        const double a = edges[k], h = edges[k + 1] - a;
        const Poly Pp = affine_substitute(P, a, h);
        const int n = roots_of(Pp, caches[k]);
        for (int i = 0; i < n; ++i) {
            const std::complex<double> z = caches[k].z[i];
            if (!(line::is_real(z) && z.real() >= -line::INTERVAL_EPS &&
                  z.real() <= 1.0 + line::INTERVAL_EPS))
                continue;
            const double t = std::clamp(z.real(), 0.0, 1.0);
            double dPt = 0.0;
            for (int d = static_cast<int>(Pp.size()) - 1; d >= 1; --d)
                dPt = dPt * t + d * Pp[d];
            if (!(std::abs(dPt) > std::numeric_limits<double>::min()))
                continue;
            const double rho = a + h * t;
            const double weight = ray.weight * h * rho * rho *
                                  std::abs(eval_real(PW, rho)) /
                                  std::abs(dPt);
            const double y[3] = {rho * ray.dir[0], rho * ray.dir[1],
                                 rho * ray.dir[2]};
            double value[BLOCK3_COMPONENTS], grad[3][BLOCK3_COMPONENTS];
            model_value_gradient(m, y, value, grad);
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> eig(
                block3_matrix(value));
            int sheet = 0;
            for (int b = 1; b < 3; ++b)
                if (std::abs(eig.eigenvalues()[b] - W) <
                    std::abs(eig.eigenvalues()[sheet] - W))
                    sheet = b;
            const Eigen::Vector3cd v = eig.eigenvectors().col(sheet);
            double g[3];
            for (int x = 0; x < 3; ++x)
                g[x] = (v.adjoint() * block3_matrix(grad[x]) * v)
                           .real()(0, 0);
            for (int q = 0; q < 6; ++q)
                tensor[q] += weight * g[A_[q]] * g[B_[q]];
            dos += weight;
        }
    }
}

} // namespace

void scan_gamma_velocity(const GammaModel& model, const int* cube_signs,
                         int n_cubes, const double* W_query, int n_W,
                         int n_panels, int num_threads,
                         double* tensor_out, double* dos_out)
{
    std::vector<double> edges{0.0};
    for (int k = n_panels; k >= 0; --k)
        edges.push_back(std::ldexp(1.0, -k));
    const int nthreads = thread_count(num_threads);
    const int n_pyr = 3 * n_cubes;
    const auto turning = pyramid_turning(model, cube_signs, n_cubes);
    const auto folds =
        pyramid_folds(model, cube_signs, n_cubes, nthreads);
    const std::size_t nw = static_cast<std::size_t>(n_W);
    std::fill(tensor_out, tensor_out + 6 * nw, 0.0);
    std::fill(dos_out, dos_out + nw, 0.0);
    // per energy and pyramid, one task with its own slots (the tensor and
    // the DOS), summed afterward in pyramid order
    std::vector<double> slot(7 * nw * n_pyr, 0.0);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
    for (int task = 0; task < n_W * n_pyr; ++task) {
        const int w = task / n_pyr, p = task % n_pyr;
        if (W_query[w] == 0.0)
            continue;
        std::vector<RootCache> caches(edges.size());
        GammaScanStats st;
        double* s = slot.data() + 7 * static_cast<std::size_t>(task);
        std::vector<Ray> rays;
        pyramid_rays(model, cube_signs + 3 * (p / 3), p % 3, turning[p],
                     folds[p].get(), W_query[w], st, false, rays);
        for (const Ray& r : rays)
            velocity_ray(model, r, W_query[w], edges, caches, s, s[6]);
    }
    for (std::size_t w = 0; w < nw; ++w)
        for (int p = 0; p < n_pyr; ++p) {
            const double* s = slot.data() + 7 * (w * n_pyr + p);
            for (int q = 0; q < 6; ++q)
                tensor_out[q * nw + w] += s[q];
            dos_out[w] += s[6];
        }
}

} // namespace tres_serols
