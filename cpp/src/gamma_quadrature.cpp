#include "gamma_quadrature.hpp"

#include "block3_quadrature.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "turning_curves.hpp"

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

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

namespace
{

using line::C;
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

// p(x0 + h t) as a polynomial in t.
Poly affine_substitute(const Poly& p, double x0, double h)
{
    const int n = static_cast<int>(p.size()) - 1;
    Poly out(p.size(), 0.0);
    // Horner in polynomial arithmetic: out = (...(p_n (x0 + h t) + p_{n-1}) (x0 + h t) + ...)
    Poly acc{p[n]};
    for (int i = n - 1; i >= 0; --i) {
        Poly next(acc.size() + 1, 0.0);
        for (std::size_t k = 0; k < acc.size(); ++k) {
            next[k] += acc[k] * x0;
            next[k + 1] += acc[k] * h;
        }
        next[0] += p[i];
        acc.swap(next);
    }
    for (std::size_t k = 0; k < out.size() && k < acc.size(); ++k)
        out[k] = acc[k];
    return out;
}

double eval_real(const Poly& a, double t)
{
    double r = 0.0;
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i)
        r = r * t + a[i];
    return r;
}

C eval_complex(const Poly& a, C z)
{
    C r = 0.0;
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
    C z[MAX_P_DEGREE];
    int n = 0;
};

// --- Roots that do not depend on the starting guesses ----------------------
//
// poly_roots stops at the rounding level of evaluating P (a backward-stable
// root), so where P' is small -- a ray grazing the isosurface: two real roots
// close together, or a close complex pair -- the roots are only good to
// eps |P|_bound / |P'| (1e-9 at |P'| ~ 1e-4), and both the values (g ~ 1 /
// |P'|) and whether such a root counts as real depended on the guesses the
// iteration started from (the previous ray's roots). The roots that matter
// (within distance 1 of [0, 1], the panel's poles) are therefore polished by
// Newton steps with P and P' evaluated in double-double arithmetic, and the
// residues use that P' instead of lead prod (z_i - z_j), which also carried
// the far roots' errors.

// double-double: hi + lo, |lo| <= ulp(hi) / 2
struct DD
{
    double hi, lo;
};

inline DD two_sum(double a, double b)
{
    const double s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

inline DD quick_two_sum(double a, double b)
{
    const double s = a + b;
    return {s, b - (s - a)};
}

inline DD dd_add(DD a, DD b)
{
    const DD s = two_sum(a.hi, b.hi);
    return quick_two_sum(s.hi, s.lo + a.lo + b.lo);
}

inline DD dd_mul(DD a, double b)
{
    const double p = a.hi * b;
    return quick_two_sum(p, std::fma(a.hi, b, -p) + a.lo * b);
}

inline DD dd_neg(DD a)
{
    return {-a.hi, -a.lo};
}

// P(z) and P'(z) (real coefficients a[0..deg]) by Horner in double-double
// arithmetic, rounded to double.
void accurate_horner(const double* a, int deg, C z, C& p, C& dp)
{
    const double x = z.real(), y = z.imag();
    DD pr{a[deg], 0.0}, pi{0.0, 0.0}, dr{0.0, 0.0}, di{0.0, 0.0};
    for (int i = deg - 1; i >= 0; --i) {
        // dp = dp z + p, p = p z + a_i
        const DD ndr =
            dd_add(dd_add(dd_mul(dr, x), dd_neg(dd_mul(di, y))), pr);
        const DD ndi = dd_add(dd_add(dd_mul(dr, y), dd_mul(di, x)), pi);
        const DD npr =
            dd_add(dd_add(dd_mul(pr, x), dd_neg(dd_mul(pi, y))),
                   DD{a[i], 0.0});
        const DD npi = dd_add(dd_mul(pr, y), dd_mul(pi, x));
        dr = ndr;
        di = ndi;
        pr = npr;
        pi = npi;
    }
    p = C(pr.hi + pr.lo, pi.hi + pi.lo);
    dp = C(dr.hi + dr.lo, di.hi + di.lo);
}

// P, P', P'' at a real x, in double-double arithmetic, rounded to double.
void accurate_horner2(const double* a, int deg, double x, double& p,
                      double& dp, double& d2p)
{
    DD q{a[deg], 0.0}, d{0.0, 0.0}, d2{0.0, 0.0};
    for (int i = deg - 1; i >= 0; --i) {
        d2 = dd_add(dd_mul(d2, x), d); // (half the second derivative)
        d = dd_add(dd_mul(d, x), q);
        q = dd_add(dd_mul(q, x), DD{a[i], 0.0});
    }
    p = q.hi + q.lo;
    dp = d.hi + d.lo;
    d2p = 2.0 * (d2.hi + d2.lo);
}

// A close pair near the real axis (two real roots, or a conjugate pair, a
// few 1e-6 apart) from the local quadratic: the critical point x_c of P
// between them (P'(x_c) = 0), and there P(x_c) / P''(x_c) decides: two real
// roots x_c +- sqrt(q) or a pair x_c +- i sqrt(-q), q = -2 P / P''. Below
// sqrt(eps) the iteration cannot tell the two apart; this does, from the
// accurate P. False (roots left alone) if the quadratic does not fit.
bool resolve_close_pair(const Poly& P, C& z1, C& z2)
{
    const int deg = static_cast<int>(P.size()) - 1;
    double x = 0.5 * (z1.real() + z2.real());
    const double scale = 1.0 + std::abs(x);
    double p = 0.0, dp = 0.0, d2p = 0.0;
    for (int it = 0; it < 8; ++it) {
        accurate_horner2(P.data(), deg, x, p, dp, d2p);
        if (!(std::abs(d2p) > 1e-300))
            return false;
        const double step = dp / d2p;
        x -= step;
        if (std::abs(step) <= 1e-16 * scale)
            break;
    }
    accurate_horner2(P.data(), deg, x, p, dp, d2p);
    if (!(std::abs(d2p) > 1e-300))
        return false;
    const double q = -2.0 * p / d2p;
    const double s = std::sqrt(std::abs(q));
    if (!(s <
          1e-4 * scale)) // not the close pair the quadratic describes
        return false;
    if (q >= 0.0) {
        z1 = x - s;
        z2 = x + s;
    }
    else {
        z1 = C(x, s);
        z2 = C(x, -s);
    }
    return true;
}

// P'(z) of a[0..deg], accurately (see above); never exactly 0.
C accurate_derivative(const double* a, int deg, C z)
{
    C p, dp;
    accurate_horner(a, deg, z, p, dp);
    return std::abs(dp) < 1e-300 ? C(1e-300) : dp;
}

// Whether z near [0, 1] matters to the panels (their poles, see
// panel_pv_integral).
inline bool near_unit_interval(C z)
{
    return std::abs(z - std::clamp(z.real(), 0.0, 1.0)) < 1.0;
}

// The roots near [0, 1], made independent of the guesses: close pairs near
// the real axis from their local quadratic (resolve_close_pair); otherwise
// a root whose conjugate is matched by no other root (no root nearer to
// conj(z) than z itself) is real, put on the axis; then Newton steps on the
// accurate P.
void settle_roots(const Poly& P, RootCache& cache)
{
    const int deg = static_cast<int>(P.size()) - 1;
    bool paired[MAX_P_DEGREE] = {};
    for (int i = 0; i < cache.n; ++i) {
        C& zi = cache.z[i];
        const double tol = 1e-5 * (1.0 + std::abs(zi));
        if (paired[i] || !near_unit_interval(zi) ||
            std::abs(zi.imag()) > tol)
            continue;
        int best = -1;
        double best_d = tol;
        for (int j = i + 1; j < cache.n; ++j) {
            const double d = std::abs(cache.z[j] - zi);
            if (!paired[j] && std::abs(cache.z[j].imag()) <= tol &&
                d < best_d) {
                best = j;
                best_d = d;
            }
        }
        if (best >= 0 && resolve_close_pair(P, zi, cache.z[best]))
            paired[i] = paired[best] = true;
    }
    for (int i = 0; i < cache.n; ++i) {
        C& z = cache.z[i];
        if (!near_unit_interval(z))
            continue;
        if (z.imag() != 0.0 && !paired[i]) {
            const C target = std::conj(z);
            double nearest = std::numeric_limits<double>::infinity();
            for (int j = 0; j < cache.n; ++j)
                if (j != i)
                    nearest = std::min(nearest,
                                       std::abs(cache.z[j] - target));
            if (nearest > std::abs(z.imag()))
                z = z.real();
        }
        for (int it = 0; it < 4; ++it) {
            C p, dp;
            accurate_horner(P.data(), deg, z, p, dp);
            if (p == 0.0 || std::abs(dp) < 1e-300)
                break;
            C step = p / dp;
            if (z.imag() == 0.0)
                step = step.real();
            if (!std::isfinite(step.real()) ||
                !std::isfinite(step.imag()) ||
                std::abs(step) > 1e-6 * (1.0 + std::abs(z)))
                break; // not near a simple root: leave it
            z -= step;
            if (std::abs(step) <= 1e-16 * std::abs(z))
                break;
        }
    }
}

int roots_of(const Poly& P, RootCache& cache)
{
    const int deg = static_cast<int>(P.size()) - 1;
    cache.n = poly_roots(P.data(), deg, cache.z, 1e-13, cache.n);
    settle_roots(P, cache);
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
    std::array<Poly, BLOCK3_COMPONENTS> out;
    for (auto& p : out)
        p.assign(D + 1, 0.0);
    const int n1 = D + 1;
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

// PV int_0^1 Np/Pp dt on a panel, given the n roots z of Pp.
// The poles near the panel (roots within
// distance 1 of [0, 1]) are integrated in closed form, r_i ln((z_i - 1)/z_i)
// with residues r_i = Np(z_i) / P'(z_i) (P' evaluated accurately, see
// settle_roots); the rest, Np/Pp minus those pole terms, is smooth on the
// panel (its singularities are >= 1 away) and is integrated by 16-point
// Gauss-Legendre. No polynomial division, so a root pushed far away by
// trimming negligible leading coefficients is harmless.
double panel_pv_integral(const Poly& Pp, const Poly& Np, const C* z,
                         int n)
{
    C zz[MAX_P_DEGREE], res[MAX_P_DEGREE];
    std::copy(z, z + n, zz);
    for (int i = 0; i < n; ++i) // separate exactly coincident roots
        for (int j = 0; j < i; ++j)
            if (std::abs(zz[i] - zz[j]) <
                1e-12 * (1.0 + std::abs(zz[i]))) {
                const C d = 1e-8 * (1.0 + std::abs(zz[i]));
                zz[i] += d;
                zz[j] -= d;
            }
    int near[MAX_P_DEGREE], n_near = 0;
    C sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!near_unit_interval(zz[i]))
            continue;
        res[i] = eval_complex(Np, zz[i]) /
                 accurate_derivative(
                     Pp.data(), static_cast<int>(Pp.size()) - 1, zz[i]);
        C zl = zz[i], zh = zz[i] - 1.0;
        if (std::abs(zl) < 1e-14)
            zl = 1e-14;
        if (std::abs(zh) < 1e-14)
            zh = 1e-14;
        sum += res[i] * std::log(zh / zl);
        near[n_near++] = i;
    }
    double smooth = 0.0;
    for (int g = 0; g < 16; ++g) {
        const double t = GL16_X[g];
        double f = eval_real(Np, t) / eval_real(Pp, t);
        for (int k = 0; k < n_near; ++k)
            f -= (res[near[k]] / (t - zz[near[k]])).real();
        smooth += GL16_W[g] * f;
    }
    return sum.real() + smooth;
}

// One panel rho in [a, a + h] of a ray: N, Re G and g from the panel's
// Pp(t) = P(a + h t) and Np(t) = N(a + h t) (N = rho^2 P_W), with the ray's
// unrestricted P, P_W and Q2 = P_WW / 2 for counting the sheets.
void panel_contribution(const Poly& Pp, const Poly& Np, const Poly& P,
                        const Poly& PW, const Poly& Q2, double a,
                        double h, double node_w, RootCache& cache,
                        GammaScanStats& st, line::Lap& lap, double& vol,
                        double& regf, double& dos, bool want_re_g)
{
    ++st.n_panels;
    const int n = roots_of(Pp, cache);
    const C* z = cache.z;
    lap.to(&st.seconds_panel_roots);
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
            regf += node_w * h * panel_pv_integral(Pp, Np, z, n);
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
                regf += node_w * h *
                        panel_pv_integral(Pr, Nr, reduced.z, nr);
            }
        }
    }
    // --- DOS and N from the real roots in [0, 1]
    double rr[MAX_P_DEGREE];
    int n_real = 0;
    for (int i = 0; i < n; ++i)
        if (line::is_real(z[i]) && z[i].real() >= -line::INTERVAL_EPS &&
            z[i].real() <= 1.0 + line::INTERVAL_EPS)
            rr[n_real++] = std::clamp(z[i].real(), 0.0, 1.0);
    std::sort(rr, rr + n_real);
    for (int i = 0; i < n_real; ++i) {
        double dPt = 0.0;
        for (int d = static_cast<int>(Pp.size()) - 1; d >= 1; --d)
            dPt = dPt * rr[i] + d * Pp[d];
        if (std::abs(dPt) > 1e-300)
            dos += node_w * h * std::abs(eval_real(Np, rr[i])) /
                   std::abs(dPt);
    }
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
    lap.to(&st.seconds_panel_rest);
}

// Integrals along one ray (rho in [0, 1], Jacobian rho^2), all W-independent
// data precomputed in `inv`.
void accumulate_ray(const Invariants& inv, double W,
                    const std::vector<double>& edges, double node_w,
                    std::vector<RootCache>& caches, GammaScanStats& st,
                    double& vol, double& regf, double& dos,
                    bool want_re_g)
{
    Poly P, PW, Q2;
    characteristic(inv, W, P, PW, Q2);
    Poly N; // rho^2 P_W
    add_product(PW, Poly{0.0, 0.0, 1.0}, 1.0, N);
    line::Lap lap(true);
    for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
        const double a = edges[k], h = edges[k + 1] - a;
        panel_contribution(affine_substitute(P, a, h),
                           affine_substitute(N, a, h), P, PW, Q2, a, h,
                           node_w, caches[k], st, lap, vol, regf, dos,
                           want_re_g);
    }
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
// from its centre by at most its half-range times r^m, so (Bauer-Fike, the
// centre matrix H0 being Hermitian) the eigenvalues stay within F r^m of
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
        double centre[BLOCK3_COMPONENTS], half[BLOCK3_COMPONENTS];
        m_ = 0;
        for (int c = 0; c < BLOCK3_COMPONENTS; ++c) {
            const Poly p = affine_substitute(comps[c], a, h);
            m_ = std::max(m_, static_cast<int>(p.size()) - 1);
            const auto r = line::bernstein_range01(
                p.data(), static_cast<int>(p.size()) - 1);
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
        const Eigen::Vector3d e =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd>(
                H0, Eigen::EigenvaluesOnly)
                .eigenvalues();
        const double margin =
            1e-12 * (e.cwiseAbs().maxCoeff() + F_ + 1e-300);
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
            double n_needed = 1e300;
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
        line::Lap lap(true);
        Poly Pp, Np;
        for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
            const auto& q = panel[k];
            if (W != 0.0 &&
                far[k].add(W, q, weight, vol, regf, want_re_g)) {
                ++st.n_far_panels;
                lap.to(&st.seconds_far_panels);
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
                               W == 0.0 ? at_zero : caches[k], st, lap,
                               vol, regf, dos, want_re_g);
        }
    }
};
// A block given as polynomials in one parameter: its eigenvalues at t and
// their derivatives along the parameter (Hellmann-Feynman).
struct Spectrum
{
    Eigen::Vector3d value, slope;
};

Eigen::Matrix3cd block_matrix(
    const std::array<double, BLOCK3_COMPONENTS>& c)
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
        block_matrix(value));
    const Eigen::Matrix3cd gradient = eig.eigenvectors().adjoint() *
                                      block_matrix(slope) *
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
        const double tol = 1e-12 * std::max(scale, 1e-300);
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
                double lo = double(j) / n, hi = double(j + 1) / n;
                const bool rising = samples[j].slope[band] < 0.0;
                for (int it = 0; it < 50 && hi - lo > 1e-13; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    const double slope =
                        block_spectrum(inner, mid).slope[band];
                    if (std::abs(slope) <= tol) {
                        lo = hi = mid;
                        break;
                    }
                    ((slope < 0.0) == rising ? lo : hi) = mid;
                }
                roots.push_back(0.5 * (lo + hi));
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

// --- Radial folds ------------------------------------------------------------
// Where a sheet is stationary along a ray from Gamma inside the pyramid,
// the ray is tangent to an isosurface there and two radial roots of P
// merge. Across the base face, the curve of such rays at energy W (a fold
// curve) separates rays with two more roots from rays without them, and
// the face integrand diverges as the inverse square root of the distance
// to it. Like the cut curves, the fold curves split the face quadrature
// (FoldTable below; docs/acoustic_gamma_block.md, section 9). Sheets
// monotonic along every ray (the usual case near Gamma) have none.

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
        if (pair_centre(s, t, rho) && newton(s, lo, hi, t, rho))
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
    bool pair_centre(double s, double t, double& rho)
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
    return (v.adjoint() * block_matrix(c) * v).real()(0, 0);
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
                block_matrix(c));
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
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
#else
    (void)num_threads;
#endif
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
    line::Lap lap(true);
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
    lap.to(&st.seconds_breakpoints);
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
    lap.to(&st.seconds_breakpoints);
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
                          bool defer_plain, bool want_re_g)
{
    std::vector<Ray> rays;
    if (pyramid_rays(m, sigma, a, turning, folds, W, st, defer_plain,
                     rays))
        return true;
    line::Lap lap(true);
    const double base[3] = {0.0, 0.0, 0.0};
    for (const Ray& r : rays) {
        const Invariants inv =
            invariants(model_on_line(m, base, r.dir.data()));
        lap.to(&st.seconds_ray_setup);
        accumulate_ray(inv, W, edges, r.weight, ray_caches, st, vol,
                       regf, dos, want_re_g);
        double counted_inside = 0.0; // (timed by the ray)
        lap.to(&counted_inside);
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

// --- Projected moments (scan_gamma_moments) --------------------------------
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

using CPoly = std::vector<C>; // ascending powers

void add_cproduct(const CPoly& a, const CPoly& b, CPoly& out)
{
    if (out.size() < a.size() + b.size() - 1)
        out.resize(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
            out[i + j] += a[i] * b[j];
}

template<class Z> C eval_cpoly(const CPoly& a, Z z)
{
    C r = 0.0;
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i)
        r = r * z + a[i];
    return r;
}

// B = H - c1 and A0 = H B + c2 along a line, entries e = 3 i + j.
void adjugate_parts(const std::array<Poly, BLOCK3_COMPONENTS>& h,
                    const Invariants& inv, std::array<CPoly, 9>& B,
                    std::array<CPoly, 9>& A0)
{
    auto real = [](const Poly& p) { return CPoly(p.begin(), p.end()); };
    auto cplx = [](const Poly& re, const Poly& im, double sign) {
        CPoly out(std::max(re.size(), im.size()), 0.0);
        for (std::size_t i = 0; i < re.size(); ++i)
            out[i] += re[i];
        for (std::size_t i = 0; i < im.size(); ++i)
            out[i] += C(0.0, sign * im[i]);
        return out;
    };
    std::array<CPoly, 9> H;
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
            CPoly& out = A0[3 * i + j];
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
                 Z rho, C* B, C* A0, double* cs = nullptr)
{
    Z v[BLOCK3_COMPONENTS];
    for (int k = 0; k < BLOCK3_COMPONENTS; ++k) {
        Z r = 0.0;
        for (int i = static_cast<int>(comps[k].size()) - 1; i >= 0; --i)
            r = r * rho + comps[k][i];
        v[k] = r;
    }
    const C I(0.0, 1.0);
    C H[9] = {v[0], v[3] + I * v[4], v[5] + I * v[6], v[3] - I * v[4],
              v[1], v[7] + I * v[8], v[5] - I * v[6], v[7] - I * v[8],
              v[2]};
    const C c1 = H[0] + H[4] + H[8];
    const C c2 = H[0] * H[4] - H[1] * H[3] + H[0] * H[8] - H[2] * H[6] +
                 H[4] * H[8] - H[5] * H[7];
    for (int e = 0; e < 9; ++e)
        B[e] = H[e] - (e % 4 == 0 ? c1 : C(0.0));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            C s = i == j ? c2 : C(0.0);
            for (int k = 0; k < 3; ++k)
                s += H[3 * i + k] * B[3 * k + j];
            A0[3 * i + j] = s;
        }
    if (cs) { // c1, c2 and c3 = det H = (H A0)_00 (Cayley-Hamilton)
        C c3 = 0.0;
        for (int k = 0; k < 3; ++k)
            c3 += H[k] * A0[3 * k];
        cs[0] = c1.real();
        cs[1] = c2.real();
        cs[2] = c3.real();
    }
}

// adj(W - H) from B and A0 at a point
inline void adjugate_at(double W, const C* B, const C* A0, C* adj)
{
    for (int e = 0; e < 9; ++e)
        adj[e] = W * B[e] + A0[e] + (e % 4 == 0 ? W * W : 0.0);
}

// A panel rho = a + h t of a ray: P's invariants in t, and B, A0 (from the
// ray's components, in rho) at the Gauss-Legendre nodes the PV part needs,
// evaluated on first use.
struct MomentPanel
{
    double a, h;
    Poly c1, c2, c3;                                  // in t
    const std::array<Poly, BLOCK3_COMPONENTS>* comps; // in rho
    struct Nodes
    {
        std::vector<std::array<C, 9>> B, A0;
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
    template<class Z> void adjugate(double W, Z t, C* adj) const
    {
        C B[9], A0[9];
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
    std::array<Poly, BLOCK3_COMPONENTS> comps; // in rho (the panels
                                               // point to them)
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
        }
        const double base[3] = {0.0, 0.0, 0.0};
        comps = model_on_line(m, base, r.dir.data());
        const Invariants inv = invariants(comps);
        panels.reserve(edges.size());
        for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
            const double a = edges[k], h = edges[k + 1] - a;
            panels.emplace_back(inv, comps, a, h);
            if (use_far)
                far.emplace_back(comps, a, h);
        }
    }

    void add(double W, bool want_re_g, GammaScanStats& st, C* md, C* mp)
    {
        line::Lap lap(true);
        for (std::size_t k = 0; k < panels.size(); ++k) {
            MomentPanel& pn = panels[k];
            if (!far.empty() && W != 0.0) {
                const int rule =
                    far[k].pick(W, want_re_g, kappa_max * pn.h, A + 2);
                if (rule != FarPanel::NOT_FAR) {
                    if (rule >= 0)
                        far_panel(pn, rule, W, mp);
                    ++st.n_far_panels;
                    lap.to(&st.seconds_far_panels);
                    continue;
                }
            }
            RootCache at_zero;
            panel(pn, W, W == 0.0 ? at_zero : caches[k], want_re_g, st,
                  md, mp);
            lap.to(&st.seconds_panel_rest);
        }
    }

    // rho^{2 + p}, p = 0 .. A
    template<class Z> void powers(Z rho, Z* pw) const
    {
        pw[0] = rho * rho;
        for (int p = 1; p <= A; ++p)
            pw[p] = pw[p - 1] * rho;
    }

    void far_panel(MomentPanel& pn, int rule, double W, C* mp) const
    {
        const line::GaussRule01& g = line::gauss_rule01(rule);
        const MomentPanel::Nodes& n = pn.rule_nodes(rule);
        const int K = 9 * (A + 1);
        double pw[16];
        C adj[9];
        for (std::size_t i = 0; i < g.x.size(); ++i) {
            const double rho = pn.a + pn.h * g.x[i];
            const auto& c = n.c[i];
            const double P = ((W - c[0]) * W + c[1]) * W - c[2];
            adjugate_at(W, n.B[i].data(), n.A0[i].data(), adj);
            powers(rho, pw);
            const double f = g.w[i] * pn.h / P;
            for (std::size_t r = 0; r < kappa.size(); ++r) {
                const C e = f * std::polar(1.0, kappa[r] * rho);
                C* out = mp + r * K;
                for (int p = 0; p <= A; ++p) {
                    const C ep = e * pw[p];
                    for (int k = 0; k < 9; ++k)
                        out[9 * p + k] += ep * adj[k];
                }
            }
        }
    }

    void panel(MomentPanel& pn, double W, RootCache& cache,
               bool want_re_g, GammaScanStats& st, C* md, C* mp) const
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
        const C* z = cache.z;
        C adj[9];

        // --- delta part: the real roots in [0, 1]
        for (int i = 0; i < n; ++i) {
            if (!(line::is_real(z[i]) &&
                  z[i].real() >= -line::INTERVAL_EPS &&
                  z[i].real() <= 1.0 + line::INTERVAL_EPS))
                continue;
            const double t = std::clamp(z[i].real(), 0.0, 1.0);
            double dPt = 0.0;
            for (int d = static_cast<int>(Pp.size()) - 1; d >= 1; --d)
                dPt = dPt * t + d * Pp[d];
            if (!(std::abs(dPt) > 1e-300))
                continue;
            const double pw_t = eval_real(PW, t);
            const double sgn =
                pw_t > 0.0 ? 1.0 : (pw_t < 0.0 ? -1.0 : 0.0);
            const double rho = a + h * t;
            double pw[16];
            powers(rho, pw);
            pn.adjugate(W, t, adj);
            const double base = h * sgn / std::abs(dPt);
            for (std::size_t r = 0; r < kappa.size(); ++r) {
                const C e = base * std::polar(1.0, kappa[r] * rho);
                C* out = md + r * K;
                for (int p = 0; p <= A; ++p) {
                    const C ep = e * pw[p];
                    for (int k = 0; k < 9; ++k)
                        out[9 * p + k] += ep * adj[k];
                }
            }
        }
        if (!want_re_g)
            return;

        // --- PV part. At W = 0 the apex is a root of high multiplicity m
        // (panel 0, a = 0): Pp = t^m Pr, and the poles are Pr's roots.
        int mP = 0;
        while (mP < static_cast<int>(Pp.size()) && Pp[mP] == 0.0)
            ++mP;
        if (mP == static_cast<int>(Pp.size()))
            return; // P identically 0
        const C* zr = z;
        int nr = n;
        RootCache reduced;
        if (mP > 0) {
            const Poly Pr(Pp.begin() + mP, Pp.end());
            nr = roots_of(Pr, reduced);
            zr = reduced.z;
        }
        thread_local std::vector<char> infinite;
        infinite.assign(K, 0);
        if (mP > 0) {
            // N_{p,e} = (h t)^{2 + p} adj_e(h t): finite iff its order in
            // t (that in rho, a = 0) is at least m
            std::array<CPoly, 9> Bs, A0s;
            adjugate_parts(*pn.comps, invariants(*pn.comps), Bs, A0s);
            for (int e = 0; e < 9; ++e) {
                const CPoly &Be = Bs[e], &Ae = A0s[e];
                CPoly ae(std::max(Be.size(), Ae.size()), 0.0);
                for (std::size_t i = 0; i < Be.size(); ++i)
                    ae[i] += W * Be[i];
                for (std::size_t i = 0; i < Ae.size(); ++i)
                    ae[i] += Ae[i];
                if (e % 4 == 0)
                    ae[0] += W * W;
                int ord = 0;
                while (ord < static_cast<int>(ae.size()) &&
                       ae[ord] == 0.0)
                    ++ord;
                if (ord == static_cast<int>(ae.size()))
                    continue; // identically 0
                for (int p = 0; p <= A; ++p)
                    if (2 + p + ord < mP) {
                        infinite[9 * p + e] = 1;
                        const double s = ae[ord].real() / Pp[mP];
                        const double inf =
                            std::numeric_limits<double>::infinity();
                        for (std::size_t r = 0; r < kappa.size(); ++r)
                            mp[r * K + 9 * p + e] +=
                                s > 0.0 ? inf : -inf;
                    }
            }
        }
        C zz[MAX_P_DEGREE];
        std::copy(zr, zr + nr, zz);
        for (int i = 0; i < nr;
             ++i) // separate exactly coincident roots
            for (int j = 0; j < i; ++j)
                if (std::abs(zz[i] - zz[j]) <
                    1e-12 * (1.0 + std::abs(zz[i]))) {
                    const C d = 1e-8 * (1.0 + std::abs(zz[i]));
                    zz[i] += d;
                    zz[j] -= d;
                }
        int near[MAX_P_DEGREE], n_near = 0;
        thread_local std::vector<C> res;
        res.clear();
        for (int i = 0; i < nr; ++i) {
            if (!near_unit_interval(zz[i]))
                continue;
            // P'(z_i) = z_i^m Pr'(z_i)
            C prod = accurate_derivative(
                Pp.data() + mP, static_cast<int>(Pp.size()) - 1 - mP,
                zz[i]);
            for (int k = 0; k < mP; ++k)
                prod *= zz[i];
            if (std::abs(prod) < 1e-300)
                prod = 1e-300;
            pn.adjugate(W, zz[i], adj);
            C pw[16];
            powers(C(a) + h * zz[i], pw);
            for (int p = 0; p <= A; ++p)
                for (int k = 0; k < 9; ++k)
                    res.push_back(pw[p] * adj[k] / prod);
            near[n_near++] = i;
        }
        // the smooth remainder at the Gauss nodes (PhaseLine's). (Not
        // reduced to its Hermitian part: the separated roots of a cluster
        // at the apex need not stay conjugate pairs.)
        const line::GaussRule01& g16r = line::gauss_rule01(4);
        const MomentPanel::Nodes& g16 = pn.gauss16();
        thread_local std::vector<C> f;
        f.resize(16 * static_cast<std::size_t>(K));
        for (int j = 0; j < 16; ++j) {
            const double t = g16r.x[j], rho = a + h * t;
            const auto& c = g16.c[j];
            const double P = ((W - c[0]) * W + c[1]) * W - c[2];
            adjugate_at(W, g16.B[j].data(), g16.A0[j].data(), adj);
            double pw[16];
            powers(rho, pw);
            C* fj = f.data() + j * K;
            for (int p = 0; p <= A; ++p)
                for (int k = 0; k < 9; ++k)
                    fj[9 * p + k] = pw[p] * adj[k] / P;
            for (int q = 0; q < n_near; ++q) {
                const C inv = 1.0 / (t - zz[near[q]]);
                const C* rq = res.data() + q * K;
                for (int k = 0; k < K; ++k)
                    fj[k] -= rq[k] * inv;
            }
        }
        // per R: the poles against the phase in closed form, plus the
        // remainder with the phase
        C J[MAX_P_DEGREE];
        for (std::size_t r = 0; r < kappa.size(); ++r) {
            const double kh = kappa[r] * h;
            const PhaseLine line(0.0, 1.0, kh);
            for (int q = 0; q < n_near; ++q)
                J[q] = line.J1(zz[near[q]]);
            C* out = mp + r * K;
            const C start = h * std::polar(1.0, kappa[r] * a);
            C acc[9 * 16];
            for (int k = 0; k < K; ++k)
                acc[k] = 0.0;
            const C* ex = line.node_phases();
            const double* w = line.weights();
            for (int j = 0; j < 16; ++j) {
                const C e = w[j] * ex[j];
                const C* fj = f.data() + j * K;
                for (int k = 0; k < K; ++k)
                    acc[k] += e * fj[k];
            }
            for (int q = 0; q < n_near; ++q) {
                const C* rq = res.data() + q * K;
                for (int k = 0; k < K; ++k)
                    acc[k] += rq[k] * J[q];
            }
            for (int k = 0; k < K; ++k)
                if (!infinite[k])
                    out[k] += start * acc[k];
        }
    }
};

// A ray's radial moments m [(r (A + 1) + p) 9 + e] times its weight and
// d^beta, into out[((r n_mon + b) 9 + e) n_W + w].
void spread_ray(const Ray& ray,
                const std::vector<std::array<int, 3>>& mons, int A,
                std::size_t n_R, const std::vector<C>& m,
                std::size_t n_W, std::size_t w, C* out)
{
    const std::size_t n_mon = mons.size();
    for (std::size_t b = 0; b < n_mon; ++b) {
        const auto& e = mons[b];
        double db = ray.weight;
        for (int ax = 0; ax < 3; ++ax)
            for (int k = 0; k < e[ax]; ++k)
                db *= ray.dir[ax];
        const int p = e[0] + e[1] + e[2];
        for (std::size_t r = 0; r < n_R; ++r) {
            const C* src = m.data() + (r * (A + 1) + p) * 9;
            C* dst = out + ((r * n_mon + b) * 9) * n_W + w;
            for (int k = 0; k < 9; ++k)
                dst[k * n_W] += db * src[k];
        }
    }
}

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
#ifdef _OPENMP
    const int nthreads =
        num_threads > 0 ? num_threads : omp_get_max_threads();
#else
    const int nthreads = 1;
    (void)num_threads;
#endif
    auto thread = [] {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
    };
    const auto mons = gamma_moment_monomials(degree);
    const std::size_t n_R = theta.size(), n_mon = mons.size(),
                      nW = static_cast<std::size_t>(n_W);
    const std::size_t size = n_R * n_mon * 9 * nW;
    const int K = 9 * (degree + 1);
    pv.assign(size, 0.0);
    delta.assign(size, 0.0);
    const int n_pyr = 3 * n_cubes;
    line::Lap turning_lap(true);
    const auto turning = pyramid_turning(model, cube_signs, n_cubes);
    const auto folds =
        pyramid_folds(model, cube_signs, n_cubes, nthreads);
    if (stats)
        turning_lap.to(&stats->seconds_breakpoints);
    std::vector<GammaScanStats> t_stats(nthreads);
    long long rays = 0;

    // per-thread outputs (both steps)
    std::vector<std::vector<C>> t_pv(nthreads), t_delta(nthreads);
    auto outputs = [&](int tid) {
        if (t_pv[tid].empty()) {
            t_pv[tid].assign(size, 0.0);
            t_delta[tid].assign(size, 0.0);
        }
    };

    // 1. per energy and pyramid, the pyramids with breakpoints (one task
    //    each: a single energy inside the model's range keeps every thread
    //    busy); the plain ones are left to 2.
    std::vector<unsigned char> plain(nW * n_pyr);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
#endif
    for (int task = 0; task < n_W * n_pyr; ++task) {
        const int w = task / n_pyr, p = task % n_pyr;
        const int tid = thread();
        GammaScanStats& st = t_stats[tid];
        std::vector<C> md(n_R * K), mp(n_R * K);
        std::vector<Ray> list;
        plain[task] = pyramid_rays(model, cube_signs + 3 * (p / 3),
                                   p % 3, turning[p], folds[p].get(),
                                   W_query[w], st, true, list);
        if (!list.empty())
            outputs(tid);
        // the panels' roots warm-started from the previous (neighbouring)
        // ray of the pyramid, as in scan_gamma_cubes
        std::vector<RootCache> caches(edges.size());
        for (const Ray& r : list) {
            line::Lap lap(true);
            MomentRay mr(model, r, edges, degree, theta, false);
            lap.to(&st.seconds_ray_setup);
            std::fill(md.begin(), md.end(), C(0.0));
            std::fill(mp.begin(), mp.end(), C(0.0));
            std::swap(mr.caches, caches);
            mr.add(W_query[w], want_re_g, st, md.data(), mp.data());
            std::swap(mr.caches, caches);
            spread_ray(r, mons, degree, n_R, md, nW, w,
                       t_delta[tid].data());
            spread_ray(r, mons, degree, n_R, mp, nW, w,
                       t_pv[tid].data());
            ++rays;
        }
    }

    // 2. the plain energies ray by ray
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
#endif
    for (int task = 0; task < n_pyr * 36; ++task) {
        const int p = task / 36;
        const int tid = thread();
        GammaScanStats& st = t_stats[tid];
        outputs(tid);
        line::Lap lap(true);
        const Ray r =
            fixed_ray_dir(cube_signs + 3 * (p / 3), p % 3, task % 36);
        MomentRay mr(model, r, edges, degree, theta, far_rule);
        lap.to(&st.seconds_ray_setup);
        std::vector<C> md(n_R * K), mp(n_R * K);
        for (int w = 0; w < n_W; ++w) {
            if (!plain[w * n_pyr + p])
                continue;
            std::fill(md.begin(), md.end(), C(0.0));
            std::fill(mp.begin(), mp.end(), C(0.0));
            mr.add(W_query[w], want_re_g, st, md.data(), mp.data());
            spread_ray(r, mons, degree, n_R, md, nW, w,
                       t_delta[tid].data());
            spread_ray(r, mons, degree, n_R, mp, nW, w,
                       t_pv[tid].data());
            ++rays;
        }
    }
    for (int t = 0; t < nthreads; ++t)
        if (!t_pv[t].empty())
            for (std::size_t i = 0; i < size; ++i) {
                pv[i] += t_pv[t][i];
                delta[i] += t_delta[t][i];
            }
    if (stats) {
        stats->n_rays += rays;
        for (const GammaScanStats& s : t_stats) {
            stats->n_panels += s.n_panels;
            stats->seconds_breakpoints += s.seconds_breakpoints;
            stats->seconds_ray_setup += s.seconds_ray_setup;
            stats->seconds_panel_roots += s.seconds_panel_roots;
            stats->seconds_panel_rest += s.seconds_panel_rest;
            stats->n_far_panels += s.n_far_panels;
            stats->seconds_far_panels += s.seconds_far_panels;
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
#ifdef _OPENMP
    const int nthreads =
        num_threads > 0 ? num_threads : omp_get_max_threads();
#else
    const int nthreads = 1;
    (void)num_threads;
#endif
    const int n_pyr = 3 * n_cubes;
    line::Lap turning_lap(true);
    const auto turning = pyramid_turning(model, cube_signs, n_cubes);
    const auto folds =
        pyramid_folds(model, cube_signs, n_cubes, nthreads);
    if (stats)
        turning_lap.to(&stats->seconds_breakpoints);
    auto thread = [] {
#ifdef _OPENMP
        return omp_get_thread_num();
#else
        return 0;
#endif
    };
    long long rays = 0;
    std::vector<GammaScanStats> t_stats(nthreads);
    const std::size_t nw = static_cast<std::size_t>(n_W);
    std::fill(N_out, N_out + nw, 0.0);
    std::fill(ReG_out, ReG_out + nw, 0.0);
    std::fill(dos_out, dos_out + nw, 0.0);
    // Every task writes its own slots, summed afterwards in a fixed order:
    // the results do not depend on the threads or the schedule.

    // 1. per energy and pyramid (one task each: a single energy inside the
    //    model's range keeps every thread busy), the breakpoints; pyramids
    //    with some are integrated here, the others (plain) are left to 2.
    std::vector<unsigned char> plain(nw * n_pyr);
    std::vector<double> slot1(3 * nw * n_pyr, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
#endif
    for (int task = 0; task < n_W * n_pyr; ++task) {
        const int w = task / n_pyr, p = task % n_pyr;
        // the panels' roots warm-started from the previous (neighbouring)
        // ray of the pyramid
        std::vector<RootCache> caches(edges.size());
        double* s = slot1.data() + 3 * static_cast<std::size_t>(task);
        long long n_rays = 0;
        plain[task] = pyramid_contribution(
            model, cube_signs + 3 * (p / 3), p % 3, turning[p],
            folds[p].get(), W_query[w], edges, caches, s[0], s[1], s[2],
            n_rays, t_stats[thread()], true, want_re_g);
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
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)       \
    reduction(+ : rays)
#endif
        for (int task = 0; task < n_tasks; ++task) {
            const int p = task / 36, ray = task % 36;
            GammaScanStats& st = t_stats[thread()];
            double* s =
                slot2.data() + 3 * static_cast<std::size_t>(task) * bw;
            for (int i = 0; i < bw; ++i) {
                const int w = w0 + i;
                if (!plain[static_cast<std::size_t>(w) * n_pyr + p])
                    continue;
                if (!fixed[task]) {
                    line::Lap lap(true);
                    fixed[task].emplace(
                        fixed_ray(model, cube_signs + 3 * (p / 3),
                                  p % 3, ray, edges, far_rule));
                    lap.to(&st.seconds_ray_setup);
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
            stats->seconds_breakpoints += s.seconds_breakpoints;
            stats->seconds_ray_setup += s.seconds_ray_setup;
            stats->seconds_panel_roots += s.seconds_panel_roots;
            stats->seconds_panel_rest += s.seconds_panel_rest;
            stats->n_far_panels += s.n_far_panels;
            stats->seconds_far_panels += s.seconds_far_panels;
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
    for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
        const double a = edges[k], h = edges[k + 1] - a;
        const Poly Pp = affine_substitute(P, a, h);
        const int n = roots_of(Pp, caches[k]);
        for (int i = 0; i < n; ++i) {
            const C z = caches[k].z[i];
            if (!(line::is_real(z) && z.real() >= -line::INTERVAL_EPS &&
                  z.real() <= 1.0 + line::INTERVAL_EPS))
                continue;
            const double t = std::clamp(z.real(), 0.0, 1.0);
            double dPt = 0.0;
            for (int d = static_cast<int>(Pp.size()) - 1; d >= 1; --d)
                dPt = dPt * t + d * Pp[d];
            if (!(std::abs(dPt) > 1e-300))
                continue;
            const double rho = a + h * t;
            const double weight = ray.weight * h * rho * rho *
                                  std::abs(eval_real(PW, rho)) /
                                  std::abs(dPt);
            const double y[3] = {rho * ray.dir[0], rho * ray.dir[1],
                                 rho * ray.dir[2]};
            double value[BLOCK3_COMPONENTS], grad[3][BLOCK3_COMPONENTS];
            model_value_gradient(m, y, value, grad);
            std::array<double, BLOCK3_COMPONENTS> v0;
            std::copy(value, value + BLOCK3_COMPONENTS, v0.begin());
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> eig(
                block_matrix(v0));
            int sheet = 0;
            for (int b = 1; b < 3; ++b)
                if (std::abs(eig.eigenvalues()[b] - W) <
                    std::abs(eig.eigenvalues()[sheet] - W))
                    sheet = b;
            const Eigen::Vector3cd v = eig.eigenvectors().col(sheet);
            double g[3];
            for (int x = 0; x < 3; ++x) {
                std::array<double, BLOCK3_COMPONENTS> gx;
                std::copy(grad[x], grad[x] + BLOCK3_COMPONENTS,
                          gx.begin());
                g[x] =
                    (v.adjoint() * block_matrix(gx) * v).real()(0, 0);
            }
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
#ifdef _OPENMP
    const int nthreads =
        num_threads > 0 ? num_threads : omp_get_max_threads();
#else
    const int nthreads = 1;
    (void)num_threads;
#endif
    const int n_pyr = 3 * n_cubes;
    const auto turning = pyramid_turning(model, cube_signs, n_cubes);
    const auto folds =
        pyramid_folds(model, cube_signs, n_cubes, nthreads);
    const std::size_t nw = static_cast<std::size_t>(n_W);
    std::fill(tensor_out, tensor_out + 6 * nw, 0.0);
    std::fill(dos_out, dos_out + nw, 0.0);
    // per energy and pyramid, one task with its own slots (the tensor and
    // the DOS), summed afterwards in pyramid order
    std::vector<double> slot(7 * nw * n_pyr, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
#endif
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
