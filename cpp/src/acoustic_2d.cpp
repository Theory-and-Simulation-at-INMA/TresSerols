#include "acoustic_2d.hpp"

#include "line_tools.hpp"
#include "phase_line.hpp"
#include "poly_roots.hpp"
#include "sectors_2d.hpp"

#include <Eigen/Dense>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace tres_serols::acoustic2d
{

namespace
{

Index wrap(Index i, Index n)
{
    return ((i % n) + n) % n;
}

// The terms x1^p x2^q of total degree lo ... hi (every other degree if
// `even`), by degree and, within a degree, by decreasing p.
std::vector<Term> terms(int lo, int hi, bool even)
{
    std::vector<Term> out;
    for (int d = lo; d <= hi; d += even ? 2 : 1)
        for (int p = d; p >= 0; --p)
            out.push_back({p, d - p});
    return out;
}

double term_value(const Term& t, double x1, double x2)
{
    return std::pow(x1, t.p) * std::pow(x2, t.q);
}

// d/dx_a of the term
double term_gradient(const Term& t, double x1, double x2, int a)
{
    if (a == 0)
        return t.p > 0 ? t.p * std::pow(x1, t.p - 1) * std::pow(x2, t.q)
                       : 0.0;
    return t.q > 0 ? t.q * std::pow(x1, t.p) * std::pow(x2, t.q - 1)
                   : 0.0;
}

// elementary symmetric polynomials e_0 ... e_K of w
std::vector<double> symmetric(const std::vector<double>& w)
{
    std::vector<double> e(w.size() + 1, 0.0);
    e[0] = 1.0;
    for (std::size_t i = 0; i < w.size(); ++i)
        for (std::size_t k = i + 1; k >= 1; --k)
            e[k] += w[i] * e[k - 1];
    return e;
}

// --- complex polynomials ---------------------------------------------

phase_moments::CPoly mul(const phase_moments::CPoly& a,
                         const phase_moments::CPoly& b)
{
    if (a.empty() || b.empty())
        return {};
    phase_moments::CPoly out(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
            out[i + j] += a[i] * b[j];
    return out;
}

phase_moments::CPoly add(const phase_moments::CPoly& a,
                         const phase_moments::CPoly& b, double s = 1.0)
{
    phase_moments::CPoly out(std::max(a.size(), b.size()), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
        out[i] += a[i];
    for (std::size_t i = 0; i < b.size(); ++i)
        out[i] += s * b[i];
    return out;
}

using PolyMatrix =
    std::vector<phase_moments::CPoly>; // K x K, row-major

// The determinant of the K x K polynomial matrix (rows and columns as
// listed), by expansion along the first listed row.
phase_moments::CPoly det(const PolyMatrix& A, Index K,
                         const std::vector<Index>& rows,
                         const std::vector<Index>& cols)
{
    if (rows.size() == 1)
        return A[rows[0] * K + cols[0]];
    phase_moments::CPoly out;
    std::vector<Index> sub_rows(rows.begin() + 1, rows.end());
    for (std::size_t c = 0; c < cols.size(); ++c) {
        std::vector<Index> sub_cols;
        for (std::size_t k = 0; k < cols.size(); ++k)
            if (k != c)
                sub_cols.push_back(cols[k]);
        const phase_moments::CPoly minor =
            det(A, K, sub_rows, sub_cols);
        out = add(out, mul(A[rows[0] * K + cols[c]], minor),
                  c % 2 == 0 ? 1.0 : -1.0);
    }
    return out;
}

std::vector<Index> range(Index K)
{
    std::vector<Index> out(K);
    for (Index i = 0; i < K; ++i)
        out[i] = i;
    return out;
}

// adj(A)_ij = (-1)^(i + j) det(A without row j and column i)
PolyMatrix adjugate(const PolyMatrix& A, Index K)
{
    PolyMatrix out(K * K);
    if (K == 1) {
        out[0] = {1.0};
        return out;
    }
    for (Index i = 0; i < K; ++i)
        for (Index j = 0; j < K; ++j) {
            std::vector<Index> rows, cols;
            for (Index k = 0; k < K; ++k) {
                if (k != j)
                    rows.push_back(k);
                if (k != i)
                    cols.push_back(k);
            }
            const phase_moments::CPoly m = det(A, K, rows, cols);
            out[i * K + j] = (i + j) % 2 == 0 ? m : add({}, m, -1.0);
        }
    return out;
}

std::vector<double> real_part(const phase_moments::CPoly& p)
{
    std::vector<double> out(p.size());
    for (std::size_t i = 0; i < p.size(); ++i)
        out[i] = p[i].real();
    while (out.size() > 1 && out.back() == 0.0)
        out.pop_back();
    return out;
}

// W - H as a polynomial matrix in s, H = sum over terms of coef * s^power
// (power: the term's power of s along the ray or the side)
PolyMatrix shifted(
    const Model& mo, double W,
    const std::vector<std::pair<int, double>>& power_scale)
{
    const Index K = mo.K();
    PolyMatrix A(K * K);
    for (std::size_t t = 0; t < mo.h_terms.size(); ++t) {
        const auto [pw, sc] = power_scale[t];
        for (Index i = 0; i < K; ++i)
            for (Index j = 0; j < K; ++j) {
                phase_moments::CPoly& a = A[i * K + j];
                if (Index(a.size()) <= pw)
                    a.resize(pw + 1, 0.0);
                a[pw] -= sc * mo.h_coef[t](i, j);
            }
    }
    for (Index i = 0; i < K; ++i) {
        phase_moments::CPoly& a = A[i * K + i];
        if (a.empty())
            a.resize(1, 0.0);
        a[0] += W;
    }
    return A;
}

// P (and P_W) of the invariants with e_k given as polynomials in s
void invariant_P(const std::vector<std::vector<double>>& e, Index K,
                 double W, std::vector<double>& P,
                 std::vector<double>& PW)
{
    std::size_t len = 1;
    for (const auto& ek : e)
        len = std::max(len, ek.size());
    P.assign(len, 0.0);
    PW.assign(len, 0.0);
    P[0] = std::pow(W, double(K));
    PW[0] = double(K) * std::pow(W, double(K - 1));
    for (Index k = 1; k <= K; ++k) {
        const double sg = k % 2 == 0 ? 1.0 : -1.0;
        const double wp = std::pow(W, double(K - k));
        const double wpd =
            k < K ? double(K - k) * std::pow(W, double(K - k - 1))
                  : 0.0;
        for (std::size_t i = 0; i < e[k - 1].size(); ++i) {
            P[i] += sg * wp * e[k - 1][i];
            PW[i] += sg * wpd * e[k - 1][i];
        }
    }
}

// minimum-norm least squares (singular values below eps max(m, n) s_max
// treated as zero)
Eigen::VectorXd solve(const Eigen::MatrixXd& A,
                      const Eigen::VectorXd& b)
{
    Eigen::BDCSVD<Eigen::MatrixXd,
                  Eigen::ComputeThinU | Eigen::ComputeThinV>
        svd(A);
    svd.setThreshold(std::numeric_limits<double>::epsilon() *
                     double(std::max(A.rows(), A.cols())));
    return svd.solve(b);
}

// --- integration -----------------------------------------------------

constexpr double TOL = 1e-7;
constexpr int MAX_REFINE = 10;

// e_1 ... e_K (e[0] = 1) of the model at x and their gradients de[a][k]:
// for the block, from H and dH/dx_a (the invariants are polynomials in H's
// entries, so their derivatives follow by the product rule); for the
// invariants, from the fitted polynomials.
void invariants_gradient(const Model& mo, double x1, double x2,
                         std::array<double, 4>& e,
                         std::array<std::array<double, 4>, 2>& de)
{
    const Index K = mo.K();
    e.fill(0.0);
    e[0] = 1.0;
    for (auto& d : de)
        d.fill(0.0);
    if (mo.kind != Model::Kind::block) {
        for (Index k = 1; k <= K; ++k)
            for (std::size_t i = 0; i < mo.e_terms[k - 1].size(); ++i) {
                const Term& t = mo.e_terms[k - 1][i];
                const double c = mo.e_coef[k - 1][i];
                e[k] += c * term_value(t, x1, x2);
                for (int a = 0; a < 2; ++a)
                    de[a][k] += c * term_gradient(t, x1, x2, a);
            }
        return;
    }
    Eigen::Matrix3cd H = Eigen::Matrix3cd::Zero();
    std::array<Eigen::Matrix3cd, 2> dH{Eigen::Matrix3cd::Zero(),
                                       Eigen::Matrix3cd::Zero()};
    for (std::size_t k = 0; k < mo.h_terms.size(); ++k) {
        const double v = term_value(mo.h_terms[k], x1, x2);
        const double g[2] = {term_gradient(mo.h_terms[k], x1, x2, 0),
                             term_gradient(mo.h_terms[k], x1, x2, 1)};
        for (Index i = 0; i < K; ++i)
            for (Index j = 0; j < K; ++j) {
                H(i, j) += v * mo.h_coef[k](i, j);
                for (int a = 0; a < 2; ++a)
                    dH[a](i, j) += g[a] * mo.h_coef[k](i, j);
            }
    }
    // e1 = Tr H, e2 = the principal 2 x 2 minors, e3 = det H
    auto det3 = [](const Eigen::Matrix3cd& A) {
        return (A(0, 0) * (A(1, 1) * A(2, 2) - A(1, 2) * A(2, 1)) -
                A(0, 1) * (A(1, 0) * A(2, 2) - A(1, 2) * A(2, 0)) +
                A(0, 2) * (A(1, 0) * A(2, 1) - A(1, 1) * A(2, 0)))
            .real();
    };
    for (Index i = 0; i < K; ++i)
        e[1] += H(i, i).real();
    for (Index i = 0; i < K; ++i)
        for (Index j = i + 1; j < K; ++j)
            e[2] += (H(i, i) * H(j, j) - H(i, j) * H(j, i)).real();
    if (K == 3)
        e[3] = det3(H);
    for (int a = 0; a < 2; ++a) {
        const Eigen::Matrix3cd& D = dH[a];
        for (Index i = 0; i < K; ++i)
            de[a][1] += D(i, i).real();
        for (Index i = 0; i < K; ++i)
            for (Index j = i + 1; j < K; ++j)
                de[a][2] += (D(i, i) * H(j, j) + H(i, i) * D(j, j) -
                             D(i, j) * H(j, i) - H(i, j) * D(j, i))
                                .real();
        if (K == 3)
            for (int c = 0; c < 3; ++c) { // det with column c from dH
                Eigen::Matrix3cd A = H;
                A.col(c) = D.col(c);
                de[a][3] += det3(A);
            }
    }
}

// The gradient (in x) of the band at energy W at x: from det(W - H(x)) = 0,
// dW/dx = -dP/dx / P_W.
std::array<double, 2> band_gradient(const Model& mo, double x1,
                                    double x2, double W)
{
    std::array<double, 4> e;
    std::array<std::array<double, 4>, 2> de;
    invariants_gradient(mo, x1, x2, e, de);
    const Index K = mo.K();
    // P = sum_k (-1)^k e_k W^(K - k)
    double PW = 0.0;
    for (Index k = 0; k < K; ++k)
        PW += (k % 2 ? -1.0 : 1.0) * e[k] * double(K - k) *
              std::pow(W, double(K - k - 1));
    std::array<double, 2> out{0.0, 0.0};
    if (PW == 0.0)
        return out;
    for (int a = 0; a < 2; ++a) {
        double dP = 0.0;
        for (Index k = 1; k <= K; ++k)
            dP += (k % 2 ? -1.0 : 1.0) * de[a][k] *
                  std::pow(W, double(K - k));
        out[a] = -dP / PW;
    }
    return out;
}

// A ray's N (sigma-weighted length below W, counted over the bands), g
// and PV int sigma Tr (W - H)^-1 dsigma, sigma in [0, 1]; with
// want_velocity the tensor of the bands' gradients in u at the points of g.
Sums ray(const Model& mo, double d1, double d2, double W,
         bool want_re_g, bool want_velocity = false)
{
    const RayPolys rp = ray_polys(mo, d1, d2, W, false);
    const phase_moments::BlockRoots roots(rp.P);
    const std::vector<double> cross =
        phase_moments::crossings(roots, 0.0, 1.0);
    Sums s;
    double a = 0.0;
    for (std::size_t k = 0; k <= cross.size(); ++k) {
        const double b = k < cross.size() ? cross[k] : 1.0;
        if (b > a) {
            const double mid = 0.5 * (a + b);
            int count = 0;
            for (double l : eigenvalues(mo, mid * d1, mid * d2))
                count += l < W;
            s.n += count * 0.5 * (b * b - a * a);
        }
        a = b;
    }
    for (double c : cross) {
        const double dP = roots.derivative(c);
        if (!(std::abs(dP) > std::numeric_limits<double>::min()))
            continue;
        const double weight =
            c * std::abs(phase_moments::eval_real(rp.PW, c)) /
            std::abs(dP);
        s.g += weight;
        if (want_velocity) {
            const std::array<double, 2> gx =
                band_gradient(mo, c * d1, c * d2, W);
            const double gu[2] = {gx[0] / mo.u_max[0],
                                  gx[1] / mo.u_max[1]};
            s.t[0] += weight * gu[0] * gu[0];
            s.t[1] += weight * gu[1] * gu[1];
            s.t[2] += weight * gu[0] * gu[1];
        }
    }
    if (want_re_g) {
        phase_moments::CPoly num(rp.PW.size() + 1, 0.0);
        for (std::size_t i = 0; i < rp.PW.size(); ++i)
            num[i + 1] = rp.PW[i];
        std::vector<std::complex<double>> dd, vv;
        phase_moments::block_moments(roots, {num}, rp.PW,
                                     PhaseLine(0.0, 1.0, 0.0), true, dd,
                                     vv);
        s.re = vv[0].real();
    }
    return s;
}

Sums sum(const Sums& a, const Sums& b)
{
    Sums s{a.n + b.n, a.g + b.g, a.re + b.re};
    for (int k = 0; k < 3; ++k)
        s.t[k] = a.t[k] + b.t[k];
    return s;
}

// the rays across the interval by patch_2d::transverse_rule (graded toward
// a turning point of the isocontour just beyond an end)
Sums across(const Model& mo, int side, const patch_2d::Interval& iv,
            double W, bool want_re_g, bool want_velocity = false)
{
    Sums s;
    double xs[patch_2d::MAX_TRANSVERSE_NODES],
        ws[patch_2d::MAX_TRANSVERSE_NODES];
    const int nq = patch_2d::transverse_rule(iv, xs, ws);
    for (int i = 0; i < nq; ++i) {
        const double x = xs[i], w = ws[i];
        for (double eps : {1.0, -1.0}) {
            const Sums r = side == 0 ? ray(mo, eps, eps * x, W,
                                           want_re_g, want_velocity)
                                     : ray(mo, eps * x, eps, W,
                                           want_re_g, want_velocity);
            s.n += w * r.n;
            s.g += w * r.g;
            s.re += w * r.re;
            for (int k = 0; k < 3; ++k)
                s.t[k] += w * r.t[k];
        }
    }
    return s;
}

// The final intervals are appended to `intervals` if given. (Refined by
// N, g and Re G only: the velocity tensor rides on the points of g. The
// halves keep the interval's turning points at its own ends.)
Sums across_adaptive(const Model& mo, int side,
                     const patch_2d::Interval& iv, double W,
                     bool want_re_g, const Sums& whole, int depth,
                     std::vector<patch_2d::Interval>* intervals,
                     bool want_velocity = false)
{
    const double tm = 0.5 * (iv.t0 + iv.t1);
    const patch_2d::Interval lo{iv.t0, tm, iv.below},
        hi{tm, iv.t1, patch_2d::Interval{}.below, iv.above};
    const Sums l = across(mo, side, lo, W, want_re_g, want_velocity),
               r = across(mo, side, hi, W, want_re_g, want_velocity);
    const Sums s = sum(l, r);
    auto close = [](double a, double b) {
        return std::abs(a - b) <=
               TOL * std::max(std::abs(a), std::abs(b));
    };
    if (depth <= 0 || (close(s.n, whole.n) && close(s.g, whole.g) &&
                       (!want_re_g || close(s.re, whole.re)))) {
        if (intervals) {
            intervals->push_back(lo);
            intervals->push_back(hi);
        }
        return s;
    }
    const Sums a = across_adaptive(mo, side, lo, W, want_re_g, l,
                                   depth - 1, intervals, want_velocity),
               b = across_adaptive(mo, side, hi, W, want_re_g, r,
                                   depth - 1, intervals, want_velocity);
    return sum(a, b);
}

// P(sigma) = det(W - H) along the side's ray at t (x = sigma (1, t) or
// sigma (t, 1)), padded with zeros to n coefficients
std::vector<double> side_ray(const Model& mo, int side, double t,
                             double W, std::size_t n)
{
    std::vector<double> P = side == 0
                                ? ray_polys(mo, 1.0, t, W, false).P
                                : ray_polys(mo, t, 1.0, W, false).P;
    P.resize(std::max(n, P.size()), 0.0);
    return P;
}

// The window's integrals on one side, and its final intervals in t: cut
// at the window's corners and where the isocontour meets the side, each
// with how far beyond its ends the isocontour turns, i.e. reaches dP/dsigma
// = 0 along the rays (patch_2d::ray_turning_point, the coefficients'
// t-derivatives by central differences): at a side crossing the ray's
// root is its end, sigma = 1; at a corner, its roots in [0, 1].
Sums side_integrals(const Model& mo, int side, double W, bool want_re_g,
                    std::vector<patch_2d::Interval>* intervals,
                    bool want_velocity = false)
{
    std::vector<double> cuts{-1.0, 1.0};
    const std::vector<double> sp = side_poly(mo, side, W);
    if (sp.size() > 1) {
        std::vector<std::complex<double>> z(sp.size());
        const int nz =
            poly_roots(sp.data(), int(sp.size()) - 1, z.data());
        for (int k = 0; k < nz; ++k)
            if (std::abs(z[k].imag()) < 1e-9 &&
                std::abs(z[k].real()) < 1.0)
                cuts.push_back(z[k].real());
    }
    std::sort(cuts.begin(), cuts.end());
    const double inf = std::numeric_limits<double>::infinity(),
                 dt = 1e-5;
    std::vector<double> below(cuts.size(), inf),
        above(cuts.size(), inf);
    for (std::size_t k = 0; k < cuts.size(); ++k) {
        const double t = cuts[k];
        std::vector<double> P = side_ray(mo, side, t, W, 0);
        const std::vector<double> Pp = side_ray(mo, side, t + dt, W,
                                                P.size()),
                                  Pm = side_ray(mo, side, t - dt, W,
                                                P.size());
        P.resize(Pp.size(), 0.0);
        std::vector<double> dP(P.size());
        for (std::size_t j = 0; j < P.size(); ++j)
            dP[j] = (Pp[j] - Pm[j]) / (2.0 * dt);
        const int n = int(P.size());
        if (std::abs(t) < 1.0) {
            patch_2d::ray_turning_point(P.data(), dP.data(), n, 1.0,
                                        below[k], above[k]);
            continue;
        }
        if (n < 2)
            continue;
        std::vector<std::complex<double>> z(P.size());
        const int nz = poly_roots(P.data(), n - 1, z.data());
        for (int r = 0; r < nz; ++r)
            if (std::abs(z[r].imag()) < 1e-9 && z[r].real() >= 0.0 &&
                z[r].real() <= 1.0)
                patch_2d::ray_turning_point(P.data(), dP.data(), n,
                                            z[r].real(), below[k],
                                            above[k]);
    }
    Sums out;
    for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
        const patch_2d::Interval iv{cuts[k], cuts[k + 1], below[k],
                                    above[k + 1]};
        if (iv.t1 - iv.t0 <= 1e-14)
            continue;
        const Sums s = across_adaptive(
            mo, side, iv, W, want_re_g,
            across(mo, side, iv, W, want_re_g, want_velocity),
            MAX_REFINE, intervals, want_velocity);
        out = sum(out, s);
    }
    return out;
}

} // namespace

std::vector<patch_2d::Interval> intervals(const Model& mo, int side,
                                          double W, bool want_re_g)
{
    std::vector<patch_2d::Interval> out;
    side_integrals(mo, side, W, want_re_g, &out);
    return out;
}

// --- the models ------------------------------------------------------

Model fit_invariants(const BandGrid2D& bands,
                     const std::vector<Index>& acoustic, Index g0,
                     Index g1, Index m, const std::set<Index>& flexural,
                     bool discriminant)
{
    const Index na = bands.n_a(), nb = bands.n_b(),
                K = Index(acoustic.size());
    Model mo;
    mo.kind = Model::Kind::invariants;
    mo.bands = acoustic;
    mo.g0 = g0;
    mo.g1 = g1;
    mo.radius = m;
    mo.u_max = {double(m) / double(na), double(m) / double(nb)};
    // the bands' orders at Gamma (q^2, or q^4 if flexural): e_k starts at
    // the sum of the k lowest
    std::vector<int> order;
    for (Index b : acoustic)
        order.push_back(flexural.count(b) ? 4 : 2);
    std::sort(order.begin(), order.end());
    // per e_k, as many even degrees above the lowest as the data determine
    // (at most 3, with at most 0.8 times as many coefficients as equations:
    // a value and a gradient per pair of nodes +-x)
    const Index n_equations = 3 * ((2 * m + 1) * (2 * m + 1) - 1) / 2;
    auto extra_for = [&](int lo) {
        int extra = 0;
        for (int e = 1; e <= 3; ++e) {
            Index n_terms = 0;
            for (int d = lo; d <= lo + 2 * e; d += 2)
                n_terms += d + 1;
            if (double(n_terms) <= 0.8 * double(n_equations))
                extra = e;
        }
        return extra;
    };
    // the window's nodes, one of each pair +-x (the data symmetrized)
    struct Node
    {
        double x1, x2;
        std::vector<double> w;
        std::vector<std::array<double, 2>> dw;
    };
    std::vector<Node> nodes;
    for (Index i = 0; i <= m; ++i)
        for (Index j = -m; j <= m; ++j) {
            if (i == 0 && j <= 0)
                continue;
            Node nd{
                double(i) / double(m), double(j) / double(m), {}, {}};
            const Index pi = wrap(g0 + i, na), pj = wrap(g1 + j, nb),
                        mi = wrap(g0 - i, na), mj = wrap(g1 - j, nb);
            for (Index b : acoustic) {
                nd.w.push_back(0.5 * (bands.value(b, pi, pj) +
                                      bands.value(b, mi, mj)));
                std::array<double, 2> g;
                for (int a = 0; a < 2; ++a)
                    g[a] = 0.5 *
                           (bands.gradient(b, pi, pj, a) -
                            bands.gradient(b, mi, mj, a)) *
                           mo.u_max[a];
                nd.dw.push_back(g);
            }
            nodes.push_back(nd);
        }
    int lo = 0;
    for (Index k = 1; k <= K; ++k) {
        lo += order[k - 1];
        const int hi = lo + 2 * extra_for(lo);
        const std::vector<Term> t = terms(lo, hi, true);
        // for a pair, the discriminant rather than the product
        const bool pair_discriminant = discriminant && K == 2 && k == 2;
        Eigen::MatrixXd A(3 * nodes.size(), t.size());
        Eigen::VectorXd y(3 * nodes.size());
        for (std::size_t r = 0; r < nodes.size(); ++r) {
            const Node& nd = nodes[r];
            const double rad = std::hypot(nd.x1, nd.x2);
            // e_k and its gradient from the bands
            const std::vector<double> e = symmetric(nd.w);
            std::array<double, 2> de{0.0, 0.0};
            for (Index b = 0; b < K; ++b) {
                std::vector<double> others;
                for (Index c = 0; c < K; ++c)
                    if (c != b)
                        others.push_back(nd.w[c]);
                const double e_rest = symmetric(others)[k - 1];
                for (int a = 0; a < 2; ++a)
                    de[a] += nd.dw[b][a] * e_rest;
            }
            const double wv = std::pow(rad, -lo),
                         wg = std::pow(rad, 1 - lo);
            for (std::size_t c = 0; c < t.size(); ++c) {
                A(3 * r, c) = wv * term_value(t[c], nd.x1, nd.x2);
                for (int a = 0; a < 2; ++a)
                    A(3 * r + 1 + a, c) =
                        wg * term_gradient(t[c], nd.x1, nd.x2, a);
            }
            y[3 * r] = wv * e[k];
            for (int a = 0; a < 2; ++a)
                y[3 * r + 1 + a] = wg * de[a];
            if (pair_discriminant) {
                // instead of e2 = w0 w1: D = (w1 - w0)^2
                const double dw = nd.w[1] - nd.w[0];
                y[3 * r] = wv * dw * dw;
                for (int a = 0; a < 2; ++a)
                    y[3 * r + 1 + a] =
                        wg * 2.0 * dw * (nd.dw[1][a] - nd.dw[0][a]);
            }
        }
        const Eigen::VectorXd c = solve(A, y);
        if (pair_discriminant) {
            // e2 = (e1^2 - D) / 4, a polynomial
            std::map<std::pair<int, int>, double> e2;
            const auto& t1 = mo.e_terms[0];
            const auto& c1 = mo.e_coef[0];
            for (std::size_t a = 0; a < t1.size(); ++a)
                for (std::size_t b = 0; b < t1.size(); ++b)
                    e2[{t1[a].p + t1[b].p, t1[a].q + t1[b].q}] +=
                        0.25 * c1[a] * c1[b];
            for (std::size_t a = 0; a < t.size(); ++a)
                e2[{t[a].p, t[a].q}] -= 0.25 * c[Index(a)];
            std::vector<Term> t2;
            std::vector<double> c2;
            int top = 0;
            for (const auto& [pq, v] : e2) {
                t2.push_back({pq.first, pq.second});
                c2.push_back(v);
                top = std::max(top, pq.first + pq.second);
            }
            mo.e_terms.push_back(t2);
            mo.e_coef.push_back(c2);
            mo.degree = std::max(mo.degree, top);
            continue;
        }
        mo.e_terms.push_back(t);
        mo.e_coef.emplace_back(c.data(), c.data() + c.size());
        mo.degree = std::max(mo.degree, hi);
    }
    // the misfit of the eigenvalues
    double num = 0.0, den = 0.0;
    for (const Node& nd : nodes) {
        bool cplx = false;
        const std::vector<double> l =
            eigenvalues(mo, nd.x1, nd.x2, &cplx);
        std::vector<double> w = nd.w;
        std::sort(w.begin(), w.end());
        for (Index b = 0; b < K; ++b) {
            num += std::pow(l[b] - w[b], 2);
            den += w[b] * w[b];
        }
        if (cplx)
            num += den; // a complex pair: a misfit of order 1
    }
    mo.misfit = std::sqrt(
        num / std::max(den, std::numeric_limits<double>::min()));
    return mo;
}

Eigen::MatrixXcd frame(const PhononGrid2D& grid, const Model& mo,
                       Index di, Index dj)
{
    const Index na = grid.bands.n_a(), nb = grid.bands.n_b(),
                n = grid.bands.n_bands(), K = mo.K();
    const auto& U = *grid.eigenvectors;
    const Index i = wrap(mo.g0 + di, na), j = wrap(mo.g1 + dj, nb);
    Eigen::MatrixXcd Ua(n, K), F0(n, K);
    for (Index a = 0; a < n; ++a)
        for (Index b = 0; b < K; ++b) {
            Ua(a, b) = U(i, j, a, mo.bands[b]);
            F0(a, b) = U(mo.g0, mo.g1, a, mo.bands[b]);
        }
    const Eigen::MatrixXcd O = Ua.adjoint() * F0;
    Eigen::JacobiSVD<Eigen::MatrixXcd> svd(O, Eigen::ComputeFullU |
                                                  Eigen::ComputeFullV);
    return svd.matrixU() * svd.matrixV().adjoint();
}

namespace
{

// A node of the block model's window other than Gamma: its position x, the
// acoustic bands' block H there in Gamma's frame (S the frame), its
// derivatives from the velocity matrices (if given), and the bands' values
// and gradients.
struct BlockNode
{
    double x1, x2;
    Eigen::MatrixXcd H, S;
    std::array<Eigen::MatrixXcd, 2> dH;
    std::vector<double> w;
    std::vector<std::array<double, 2>> dw;
};

std::vector<BlockNode> block_nodes(const PhononGrid2D& grid,
                                   const Model& mo)
{
    const BandGrid2D& bands = grid.bands;
    const Index na = bands.n_a(), nb = bands.n_b(), K = mo.K(),
                m = mo.radius;
    std::vector<BlockNode> nodes;
    for (Index i = -m; i <= m; ++i)
        for (Index j = -m; j <= m; ++j) {
            if (i == 0 && j == 0)
                continue;
            BlockNode nd;
            nd.x1 = double(i) / double(m);
            nd.x2 = double(j) / double(m);
            nd.S = frame(grid, mo, i, j);
            const Index pi = wrap(mo.g0 + i, na),
                        pj = wrap(mo.g1 + j, nb);
            Eigen::VectorXd w(K);
            for (Index b = 0; b < K; ++b) {
                const Index band = mo.bands[b];
                w[b] = bands.value(band, pi, pj);
                nd.w.push_back(w[b]);
                nd.dw.push_back(
                    {bands.gradient(band, pi, pj, 0) * mo.u_max[0],
                     bands.gradient(band, pi, pj, 1) * mo.u_max[1]});
            }
            nd.H = nd.S.adjoint() *
                   w.cast<std::complex<double>>().asDiagonal() * nd.S;
            if (grid.velocities)
                for (int a = 0; a < 2; ++a) {
                    Eigen::MatrixXcd V(K, K);
                    for (Index r = 0; r < K; ++r)
                        for (Index c = 0; c < K; ++c)
                            V(r, c) = (*grid.velocities)(
                                pi, pj, a, mo.bands[r], mo.bands[c]);
                    nd.dH[a] = mo.u_max[a] * nd.S.adjoint() * V * nd.S;
                }
            nodes.push_back(nd);
        }
    return nodes;
}

// The least-squares system for the block's coefficients: per term of the
// polynomial, K x K Hermitian parameters, the diagonal entries (component c
// < K, entry (c, c)) and then, per pair a < b, Re and Im of entry (a, b).
class BlockSystem
{
public:
    BlockSystem(Index K, const std::vector<Term>& terms)
        : K_(K), nt_(Index(terms.size())), np_(K * K * nt_)
    {
        for (Index a = 0; a < K; ++a)
            for (Index b = a + 1; b < K; ++b)
                pairs_.push_back({a, b});
    }

    // Rows that fit sum_k basis_k C_k to the matrix target, weighted.
    // The entries (a, b) and (b, a) both count, as the Frobenius norm
    // counts them: a misfit independent of the frame, so that the fit
    // turns with Gamma's eigenvectors (any basis of the degenerate
    // acoustic subspace there).
    void add_matrix(const std::vector<double>& basis,
                    const Eigen::MatrixXcd& target, double weight)
    {
        for (Index a = 0; a < K_; ++a) {
            Eigen::RowVectorXd row = Eigen::RowVectorXd::Zero(np_);
            for (Index k = 0; k < nt_; ++k)
                row[index(k, a)] = weight * basis[k];
            add(row, weight * target(a, a).real());
        }
        const double w_off = std::sqrt(2.0) * weight;
        for (std::size_t p = 0; p < pairs_.size(); ++p) {
            const auto [a, b] = pairs_[p];
            for (int part = 0; part < 2; ++part) {
                Eigen::RowVectorXd row = Eigen::RowVectorXd::Zero(np_);
                for (Index k = 0; k < nt_; ++k)
                    row[index(k, K_ + 2 * Index(p) + part)] =
                        w_off * basis[k];
                add(row, w_off * (part == 0 ? target(a, b).real()
                                            : target(a, b).imag()));
            }
        }
    }

    // A row that fits <b|sum_k basis_k C_k|b> to the band's derivative
    // dw, for the band's state |b> = v in Gamma's frame, divided by rad.
    void add_band_derivative(const std::vector<double>& basis,
                             const Eigen::VectorXcd& v, double dw,
                             double rad)
    {
        Eigen::RowVectorXd row = Eigen::RowVectorXd::Zero(np_);
        for (Index k = 0; k < nt_; ++k) {
            for (Index c = 0; c < K_; ++c)
                row[index(k, c)] = std::norm(v[c]) * basis[k];
            for (std::size_t p = 0; p < pairs_.size(); ++p) {
                const auto [c, e] = pairs_[p];
                const std::complex<double> z = std::conj(v[c]) * v[e];
                row[index(k, K_ + 2 * Index(p))] =
                    2.0 * z.real() * basis[k];
                row[index(k, K_ + 2 * Index(p) + 1)] =
                    -2.0 * z.imag() * basis[k];
            }
        }
        add(row / rad, dw / rad);
    }

    // Rows, weighted by big, that make the degree-2 term k annihilate the
    // polarization v: (C_k v)_r = sum_c C_rc v_c = 0, real and imaginary
    // parts.
    void add_annihilation(Index k, const Eigen::VectorXcd& v,
                          double big)
    {
        for (Index r = 0; r < K_; ++r)
            for (int part = 0; part < 2; ++part) {
                Eigen::RowVectorXd row = Eigen::RowVectorXd::Zero(np_);
                for (Index c = 0; c < K_; ++c) {
                    if (r == c) {
                        const std::complex<double> z = v[c];
                        row[index(k, r)] +=
                            part == 0 ? z.real() : z.imag();
                        continue;
                    }
                    const Index a = std::min(r, c), b = std::max(r, c);
                    Index p = 0;
                    while (pairs_[p][0] != a || pairs_[p][1] != b)
                        ++p;
                    // C_rc = Re + i Im (r < c) or Re - i Im: the
                    // derivatives of C_rc v_c with respect to Re and Im
                    const std::complex<double> coef_re = v[c];
                    const std::complex<double> coef_im =
                        (r < c ? std::complex<double>(0.0, 1.0)
                               : std::complex<double>(0.0, -1.0)) *
                        v[c];
                    row[index(k, K_ + 2 * p)] +=
                        part == 0 ? coef_re.real() : coef_re.imag();
                    row[index(k, K_ + 2 * p + 1)] +=
                        part == 0 ? coef_im.real() : coef_im.imag();
                }
                add(big * row, 0.0);
            }
    }

    // The least-squares coefficients, one K x K matrix per term.
    std::vector<Eigen::MatrixXcd> solve() const
    {
        Eigen::MatrixXd A(rows_.size(), np_);
        Eigen::VectorXd y(rows_.size());
        for (std::size_t r = 0; r < rows_.size(); ++r) {
            A.row(Index(r)) = rows_[r];
            y[Index(r)] = rhs_[r];
        }
        const Eigen::VectorXd sol = acoustic2d::solve(A, y);
        std::vector<Eigen::MatrixXcd> out;
        for (Index k = 0; k < nt_; ++k) {
            Eigen::MatrixXcd C = Eigen::MatrixXcd::Zero(K_, K_);
            for (Index a = 0; a < K_; ++a)
                C(a, a) = sol[index(k, a)];
            for (std::size_t p = 0; p < pairs_.size(); ++p) {
                const auto [a, b] = pairs_[p];
                C(a, b) = std::complex<double>(
                    sol[index(k, K_ + 2 * Index(p))],
                    sol[index(k, K_ + 2 * Index(p) + 1)]);
                C(b, a) = std::conj(C(a, b));
            }
            out.push_back(C);
        }
        return out;
    }

private:
    Index index(Index term, Index comp) const
    {
        return term * K_ * K_ + comp;
    }

    void add(const Eigen::RowVectorXd& row, double rhs)
    {
        rows_.push_back(row);
        rhs_.push_back(rhs);
    }

    Index K_, nt_, np_;
    std::vector<std::array<Index, 2>> pairs_;
    std::vector<Eigen::RowVectorXd> rows_;
    std::vector<double> rhs_;
};

// The polynomial's degree: the largest of 8, 6, 4 with at most 0.8 times
// as many parameters as equations.
int block_degree(Index K, std::size_t n_nodes, bool velocities)
{
    const Index n_eq_node = K * K + (velocities ? 2 * K * K : 2 * K);
    for (int d : {8, 6}) {
        const Index n_terms =
            (d + 1) * (d + 2) / 2 - 3; // degrees 2 ... d
        if (double(K * K * n_terms) <=
            0.8 * double(n_nodes * n_eq_node))
            return d;
    }
    return 4;
}

} // namespace

Model fit_block(const PhononGrid2D& grid,
                const std::vector<Index>& acoustic, Index g0, Index g1,
                Index m, const std::set<Index>& flexural)
{
    const BandGrid2D& bands = grid.bands;
    const Index na = bands.n_a(), nb = bands.n_b(),
                K = Index(acoustic.size());
    Model mo;
    mo.kind = Model::Kind::block;
    mo.bands = acoustic;
    mo.g0 = g0;
    mo.g1 = g1;
    mo.radius = m;
    mo.u_max = {double(m) / double(na), double(m) / double(nb)};
    const bool velocities = bool(grid.velocities);
    const std::vector<BlockNode> nodes = block_nodes(grid, mo);
    const int D = block_degree(K, nodes.size(), velocities);
    const std::vector<Term> t = terms(2, D, false);
    const Index nt = Index(t.size());

    BlockSystem system(K, t);
    for (const BlockNode& nd : nodes) {
        const double rad = std::hypot(nd.x1, nd.x2);
        std::vector<double> bv(nt);
        for (Index k = 0; k < nt; ++k)
            bv[k] = term_value(t[k], nd.x1, nd.x2);
        system.add_matrix(bv, nd.H, 1.0 / (rad * rad));
        for (int a = 0; a < 2; ++a) {
            std::vector<double> bg(nt);
            for (Index k = 0; k < nt; ++k)
                bg[k] = term_gradient(t[k], nd.x1, nd.x2, a);
            if (velocities) {
                system.add_matrix(bg, nd.dH[a], 1.0 / rad);
                continue;
            }
            // <b|dH|b> = dW_b, |b> = S^H e_b
            for (Index b = 0; b < K; ++b)
                system.add_band_derivative(bg, nd.S.adjoint().col(b),
                                           nd.dw[b][a], rad);
        }
    }
    // flexural bands: the degree-2 coefficients annihilate the flexural
    // polarizations at Gamma, the eigenvectors of the q^2 estimate sum H /
    // |x|^2 with the smallest eigenvalues
    Index n_flex = 0;
    for (Index b : acoustic)
        n_flex += flexural.count(b);
    if (n_flex > 0) {
        Eigen::MatrixXcd M = Eigen::MatrixXcd::Zero(K, K);
        for (const BlockNode& nd : nodes)
            M += nd.H / (nd.x1 * nd.x1 + nd.x2 * nd.x2);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(M);
        for (Index f = 0; f < n_flex; ++f)
            for (Index k = 0; k < nt; ++k)
                if (t[k].p + t[k].q == 2)
                    system.add_annihilation(k, es.eigenvectors().col(f),
                                            1e6);
    }
    mo.h_terms = t;
    mo.h_coef = system.solve();
    mo.degree = int(K) * D;
    double num = 0.0, den = 0.0;
    for (const BlockNode& nd : nodes) {
        Eigen::MatrixXcd Hf = Eigen::MatrixXcd::Zero(K, K);
        for (Index k = 0; k < nt; ++k)
            Hf += term_value(t[k], nd.x1, nd.x2) * mo.h_coef[k];
        num += (Hf - nd.H).squaredNorm();
        den += nd.H.squaredNorm();
    }
    mo.misfit = std::sqrt(
        num / std::max(den, std::numeric_limits<double>::min()));
    return mo;
}

std::vector<double> eigenvalues(const Model& mo, double x1, double x2,
                                bool* complex)
{
    const Index K = mo.K();
    if (complex)
        *complex = false;
    // the coefficients e_k of the characteristic polynomial
    // lambda^K - e1 lambda^(K-1) + e2 lambda^(K-2) - ...
    // (for the block, from H's invariants)
    std::vector<double> e(K + 1, 0.0);
    if (mo.kind == Model::Kind::block) {
        Eigen::Matrix3cd H = Eigen::Matrix3cd::Zero();
        for (std::size_t k = 0; k < mo.h_terms.size(); ++k) {
            const double v = term_value(mo.h_terms[k], x1, x2);
            for (Index i = 0; i < K; ++i)
                for (Index j = 0; j < K; ++j)
                    H(i, j) += v * mo.h_coef[k](i, j);
        }
        // e1 = Tr H, e2 = the principal 2 x 2 minors, e3 = det H
        for (Index i = 0; i < K; ++i)
            e[1] += H(i, i).real();
        for (Index i = 0; i < K; ++i)
            for (Index j = i + 1; j < K; ++j)
                e[2] += (H(i, i) * H(j, j) - H(i, j) * H(j, i)).real();
        if (K == 3)
            e[3] = (H(0, 0) * (H(1, 1) * H(2, 2) - H(1, 2) * H(2, 1)) -
                    H(0, 1) * (H(1, 0) * H(2, 2) - H(1, 2) * H(2, 0)) +
                    H(0, 2) * (H(1, 0) * H(2, 1) - H(1, 1) * H(2, 0)))
                       .real();
    }
    else
        for (Index k = 1; k <= K; ++k)
            for (std::size_t i = 0; i < mo.e_terms[k - 1].size(); ++i)
                e[k] += mo.e_coef[k - 1][i] *
                        term_value(mo.e_terms[k - 1][i], x1, x2);
    std::vector<double> c(K + 1, 0.0);
    c[K] = 1.0;
    for (Index k = 1; k <= K; ++k)
        c[K - k] = (k % 2 == 0 ? 1.0 : -1.0) * e[k];
    const double scale = std::abs(e[1]);
    if (mo.kind == Model::Kind::block)
        complex = nullptr; // Hermitian: real up to rounding
    std::vector<std::complex<double>> z(K);
    const int nz = poly_roots(c.data(), int(K), z.data());
    std::vector<double> out;
    for (int i = 0; i < nz; ++i) {
        out.push_back(z[i].real());
        if (complex &&
            std::abs(z[i].imag()) >
                1e-8 * (scale + std::numeric_limits<double>::min()))
            *complex = true;
    }
    while (Index(out.size()) < K)
        out.push_back(0.0);
    std::sort(out.begin(), out.end());
    return out;
}

RayPolys ray_polys(const Model& mo, double d1, double d2, double W,
                   bool want_adj)
{
    const Index K = mo.K();
    RayPolys out;
    if (mo.kind == Model::Kind::invariants) {
        std::vector<std::vector<double>> e(K);
        for (Index k = 0; k < K; ++k) {
            for (std::size_t i = 0; i < mo.e_terms[k].size(); ++i) {
                const Term& t = mo.e_terms[k][i];
                const std::size_t pw = std::size_t(t.p + t.q);
                if (e[k].size() <= pw)
                    e[k].resize(pw + 1, 0.0);
                e[k][pw] += mo.e_coef[k][i] * term_value(t, d1, d2);
            }
        }
        invariant_P(e, K, W, out.P, out.PW);
        return out;
    }
    std::vector<std::pair<int, double>> ps;
    for (const Term& t : mo.h_terms)
        ps.push_back({t.p + t.q, term_value(t, d1, d2)});
    const PolyMatrix A = shifted(mo, W, ps);
    out.P = real_part(det(A, K, range(K), range(K)));
    const PolyMatrix adj = adjugate(A, K);
    phase_moments::CPoly tr;
    for (Index i = 0; i < K; ++i)
        tr = add(tr, adj[i * K + i]);
    out.PW = real_part(tr);
    if (want_adj)
        out.adj = adj;
    return out;
}

std::vector<double> side_poly(const Model& mo, int side, double W)
{
    const Index K = mo.K();
    if (mo.kind == Model::Kind::invariants) {
        std::vector<std::vector<double>> e(K);
        for (Index k = 0; k < K; ++k)
            for (std::size_t i = 0; i < mo.e_terms[k].size(); ++i) {
                const Term& t = mo.e_terms[k][i];
                const std::size_t pw =
                    std::size_t(side == 0 ? t.q : t.p);
                if (e[k].size() <= pw)
                    e[k].resize(pw + 1, 0.0);
                e[k][pw] += mo.e_coef[k][i];
            }
        std::vector<double> P, PW;
        invariant_P(e, K, W, P, PW);
        return P;
    }
    std::vector<std::pair<int, double>> ps;
    for (const Term& t : mo.h_terms)
        ps.push_back({side == 0 ? t.q : t.p, 1.0});
    return real_part(det(shifted(mo, W, ps), K, range(K), range(K)));
}

Sums integrals(const Model& mo, double W, bool want_re_g,
               bool want_velocity)
{
    Sums out;
    if (W == 0.0) {
        if (want_re_g)
            out.re = -std::numeric_limits<double>::infinity();
        return out;
    }
    for (int side = 0; side < 2; ++side)
        out = sum(out, side_integrals(mo, side, W, want_re_g, nullptr,
                                      want_velocity));
    // both sides and both signs cover the window, d^2x = sigma dsigma dt
    const double area = mo.u_max[0] * mo.u_max[1];
    Sums scaled{area * out.n, area * out.g, area * out.re};
    for (int k = 0; k < 3; ++k)
        scaled.t[k] = area * out.t[k];
    return scaled;
}

std::string usable(const PhononGrid2D& grid,
                   const std::vector<Index>& acoustic, Index g0,
                   Index g1, Index m, bool block)
{
    const BandGrid2D& bands = grid.bands;
    const Index na = bands.n_a(), nb = bands.n_b(), n = bands.n_bands(),
                K = Index(acoustic.size());
    if (K < 1 || K > 3)
        return fmt::format("{} acoustic bands (at most 3 are treated "
                           "jointly)",
                           K);
    for (Index b = 1; b < K; ++b)
        if (acoustic[b] != acoustic[0] + b)
            return "the jointly treated bands are not consecutive";
    // within one sector (see PhononGrid2D), the lowest of it
    const std::vector<Index>& sec = grid.sectors;
    if (!sectors2d::same(sec, acoustic[0], acoustic[K - 1]))
        return "the jointly treated bands are in different sectors";
    if (block && acoustic[0] != sectors2d::begin(sec, acoustic[0]))
        return "the acoustic bands are not the lowest ones";
    // isolated: the bands next to the group in its sector, below and above,
    // apart from it at every node of the window but Gamma (where all
    // acoustic bands meet)
    const Index lo = acoustic[0], hi = acoustic[K - 1];
    const Index first = sectors2d::begin(sec, lo),
                stop = sectors2d::end(sec, n, hi);
    for (Index i = -m; i <= m; ++i)
        for (Index j = -m; j <= m; ++j) {
            if (i == 0 && j == 0)
                continue;
            const Index pi = wrap(g0 + i, na), pj = wrap(g1 + j, nb);
            if (hi + 1 < stop) {
                const double top = bands.value(hi, pi, pj),
                             next = bands.value(hi + 1, pi, pj);
                if (!(next - top > 1e-6 * std::abs(next)))
                    return fmt::format("band {} touches band {} within "
                                       "the window",
                                       hi + 1, hi);
            }
            if (lo > first) {
                const double bottom = bands.value(lo, pi, pj),
                             below = bands.value(lo - 1, pi, pj);
                if (!(bottom - below > 1e-6 * std::abs(bottom)))
                    return fmt::format("band {} touches band {} within "
                                       "the window",
                                       lo - 1, lo);
            }
        }
    if (!block)
        return "";
    const auto& U = *grid.eigenvectors;
    for (Index i = -m; i <= m; ++i)
        for (Index j = -m; j <= m; ++j) {
            const Index pi = wrap(g0 + i, na), pj = wrap(g1 + j, nb);
            Eigen::MatrixXcd Ua(n, K), F0(n, K);
            for (Index a = 0; a < n; ++a)
                for (Index b = 0; b < K; ++b) {
                    Ua(a, b) = U(pi, pj, a, acoustic[b]);
                    F0(a, b) = U(g0, g1, a, acoustic[b]);
                }
            const Eigen::MatrixXcd O = Ua.adjoint() * F0;
            const Eigen::VectorXd sv =
                Eigen::JacobiSVD<Eigen::MatrixXcd>(O).singularValues();
            if (sv.minCoeff() < 0.1)
                return "the acoustic subspace turns too far within the "
                       "window for an aligned frame";
        }
    return "";
}

} // namespace tres_serols::acoustic2d
