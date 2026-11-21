#include "quadrature.hpp"

#include "box_rule.hpp"
#include "cardano.hpp"
#include "corner_weights.hpp"
#include "cubic_line.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "poly3.hpp"
#include "turning_curves.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

namespace tres_serols
{

namespace
{

constexpr double GL6_X[6] = {-0.9324695142031521, -0.6612093864662645,
                             -0.2386191860831969, 0.2386191860831969,
                             0.6612093864662645,  0.9324695142031521};
constexpr double GL6_W[6] = {0.1713244923791704, 0.3607615730481386,
                             0.4679139345726910, 0.4679139345726910,
                             0.3607615730481386, 0.1713244923791704};

void gauss_legendre_interval(double lo, double hi, double x[6],
                             double w[6])
{
    const double c1 = 0.5 * (hi - lo), c2 = 0.5 * (hi + lo);
    for (int i = 0; i < 6; ++i) {
        x[i] = c1 * GL6_X[i] + c2;
        w[i] = c1 * GL6_W[i];
    }
}

void other_axes(int axis, int& oa, int& ob)
{
    if (axis == 0) {
        oa = 1;
        ob = 2;
    }
    else if (axis == 1) {
        oa = 0;
        ob = 2;
    }
    else {
        oa = 0;
        ob = 1;
    }
}

// Cubic-in-`axis` coefficients A0..A3 evaluated at the other two local
// coordinates' values (va, vb).
void axis_coeffs(const double c[64], int axis, int oa, int ob,
                 double va, double vb, double A[4])
{
    const double va_p[4] = {1.0, va, va * va, va * va * va};
    const double vb_p[4] = {1.0, vb, vb * vb, vb * vb * vb};
    A[0] = A[1] = A[2] = A[3] = 0.0;
    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 4; ++q) {
            const double coef = va_p[p] * vb_p[q];
            int idx[3];
            idx[oa] = p;
            idx[ob] = q;
            for (int k = 0; k < 4; ++k) {
                idx[axis] = k;
                A[k] += c[idx[0] * 16 + idx[1] * 4 + idx[2]] * coef;
            }
        }
    }
}

using C = std::complex<double>;
using namespace cubic_line;


// One (va,vb) transverse node's contribution, for a single W -- the
// innermost step of the exact transverse treatment below. Accumulates
// N(W) (vol), Re G(W) (regf), and g(W) (dos) together since all three
// come from the same per-node roots.
void accumulate_line(const double A[4], double node_w, double W,
                     double lo_k, double hi_k, double span,
                     double& vol_out, double& regf_out, double& dos_out,
                     bool want_re_g);

// The line integral along the safe axis for the cubic A (in the axis's
// absolute coordinate) at one transverse node.
void accumulate_line(const double A[4], double node_w, double W,
                     double lo_k, double hi_k, double span,
                     double& vol_out, double& regf_out, double& dos_out,
                     bool want_re_g)
{
    const double A0 = A[0], A1 = A[1], A2 = A[2], A3 = A[3];
    const double Wtilde_lo =
        A0 + A1 * lo_k + A2 * lo_k * lo_k + A3 * lo_k * lo_k * lo_k;

    const LineRoots lr = line_roots(A3, A2, A1, A0 - W);
    const auto& z = lr.z;
    double root = 0.0;
    const bool has_root = line_crossing(A, W, lo_k, hi_k, z, root);
    const bool inside_at_lo = Wtilde_lo < W;
    double length = has_root
                        ? (inside_at_lo ? root - lo_k : hi_k - root)
                        : (inside_at_lo ? span : 0.0);
    length = std::clamp(length, 0.0, span);
    vol_out += node_w * length;
    if (want_re_g)
        regf_out += node_w * regf_line(lr, lo_k, hi_k);
    if (has_root) {
        const double deriv =
            std::abs(A1 + root * (2.0 * A2 + 3.0 * root * A3));
        if (deriv > std::numeric_limits<double>::min())
            dos_out += node_w / deriv;
    }
}

// Contracts a (4,4) power-basis tensor's outer local axis (0 or 1, indexing
// the tensor's own [p,q] = [oa-power, ob-power] layout) at outer_val,
// leaving the surviving cubic-in-inner-axis coefficients.
void contract_outer_axis(const double tensor16[16],
                         int outer_local_axis, double outer_val,
                         double cubic[4])
{
    const double vp[4] = {1.0, outer_val, outer_val * outer_val,
                          outer_val * outer_val * outer_val};
    for (int inner = 0; inner < 4; ++inner) {
        double sum = 0.0;
        for (int outer = 0; outer < 4; ++outer) {
            const int p = (outer_local_axis == 0) ? outer : inner;
            const int q = (outer_local_axis == 0) ? inner : outer;
            sum += tensor16[p * 4 + q] * vp[outer];
        }
        cubic[inner] = sum;
    }
}

// What a transverse breakpoint is, for the endpoint behaviour of the
// integrands there: an end of the leaf (none), one with a crossing just
// outside, the crossing of a face curve with W or with an inner edge (a
// kink in N, a jump or kink in g, a logarithm in Re G), or a turning point
// of a face curve (square root in N, inverse square root in g, logarithm in
// Re G).
enum BreakpointKind
{
    BP_END = 0,
    BP_NEAR = 1,
    BP_EDGE = 2,
    BP_TURNING = 3
};

// A transverse breakpoint, and the singular point c + i d (d >= 0) that the
// segments next to it are graded towards (line::endpoint_rule): the
// breakpoint itself for a real crossing, a conjugate pair just off the real
// axis at it, or the crossing just outside a leaf end of kind BP_NEAR.
struct Breakpoint
{
    double x;
    int kind;
    double c, d;
};

// How far the singular point lies from its breakpoint (a plain end has
// none).
inline double distance(const Breakpoint& p)
{
    return p.kind == BP_END ? HUGE_VAL : std::abs(p.x - p.c) + p.d;
}

// A crossing (real or complex) near a segment makes the integrand nearly
// singular there (a logarithm in Re G just past an end, or just off the
// real axis), which then gets the endpoint substitution too, graded towards
// the crossing. Near means inside the Bernstein ellipse that a real
// crossing NEAR_END of the segment's length past an end lies on (a
// conjugate pair over the middle of the segment then counts as near up to
// 0.56 of the length off it). The 6-point rule's error goes as rho^-12;
// beyond this ellipse a logarithm is integrated plainly to about 3e-6 of
// the segment's integral. This also covers the near misses, energies just
// outside the band's range on the leaf, whose face cubics have roots
// slightly off the axis or past the ends: on E = (x - 1/2)^2 + 0.3 y +
// 0.1 z at W 2 % below its minimum, Re G is right to 3e-7 with this
// value, against 7e-3 with 0.1.
constexpr double NEAR_END = 0.25;

// The Bernstein ellipse parameter of z on [lo, hi], and the one of a real
// point NEAR_END past an end.
inline double bernstein_rho(C z, double lo, double hi)
{
    const C t = (2.0 * z - lo - hi) / (hi - lo);
    const C r = std::sqrt(t - 1.0) * std::sqrt(t + 1.0);
    return std::max(std::abs(t + r), std::abs(t - r));
}
const double NEAR_RHO =
    1.0 + 2.0 * NEAR_END +
    std::sqrt((1.0 + 2.0 * NEAR_END) * (1.0 + 2.0 * NEAR_END) - 1.0);
// Its semi-axes in units of the half-length, for the cheap test.
constexpr double NEAR_A = 1.0 + 2.0 * NEAR_END;
const double NEAR_B = std::sqrt(NEAR_A * NEAR_A - 1.0);

// Breakpoints along [lo,hi] where any of `cubics` crosses W, also off the
// real axis or outside [lo, hi] when near it (NEAR_RHO), plus the range
// endpoints (BP_NEAR if a crossing lies just beyond them, the nearest one
// by the ellipse), sorted and deduplicated. `out` must have capacity >= 2 +
// 3*n_cubics. Used both for the inner-axis split (2 boundary cubics:
// wtilde_lo/hi at the current outer value) and the outer-axis split (4
// boundary cubics: wtilde_lo/hi at each of the leaf's two inner-axis edges)
// -- see leaf_contribution_exact.
int breakpoints_from_cubics(const double* const cubics[], int n_cubics,
                            double lo, double hi, double W,
                            Breakpoint out[])
{
    Breakpoint near_lo{lo, BP_END, lo, 0.0},
        near_hi{hi, BP_END, hi, 0.0};
    double rho_lo = NEAR_RHO, rho_hi = NEAR_RHO;
    int n = 1;
    for (int ci = 0; ci < n_cubics; ++ci) {
        const double* cubic = cubics[ci];
        const auto z =
            line_roots(cubic[3], cubic[2], cubic[1], cubic[0] - W).z;
        for (const auto& zi : z) {
            // a double root comes out as a pair ~sqrt(eps) off the axis,
            // which the rule for pairs (sinh_piece) would resolve as one
            const double x = zi.real(),
                         im = std::abs(zi.imag()) <
                                      line::DOUBLE_ROOT * (hi - lo)
                                  ? 0.0
                                  : std::abs(zi.imag());
            // inside the ellipse (rho < NEAR_RHO)?
            const double tr = (2.0 * x - lo - hi) / (hi - lo) / NEAR_A,
                         ti = 2.0 * im / (hi - lo) / NEAR_B;
            if (!(tr * tr + ti * ti < 1.0))
                continue;
            const double rho = bernstein_rho(C(x, im), lo, hi);
            if (x > lo + 1e-9 && x < hi - 1e-9)
                out[n++] = {x, BP_EDGE, x, im};
            else if (x <= lo + 1e-9) {
                if (rho < rho_lo) {
                    rho_lo = rho;
                    near_lo = {lo, BP_NEAR, std::min(x, lo), im};
                }
            }
            else if (rho < rho_hi) {
                rho_hi = rho;
                near_hi = {hi, BP_NEAR, std::max(x, hi), im};
            }
        }
    }
    std::sort(out + 1, out + n,
              [](const Breakpoint& p, const Breakpoint& q) {
                  return p.x < q.x;
              });
    out[0] = near_lo;
    out[n++] = near_hi;
    int m = 1;
    for (int i = 1; i < n; ++i)
        if (out[i].x - out[m - 1].x > 1e-9)
            out[m++] = out[i];
        else {
            // coinciding: the most singular kind, the nearest singularity
            Breakpoint& p = out[m - 1];
            const Breakpoint q = out[i];
            p.kind = std::max(p.kind, q.kind);
            if (distance(q) < distance(p)) {
                p.c = q.c;
                p.d = q.d;
            }
            if (i + 1 == n)
                p.x = hi;
            // a real crossing merged into an end lies at it, not inside
            if (p.d == 0.0 && m == 1)
                p.c = std::min(p.c, lo);
            else if (p.d == 0.0 && i + 1 == n)
                p.c = std::max(p.c, hi);
        }
    return m;
}

// Exact transverse treatment: for each outer-axis GL node and each
// W_query, the inner axis is split exactly at the transverse "clip
// boundary" (wherever wtilde_lo/hi crosses W) via cardano_roots -- which
// finds every real root, not just one, so this is correct regardless of
// whether either axis happens to be monotonic there -- and each resulting
// sub-interval (provably free of any internal clip transition) gets its
// own GL quadrature, so the integrand is smooth on every sub-interval
// however the boundary moves with W.
//
// Both transverse directions are split exactly, not just the inner one:
// the outer axis is split at the W-crossings of wtilde_lo/hi restricted
// to the leaf's two inner-axis edges (themselves plain cubics in outer,
// via contract_outer_axis) -- exactly the outer-axis values where the
// inner-axis breakpoint count can change, i.e. where the transverse clip
// boundary curve crosses in or out through an inner edge -- and at the
// turning points of that curve inside the box (where wtilde_lo/hi is
// stationary along the inner axis; line::TurningCurves, traced once per leaf),
// where it folds back without touching an inner edge. Segment ends at those
// points get an endpoint substitution (endpoint_rule).
//
// What the lines add up to is the sink's business (TotalSink: N, Re G and
// g; CornerSink: the trilinear corner weights), so the decomposition, the
// breakpoints and the roots are shared.

// --- The far rule as a Chebyshev series ---------------------------------
//
// A box's tensor rule at a far energy, S(W) = sum_q w_q / (W - v_q), is
// the Stieltjes transform of a positive discrete measure (the weights)
// on the band's Bernstein range [lo, hi], which holds every node's value.
// With c, R the range's centre and half-width, x = (v - c) / R and z =
// (W - c) / R, |z| > 1,
//   1 / (z - x) = s (2 / sqrt(z^2 - 1)) sum'_k (s / rho)^k T_k(x),
// s = sgn z, rho = |z| + sqrt(z^2 - 1), the prime halving the k = 0 term
// (from the generating function of the T_k). So S(W) = s (2 / (R sqrt(z^2
// - 1))) sum'_k (s / rho)^k mu_k with the moments mu_k = sum_q w_q
// T_k(x_q); |T_k| <= 1 on [-1, 1], so the terms from K on add at most
// mu_0 (2 / (R sqrt(z^2 - 1))) rho^-K / (1 - 1 / rho). The moments, taken
// once per box from the largest rule its far energies need (a larger rule
// keeps every smaller one's bound), then serve each energy with K terms
// instead of n^3 divisions. The truncation is held to half the far rule's
// tolerance: with a tensor rule's moments the error stays within 1.5
// times that tolerance; with a leaf's lines (exact moments, see
// build_lines) within half of it.
class FarSeries
{
public:
    static constexpr int MAX_TERMS = 48;

    // The terms needed at W, or MAX_TERMS + 1 if more.
    static int terms(double lo, double hi, double W)
    {
        const double c = 0.5 * (lo + hi), R = 0.5 * (hi - lo);
        if (!(R > 0.0))
            return 1; // a constant band: mu_0 / (W - c) exactly
        const double a = std::abs(W - c) / R;
        if (!(a > 1.0))
            return MAX_TERMS + 1;
        const double root = std::sqrt((a - 1.0) * (a + 1.0));
        const double rho = a + root;
        const double bound = 2.0 / (R * root) / (1.0 - 1.0 / rho);
        const double tol =
            0.5e-15 / std::max(std::abs(W - lo), std::abs(W - hi));
        if (bound <= tol)
            return 1;
        const double K =
            std::ceil(std::log(bound / tol) / std::log(rho));
        return K > MAX_TERMS ? MAX_TERMS + 1 : std::max(1, int(K));
    }

    // The moments up to n_terms of the rule's measure on the box (volume
    // times the tensor Gauss weights), the band's range [lo, hi].
    void build(const double coeffs[64],
               const std::array<double, 3>& blo,
               const std::array<double, 3>& bhi, int rule, double lo,
               double hi, int n_terms)
    {
        c_ = 0.5 * (lo + hi);
        R_ = 0.5 * (hi - lo);
        thread_local std::vector<double> values;
        box::values(coeffs, blo, bhi, rule, values);
        const line::GaussRule01& g = line::gauss_rule01(rule);
        const std::size_t n = g.x.size();
        const double volume =
            (bhi[0] - blo[0]) * (bhi[1] - blo[1]) * (bhi[2] - blo[2]);
        mu_.assign(static_cast<std::size_t>(n_terms), 0.0);
        const double inv_R = R_ > 0.0 ? 1.0 / R_ : 0.0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const double wij = volume * g.w[i] * g.w[j];
                for (std::size_t k = 0; k < n; ++k) {
                    const double w = wij * g.w[k];
                    const double x = std::clamp(
                        (values[(i * n + j) * n + k] - c_) * inv_R,
                        -1.0, 1.0);
                    double t0 = 1.0, t1 = x;
                    mu_[0] += w;
                    if (n_terms > 1)
                        mu_[1] += w * x;
                    for (int q = 2; q < n_terms; ++q) {
                        const double t2 = 2.0 * x * t1 - t0;
                        mu_[q] += w * t2;
                        t0 = t1;
                        t1 = t2;
                    }
                }
            }
    }

    // The terms at most for a leaf's lines (build_lines).
    static constexpr int LINE_TERMS = 16;

    // The moments up to LINE_TERMS of the measure of n lines (line k:
    // the band B_k(t), a cubic on [0, 1], weight w[k] dt), the band's
    // range on them within [lo, hi]: each moment's integrand T_q(x(B_k))
    // a polynomial of degree 3 q <= 45 in t, which 24-point Gauss-Legendre
    // integrates exactly.
    void build_lines(const double (*B)[4], const double* w, int n,
                     double lo, double hi)
    {
        c_ = 0.5 * (lo + hi);
        R_ = 0.5 * (hi - lo);
        const double inv_R = R_ > 0.0 ? 1.0 / R_ : 0.0;
        const line::GaussRule01& g = line::gauss_rule01(LINE_RULE);
        mu_.assign(LINE_TERMS, 0.0);
        for (int k = 0; k < n; ++k)
            for (std::size_t i = 0; i < g.x.size(); ++i) {
                const double t = g.x[i];
                const double v =
                    ((B[k][3] * t + B[k][2]) * t + B[k][1]) * t +
                    B[k][0];
                const double x =
                    std::clamp((v - c_) * inv_R, -1.0, 1.0);
                const double wq = w[k] * g.w[i];
                double t0 = 1.0, t1 = x;
                mu_[0] += wq;
                mu_[1] += wq * x;
                for (int q = 2; q < LINE_TERMS; ++q) {
                    const double t2 = 2.0 * x * t1 - t0;
                    mu_[q] += wq * t2;
                    t0 = t1;
                    t1 = t2;
                }
            }
    }

    // S(W) from the first K moments (K <= the moments built).
    double sum(double W, int K) const
    {
        if (!(R_ > 0.0))
            return mu_[0] / (W - c_);
        const double z = (W - c_) / R_, a = std::abs(z);
        const double s = z > 0.0 ? 1.0 : -1.0;
        const double root = std::sqrt((a - 1.0) * (a + 1.0));
        const double t = s / (a + root);
        double h = 0.0;
        for (int k = K - 1; k >= 1; --k)
            h = h * t + mu_[static_cast<std::size_t>(k)];
        h = h * t + 0.5 * mu_[0];
        return s * 2.0 / (R_ * root) * h;
    }

private:
    static constexpr int LINE_RULE = 5; // 24 nodes
    double c_ = 0.0, R_ = 0.0;
    std::vector<double> mu_;
};

// N, Re G and g of the band, per energy.
struct TotalSink
{
    std::vector<double>& vol;
    std::vector<double>& regf;
    std::vector<double>& dos;
    bool want_re_g;

    // the DOS path's leaf skip: W outside the leaf's band range
    void skip(std::size_t w, bool above, double leaf_volume)
    {
        if (above)
            vol[w] += leaf_volume;
    }
    bool far(std::size_t w, FarLine& f, double node_w, double, double,
             double W, double, double span)
    {
        return f.add(W, span, node_w, vol[w], regf[w], want_re_g);
    }
    void line(std::size_t w, const double A[4], double node_w, double,
              double, double W, double lo_k, double hi_k, double span)
    {
        accumulate_line(A, node_w, W, lo_k, hi_k, span, vol[w], regf[w],
                        dos[w], want_re_g);
    }
};

// The weights of the trilinear corner functions of the cube: corner
// c = 4 b0 + 2 b1 + b2 (b_a: 0 at the cube's low face along axis a, 1 at
// its high face) has phi_c(x) = prod_a (b_a ? x_a : 1 - x_a), and gets
// delta[c n_e + w] += int phi_c delta(W - E) and pv[c n_e + w] += PV int
// phi_c / (W - E) over the leaves (cube-local volume). Along a line the
// transverse factors are constants and the axis factor is x or 1 - x, so
// each line needs only the moments int {1, x} (...) dx.
struct CornerSink
{
    int axis, oa, ob;
    std::size_t n_e;
    std::vector<double>& pv;
    std::vector<double>& delta;
    bool want_re_g;

    void spread(std::vector<double>& out, std::size_t w, double node_w,
                double va, double vb, double m0, double m1) const
    {
        for (int c = 0; c < 8; ++c) {
            const int b[3] = {c >> 2, (c >> 1) & 1, c & 1};
            const double ta = b[oa] ? va : 1.0 - va;
            const double tb = b[ob] ? vb : 1.0 - vb;
            const double tk = b[axis] ? m1 : m0 - m1;
            out[c * n_e + w] += node_w * ta * tb * tk;
        }
    }
    void skip(std::size_t, bool, double)
    {
    }
    bool far(std::size_t w, FarLine& f, double node_w, double va,
             double vb, double W, double lo_k, double span)
    {
        double s0, s1;
        if (!f.moments(W, want_re_g, s0, s1))
            return false;
        if (want_re_g) // x = lo_k + span t on the line
            spread(pv, w, node_w, va, vb, span * s0,
                   span * (lo_k * s0 + span * s1));
        return true;
    }
    void line(std::size_t w, const double A[4], double node_w,
              double va, double vb, double W, double lo_k, double hi_k,
              double)
    {
        const LineRoots lr = line_roots(A[3], A[2], A[1], A[0] - W);
        double d0, d1;
        dos_moments(A, W, lo_k, hi_k, lr.z, d0, d1);
        spread(delta, w, node_w, va, vb, d0, d1);
        if (want_re_g)
            spread(pv, w, node_w, va, vb, regf_line(lr, lo_k, hi_k),
                   regf1_line(lr, lo_k, hi_k));
    }
};

// The quadrature points of delta(W - E) themselves: each real root of a
// line in the leaf, with the transverse coordinates of the line and the
// weight node_w / |dE/dx| (the crossing of line_crossing).
struct PointSink
{
    int axis, oa, ob;
    const PointCallback& emit;

    void skip(std::size_t, bool, double)
    {
    }
    // a far line has no root in the leaf
    bool far(std::size_t, FarLine& f, double, double, double, double W,
             double, double)
    {
        double s0, s1;
        return f.moments(W, false, s0, s1);
    }
    void line(std::size_t w, const double A[4], double node_w,
              double va, double vb, double W, double lo_k, double hi_k,
              double)
    {
        const auto z = line_roots(A[3], A[2], A[1], A[0] - W).z;
        double r;
        if (line_crossing(A, W, lo_k, hi_k, z, r)) {
            const double deriv =
                std::abs(A[1] + 2.0 * A[2] * r + 3.0 * A[3] * r * r);
            if (deriv <= std::numeric_limits<double>::min())
                return;
            std::array<double, 3> x;
            x[axis] = r;
            x[oa] = va;
            x[ob] = vb;
            emit(w, x, node_w / deriv);
        }
    }
};

// The corner weights with the supercell phase: for each R, theta_a =
// 2 pi R_a / N_a, and
//   w_c(R) = e^{-i theta.b_c} int phi_c(x) e^{i theta.x} (...) dx
// (pv and delta, complex), so that the node's own phase e^{2 pi i q_m.R}
// completes e^{2 pi i q.R} inside the cube. Along a line the transverse
// part of the phase is a constant; only kappa = theta[axis] enters the
// line integrals, and the R share the roots.
//
// The R-dependent factors, the same for every leaf of every cube
// (box::PhaseTables).
using box::PhaseTables;

struct PhaseCornerSink
{
    int axis, oa, ob;
    std::size_t n_e;
    const std::vector<std::array<double, 3>>& theta;
    std::vector<C>& pv;    // [(r * 8 + c) * n_e + w]
    std::vector<C>& delta; // same
    bool want_re_g;
    const std::vector<double>& kappas; // the distinct theta[axis]
    const std::vector<int>& kappa_of;  // per R
    std::vector<PhaseLine> lines;      // per kappa
    const std::vector<std::array<C, 8>>& back; // e^{-i theta.b_c} per R
    const PhaseTables& tables;
    // the lines' moments onto the R and corners (begun on the leaf's
    // corner::Phases by the caller)
    corner::Spread<1>& spread_pv;
    corner::Spread<1>& spread_delta;
    // per line: the moments per kappa (buffers reused by the lines)
    std::vector<C> m0, m1, m2, m3;
    corner::Moments<1> mm;

    // the leaf's lines come grouped by their coordinate along `axis`
    void group_by(int axis_global)
    {
        spread_pv.group_by(axis_global);
        spread_delta.group_by(axis_global);
    }

    // the moments (p0, p1) per kappa through `to`
    void add(corner::Spread<1>& to, std::size_t w, double node_w,
             double va, double vb, const std::vector<C>& p0,
             const std::vector<C>& p1)
    {
        mm.resize(p0.size());
        for (std::size_t k = 0; k < p0.size(); ++k)
            mm[k][0] = {p0[k], p1[k]};
        to.add(w, node_w, va, vb, mm);
    }

    PhaseCornerSink(int axis_, int oa_, int ob_, std::size_t n_e_,
                    const PhaseTables& tables_, std::vector<C>& pv_,
                    std::vector<C>& delta_, bool want_re_g_,
                    double lo_k, double hi_k,
                    corner::Spread<1>& spread_pv_,
                    corner::Spread<1>& spread_delta_)
        : axis(axis_),
          oa(oa_),
          ob(ob_),
          n_e(n_e_),
          theta(tables_.theta),
          pv(pv_),
          delta(delta_),
          want_re_g(want_re_g_),
          kappas(tables_.values[axis_ < 0 ? 0 : axis_]),
          kappa_of(tables_.index[axis_ < 0 ? 0 : axis_]),
          back(tables_.back),
          tables(tables_),
          spread_pv(spread_pv_),
          spread_delta(spread_delta_)
    {
        if (axis >= 0)
            for (double kappa : kappas)
                lines.emplace_back(lo_k, hi_k, kappa);
    }

    void skip(std::size_t, bool, double)
    {
    }
    bool far(std::size_t w, FarLine& f, double node_w, double va,
             double vb, double W, double lo_k, double span)
    {
        // the rule's decision does not depend on kappa
        double t0, t1;
        if (!f.moments(W, want_re_g, t0, t1))
            return false;
        if (!want_re_g)
            return true;
        const std::size_t nk = kappas.size();
        m0.resize(nk);
        m1.resize(nk);
        for (std::size_t k = 0; k < nk; ++k) {
            C s0 = t0, s1 = t1;
            if (kappas[k] != 0.0)
                f.moments_phase(W, kappas[k], lo_k, span, true, s0, s1);
            // x = lo_k + span t on the line
            m0[k] = span * s0;
            m1[k] = span * (lo_k * s0 + span * s1);
        }
        add(spread_pv, w, node_w, va, vb, m0, m1);
        return true;
    }
    void line(std::size_t w, const double A[4], double node_w,
              double va, double vb, double W, double lo_k, double hi_k,
              double)
    {
        const LineRoots lr = line_roots(A[3], A[2], A[1], A[0] - W);
        const auto& z = lr.z;
        // the crossing (line_crossing)
        double cr[1], inv[1];
        int n_cr = 0;
        double r;
        if (line_crossing(A, W, lo_k, hi_k, z, r)) {
            const double deriv =
                std::abs(A[1] + 2.0 * A[2] * r + 3.0 * A[3] * r * r);
            if (deriv > std::numeric_limits<double>::min()) {
                cr[n_cr] = r;
                inv[n_cr++] = 1.0 / deriv;
            }
        }
        const std::size_t nk = kappas.size();
        // m0, m1: the delta moments; m2, m3: the PV ones
        m0.assign(nk, C(0.0));
        m1.assign(nk, C(0.0));
        m2.assign(nk, C(0.0));
        m3.assign(nk, C(0.0));
        for (std::size_t k = 0; k < nk; ++k) {
            for (int i = 0; i < n_cr; ++i) {
                const C e = inv[i] * std::polar(1.0, kappas[k] * cr[i]);
                m0[k] += e;
                m1[k] += cr[i] * e;
            }
            if (!want_re_g)
                continue;
            if (kappas[k] == 0.0) {
                m2[k] = regf_line(lr, lo_k, hi_k);
                m3[k] = regf1_line(lr, lo_k, hi_k);
            }
            else
                pv_phase_moments_line(lr, lines[k], m2[k], m3[k]);
        }
        if (n_cr == 0 && !want_re_g)
            return;
        if (n_cr > 0)
            add(spread_delta, w, node_w, va, vb, m0, m1);
        if (want_re_g)
            add(spread_pv, w, node_w, va, vb, m2, m3);
    }
};

// A leaf's patch in its local coordinates [0, 1]^3, as T[p][q][r]: powers of
// the height (the leaf's safe axis), inner and outer coordinates.
struct LocalPatch
{
    double T[4][4][4];
    int height, inner, outer;

    LocalPatch(const double c[64], const Leaf& leaf, int height_,
               int inner_, int outer_)
        : height(height_), inner(inner_), outer(outer_)
    {
        const Poly3 L = Poly3::from_tricubic(c).restricted(
            leaf.lo.data(), leaf.hi.data());
        const std::vector<double>& lc = L.coeffs();
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) {
                    const int e[3] = {i, j, k};
                    T[e[height]][e[inner]][e[outer]] =
                        lc[16 * i + 4 * j + k];
                }
    }
};

// --- turning points of the base's curves ---------------------------------
//
// Along the outer axis the inner breakpoint set also changes where one of
// the curves splitting the base turns back in the outer direction (a
// vertical tangent in the base: Saye's branch points one level down). For
// a curve family given at each outer position x by its points -- the
// solutions s of an energy-independent equation, ordered -- with the band's
// value W at each, these are the x where a point's W equals the energy.
// The family is traced once per leaf: samples, refined by each branch's
// extrema and the x where the number of points changes, so that between
// consecutive nodes every branch keeps its order and is monotone; per
// energy, a branch whose W crosses the energy between two nodes is
// located by bisection.

// The real roots in [0, 1] of q0 + q1 s + q2 s^2, ascending.
int unit_quadratic_roots(double q0, double q1, double q2, double s[2])
{
    int n = 0;
    const double scale = std::abs(q0) + std::abs(q1) + std::abs(q2);
    if (scale == 0.0)
        return 0;
    if (std::abs(q2) <= 1e-14 * scale) {
        if (q1 != 0.0)
            s[n++] = -q0 / q1;
    }
    else {
        const double disc = q1 * q1 - 4.0 * q2 * q0;
        if (disc < 0.0)
            return 0;
        const double sq = std::sqrt(disc);
        const double qq = -0.5 * (q1 + (q1 >= 0.0 ? sq : -sq));
        s[n++] = qq / q2;
        if (qq != 0.0)
            s[n++] = q0 / qq;
    }
    int m = 0;
    for (int i = 0; i < n; ++i)
        if (s[i] >= 0.0 && s[i] <= 1.0)
            s[m++] = s[i];
    if (m == 2 && s[0] > s[1])
        std::swap(s[0], s[1]);
    return m;
}

// The band on the height face t0 (0 or 1) at outer x, as a cubic in the
// inner coordinate: b[q].
void face_cubic(const LocalPatch& P, double t0, double x, double b[4])
{
    for (int q = 0; q < 4; ++q) {
        double v = 0.0;
        for (int p = 3; p >= 0; --p) {
            double w = 0.0;
            for (int r = 3; r >= 0; --r)
                w = w * x + P.T[p][q][r];
            v = v * t0 + w;
        }
        b[q] = v;
    }
}

// The face curves' turning family: on the height face t0, the points where
// the face's band is stationary along the inner axis.
line::TurningCurves face_turning(const LocalPatch& P, double t0)
{
    return line::TurningCurves([&P, t0](double x,
                                        std::vector<double>& w) {
        double b[4], s[2];
        face_cubic(P, t0, x, b);
        const int n =
            unit_quadratic_roots(b[1], 2.0 * b[2], 3.0 * b[3], s);
        w.clear();
        for (int i = 0; i < n; ++i)
            w.push_back(((b[3] * s[i] + b[2]) * s[i] + b[1]) * s[i] +
                        b[0]);
    });
}


// The power of the endpoint substitution (line::endpoint_rule) at a
// segment's end of that kind, on an inner line or an outer segment: t^2
// at the breakpoints inside the leaf (a turning point's square roots in N
// and g, an edge crossing's x ln x in Re G) and INNER_LOG_POWER at the
// inner lines' crossings, whose logarithm t^2 leaves at 6e-4 of the
// segment's integral (t^3 at 4e-5, t^4 at 5e-6; and graded on a quarter of
// the segment at 1e-6, see segment_rule); the same at a leaf end with a
// crossing just outside; none at other ends. The same on both paths: they
// share the nodes, so g is the same on both.
constexpr int INNER_LOG_POWER = 4;
inline int end_power(int kind, bool inner)
{
    if (kind == BP_END)
        return 0;
    return inner && kind != BP_TURNING ? INNER_LOG_POWER : 2;
}

// Sorted, deduplicated breakpoints of [lo, hi], the ends included; of
// coinciding ones the most singular kind and the nearest singularity are
// kept.
void finish_kinded_breakpoints(std::vector<Breakpoint>& bp, double lo,
                               double hi)
{
    std::sort(bp.begin(), bp.end(),
              [](const Breakpoint& p, const Breakpoint& q) {
                  return p.x < q.x;
              });
    std::vector<Breakpoint> out;
    const double tol = 1e-12 * (1.0 + std::abs(hi - lo));
    for (const Breakpoint& p : bp) {
        if (p.x < lo - tol || p.x > hi + tol)
            continue;
        if (!out.empty() && p.x - out.back().x <= tol) {
            Breakpoint& q = out.back();
            q.kind = std::max(q.kind, p.kind);
            if (distance(p) < distance(q)) {
                q.c = p.c;
                q.d = p.d;
            }
        }
        else
            out.push_back(p);
    }
    out.front().x = lo;
    out.back().x = hi;
    bp = std::move(out);
}

// line::endpoint_rule on the segment between two breakpoints, graded
// towards their singular points: on an inner line over the first
// line::GRADED_SHARE of the segment (the logarithm of t^4 needs it, which
// over the whole segment would sample its far end poorly); on an outer
// segment over all of it (t^2, 6 nodes), which keeps the outer integrals'
// errors at about 1e-5 of Re G's maximum on the closed-form cube at less
// cost than a split there. A conjugate pair takes line::sinh_piece on the
// first GRADED_SHARE on both, graded towards the pair rather than a real
// point: near misses below a minimum inside a face then stay within about
// 2e-8 of Re G's maximum.
inline int segment_rule(const Breakpoint& a, const Breakpoint& b,
                        bool inner, double x[line::MAX_RULE_NODES],
                        double w[line::MAX_RULE_NODES])
{
    return line::endpoint_rule(
        a.x, b.x, end_power(a.kind, inner), end_power(b.kind, inner), x,
        w, a.c, b.c, inner ? line::GRADED_SHARE : 1.0, a.d, b.d);
}

// The tricubic at the cube-local point x: its value, its first and second
// derivatives along axis r, its derivative along axis t and the mixed
// one.
struct AxisPartials
{
    double f = 0.0, fr = 0.0, frr = 0.0, ft = 0.0, frt = 0.0;
};

AxisPartials axis_partials(const double c[64], const double x[3], int r,
                           int t)
{
    const int q = 3 - r - t;
    // x^n along q; x^n, n x^(n-1), n (n-1) x^(n-2) along r; x^n, n
    // x^(n-1) along t
    auto powers = [](double v, double* pw) {
        pw[0] = 1.0;
        pw[1] = v;
        pw[2] = v * v;
        pw[3] = v * v * v;
    };
    double pq[4], pr[4], pt[4];
    powers(x[q], pq);
    powers(x[r], pr);
    powers(x[t], pt);
    const double dr[4] = {0.0, 1.0, 2.0 * pr[1], 3.0 * pr[2]},
                 ddr[4] = {0.0, 0.0, 2.0, 6.0 * pr[1]},
                 dt[4] = {0.0, 1.0, 2.0 * pt[1], 3.0 * pt[2]};
    // the tricubic summed over q: M[n_r][n_t]
    double M[4][4] = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) {
                const int e[3] = {i, j, k};
                M[e[r]][e[t]] += c[16 * i + 4 * j + k] * pq[e[q]];
            }
    AxisPartials out;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            out.f += M[a][b] * pr[a] * pt[b];
            out.fr += M[a][b] * dr[a] * pt[b];
            out.frr += M[a][b] * ddr[a] * pt[b];
            out.ft += M[a][b] * pr[a] * dt[b];
            out.frt += M[a][b] * dr[a] * dt[b];
        }
    return out;
}

// Where the isosurface, crossing W at p, turns along t, i.e. reaches dE/dr
// = 0 with E = W (the third coordinate fixed): from the second-order
// estimate t* - p[t] = E_r^2 / (2 E_rr E_t), r* - p[r] = -E_r / E_rr,
// Newton on the tricubic itself. Returns t* - p[t], or 0 if Newton does
// not settle within a few steps or lands on the other side of p: on a
// cubic patch the estimate can point where nothing turns, and grading
// towards such a point costs accuracy instead of gaining it. Also 0
// without the Newton steps if the estimate lies more than 8 times `reach`
// (the farthest shift the caller uses) from p, or a step does (the
// estimate overshoots by up to ~4 times where the patch is far from
// quadratic), or the estimate is within 1e-13 reach of p: rounding, as on
// a mirror face of the band, where every crossing turns and Newton would
// land ~1e-14 away instead of at p. (A real turning point 1e-13 beyond the
// end still costs g ~1e-6 if ignored.)
double turning_shift(const double c[64], const double p[3], int r,
                     int t, double W, double reach)
{
    const AxisPartials d = axis_partials(c, p, r, t);
    const double den = 2.0 * d.frr * d.ft;
    if (!(den != 0.0))
        return 0.0;
    const double estimate = d.fr * d.fr / den, far = 8.0 * reach;
    if (!(std::abs(estimate) > 1e-13 * reach &&
          std::abs(estimate) < far))
        return 0.0;
    const double tol = 1e-15 + 1e-8 * std::abs(estimate);
    double x[3] = {p[0], p[1], p[2]};
    x[r] -= d.fr / d.frr;
    x[t] += estimate;
    for (int it = 0; it < 12; ++it) {
        const AxisPartials e = axis_partials(c, x, r, t);
        const double f1 = e.f - W, f2 = e.fr;
        const double det = e.fr * e.frt - e.ft * e.frr;
        if (!(det != 0.0))
            return 0.0;
        const double step_r = (f1 * e.frt - e.ft * f2) / det,
                     step_t = (e.fr * f2 - e.frr * f1) / det;
        x[r] -= step_r;
        x[t] -= step_t;
        if (!(std::abs(x[t] - p[t]) < far))
            return 0.0;
        if (std::abs(step_r) + std::abs(step_t) < tol) {
            const double s = x[t] - p[t];
            return s * estimate > 0.0 ? s : 0.0;
        }
    }
    return 0.0;
}

// Where the isosurface crosses a face of the leaf's lines (r = lo_k or
// hi_k) at the inner coordinate x of an inner line, it turns, i.e. reaches
// dE/dr = 0 (turning_shift, t the inner axis): there the lines' 1 /
// |dE/dr| has a square-root singularity. The face: the one whose inner
// cubic (lo_cubic, hi_cubic: E on the faces along the inner line) is
// closer to W at x. Returns t* - x (0 if not found; reach as for
// turning_shift).
double face_turning_shift(const double c[64], int axis, int inner_axis,
                          int outer_axis, double outer, double x,
                          double lo_k, double hi_k,
                          const double lo_cubic[4],
                          const double hi_cubic[4], double W,
                          double reach)
{
    auto at = [x](const double* A) {
        return ((A[3] * x + A[2]) * x + A[1]) * x + A[0];
    };
    double p[3];
    p[inner_axis] = x;
    p[outer_axis] = outer;
    p[axis] = std::abs(at(lo_cubic) - W) <= std::abs(at(hi_cubic) - W)
                  ? lo_k
                  : hi_k;
    return turning_shift(c, p, axis, inner_axis, W, reach);
}

// The share of a segment next to an end with a near miss that
// near_miss_rule takes: on an inner line segment_rule's graded share; on
// an outer segment half of it if the other end has a singularity of its
// own (graded over the other half), all of it if not.
double near_miss_share(const Breakpoint& a, const Breakpoint& b,
                       bool inner, bool both)
{
    const double L = b.x - a.x;
    if (inner)
        return line::GRADED_SHARE * L;
    return both || a.kind != BP_END || b.kind != BP_END ? 0.5 * L : L;
}

// The rule of a segment [a.x, b.x] (inner: of an inner line; else of the
// outer axis) one of whose ends has the isosurface turning d_lo below a.x
// or d_hi above b.x (0: none): its integrand has a square-root singularity
// that distance beyond the end, besides the end's own singularity (on an
// inner line Re G's logarithm at a face crossing, on the outer axis the
// square root at a face curve's turning point), which segment_rule's
// grading towards the end cannot both resolve. Next to such an end, over
// near_miss_share of the segment: the piece of length d / 2 at the end
// graded towards it (segment_rule's power), then pieces doubling in length
// with the plain rule, each at least its own length from both
// singularities (the 6-point rule's error there ~ 1e-9); the rest of the
// segment as segment_rule would take it.
void near_miss_rule(const Breakpoint& a, const Breakpoint& b,
                    double d_lo, double d_hi, bool inner,
                    std::vector<double>& x, std::vector<double>& w)
{
    const double L = b.x - a.x;
    const double q =
        near_miss_share(a, b, inner, d_lo > 0.0 && d_hi > 0.0);
    double xs[line::MAX_RULE_NODES], ws[line::MAX_RULE_NODES];
    auto add = [&](int n) {
        x.insert(x.end(), xs, xs + n);
        w.insert(w.end(), ws, ws + n);
    };
    // from the end `e` inwards (sign +1 at a, -1 at b) over q
    auto graded_end = [&](double e, double sign, double d) {
        // (at least a few ulps of the end, so that the piece has a length)
        double u = std::min(
            std::max(0.5 * d,
                     64.0 * std::numeric_limits<double>::epsilon() *
                         (1.0 + std::abs(e))),
            q);
        line::graded_piece(e, e + sign * u, e,
                           inner ? INNER_LOG_POWER : 2, xs, ws);
        add(6);
        while (u < q) {
            const double next = std::min(2.0 * u, q);
            line::plain_piece(std::min(e + sign * u, e + sign * next),
                              std::max(e + sign * u, e + sign * next),
                              xs, ws);
            add(6);
            u = next;
        }
    };
    const bool lo_near = d_lo > 0.0, hi_near = d_hi > 0.0;
    double lo = a.x, hi = b.x;
    if (lo_near) {
        graded_end(a.x, 1.0, d_lo);
        lo = a.x + q;
    }
    if (hi_near) {
        graded_end(b.x, -1.0, d_hi);
        hi = b.x - q;
    }
    if (!(hi - lo > 1e-15 * L))
        return;
    // the rest: plain next to a replaced end, as segment_rule at the other
    // (on an inner line its graded share the same length q, on the outer
    // axis all of the rest)
    const int k_a = lo_near ? 0 : end_power(a.kind, inner),
              k_b = hi_near ? 0 : end_power(b.kind, inner);
    const int n = line::endpoint_rule(
        lo, hi, k_a, k_b, xs, ws, lo_near ? lo : a.c,
        hi_near ? hi : b.c, inner ? q / (hi - lo) : 1.0,
        lo_near ? 0.0 : a.d, hi_near ? 0.0 : b.d);
    add(n);
}

// A certified leaf's transverse frame: the reduction axis, the outer and
// inner transverse axes (the outer one split first), their extents, and
// the four outer-axis boundary cubics (wtilde_lo/hi at the leaf's two
// inner edges), which do not depend on W.
struct LeafFrame
{
    const Leaf& leaf;
    int axis, oa, ob;
    int inner_local, outer_local;
    double inner_lo, inner_hi, outer_lo, outer_hi;
    double edge_cubics[4][4];
    const double* outer_edge_cubics[4];

    LeafFrame(const Leaf& l, int axis_, int oa_, int ob_)
        : leaf(l), axis(axis_), oa(oa_), ob(ob_)
    {
        inner_local = leaf.transverse_inner_local_axis;
        outer_local = 1 - inner_local;
        const int inner_global = inner_local == 0 ? oa : ob;
        const int outer_global = inner_local == 0 ? ob : oa;
        inner_lo = leaf.lo[inner_global];
        inner_hi = leaf.hi[inner_global];
        outer_lo = leaf.lo[outer_global];
        outer_hi = leaf.hi[outer_global];
        contract_outer_axis(leaf.wtilde_lo_coeffs.data(), inner_local,
                            inner_lo, edge_cubics[0]);
        contract_outer_axis(leaf.wtilde_lo_coeffs.data(), inner_local,
                            inner_hi, edge_cubics[1]);
        contract_outer_axis(leaf.wtilde_hi_coeffs.data(), inner_local,
                            inner_lo, edge_cubics[2]);
        contract_outer_axis(leaf.wtilde_hi_coeffs.data(), inner_local,
                            inner_hi, edge_cubics[3]);
        for (int k = 0; k < 4; ++k)
            outer_edge_cubics[k] = edge_cubics[k];
    }

    int inner_global() const
    {
        return inner_local == 0 ? oa : ob;
    }
    int outer_global() const
    {
        return inner_local == 0 ? ob : oa;
    }
    // the line's transverse coordinates (va along oa, vb along ob)
    void transverse(double outer, double inner, double& va,
                    double& vb) const
    {
        va = inner_local == 0 ? inner : outer;
        vb = inner_local == 0 ? outer : inner;
    }
    // the inner-axis boundary cubics at an outer coordinate
    void inner_cubics(double outer, double lo_cubic[4],
                      double hi_cubic[4]) const
    {
        contract_outer_axis(leaf.wtilde_lo_coeffs.data(), outer_local,
                            outer, lo_cubic);
        contract_outer_axis(leaf.wtilde_hi_coeffs.data(), outer_local,
                            outer, hi_cubic);
    }
};

// Where a face curve turns at the outer coordinate o (a BP_TURNING
// breakpoint of the outer axis), how far beyond o along the outer axis the
// isosurface itself turns (dE/dr = 0; turning_shift from the face curve's
// point there): the outer integrand's square-root singularity. The
// point: on the face (lo_k or hi_k) whose inner cubic at o touches W
// best, where its derivative vanishes. 0 if none is found (reach as for
// turning_shift).
double outer_turning_shift(const double c[64], const LeafFrame& f,
                           int axis, double o, double lo_k, double hi_k,
                           double W, double reach)
{
    double cubics[2][4];
    f.inner_cubics(o, cubics[0], cubics[1]);
    double best = HUGE_VAL, t_best = 0.0, face = lo_k;
    for (int k = 0; k < 2; ++k) {
        const double* A = cubics[k];
        // A'(t) = A1 + 2 A2 t + 3 A3 t^2 = 0
        const double qa = 3.0 * A[3], qb = 2.0 * A[2], qc = A[1];
        double ts[2];
        int nt = 0;
        if (qa != 0.0) {
            const double disc = qb * qb - 4.0 * qa * qc;
            if (disc >= 0.0) {
                const double sq = std::sqrt(disc);
                ts[nt++] = (-qb - sq) / (2.0 * qa);
                ts[nt++] = (-qb + sq) / (2.0 * qa);
            }
        }
        else if (qb != 0.0)
            ts[nt++] = -qc / qb;
        for (int i = 0; i < nt; ++i) {
            const double t = ts[i];
            const double r =
                std::abs(((A[3] * t + A[2]) * t + A[1]) * t + A[0] - W);
            if (r < best) {
                best = r;
                t_best = t;
                face = k == 0 ? lo_k : hi_k;
            }
        }
    }
    if (!(best < HUGE_VAL))
        return 0.0;
    double p[3];
    p[axis] = face;
    p[f.inner_global()] = t_best;
    p[f.outer_global()] = o;
    return turning_shift(c, p, axis, f.outer_global(), W, reach);
}

// The lines of the energies without a transverse breakpoint (almost
// all): the same 6 x 6 Gauss nodes, one segment per transverse axis, so
// the same lines, their cubics built once, each with its far-line rule.
// For the totals on the Green's path, the Chebyshev series of their
// measure (FarSeries::build_lines, built on first use) can take an
// energy instead: the same lines, integrated exactly up to the series'
// truncation.
class PlainLines
{
public:
    PlainLines(const double c[64], const LeafFrame& f, double lo_k,
               double hi_k, double span, bool far_rule)
        : lo_k_(lo_k), hi_k_(hi_k), span_(span)
    {
        double pxo[6], pwo[6], pxi[6], pwi[6];
        gauss_legendre_interval(f.outer_lo, f.outer_hi, pxo, pwo);
        gauss_legendre_interval(f.inner_lo, f.inner_hi, pxi, pwi);
        far_.reserve(36);
        for (int io = 0; io < 6; ++io)
            for (int ii = 0; ii < 6; ++ii) {
                const int k = 6 * io + ii;
                f.transverse(pxo[io], pxi[ii], va_[k], vb_[k]);
                node_w_[k] = pwo[io] * pwi[ii];
                axis_coeffs(c, f.axis, f.oa, f.ob, va_[k], vb_[k],
                            A_[k]);
                far_.emplace_back(A_[k], lo_k, span, far_rule);
            }
    }

    // Every line at W into the sink: by its far-line rule where that
    // applies, otherwise by its roots.
    template<class Sink> void add(Sink& sink, std::size_t w, double W)
    {
        for (int k = 0; k < 36; ++k) {
            if (sink.far(w, far_[k], node_w_[k], va_[k], vb_[k], W,
                         lo_k_, span_))
                continue;
            sink.line(w, A_[k], node_w_[k], va_[k], vb_[k], W, lo_k_,
                      hi_k_, span_);
        }
    }

    // The lines at W by the series, if it needs at most LINE_TERMS terms
    // there (W outside the band's range [lo, hi] on the leaf); returns
    // whether it did. Re G added to regf, the leaf's volume to vol if W
    // is above the range.
    bool add_series(double W, double lo, double hi, double volume,
                    double& vol, double& regf)
    {
        if (W >= lo && W <= hi)
            return false;
        const int K = FarSeries::terms(lo, hi, W);
        if (K > FarSeries::LINE_TERMS)
            return false;
        if (!series_built_) {
            double B[36][4], w[36];
            for (int k = 0; k < 36; ++k) {
                line::restrict_cubic(A_[k], lo_k_, span_, B[k]);
                w[k] = node_w_[k] * span_;
            }
            series_.build_lines(B, w, 36, lo, hi);
            series_built_ = true;
        }
        regf += series_.sum(W, K);
        if (W > hi)
            vol += volume;
        return true;
    }

private:
    double lo_k_, hi_k_, span_;
    double A_[36][4], va_[36], vb_[36], node_w_[36];
    std::vector<FarLine> far_;
    FarSeries series_;
    bool series_built_ = false;
};

// The energies at which a leaf is plain without a breakpoint search: no
// root, within the near ellipse (E_rho, rho = NEAR_RHO) of its segment,
// of the face cubics the search examines when it finds nothing -- the
// four outer edges' and the inner ones at the outer segment's nodes; a
// cubic deviates on E_rho from the centre of its range on its segment by
// at most rho^3 times the half-range (Bernstein-Walsh), so has none once
// W is farther than that (with margins, relative and absolute, for the
// roots' rounding) -- and no turning curve's near miss (its window).
class NoSearchTest
{
public:
    NoSearchTest(const LeafFrame& f,
                 const std::vector<line::TurningCurves>& turning)
    {
        for (const double* cubic : f.outer_edge_cubics)
            add(cubic, f.outer_lo, f.outer_hi);
        const Breakpoint ends[2] = {
            {f.outer_lo, BP_END, f.outer_lo, 0.0},
            {f.outer_hi, BP_END, f.outer_hi, 0.0}};
        double xo[line::MAX_RULE_NODES], wo[line::MAX_RULE_NODES];
        const int n = segment_rule(ends[0], ends[1], false, xo, wo);
        for (int node = 0; node < n; ++node) {
            double lo_cubic[4], hi_cubic[4];
            f.inner_cubics(xo[node], lo_cubic, hi_cubic);
            add(lo_cubic, f.inner_lo, f.inner_hi);
            add(hi_cubic, f.inner_lo, f.inner_hi);
        }
        for (const line::TurningCurves& t : turning) {
            double lo, hi;
            t.near_window(NEAR_END, lo, hi);
            near_lo_ = std::min(near_lo_, lo);
            near_hi_ = std::max(near_hi_, hi);
        }
    }

    bool operator()(double W) const
    {
        if (!(W < near_lo_ || W > near_hi_))
            return false;
        for (int k = 0; k < n_; ++k)
            if (!(std::abs(W - c_[k]) >
                  rho3_ * r_[k] + 1e-14 * std::abs(c_[k])))
                return false;
        return true;
    }

private:
    // a cubic's centre and half-width of its range on [lo, hi]
    void add(const double A[4], double lo, double hi)
    {
        double B[4];
        line::restrict_cubic(A, lo, hi - lo, B);
        const auto r = line::bernstein_range01(B, 3);
        c_[n_] = 0.5 * (r[0] + r[1]);
        r_[n_++] = 0.5 * (r[1] - r[0]);
    }

    double c_[4 + 2 * line::MAX_RULE_NODES],
        r_[4 + 2 * line::MAX_RULE_NODES];
    int n_ = 0;
    double rho3_ = 1.01 * NEAR_RHO * NEAR_RHO * NEAR_RHO;
    double near_lo_ = std::numeric_limits<double>::infinity(),
           near_hi_ = -std::numeric_limits<double>::infinity();
};

// The outer breakpoints at W and what each is: an end of the leaf (no
// singularity), a face curve meeting an inner edge (a kink in N and g, x
// ln x in Re G) or a turning point (square root in N, inverse square root
// in g, log in Re G); and where the band comes close to W inside a face
// (an extremum of a turning curve) or just past the leaf's outer ends
// without reaching it, graded towards that point, as for the edge
// cubics' complex roots (a conjugate pair at an extremum, the tangent's
// real crossing past an end).
std::vector<Breakpoint> outer_breakpoints(
    const LeafFrame& f, const std::vector<line::TurningCurves>& turning,
    double W)
{
    Breakpoint edge_bp[14]; // 2 + 3*4
    const int n_edge = breakpoints_from_cubics(
        f.outer_edge_cubics, 4, f.outer_lo, f.outer_hi, W, edge_bp);
    std::vector<Breakpoint> bp(edge_bp, edge_bp + n_edge);
    if (turning.empty())
        return bp;
    const double L = f.outer_hi - f.outer_lo;
    std::vector<double> tp;
    for (const line::TurningCurves& t : turning)
        t.breakpoints(W, tp);
    for (double x : tp)
        bp.push_back(
            {f.outer_lo + x * L, BP_TURNING, f.outer_lo + x * L, 0.0});
    std::vector<std::pair<double, double>> near;
    for (const line::TurningCurves& t : turning)
        t.near_misses(W, NEAR_END, near);
    for (const auto& [x, s] : near) {
        const double xb = f.outer_lo + x * L;
        if (x == 0.0)
            bp.push_back({xb, BP_NEAR, xb - s * L, 0.0});
        else if (x == 1.0)
            bp.push_back({xb, BP_NEAR, xb + s * L, 0.0});
        else
            bp.push_back({xb, BP_TURNING, xb, s * L});
    }
    finish_kinded_breakpoints(bp, f.outer_lo, f.outer_hi);
    return bp;
}

// sink.group_by(axis), for the sinks that take it: the leaf's lines come
// grouped by their coordinate along that axis
template<class Sink>
auto lines_grouped_by(Sink& sink, int axis, int)
    -> decltype(sink.group_by(axis), void())
{
    sink.group_by(axis);
}
template<class Sink> void lines_grouped_by(Sink&, int, long)
{
}

template<class Sink>
void leaf_contribution_exact(const double c[64], const Leaf& leaf,
                             int axis, int oa, int ob, double lo_k,
                             double hi_k, double span,
                             const std::vector<double>& W_query,
                             Sink& sink, bool want_re_g, bool far_rule)
{
    const LeafFrame f(leaf, axis, oa, ob);
    lines_grouped_by(sink, f.outer_global(), 0);
    PlainLines plain_lines(c, f, lo_k, hi_k, span, far_rule);

    // The band's range on the leaf (rigorous Bernstein bounds). Energies
    // outside it need no lines on the DOS path (g = 0, N is 0 or the
    // leaf's volume). On the Green's path, and on both inside the bounds
    // (they share the nodes, so g is the same on both), an energy just
    // outside the band's actual range (a near miss) has no crossings, but
    // the face cubics' roots just outside the leaf or off the real axis
    // grade the rule towards where the band comes closest
    // (breakpoints_from_cubics).
    const std::vector<double> range_b =
        Poly3::from_tricubic(c)
            .restricted(leaf.lo.data(), leaf.hi.data())
            .bernstein();
    const auto [range_mn, range_mx] =
        std::minmax_element(range_b.begin(), range_b.end());
    const double leaf_lo = *range_mn, leaf_hi = *range_mx;
    const double leaf_volume = (leaf.hi[0] - leaf.lo[0]) *
                               (leaf.hi[1] - leaf.lo[1]) *
                               (leaf.hi[2] - leaf.lo[2]);
    // the face curves' turning points (energy-independent families)
    const LocalPatch local(c, leaf, axis, f.inner_global(),
                           f.outer_global());
    std::vector<line::TurningCurves> turning;
    for (double t0 : {0.0, 1.0}) {
        line::TurningCurves tc = face_turning(local, t0);
        if (!tc.empty())
            turning.push_back(std::move(tc));
    }
    const NoSearchTest no_search(f, turning);

    for (std::size_t w_idx = 0; w_idx < W_query.size(); ++w_idx) {
        const double W = W_query[w_idx];
        if (!want_re_g && (W < leaf_lo || W > leaf_hi)) {
            sink.skip(w_idx, W > leaf_hi, leaf_volume);
            continue;
        }
        if (no_search(W)) {
            if constexpr (std::is_same_v<Sink, TotalSink>) {
                if (want_re_g && far_rule &&
                    plain_lines.add_series(W, leaf_lo, leaf_hi,
                                           leaf_volume, sink.vol[w_idx],
                                           sink.regf[w_idx]))
                    continue;
            }
            plain_lines.add(sink, w_idx, W);
            continue;
        }
        const std::vector<Breakpoint> outer_bp =
            outer_breakpoints(f, turning, W);
        const int n_obp = static_cast<int>(outer_bp.size());

        // the outer rule: where the isosurface turns just beyond a face
        // curve's turning point (outer_turning_shift), a square root in
        // the outer integrand there
        std::vector<double> oshift(n_obp, 0.0);
        // (used up to the length of the segment next to the breakpoint)
        for (int k = 0; k < n_obp; ++k)
            if (outer_bp[k].kind == BP_TURNING &&
                outer_bp[k].d == 0.0) {
                const double reach = std::max(
                    k > 0 ? outer_bp[k].x - outer_bp[k - 1].x : 0.0,
                    k + 1 < n_obp ? outer_bp[k + 1].x - outer_bp[k].x
                                  : 0.0);
                oshift[k] = outer_turning_shift(
                    c, f, axis, outer_bp[k].x, lo_k, hi_k, W, reach);
            }
        // inner breakpoints at every outer node
        std::vector<double> xo_all, wo_all;
        for (int oseg = 0; oseg + 1 < n_obp; ++oseg) {
            const Breakpoint &a = outer_bp[oseg],
                             &b = outer_bp[oseg + 1];
            auto near = [&](double d) {
                return d > 1e-13 * (b.x - a.x) && d < b.x - a.x ? d
                                                                : 0.0;
            };
            const double d_lo = near(-oshift[oseg]),
                         d_hi = near(oshift[oseg + 1]);
            if (d_lo > 0.0 || d_hi > 0.0) {
                near_miss_rule(a, b, d_lo, d_hi, false, xo_all, wo_all);
                continue;
            }
            double x[line::MAX_RULE_NODES], w[line::MAX_RULE_NODES];
            const int n = segment_rule(a, b, false, x, w);
            xo_all.insert(xo_all.end(), x, x + n);
            wo_all.insert(wo_all.end(), w, w + n);
        }
        const int n_nodes = static_cast<int>(xo_all.size());
        std::vector<std::array<Breakpoint, 8>> bp_all(n_nodes);
        std::vector<int> n_bp_all(n_nodes);
        bool plain = n_obp == 2 && outer_bp[0].kind == BP_END &&
                     outer_bp[1].kind == BP_END;
        for (int node = 0; node < n_nodes; ++node) {
            double lo_cubic[4], hi_cubic[4];
            f.inner_cubics(xo_all[node], lo_cubic, hi_cubic);
            const double* inner_cubics[2] = {lo_cubic, hi_cubic};
            n_bp_all[node] = breakpoints_from_cubics(
                inner_cubics, 2, f.inner_lo, f.inner_hi, W,
                bp_all[node].data());
            plain = plain && n_bp_all[node] == 2 &&
                    bp_all[node][0].kind == BP_END &&
                    bp_all[node][1].kind == BP_END;
        }
        if (plain) {
            plain_lines.add(sink, w_idx, W);
            continue;
        }
        // the inner breakpoints are face crossings: a kink in N, a jump in
        // g, a log in Re G; and where the isosurface turns just beyond one
        // (face_turning_shift), a square root in g there; not at a
        // conjugate pair (d > 0), where the face does not reach W
        std::vector<double> xi, wi, shift;
        for (int node = 0; node < n_nodes; ++node) {
            const Breakpoint* breakpoints = bp_all[node].data();
            const int nb = n_bp_all[node];
            shift.assign(nb, 0.0);
            double lo_cubic[4], hi_cubic[4];
            bool have_cubics = false;
            for (int k = 0; k < nb; ++k)
                if (breakpoints[k].kind == BP_EDGE &&
                    breakpoints[k].d == 0.0) {
                    if (!have_cubics) {
                        f.inner_cubics(xo_all[node], lo_cubic,
                                       hi_cubic);
                        have_cubics = true;
                    }
                    // (used up to twice the graded share of the segment
                    // next to the breakpoint)
                    const double reach =
                        2.0 * line::GRADED_SHARE *
                        std::max(k > 0 ? breakpoints[k].x -
                                             breakpoints[k - 1].x
                                       : 0.0,
                                 k + 1 < nb ? breakpoints[k + 1].x -
                                                  breakpoints[k].x
                                            : 0.0);
                    shift[k] = face_turning_shift(
                        c, axis, f.inner_global(), f.outer_global(),
                        xo_all[node], breakpoints[k].x, lo_k, hi_k,
                        lo_cubic, hi_cubic, W, reach);
                }
            for (int seg = 0; seg + 1 < nb; ++seg) {
                const Breakpoint &a = breakpoints[seg],
                                 &b = breakpoints[seg + 1];
                const double q = line::GRADED_SHARE * (b.x - a.x);
                // beyond the segment's ends, and near: between rounding
                // and twice the graded share
                auto near = [&](double d) {
                    return d > 1e-13 * (b.x - a.x) && d < 2.0 * q ? d
                                                                  : 0.0;
                };
                const double d_lo = near(-shift[seg]),
                             d_hi = near(shift[seg + 1]);
                xi.clear();
                wi.clear();
                if (d_lo > 0.0 || d_hi > 0.0)
                    near_miss_rule(a, b, d_lo, d_hi, true, xi, wi);
                else {
                    double xs[line::MAX_RULE_NODES],
                        ws[line::MAX_RULE_NODES];
                    const int n = segment_rule(a, b, true, xs, ws);
                    xi.assign(xs, xs + n);
                    wi.assign(ws, ws + n);
                }
                const int n = static_cast<int>(xi.size());
                for (int ii = 0; ii < n; ++ii) {
                    double va, vb, A[4];
                    f.transverse(xo_all[node], xi[ii], va, vb);
                    axis_coeffs(c, axis, oa, ob, va, vb, A);
                    sink.line(w_idx, A, wo_all[node] * wi[ii], va, vb,
                              W, lo_k, hi_k, span);
                }
            }
        }
    }
}

// The leaf's line integrals along its certified axis, into the sink.
template<class Sink>
void leaf_contribution(const double c[64], const Leaf& leaf,
                       const std::vector<double>& W_query, Sink& sink,
                       bool want_re_g, bool far_rule)
{
    const int axis = leaf.axis;
    int oa, ob;
    other_axes(axis, oa, ob);
    const double lo_k = leaf.lo[axis], hi_k = leaf.hi[axis];
    const double span = hi_k - lo_k;

    leaf_contribution_exact(c, leaf, axis, oa, ob, lo_k, hi_k, span,
                            W_query, sink, want_re_g, far_rule);
}

// The band at the fallback leaf's n_sample^3 sample points, the centres of
// as many equal cells (the midpoint rule: equal weights, unlike a lattice
// that includes the faces); cube-local coordinates in xyz when given.
std::vector<double> fallback_samples(const double c[64],
                                     const Leaf& leaf, int n_sample,
                                     std::vector<double>* xyz = nullptr)
{
    const double dlo[3] = {leaf.lo[0], leaf.lo[1], leaf.lo[2]};
    const double span[3] = {leaf.hi[0] - leaf.lo[0],
                            leaf.hi[1] - leaf.lo[1],
                            leaf.hi[2] - leaf.lo[2]};
    const int total = n_sample * n_sample * n_sample;
    std::vector<double> Wvals(static_cast<std::size_t>(total));
    if (xyz)
        xyz->resize(3 * static_cast<std::size_t>(total));
    int idx = 0;
    for (int a = 0; a < n_sample; ++a) {
        const double x = dlo[0] + span[0] * (a + 0.5) / n_sample;
        const double xp[4] = {1.0, x, x * x, x * x * x};
        for (int b = 0; b < n_sample; ++b) {
            const double y = dlo[1] + span[1] * (b + 0.5) / n_sample;
            const double yp[4] = {1.0, y, y * y, y * y * y};
            for (int cc = 0; cc < n_sample; ++cc) {
                const double z =
                    dlo[2] + span[2] * (cc + 0.5) / n_sample;
                const double zp[4] = {1.0, z, z * z, z * z * z};
                double val = 0.0;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        for (int k = 0; k < 4; ++k)
                            val += c[i * 16 + j * 4 + k] * xp[i] *
                                   yp[j] * zp[k];
                if (xyz) {
                    (*xyz)[3 * idx] = x;
                    (*xyz)[3 * idx + 1] = y;
                    (*xyz)[3 * idx + 2] = z;
                }
                Wvals[static_cast<std::size_t>(idx++)] = val;
            }
        }
    }
    return Wvals;
}

// The fallback spreads its samples' masses onto equally spaced nodes c_j =
// lo + (j + 1) h, h = (hi - lo) / FALLBACK_BINS, inside their range [lo,
// hi] (each sample linearly onto its two nearest nodes, those beyond the end
// nodes wholly onto them), and each node's mass over the hat of half-width
// h around it: a continuous, piecewise-linear density that vanishes at lo,
// hi and beyond. N, g and Re G are its exact integral, value and principal
// value, all continuous in W (Re G and g a Hilbert pair of the same
// density). Unlike the samples' count in a window of their typical spacing
// (about one sample) and their sum of 1 / (W - w), they do not jump or
// spike where W meets a sample; h is no finer than the sampling resolves (a
// sample lattice puts many samples at nearly equal values).
constexpr int FALLBACK_BINS = 2 * FALLBACK_SAMPLES;

// A fallback leaf whose samples are all equal (h = 0) has g a box of this
// width around their value.
constexpr double FALLBACK_POINT_WIDTH = 1e-9;

struct FallbackNodes
{
    double lo, h; // h = 0: every sample at lo, one node there
    int n;

    FallbackNodes(double lo_, double hi_)
        : lo(lo_),
          h(hi_ > lo_ ? (hi_ - lo_) / FALLBACK_BINS : 0.0),
          n(hi_ > lo_ ? FALLBACK_BINS - 1 : 1)
    {
    }

    double node(int j) const
    {
        return lo + (j + 1) * h;
    }

    // the sample w's nodes j and j + 1, and its share f on j
    void split(double w, int& j, double& f) const
    {
        if (n == 1) {
            j = 0;
            f = 1.0;
            return;
        }
        const double x =
            std::clamp((w - lo) / h - 1.0, 0.0, double(n - 1));
        j = std::min(static_cast<int>(x), n - 2);
        f = 1.0 - (x - j);
    }

    // Per unit mass on node j: the density at W, its integral below W, and
    // its principal value PV int hat_j(w) / (W - w) dw, with t = (W - c_j) /
    // h, (phi(t + 1) - 2 phi(t) + phi(t - 1)) / h, phi(x) = x ln|x| (log1p
    // terms away from the hat, where they cancel to ~1 / t).
    double density(double W, int j) const
    {
        const double d = W - node(j);
        if (h == 0.0)
            return std::abs(d) < 0.5 * FALLBACK_POINT_WIDTH
                       ? 1.0 / FALLBACK_POINT_WIDTH
                       : 0.0;
        return std::max(0.0, 1.0 - std::abs(d) / h) / h;
    }

    double cumulative(double W, int j) const
    {
        const double d = W - node(j);
        if (h == 0.0)
            return d > 0.0 ? 1.0 : 0.0;
        const double t = d / h;
        if (t <= -1.0)
            return 0.0;
        if (t >= 1.0)
            return 1.0;
        return t <= 0.0 ? 0.5 * (1.0 + t) * (1.0 + t)
                        : 1.0 - 0.5 * (1.0 - t) * (1.0 - t);
    }

    double kernel(double W, int j) const
    {
        const double d = W - node(j);
        if (h == 0.0)
            return d == 0.0 ? 0.0 : 1.0 / d;
        const double t = d / h;
        if (std::abs(t) > 2.0)
            return (t * std::log1p(-1.0 / (t * t)) +
                    std::log1p(1.0 / t) - std::log1p(-1.0 / t)) /
                   h;
        auto phi = [](double x) {
            return x == 0.0 ? 0.0 : x * std::log(std::abs(x));
        };
        return (phi(t + 1.0) - 2.0 * phi(t) + phi(t - 1.0)) / h;
    }
};

FallbackNodes fallback_nodes(const std::vector<double>& Wvals)
{
    const auto [mn, mx] =
        std::minmax_element(Wvals.begin(), Wvals.end());
    return FallbackNodes(*mn, *mx);
}

// (the energies W_query[w] for w in which)
void fallback_contribution(const double c[64], const Leaf& leaf,
                           const std::vector<double>& W_query,
                           const std::vector<std::size_t>& which,
                           std::vector<double>& vol,
                           std::vector<double>& regf,
                           std::vector<double>& dos, bool want_re_g,
                           int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    const std::vector<double> Wvals =
        fallback_samples(c, leaf, n_sample);
    const double dv = box_vol / total;
    const FallbackNodes nodes = fallback_nodes(Wvals);
    std::vector<double> mass(nodes.n, 0.0);
    for (double wv : Wvals) {
        int j;
        double f;
        nodes.split(wv, j, f);
        mass[j] += f;
        if (f < 1.0)
            mass[j + 1] += 1.0 - f;
    }
    for (const std::size_t w : which) {
        const double W = W_query[w];
        double n_sum = 0.0, g_sum = 0.0, regf_sum = 0.0;
        for (int j = 0; j < nodes.n; ++j) {
            n_sum += mass[j] * nodes.cumulative(W, j);
            g_sum += mass[j] * nodes.density(W, j);
            if (want_re_g)
                regf_sum += mass[j] * nodes.kernel(W, j);
        }
        vol[w] += n_sum * dv;
        dos[w] += g_sum * dv;
        regf[w] += regf_sum * dv;
    }
}

// The fallback's corner weights: the same density as fallback_contribution,
// each sample's mass weighted by the corner functions at its position
// (whose sum over corners is 1, so the corners add up to the fallback's Re
// G and g). The energies W_query[w] for w in which.
void fallback_corners(const double c[64], const Leaf& leaf,
                      const std::vector<double>& W_query,
                      const std::vector<std::size_t>& which,
                      CornerSink& sink, int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    std::vector<double> xyz;
    const std::vector<double> Wvals =
        fallback_samples(c, leaf, n_sample, &xyz);
    const FallbackNodes nodes = fallback_nodes(Wvals);
    // the corner functions' masses on the nodes
    std::vector<double> mass(8 * nodes.n, 0.0);
    for (int s = 0; s < total; ++s) {
        const double* x = &xyz[3 * s];
        int j;
        double share;
        nodes.split(Wvals[s], j, share);
        for (int cc = 0; cc < 8; ++cc) {
            const double f = ((cc >> 2) ? x[0] : 1.0 - x[0]) *
                             (((cc >> 1) & 1) ? x[1] : 1.0 - x[1]) *
                             ((cc & 1) ? x[2] : 1.0 - x[2]);
            mass[8 * j + cc] += share * f;
            if (share < 1.0)
                mass[8 * (j + 1) + cc] += (1.0 - share) * f;
        }
    }
    const double dv = box_vol / total;
    const std::size_t n_e = sink.n_e;
    for (const std::size_t w : which) {
        const double W = W_query[w];
        double pv[8] = {}, delta[8] = {};
        for (int j = 0; j < nodes.n; ++j) {
            const double g = nodes.density(W, j);
            const double k = sink.want_re_g ? nodes.kernel(W, j) : 0.0;
            for (int cc = 0; cc < 8; ++cc) {
                delta[cc] += g * mass[8 * j + cc];
                pv[cc] += k * mass[8 * j + cc];
            }
        }
        for (int cc = 0; cc < 8; ++cc) {
            sink.delta[cc * n_e + w] += delta[cc] * dv;
            if (sink.want_re_g)
                sink.pv[cc * n_e + w] += pv[cc] * dv;
        }
    }
}

// The fallback's quadrature points: the samples whose nodes' hats reach W
// (those within 2 h of it), each with its share of the density at W (so
// that, weighted by the corner functions, they are fallback_corners).
void fallback_points(const double c[64], const Leaf& leaf,
                     const std::vector<double>& W_query,
                     const PointCallback& emit,
                     int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    std::vector<double> xyz;
    const std::vector<double> Wraw =
        fallback_samples(c, leaf, n_sample, &xyz);
    const FallbackNodes nodes = fallback_nodes(Wraw);
    const double dv = box_vol / total;
    const double reach =
        nodes.h > 0.0 ? 2.0 * nodes.h : FALLBACK_POINT_WIDTH;
    // the samples sorted by value once: each energy's samples are then a
    // contiguous run
    std::vector<int> order(static_cast<std::size_t>(total));
    for (int i = 0; i < total; ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return Wraw[a] < Wraw[b]; });
    std::vector<double> Wsorted(static_cast<std::size_t>(total));
    for (int i = 0; i < total; ++i)
        Wsorted[i] = Wraw[order[i]];
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        auto it =
            std::lower_bound(Wsorted.begin(), Wsorted.end(), W - reach);
        for (; it != Wsorted.end() && *it <= W + reach; ++it) {
            int j;
            double share;
            nodes.split(*it, j, share);
            double weight = share * nodes.density(W, j);
            if (share < 1.0)
                weight += (1.0 - share) * nodes.density(W, j + 1);
            if (weight == 0.0)
                continue;
            const int s = order[std::size_t(it - Wsorted.begin())];
            emit(w, {xyz[3 * s], xyz[3 * s + 1], xyz[3 * s + 2]},
                 weight * dv);
        }
    }
}

// fallback_corners with the supercell phase: each sample's corner weights
// times e^{i theta.x} e^{-i theta.b_c}, onto the nodes. Only the energies
// W_query[which[q]].
void fallback_phase_corners(const double c[64], const Leaf& leaf,
                            const std::vector<double>& W_query,
                            const std::vector<std::size_t>& which,
                            PhaseCornerSink& sink,
                            int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    const std::size_t n_r = sink.theta.size(), nf = 8 * n_r;
    const std::size_t n_e = sink.n_e;
    std::vector<double> xyz;
    const std::vector<double> Wvals =
        fallback_samples(c, leaf, n_sample, &xyz);
    const double dv = box_vol / total;
    const FallbackNodes nodes = fallback_nodes(Wvals);
    // the samples' f on the nodes (reused by the thread's next leaves)
    thread_local std::vector<C> f, mass;
    thread_local std::array<std::vector<C>, 3> axis_phase;
    const PhaseTables& t = sink.tables;
    f.resize(nf);
    mass.assign(nodes.n * nf, C(0.0));
    for (int s = 0; s < total; ++s) {
        // f[r * 8 + c] = phi_c e^{i theta_r.x} e^{-i theta_r.b_c}, the
        // phase as the product of the axes' factors
        const double* x = &xyz[3 * s];
        for (int a = 0; a < 3; ++a) {
            axis_phase[a].resize(t.values[a].size());
            for (std::size_t k = 0; k < t.values[a].size(); ++k)
                axis_phase[a][k] =
                    std::polar(1.0, t.values[a][k] * x[a]);
        }
        double phi[8];
        for (int cc = 0; cc < 8; ++cc)
            phi[cc] = ((cc >> 2) ? x[0] : 1.0 - x[0]) *
                      (((cc >> 1) & 1) ? x[1] : 1.0 - x[1]) *
                      ((cc & 1) ? x[2] : 1.0 - x[2]);
        for (std::size_t r = 0; r < n_r; ++r) {
            const C ph = axis_phase[0][t.index[0][r]] *
                         axis_phase[1][t.index[1][r]] *
                         axis_phase[2][t.index[2][r]];
            for (int cc = 0; cc < 8; ++cc)
                f[r * 8 + cc] = phi[cc] * ph * sink.back[r][cc];
        }
        int j;
        double share;
        nodes.split(Wvals[s], j, share);
        C* m = &mass[j * nf];
        for (std::size_t q = 0; q < nf; ++q)
            m[q] += share * f[q];
        if (share < 1.0)
            for (std::size_t q = 0; q < nf; ++q)
                m[nf + q] += (1.0 - share) * f[q];
    }
    for (const std::size_t w : which) {
        const double W = W_query[w];
        for (int j = 0; j < nodes.n; ++j) {
            const double g = nodes.density(W, j) * dv;
            const double k =
                sink.want_re_g ? nodes.kernel(W, j) * dv : 0.0;
            const C* m = &mass[j * nf];
            for (std::size_t q = 0; q < nf; ++q) {
                const std::size_t out = q * n_e + w;
                if (g != 0.0)
                    sink.delta[out] += g * m[q];
                if (sink.want_re_g)
                    sink.pv[out] += k * m[q];
            }
        }
    }
}

// --- The far rule of boxes (whole cubes, or fallback leaves) ---
//
// At an energy W outside a box's range, int_box phi_c(x) e^{i theta.x} /
// (W - E(x)) dx (the delta part is 0) by a tensor Gauss-Legendre rule, with
// a rigorous error bound as for FarLine's on a line: on the polyellipse
// E_r^3 (the box mapped to [0, 1]^3, foci 0 and 1 along each axis) |t| +
// |1 - t| <= a = (r + 1/r) / 2 and |Im t| <= (r - 1/r) / 4, so that
// |E - c| <= R a^9 (Bernstein form; [c - R, c + R] the box's range), each
// trilinear factor of phi_c is at most 1 + s_a ((a - 1) / 2 + (r - 1/r) /
// 4) (s_a the box's span, in cube-local coordinates), and |e^{i theta.x}|
// at most e^{sum_a |theta_a| s_a (r - 1/r) / 4}. The pole stays outside
// while R a^9 < G = |W - c|, with |1 / (W - E)| <= 1 / (G - R a^9), and
// the tensor rule's error is at most three times the one-dimensional bound
// (32/15) M r^{-2n} / (r^2 - 1) (times the volume); it must stay below
// 1e-15 vol / (the largest distance from W to the range), as FarLine's.

// the largest rule of the boxes: 32 nodes per axis
constexpr int BOX_FAR_MAX_RULE = 6;

// The smallest rule (an index of line::GAUSS_RULE_SIZES) within the
// tolerance at W, or -1 if none is.
int box_far_rule(double lo, double hi, double W,
                 const std::array<double, 3>& span,
                 const std::array<double, 3>& max_theta)
{
    if (W >= lo && W <= hi)
        return -1;
    const double c = 0.5 * (lo + hi), R = 0.5 * (hi - lo);
    const double G = std::abs(W - c);
    const double tol =
        1e-15 / std::max(std::abs(W - lo), std::abs(W - hi));
    double n_needed = std::numeric_limits<double>::infinity();
    for (double r : {1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0,
                     12.0, 16.0, 32.0}) {
        const double a = 0.5 * (r + 1.0 / r), im = 0.25 * (r - 1.0 / r);
        const double reach = R * std::pow(a, 9);
        if (!(reach < 0.95 * G))
            break; // and for every larger r
        double M = 1.0 / (G - reach);
        for (int ax = 0; ax < 3; ++ax)
            M *= (1.0 + span[ax] * (0.5 * (a - 1.0) + im)) *
                 std::exp(max_theta[ax] * span[ax] * im);
        const double bound = 3.0 * (32.0 / 15.0) * M / (r * r - 1.0);
        n_needed =
            std::min(n_needed, std::log(std::max(bound / tol, 1.0)) /
                                   (2.0 * std::log(r)));
    }
    for (int k = 0; k <= BOX_FAR_MAX_RULE; ++k)
        if (line::GAUSS_RULE_SIZES[k] >= n_needed)
            return k;
    return -1;
}

// The band on the box's tensor grid of the rule, [(i n + j) n + k].
void box_values(const double c[64], const std::array<double, 3>& lo,
                const std::array<double, 3>& hi, int rule,
                std::vector<double>& out)
{
    box::values(c, lo, hi, rule, out);
}

// The far rule's estimated cost at one energy (complex multiply-adds):
// the contractions along the last two axes, then one sum per (R, c).
double box_far_cost(int rule, const PhaseTables& t)
{
    return box::contraction_cost(rule, t);
}

// The phase corner weights' pv of the box at the energies W_query[w] of
// far (w, rule): per axis, the rule's nodes times the trilinear factor
// and the phase of each distinct theta[a], contracted with 1 / (W - E)
// along the last axis, then the middle one, then summed along the first
// for each (R, c).
void box_far_phase(const double c[64], const std::array<double, 3>& lo,
                   const std::array<double, 3>& hi,
                   const std::vector<double>& W_query,
                   const std::vector<std::pair<std::size_t, int>>& far,
                   const PhaseTables& t, std::vector<C>& pv,
                   std::size_t n_e)
{
    thread_local std::vector<double> values, inv;
    for (int rule = 0; rule <= BOX_FAR_MAX_RULE; ++rule) {
        if (std::none_of(far.begin(), far.end(), [&](const auto& f) {
                return f.second == rule;
            }))
            continue;
        box::PhaseContraction contraction(t, lo, hi, rule);
        box_values(c, lo, hi, rule, values);
        inv.resize(values.size());
        for (const auto& [w, f_rule] : far) {
            if (f_rule != rule)
                continue;
            const double W = W_query[w];
            for (std::size_t p = 0; p < values.size(); ++p)
                inv[p] = 1.0 / (W - values[p]);
            contraction.add(inv.data(), pv.data() + w, n_e);
        }
    }
}

// A fallback leaf's energies: in far those outside its range (by a margin
// beyond the reach of the samples' g), with want_re_g the far rule's size
// where it is within tolerance (without, -1); in near the others, for the
// samples. The band's range on it (Bernstein bounds) in lo, hi.
void split_fallback_energies(
    const Poly3& poly, const Leaf& leaf,
    const std::vector<double>& W_query, bool want_re_g, bool far_rule,
    const std::array<double, 3>& max_theta,
    std::vector<std::pair<std::size_t, int>>& far,
    std::vector<std::size_t>& near, double& lo, double& hi)
{
    far.clear();
    near.clear();
    const std::vector<double> b =
        poly.restricted(leaf.lo.data(), leaf.hi.data()).bernstein();
    const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
    lo = *mn;
    hi = *mx;
    constexpr double total =
        double(FALLBACK_SAMPLES) * FALLBACK_SAMPLES * FALLBACK_SAMPLES;
    const double margin = std::max((*mx - *mn) / total, 1e-9);
    const std::array<double, 3> span{leaf.hi[0] - leaf.lo[0],
                                     leaf.hi[1] - leaf.lo[1],
                                     leaf.hi[2] - leaf.lo[2]};
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        const bool outside = W < *mn - margin || W > *mx + margin;
        if (outside && !want_re_g) {
            far.emplace_back(w, -1);
            continue;
        }
        const int rule =
            outside && far_rule
                ? box_far_rule(*mn, *mx, W, span, max_theta)
                : -1;
        if (rule >= 0)
            far.emplace_back(w, rule);
        else
            near.push_back(w);
    }
}

// The far rule without a phase (theta = 0): the corners' pv into
// pv[c n_e + w].
void box_far_corners(
    const double c[64], const Leaf& leaf,
    const std::vector<double>& W_query,
    const std::vector<std::pair<std::size_t, int>>& far,
    std::vector<double>& pv)
{
    static const std::vector<std::array<double, 3>> zero{
        {0.0, 0.0, 0.0}};
    static const PhaseTables tables(zero);
    const std::size_t n_e = W_query.size();
    thread_local std::vector<C> out;
    out.assign(8 * n_e, C(0.0));
    box_far_phase(c, leaf.lo, leaf.hi, W_query, far, tables, out, n_e);
    for (const auto& f : far)
        for (int cc = 0; cc < 8; ++cc)
            pv[cc * n_e + f.first] += out[cc * n_e + f.first].real();
}

// Re G of a box (a cube or a leaf; the band's range on it [lo, hi]) at
// the energies W_query[w] of far (w, rule), added to regf[w]: by the
// series where it needs at most FarSeries::MAX_TERMS terms (the moments
// from the largest of their rules), the others by their tensor rule.
void box_far_regf(const double c[64], const std::array<double, 3>& blo,
                  const std::array<double, 3>& bhi, double lo,
                  double hi, const std::vector<double>& W_query,
                  const std::vector<std::pair<std::size_t, int>>& far,
                  std::vector<double>& regf)
{
    thread_local std::vector<std::pair<std::size_t, int>> series,
        direct;
    series.clear();
    direct.clear();
    int rule_s = -1, terms_s = 0;
    for (const auto& [w, rule] : far) {
        const int K = FarSeries::terms(lo, hi, W_query[w]);
        if (K <= FarSeries::MAX_TERMS) {
            series.emplace_back(w, K);
            rule_s = std::max(rule_s, rule);
            terms_s = std::max(terms_s, K);
        }
        else
            direct.emplace_back(w, rule);
    }
    if (!series.empty()) {
        thread_local FarSeries s;
        s.build(c, blo, bhi, rule_s, lo, hi, terms_s);
        for (const auto& [w, K] : series)
            regf[w] += s.sum(W_query[w], K);
    }
    if (direct.empty())
        return;
    const double volume =
        (bhi[0] - blo[0]) * (bhi[1] - blo[1]) * (bhi[2] - blo[2]);
    thread_local std::vector<double> values, weights;
    for (int rule = 0; rule <= BOX_FAR_MAX_RULE; ++rule) {
        if (std::none_of(
                direct.begin(), direct.end(),
                [&](const auto& f) { return f.second == rule; }))
            continue;
        box_values(c, blo, bhi, rule, values);
        const line::GaussRule01& g = line::gauss_rule01(rule);
        const std::size_t n = g.x.size();
        weights.resize(n * n * n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = 0; k < n; ++k)
                    weights[(i * n + j) * n + k] =
                        volume * g.w[i] * g.w[j] * g.w[k];
        for (const auto& [w, f_rule] : direct) {
            if (f_rule != rule)
                continue;
            const double W = W_query[w];
            double sum = 0.0;
            for (std::size_t q = 0; q < values.size(); ++q)
                sum += weights[q] / (W - values[q]);
            regf[w] += sum;
        }
    }
}

// The leaves' phase corner weights; a fallback leaf's energies far from
// its range by the far rule (if any is within tolerance; with want_re_g
// false they get nothing), the others by its samples.
void scan_phase_leaves(const double coeffs[64], const Poly3& poly,
                       const std::vector<Leaf>& leaves,
                       const std::vector<double>& W_query,
                       const PhaseTables& tables, std::vector<C>& pv,
                       std::vector<C>& delta, bool want_re_g,
                       bool far_rule)
{
    const std::size_t n_e = W_query.size();
    std::vector<std::size_t> near;
    std::vector<std::pair<std::size_t, int>> far;
    double lo = 0.0, hi = 0.0;
    corner::Spread<1> spread_pv(pv, n_e), spread_delta(delta, n_e);
    for (const Leaf& leaf : leaves) {
        int oa = 1, ob = 2;
        double lo_k = 0.0, hi_k = 1.0;
        if (leaf.axis >= 0) {
            other_axes(leaf.axis, oa, ob);
            lo_k = leaf.lo[leaf.axis];
            hi_k = leaf.hi[leaf.axis];
        }
        PhaseCornerSink sink(leaf.axis, oa, ob, n_e, tables, pv, delta,
                             want_re_g, lo_k, hi_k, spread_pv,
                             spread_delta);
        if (leaf.axis >= 0) {
            const corner::Phases ph(leaf.axis, oa, ob, lo_k,
                                    hi_k - lo_k, tables.theta,
                                    tables.back);
            spread_pv.begin(ph);
            spread_delta.begin(ph);
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
            spread_pv.finish();
            spread_delta.finish();
            continue;
        }
        split_fallback_energies(poly, leaf, W_query, want_re_g,
                                far_rule, tables.max_abs, far, near, lo,
                                hi);
        if (want_re_g && !far.empty())
            box_far_phase(coeffs, leaf.lo, leaf.hi, W_query, far,
                          tables, pv, n_e);
        if (!near.empty()) {
            fallback_phase_corners(coeffs, leaf, W_query, near, sink);
        }
    }
}

} // namespace

PatchRange patch_range(const double coeffs[64])
{
    const std::vector<double> b =
        Poly3::from_tricubic(coeffs).bernstein();
    const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
    constexpr double total =
        double(FALLBACK_SAMPLES) * FALLBACK_SAMPLES * FALLBACK_SAMPLES;
    // (beyond the fallback's g, which vanishes outside its samples' range
    // but for a constant band: a box 1e-9 wide)
    return {*mn, *mx, std::max((*mx - *mn) / total, 1e-9)};
}

void cube_far_energies(const double coeffs[64],
                       const std::vector<double>& W_query,
                       std::vector<double>& vol,
                       std::vector<double>& regf,
                       std::vector<std::size_t>& near)
{
    near.clear();
    const std::vector<double> b =
        Poly3::from_tricubic(coeffs).bernstein();
    const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
    // the energies with a far rule, the others near
    thread_local std::vector<std::pair<std::size_t, int>> far;
    far.clear();
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const int rule = box_far_rule(*mn, *mx, W_query[w],
                                      {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        if (rule < 0) {
            near.push_back(w);
            continue;
        }
        far.emplace_back(w, rule);
        if (W_query[w] > *mx)
            vol[w] += 1.0; // the whole cube below W
    }
    box_far_regf(coeffs, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, *mn, *mx,
                 W_query, far, regf);
}

void cube_scan(const double coeffs[64], const std::vector<Leaf>& leaves,
               const std::vector<double>& W_query,
               std::vector<double>& vol, std::vector<double>& regf,
               std::vector<double>& dos, bool want_re_g, bool far_rule)
{
    TotalSink sink{vol, regf, dos, want_re_g};
    const Poly3 poly = Poly3::from_tricubic(coeffs);
    std::vector<std::size_t> near;
    std::vector<std::pair<std::size_t, int>> far;
    double lo = 0.0, hi = 0.0;
    for (const Leaf& leaf : leaves) {
        if (leaf.axis >= 0) {
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
            continue;
        }
        // the energies far from the leaf's range: g = 0, N = 0 or the
        // leaf, Re G by the far rule
        split_fallback_energies(poly, leaf, W_query, want_re_g,
                                far_rule, {0.0, 0.0, 0.0}, far, near,
                                lo, hi);
        if (want_re_g && !far.empty())
            box_far_regf(coeffs, leaf.lo, leaf.hi, lo, hi, W_query, far,
                         regf);
        const double leaf_volume = (leaf.hi[0] - leaf.lo[0]) *
                                   (leaf.hi[1] - leaf.lo[1]) *
                                   (leaf.hi[2] - leaf.lo[2]);
        for (const auto& f : far)
            if (W_query[f.first] > hi)
                vol[f.first] += leaf_volume;
        if (!near.empty()) {
            fallback_contribution(coeffs, leaf, W_query, near, vol,
                                  regf, dos, want_re_g);
        }
    }
}

void cube_scan_points(const double coeffs[64],
                      const std::vector<Leaf>& leaves,
                      const std::vector<double>& W_query,
                      const PointCallback& emit)
{
    for (const Leaf& leaf : leaves) {
        if (leaf.axis < 0) {
            fallback_points(coeffs, leaf, W_query, emit);
            continue;
        }
        int oa, ob;
        other_axes(leaf.axis, oa, ob);
        PointSink sink{leaf.axis, oa, ob, emit};
        leaf_contribution(coeffs, leaf, W_query, sink, false, true);
    }
}

void cube_scan_corners(const double coeffs[64],
                       const std::vector<Leaf>& leaves,
                       const std::vector<double>& W_query,
                       std::vector<double>& pv,
                       std::vector<double>& delta, bool want_re_g,
                       bool far_rule)
{
    const std::size_t n_e = W_query.size();
    const Poly3 poly = Poly3::from_tricubic(coeffs);
    std::vector<std::size_t> near;
    std::vector<std::pair<std::size_t, int>> far;
    double lo = 0.0, hi = 0.0;
    for (const Leaf& leaf : leaves) {
        int oa = 1, ob = 2;
        if (leaf.axis >= 0)
            other_axes(leaf.axis, oa, ob);
        CornerSink sink{leaf.axis, oa, ob, n_e, pv, delta, want_re_g};
        if (leaf.axis >= 0) {
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
            continue;
        }
        split_fallback_energies(poly, leaf, W_query, want_re_g,
                                far_rule, {0.0, 0.0, 0.0}, far, near,
                                lo, hi);
        if (want_re_g && !far.empty())
            box_far_corners(coeffs, leaf, W_query, far, pv);
        if (!near.empty())
            fallback_corners(coeffs, leaf, W_query, near, sink);
    }
}

void cube_scan_phase_corners(
    const double coeffs[64], const std::vector<Leaf>& leaves,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g,
    bool far_rule)
{
    const PhaseTables tables(theta);
    scan_phase_leaves(coeffs, Poly3::from_tricubic(coeffs), leaves,
                      W_query, tables, pv, delta, want_re_g, far_rule);
}

void cube_phase_corners(const double coeffs[64], int max_depth,
                        const std::vector<double>& W_query,
                        const std::vector<std::array<double, 3>>& theta,
                        std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta,
                        bool want_re_g)
{
    cube_phase_corners(coeffs, max_depth, W_query, PhaseTables(theta),
                       pv, delta, want_re_g);
}

void cube_phase_corners(const double coeffs[64], int max_depth,
                        const std::vector<double>& W_query,
                        const PhaseTables& tables,
                        std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta,
                        bool want_re_g)
{
    const Poly3 poly = Poly3::from_tricubic(coeffs);
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(coeffs, max_depth);
    if (!want_re_g) {
        scan_phase_leaves(coeffs, poly, leaves, W_query, tables, pv,
                          delta, false, true);
        return;
    }
    // Each energy far from the cube's range by the far rule of the whole
    // cube where that is the cheaper (against 36 lines per certified
    // leaf, the samples per fallback leaf, at each energy); the others by
    // the leaves.
    const std::size_t n_e = W_query.size();
    const std::vector<double> b = poly.bernstein();
    const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
    double leaf_cost = 0.0;
    for (const Leaf& leaf : leaves)
        leaf_cost += leaf.axis >= 0
                         ? 36.0
                         : double(FALLBACK_SAMPLES) * FALLBACK_SAMPLES *
                               FALLBACK_SAMPLES;
    leaf_cost *= 8.0 * double(tables.theta.size());
    std::vector<std::pair<std::size_t, int>> far;
    std::vector<std::size_t> near;
    for (std::size_t w = 0; w < n_e; ++w) {
        const int rule = box_far_rule(*mn, *mx, W_query[w],
                                      {1.0, 1.0, 1.0}, tables.max_abs);
        if (rule >= 0 && box_far_cost(rule, tables) < leaf_cost)
            far.emplace_back(w, rule);
        else
            near.push_back(w);
    }
    if (!far.empty())
        box_far_phase(coeffs, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, W_query,
                      far, tables, pv, n_e);
    if (near.empty())
        return;
    if (near.size() == n_e) {
        scan_phase_leaves(coeffs, poly, leaves, W_query, tables, pv,
                          delta, true, true);
        return;
    }
    // the near energies on their own, then back into [(r 8 + c) n_e + w]
    const std::size_t m = near.size(), rows = pv.size() / n_e;
    std::vector<double> e_near(m);
    for (std::size_t i = 0; i < m; ++i)
        e_near[i] = W_query[near[i]];
    thread_local std::vector<std::complex<double>> pv_near, delta_near;
    pv_near.assign(rows * m, 0.0);
    delta_near.assign(rows * m, 0.0);
    scan_phase_leaves(coeffs, poly, leaves, e_near, tables, pv_near,
                      delta_near, true, true);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t i = 0; i < m; ++i) {
            pv[row * n_e + near[i]] += pv_near[row * m + i];
            delta[row * n_e + near[i]] += delta_near[row * m + i];
        }
}

} // namespace tres_serols
