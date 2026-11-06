#include "quadrature.hpp"

#include "cardano.hpp"
#include "cubic_line.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "poly3.hpp"
#include "turning_curves.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>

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
#ifdef TRES_SEROLS_PROFILE
thread_local QuadratureProfile profile;
#define TSRLS_LAP(field) lap.to(&profile.field)
#define TSRLS_COUNT(field) ++profile.field
#define TSRLS_LAP_START line::Lap lap(true)
#define TSRLS_LAP_RESET                                                \
    {                                                                  \
        double ignored_ = 0.0;                                         \
        lap.to(&ignored_);                                             \
    }
#else
#define TSRLS_LAP(field)
#define TSRLS_COUNT(field)
#define TSRLS_LAP_START
#define TSRLS_LAP_RESET
#endif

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
    TSRLS_LAP_START;
    TSRLS_COUNT(n_lines);
    const double A0 = A[0], A1 = A[1], A2 = A[2], A3 = A[3];
    const double Wtilde_lo =
        A0 + A1 * lo_k + A2 * lo_k * lo_k + A3 * lo_k * lo_k * lo_k;

    TSRLS_LAP(lines);
    const LineRoots lr = line_roots(A3, A2, A1, A0 - W);
    const auto& z = lr.z;
    double root = 0.0;
    const bool has_root = pick_crossing(z, lo_k, hi_k, root);
    const bool inside_at_lo = Wtilde_lo < W;
    double length = has_root
                        ? (inside_at_lo ? root - lo_k : hi_k - root)
                        : (inside_at_lo ? span : 0.0);
    length = std::clamp(length, 0.0, span);
    TSRLS_LAP(roots);
    vol_out += node_w * length;
    if (want_re_g)
        regf_out += node_w * regf_line(lr, lo_k, hi_k);
    TSRLS_LAP(re_g);
    dos_out += node_w * dos_from_roots(z, A1, A2, A3, lo_k, hi_k);
    TSRLS_LAP(rest);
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
// crossing NEAR_END of the segment's length past an end lies on: the
// 6-point rule's error goes as rho^-12, and a conjugate pair over the
// middle of the segment, a distance D off it, lies on that ellipse for D =
// 0.56 of the length (D = 0.25 left a logarithm off by 1e-3 of the
// segment's integral; plain beyond the ellipse, 3e-6). This also covers the
// near misses, energies just outside the band's range on the leaf: on E =
// (x - 1/2)^2 + 0.3 y + 0.1 z, W = -0.02 (2 % below its minimum, in the
// middle of an edge) puts the edge cubics' roots 0.14 off the real axis and
// the inner lines' crossings up to 0.2 beyond their ends; 0.1 for NEAR_END
// left Re G off by 7e-3, 0.25 by 3e-7.
constexpr double NEAR_END = 0.25;

// A conjugate pair closer to the real axis than this share of the range is
// taken for a double root split by rounding, and graded as a real point.
constexpr double DOUBLE_ROOT = 1e-6;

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
                                      DOUBLE_ROOT * (hi - lo)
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
// own GL quadrature. This is what fixes the moving-boundary jitter a
// fixed grid cannot track (see the README's "How it works").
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
        dos_moments_from_roots(lr.z, A[1], A[2], A[3], lo_k, hi_k, d0,
                               d1);
        spread(delta, w, node_w, va, vb, d0, d1);
        if (want_re_g)
            spread(pv, w, node_w, va, vb, regf_line(lr, lo_k, hi_k),
                   regf1_line(lr, lo_k, hi_k));
    }
};

// The quadrature points of delta(W - E) themselves: each real root of a
// line in the leaf, with the transverse coordinates of the line and the
// weight node_w / |dE/dx| (the same roots as dos_moments_from_roots).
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
        for (const C& zi : z) {
            if (!is_crossing(zi, lo_k, hi_k))
                continue;
            const double r = zi.real();
            const double deriv =
                std::abs(A[1] + 2.0 * A[2] * r + 3.0 * A[3] * r * r);
            if (deriv <= 1e-300)
                continue;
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
// The R-dependent factors, the same for every leaf of every cube: per R,
// e^{-i theta.b_c}; per axis, the distinct theta[a] (and each R's index
// among them) and the largest |theta[a]|.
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
    // per line: the moments per kappa; the transverse phase per distinct
    // theta[oa] and theta[ob], and per R (buffers reused by the lines)
    std::vector<C> m0, m1, m2, m3, ea, eb, tau;

    PhaseCornerSink(int axis_, int oa_, int ob_, std::size_t n_e_,
                    const PhaseTables& tables_, std::vector<C>& pv_,
                    std::vector<C>& delta_, bool want_re_g_,
                    double lo_k, double hi_k)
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
          tables(tables_)
    {
        if (axis >= 0)
            for (double kappa : kappas)
                lines.emplace_back(lo_k, hi_k, kappa);
    }

    // tau[r] = e^{i (theta_r[oa] va + theta_r[ob] vb)}, as the product of
    // the two axes' factors (one sincos per distinct theta, not per R)
    void phases(double va, double vb)
    {
        const std::vector<double>& A = tables.values[oa];
        const std::vector<double>& B = tables.values[ob];
        ea.resize(A.size());
        eb.resize(B.size());
        for (std::size_t k = 0; k < A.size(); ++k)
            ea[k] = std::polar(1.0, A[k] * va);
        for (std::size_t k = 0; k < B.size(); ++k)
            eb[k] = std::polar(1.0, B[k] * vb);
        const std::vector<int>& ia = tables.index[oa];
        const std::vector<int>& ib = tables.index[ob];
        tau.resize(theta.size());
        for (std::size_t r = 0; r < theta.size(); ++r)
            tau[r] = ea[ia[r]] * eb[ib[r]];
    }
    // out[(r 8 + c) n_e + w] += node_w phi_c tau[r] back[r][c] with the
    // axis moments p0, p1 per kappa (after phases(va, vb))
    void spread(std::vector<C>& out, std::size_t w, double node_w,
                double va, double vb, const std::vector<C>& p0,
                const std::vector<C>& p1) const
    {
        double g[8];
        int high[8];
        for (int c = 0; c < 8; ++c) {
            const int b[3] = {c >> 2, (c >> 1) & 1, c & 1};
            g[c] = node_w * (b[oa] ? va : 1.0 - va) *
                   (b[ob] ? vb : 1.0 - vb);
            high[c] = b[axis];
        }
        for (std::size_t r = 0; r < theta.size(); ++r) {
            const int k = kappa_of[r];
            const C tk[2] = {(p0[k] - p1[k]) * tau[r], p1[k] * tau[r]};
            C* o = &out[r * 8 * n_e + w];
            for (int c = 0; c < 8; ++c)
                o[c * n_e] += g[c] * back[r][c] * tk[high[c]];
        }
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
        phases(va, vb);
        spread(pv, w, node_w, va, vb, m0, m1);
        return true;
    }
    void line(std::size_t w, const double A[4], double node_w,
              double va, double vb, double W, double lo_k, double hi_k,
              double)
    {
        const LineRoots lr = line_roots(A[3], A[2], A[1], A[0] - W);
        const auto& z = lr.z;
        // the crossings (the criterion of dos_from_roots)
        double cr[3], inv[3];
        int n_cr = 0;
        for (const C& zi : z) {
            if (is_crossing(zi, lo_k, hi_k)) {
                const double r = zi.real();
                const double deriv = std::abs(A[1] + 2.0 * A[2] * r +
                                              3.0 * A[3] * r * r);
                if (deriv > 1e-300) {
                    cr[n_cr] = r;
                    inv[n_cr++] = 1.0 / deriv;
                }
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
        phases(va, vb);
        if (n_cr > 0)
            spread(delta, w, node_w, va, vb, m0, m1);
        if (want_re_g)
            spread(pv, w, node_w, va, vb, m2, m3);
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
// crossing just outside, and t^2 at the ends of a tightly certified
// leaf; none at other ends. The same on both paths: they share the nodes,
// so g is the same on both.
constexpr int INNER_LOG_POWER = 4;
inline int end_power(int kind, bool tight, bool inner)
{
    if (kind == BP_END)
        return tight ? 2 : 0;
    return inner && kind != BP_TURNING ? INNER_LOG_POWER : 2;
}

// A certification margin below which a leaf's own edges get the endpoint
// substitution too (a critical point just outside; see Leaf::margin).
constexpr double TIGHT_MARGIN = 0.1;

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
// towards their singular points: on an inner line, over the first
// line::GRADED_SHARE of the segment (the logarithm of t^4 needs it, which
// over the whole segment would sample its far end poorly); on an outer
// segment over all of it (t^2, 6 nodes), which keeps the outer integrals'
// errors at ~1e-5 of Re G's maximum on the closed-form cube while the
// split there would make the Green's path ~15 % slower for ~3x less. A
// conjugate pair takes line::sinh_piece on the first GRADED_SHARE on
// both: on E = (x - 1/2)^2 + (z - 1/2)^2 + 0.3 y, whose minimum is inside
// the face y = 0, the near misses below it were up to 1.3e-4 of Re G's
// maximum off its closed form graded towards a real point instead (t^4
// inner, t^2 outer), now 2e-8.
inline int segment_rule(const Breakpoint& a, const Breakpoint& b,
                        bool tight, bool inner,
                        double x[line::MAX_RULE_NODES],
                        double w[line::MAX_RULE_NODES])
{
    return line::endpoint_rule(
        a.x, b.x, end_power(a.kind, tight, inner),
        end_power(b.kind, tight, inner), x, w, a.c, b.c,
        inner ? line::GRADED_SHARE : 1.0, a.d, b.d);
}

template<class Sink>
void leaf_contribution_exact(const double c[64], const Leaf& leaf,
                             int axis, int oa, int ob, double lo_k,
                             double hi_k, double span,
                             const std::vector<double>& W_query,
                             Sink& sink, bool want_re_g, bool far_rule)
{
    const int inner_local = leaf.transverse_inner_local_axis;
    const int outer_local = 1 - inner_local;
    const int inner_global = (inner_local == 0) ? oa : ob;
    const int outer_global = (inner_local == 0) ? ob : oa;
    const double inner_lo = leaf.lo[inner_global],
                 inner_hi = leaf.hi[inner_global];
    const double outer_lo = leaf.lo[outer_global],
                 outer_hi = leaf.hi[outer_global];

    // Outer-axis boundary cubics, W-independent (computed once per leaf):
    // wtilde_lo/hi each restricted to inner=inner_lo and inner=inner_hi.
    double edge_lo_at_inner_lo[4], edge_lo_at_inner_hi[4];
    double edge_hi_at_inner_lo[4], edge_hi_at_inner_hi[4];
    contract_outer_axis(leaf.wtilde_lo_coeffs.data(), inner_local,
                        inner_lo, edge_lo_at_inner_lo);
    contract_outer_axis(leaf.wtilde_lo_coeffs.data(), inner_local,
                        inner_hi, edge_lo_at_inner_hi);
    contract_outer_axis(leaf.wtilde_hi_coeffs.data(), inner_local,
                        inner_lo, edge_hi_at_inner_lo);
    contract_outer_axis(leaf.wtilde_hi_coeffs.data(), inner_local,
                        inner_hi, edge_hi_at_inner_hi);
    const double* outer_edge_cubics[4] = {
        edge_lo_at_inner_lo, edge_lo_at_inner_hi, edge_hi_at_inner_lo,
        edge_hi_at_inner_hi};

    // Energies with no transverse breakpoint (almost all) use the same
    // Gauss nodes -- one segment per transverse axis -- so the same lines:
    // their cubics built once, each with its far-line rule.
    double pxo[6], pwo[6], pxi[6], pwi[6];
    gauss_legendre_interval(outer_lo, outer_hi, pxo, pwo);
    gauss_legendre_interval(inner_lo, inner_hi, pxi, pwi);
    double plain_A[36][4], plain_va[36], plain_vb[36];
    std::vector<FarLine> far;
    far.reserve(36);
    for (int io = 0; io < 6; ++io)
        for (int ii = 0; ii < 6; ++ii) {
            const int k = 6 * io + ii;
            plain_va[k] = (inner_local == 0) ? pxi[ii] : pxo[io];
            plain_vb[k] = (inner_local == 0) ? pxo[io] : pxi[ii];
            axis_coeffs(c, axis, oa, ob, plain_va[k], plain_vb[k],
                        plain_A[k]);
            far.emplace_back(plain_A[k], lo_k, span, far_rule);
        }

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
    const auto range_mn =
        std::min_element(range_b.begin(), range_b.end());
    const auto range_mx =
        std::max_element(range_b.begin(), range_b.end());
    const double leaf_lo = *range_mn, leaf_hi = *range_mx;
    const double leaf_volume = (leaf.hi[0] - leaf.lo[0]) *
                               (leaf.hi[1] - leaf.lo[1]) *
                               (leaf.hi[2] - leaf.lo[2]);
    // the face curves' turning points (energy-independent families)
    const LocalPatch local(c, leaf, axis, inner_global, outer_global);
    std::vector<line::TurningCurves> turning;
    for (double t0 : {0.0, 1.0}) {
        line::TurningCurves tc = face_turning(local, t0);
        if (!tc.empty())
            turning.push_back(std::move(tc));
    }
    TSRLS_LAP_START;
    for (std::size_t w_idx = 0; w_idx < W_query.size(); ++w_idx) {
        const double W = W_query[w_idx];
        if (!want_re_g && (W < leaf_lo || W > leaf_hi)) {
            sink.skip(w_idx, W > leaf_hi, leaf_volume);
            continue;
        }
        // The outer breakpoints and what each is: an end of the leaf (no
        // singularity), a face curve meeting an inner edge (a kink in N
        // and g, x ln x in Re G) or a turning point (square root in N,
        // inverse square root in g, log in Re G).
        Breakpoint edge_bp[14]; // 2 + 3*4
        const int n_edge = breakpoints_from_cubics(
            outer_edge_cubics, 4, outer_lo, outer_hi, W, edge_bp);
        std::vector<Breakpoint> outer_bp(edge_bp, edge_bp + n_edge);
        if (!turning.empty()) {
            std::vector<double> tp;
            for (const line::TurningCurves& t : turning)
                t.breakpoints(W, tp);
            for (double x : tp)
                outer_bp.push_back(
                    {outer_lo + x * (outer_hi - outer_lo), BP_TURNING,
                     outer_lo + x * (outer_hi - outer_lo), 0.0});
            // where the band comes close to W inside a face (an extremum
            // of a turning curve) or just past the leaf's outer ends,
            // without reaching it: graded towards that point, as for the
            // edge cubics' complex roots (a conjugate pair at an
            // extremum, the tangent's real crossing past an end)
            std::vector<std::pair<double, double>> near;
            for (const line::TurningCurves& t : turning)
                t.near_misses(W, NEAR_END, near);
            const double L = outer_hi - outer_lo;
            for (const auto& [x, s] : near) {
                const double xb = outer_lo + x * L;
                if (x == 0.0)
                    outer_bp.push_back({xb, BP_NEAR, xb - s * L, 0.0});
                else if (x == 1.0)
                    outer_bp.push_back({xb, BP_NEAR, xb + s * L, 0.0});
                else
                    outer_bp.push_back({xb, BP_TURNING, xb, s * L});
            }
            finish_kinded_breakpoints(outer_bp, outer_lo, outer_hi);
        }
        const int n_obp = static_cast<int>(outer_bp.size());
        const bool tight = leaf.margin < TIGHT_MARGIN;
        TSRLS_COUNT(n_leaf_energies);

        // inner breakpoints at every outer node
        std::vector<double> xo_all, wo_all;
        for (int oseg = 0; oseg + 1 < n_obp; ++oseg) {
            double x[line::MAX_RULE_NODES], w[line::MAX_RULE_NODES];
            const int n = segment_rule(
                outer_bp[oseg], outer_bp[oseg + 1], tight, false, x, w);
            xo_all.insert(xo_all.end(), x, x + n);
            wo_all.insert(wo_all.end(), w, w + n);
        }
        const int n_nodes = static_cast<int>(xo_all.size());
        std::vector<std::array<Breakpoint, 8>> bp_all(n_nodes);
        std::vector<int> n_bp_all(n_nodes);
        bool plain = n_obp == 2 && outer_bp[0].kind == BP_END &&
                     outer_bp[1].kind == BP_END;
        for (int node = 0; node < n_nodes; ++node) {
            double wlo_cubic[4], whi_cubic[4];
            contract_outer_axis(leaf.wtilde_lo_coeffs.data(),
                                outer_local, xo_all[node], wlo_cubic);
            contract_outer_axis(leaf.wtilde_hi_coeffs.data(),
                                outer_local, xo_all[node], whi_cubic);
            const double* inner_cubics[2] = {wlo_cubic, whi_cubic};
            n_bp_all[node] = breakpoints_from_cubics(
                inner_cubics, 2, inner_lo, inner_hi, W,
                bp_all[node].data());
            plain = plain && n_bp_all[node] == 2 &&
                    bp_all[node][0].kind == BP_END &&
                    bp_all[node][1].kind == BP_END;
        }
        TSRLS_LAP(breakpoints);

        if (plain) {
#ifdef TRES_SEROLS_PROFILE
            ++profile.n_plain;
#endif
            for (int k = 0; k < 36; ++k) {
                const double node_w = pwo[k / 6] * pwi[k % 6];
                TSRLS_LAP_RESET;
                if (sink.far(w_idx, far[k], node_w, plain_va[k],
                             plain_vb[k], W, lo_k, span)) {
                    TSRLS_LAP(far);
                    TSRLS_COUNT(n_far_lines);
                    continue;
                }
                sink.line(w_idx, plain_A[k], node_w, plain_va[k],
                          plain_vb[k], W, lo_k, hi_k, span);
            }
            TSRLS_LAP_RESET;
            continue;
        }
        for (int node = 0; node < n_nodes; ++node) {
            const double outer_val = xo_all[node];
            const Breakpoint* breakpoints = bp_all[node].data();
            const int n_bp = n_bp_all[node];
            for (int seg = 0; seg + 1 < n_bp; ++seg) {
                // the inner breakpoints are face crossings: a kink in N,
                // a jump in g, a log in Re G
                double xi[line::MAX_RULE_NODES],
                    wi[line::MAX_RULE_NODES];
                const int n =
                    segment_rule(breakpoints[seg], breakpoints[seg + 1],
                                 tight, true, xi, wi);
                for (int ii = 0; ii < n; ++ii) {
                    const double va =
                        (inner_local == 0) ? xi[ii] : outer_val;
                    const double vb =
                        (inner_local == 0) ? outer_val : xi[ii];
                    double A[4];
                    axis_coeffs(c, axis, oa, ob, va, vb, A);
                    sink.line(w_idx, A, wo_all[node] * wi[ii], va, vb,
                              W, lo_k, hi_k, span);
                }
            }
        }
        TSRLS_LAP_RESET; // (the lines time themselves)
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
    double n_needed = 1e300;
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

// The far rule's estimated cost at one energy (complex multiply-adds):
// the contractions along the last two axes, then one sum per (R, c).
double box_far_cost(int rule, const PhaseTables& t)
{
    const double n = line::GAUSS_RULE_SIZES[rule];
    const double m1 = 2.0 * double(t.values[1].size()),
                 m2 = 2.0 * double(t.values[2].size());
    return n * n * n * m2 + n * n * m1 * m2 +
           8.0 * n * double(t.theta.size());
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
    thread_local std::array<std::vector<C>, 3> basis;
    thread_local std::vector<C> along2, along1;
    const std::size_t n_r = t.theta.size();
    for (int rule = 0; rule <= BOX_FAR_MAX_RULE; ++rule) {
        if (std::none_of(far.begin(), far.end(), [&](const auto& f) {
                return f.second == rule;
            }))
            continue;
        const line::GaussRule01& g = line::gauss_rule01(rule);
        const std::size_t n = g.x.size();
        std::array<std::size_t, 3> m;
        for (int a = 0; a < 3; ++a) {
            // basis[a][i m_a + b K_a + k] = s_a w_i phi_b(x_i)
            // e^{i theta_k x_i}
            const std::size_t K = t.values[a].size();
            m[a] = 2 * K;
            basis[a].resize(n * m[a]);
            const double s = hi[a] - lo[a];
            for (std::size_t i = 0; i < n; ++i) {
                const double x = lo[a] + s * g.x[i];
                for (int b = 0; b < 2; ++b)
                    for (std::size_t k = 0; k < K; ++k)
                        basis[a][i * m[a] + b * K + k] =
                            s * g.w[i] * (b ? x : 1.0 - x) *
                            std::polar(1.0, t.values[a][k] * x);
            }
        }
        box_values(c, lo, hi, rule, values);
        inv.resize(values.size());
        along2.resize(n * n * m[2]);
        along1.resize(n * m[1] * m[2]);
        for (const auto& [w, f_rule] : far) {
            if (f_rule != rule)
                continue;
            const double W = W_query[w];
            for (std::size_t p = 0; p < values.size(); ++p)
                inv[p] = 1.0 / (W - values[p]);
            // along2[(i n + j) m2 + q] = sum_k inv[ijk] basis2[k, q]
            std::fill(along2.begin(), along2.end(), C(0.0));
            for (std::size_t ij = 0; ij < n * n; ++ij) {
                C* out = &along2[ij * m[2]];
                for (std::size_t k = 0; k < n; ++k) {
                    const double f = inv[ij * n + k];
                    const C* b = &basis[2][k * m[2]];
                    for (std::size_t q = 0; q < m[2]; ++q)
                        out[q] += f * b[q];
                }
            }
            // along1[(i m1 + p) m2 + q] = sum_j basis1[j, p]
            // along2[(i n + j) m2 + q]
            std::fill(along1.begin(), along1.end(), C(0.0));
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) {
                    const C* src = &along2[(i * n + j) * m[2]];
                    for (std::size_t p = 0; p < m[1]; ++p) {
                        const C b = basis[1][j * m[1] + p];
                        C* out = &along1[(i * m[1] + p) * m[2]];
                        for (std::size_t q = 0; q < m[2]; ++q)
                            out[q] += b * src[q];
                    }
                }
            for (std::size_t r = 0; r < n_r; ++r)
                for (int cc = 0; cc < 8; ++cc) {
                    const std::size_t i0 =
                        (cc >> 2) * t.values[0].size() + t.index[0][r];
                    const std::size_t i1 =
                        ((cc >> 1) & 1) * t.values[1].size() +
                        t.index[1][r];
                    const std::size_t i2 =
                        (cc & 1) * t.values[2].size() + t.index[2][r];
                    C sum = 0.0;
                    for (std::size_t i = 0; i < n; ++i)
                        sum += basis[0][i * m[0] + i0] *
                               along1[(i * m[1] + i1) * m[2] + i2];
                    pv[(r * 8 + cc) * n_e + w] += t.back[r][cc] * sum;
                }
        }
    }
}

// A fallback leaf's energies: in far those outside its range (by a margin
// beyond the reach of the samples' g), with want_re_g the far rule's size
// where it is within tolerance (without, -1); in near the others, for the
// samples. Its range's top in hi.
void split_fallback_energies(
    const Poly3& poly, const Leaf& leaf,
    const std::vector<double>& W_query, bool want_re_g, bool far_rule,
    const std::array<double, 3>& max_theta,
    std::vector<std::pair<std::size_t, int>>& far,
    std::vector<std::size_t>& near, double& hi)
{
    far.clear();
    near.clear();
    const std::vector<double> b =
        poly.restricted(leaf.lo.data(), leaf.hi.data()).bernstein();
    const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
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
    double hi = 0.0;
    for (const Leaf& leaf : leaves) {
        int oa = 1, ob = 2;
        double lo_k = 0.0, hi_k = 1.0;
        if (leaf.axis >= 0) {
            other_axes(leaf.axis, oa, ob);
            lo_k = leaf.lo[leaf.axis];
            hi_k = leaf.hi[leaf.axis];
        }
        PhaseCornerSink sink(leaf.axis, oa, ob, n_e, tables, pv, delta,
                             want_re_g, lo_k, hi_k);
        if (leaf.axis >= 0) {
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
            continue;
        }
        split_fallback_energies(poly, leaf, W_query, want_re_g,
                                far_rule, tables.max_abs, far, near,
                                hi);
        if (want_re_g && !far.empty())
            box_far_phase(coeffs, leaf.lo, leaf.hi, W_query, far,
                          tables, pv, n_e);
        if (!near.empty()) {
            TSRLS_LAP_START;
            fallback_phase_corners(coeffs, leaf, W_query, near, sink);
            TSRLS_LAP(fallback);
            TSRLS_COUNT(n_fallback_leaves);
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

void cube_scan(const double coeffs[64], const std::vector<Leaf>& leaves,
               const std::vector<double>& W_query,
               std::vector<double>& vol, std::vector<double>& regf,
               std::vector<double>& dos, bool want_re_g, bool far_rule)
{
    TotalSink sink{vol, regf, dos, want_re_g};
    const Poly3 poly = Poly3::from_tricubic(coeffs);
    const std::size_t n_e = W_query.size();
    std::vector<std::size_t> near;
    std::vector<std::pair<std::size_t, int>> far;
    std::vector<double> pv;
    double hi = 0.0;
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
                                hi);
        if (want_re_g && !far.empty()) {
            pv.assign(8 * n_e, 0.0);
            box_far_corners(coeffs, leaf, W_query, far, pv);
            for (const auto& f : far)
                for (int cc = 0; cc < 8; ++cc)
                    regf[f.first] += pv[cc * n_e + f.first];
        }
        const double leaf_volume = (leaf.hi[0] - leaf.lo[0]) *
                                   (leaf.hi[1] - leaf.lo[1]) *
                                   (leaf.hi[2] - leaf.lo[2]);
        for (const auto& f : far)
            if (W_query[f.first] > hi)
                vol[f.first] += leaf_volume;
        if (!near.empty()) {
            TSRLS_LAP_START;
            fallback_contribution(coeffs, leaf, W_query, near, vol,
                                  regf, dos, want_re_g);
            TSRLS_LAP(fallback);
            TSRLS_COUNT(n_fallback_leaves);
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
    double hi = 0.0;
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
                                hi);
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
    const PhaseTables tables(theta);
    const Poly3 poly = Poly3::from_tricubic(coeffs);
    const std::vector<Leaf> leaves =
        build_leaf_decomposition(coeffs, max_depth);
    if (want_re_g) {
        // the whole cube by the far rule, if every energy is far from its
        // range and the rule is the cheaper (against 36 lines per
        // certified leaf, the samples per fallback leaf)
        const std::vector<double> b = poly.bernstein();
        const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
        std::vector<std::pair<std::size_t, int>> far;
        double cost = 0.0;
        for (std::size_t w = 0; w < W_query.size(); ++w) {
            const int rule = box_far_rule(
                *mn, *mx, W_query[w], {1.0, 1.0, 1.0}, tables.max_abs);
            if (rule < 0)
                break;
            far.emplace_back(w, rule);
            cost += box_far_cost(rule, tables);
        }
        double leaf_cost = 0.0;
        for (const Leaf& leaf : leaves)
            leaf_cost += leaf.axis >= 0
                             ? 36.0
                             : double(FALLBACK_SAMPLES) *
                                   FALLBACK_SAMPLES * FALLBACK_SAMPLES;
        leaf_cost *=
            8.0 * double(theta.size()) * double(W_query.size());
        if (far.size() == W_query.size() && cost < leaf_cost) {
            box_far_phase(coeffs, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
                          W_query, far, tables, pv, W_query.size());
            return;
        }
    }
    scan_phase_leaves(coeffs, poly, leaves, W_query, tables, pv, delta,
                      want_re_g, true);
}

#ifdef TRES_SEROLS_PROFILE
QuadratureProfile& quadrature_profile()
{
    return profile;
}
#endif

} // namespace tres_serols
