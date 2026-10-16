#include "quadrature.hpp"

#include "cardano.hpp"
#include "cubic_line.hpp"
#include "line_tools.hpp"
#include "phase_line.hpp"
#include "poly3.hpp"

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
    const auto z = cardano_roots(A3, A2, A1, A0 - W);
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
        regf_out +=
            node_w * regf_from_roots(z[0], z[1], z[2], A3, lo_k, hi_k);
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

// Breakpoints along [lo,hi] where any of `cubics` crosses W, plus the
// range endpoints, sorted and deduplicated. `out` must have capacity
// >= 2 + 3*n_cubics. Used both for the inner-axis split (2 boundary
// cubics: wtilde_lo/hi at the current outer value) and the outer-axis
// split (4 boundary cubics: wtilde_lo/hi at each of the leaf's two
// inner-axis edges) -- see leaf_contribution_exact.
int breakpoints_from_cubics(const double* const cubics[], int n_cubics,
                            double lo, double hi, double W,
                            double out[])
{
    int n = 0;
    out[n++] = lo;
    out[n++] = hi;
    for (int ci = 0; ci < n_cubics; ++ci) {
        const double* cubic = cubics[ci];
        const auto z =
            cardano_roots(cubic[3], cubic[2], cubic[1], cubic[0] - W);
        for (const auto& zi : z)
            if (std::abs(zi.imag()) < 1e-6 && zi.real() > lo + 1e-9 &&
                zi.real() < hi - 1e-9)
                out[n++] = zi.real();
    }
    std::sort(out, out + n);
    int m = 1;
    for (int i = 1; i < n; ++i)
        if (out[i] - out[m - 1] > 1e-9)
            out[m++] = out[i];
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
// stationary along the inner axis; TurningCurves, traced once per leaf),
// where it folds back without touching an inner edge. Segments ending at
// those points get the smoothstep substitution.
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
        const auto z = cardano_roots(A[3], A[2], A[1], A[0] - W);
        double d0, d1;
        dos_moments_from_roots(z, A[1], A[2], A[3], lo_k, hi_k, d0, d1);
        spread(delta, w, node_w, va, vb, d0, d1);
        if (want_re_g)
            spread(
                pv, w, node_w, va, vb,
                regf_from_roots(z[0], z[1], z[2], A[3], lo_k, hi_k),
                regf1_from_roots(z[0], z[1], z[2], A[3], lo_k, hi_k));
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
        const auto z = cardano_roots(A[3], A[2], A[1], A[0] - W);
        for (const C& zi : z) {
            if (std::abs(zi.imag()) >= 1e-6 ||
                zi.real() <= lo_k - 1e-9 || zi.real() >= hi_k + 1e-9)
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
struct PhaseCornerSink
{
    int axis, oa, ob;
    std::size_t n_e;
    const std::vector<std::array<double, 3>>& theta;
    std::vector<C>& pv;    // [(r * 8 + c) * n_e + w]
    std::vector<C>& delta; // same
    bool want_re_g;
    std::vector<double> kappas;         // the distinct theta[axis]
    std::vector<int> kappa_of;          // per R
    std::vector<PhaseLine> lines;       // per kappa
    std::vector<std::array<C, 8>> back; // e^{-i theta.b_c} per R

    PhaseCornerSink(int axis_, int oa_, int ob_, std::size_t n_e_,
                    const std::vector<std::array<double, 3>>& theta_,
                    std::vector<C>& pv_, std::vector<C>& delta_,
                    bool want_re_g_, double lo_k, double hi_k)
        : axis(axis_),
          oa(oa_),
          ob(ob_),
          n_e(n_e_),
          theta(theta_),
          pv(pv_),
          delta(delta_),
          want_re_g(want_re_g_)
    {
        for (const auto& th : theta) {
            int k = -1;
            if (axis >= 0)
                for (std::size_t i = 0; i < kappas.size(); ++i)
                    if (kappas[i] == th[axis])
                        k = int(i);
            if (k < 0 && axis >= 0) {
                k = int(kappas.size());
                kappas.push_back(th[axis]);
                lines.emplace_back(lo_k, hi_k, th[axis]);
            }
            kappa_of.push_back(k);
            std::array<C, 8> b8;
            for (int c = 0; c < 8; ++c)
                b8[c] = std::polar(1.0, -(th[0] * (c >> 2) +
                                          th[1] * ((c >> 1) & 1) +
                                          th[2] * (c & 1)));
            back.push_back(b8);
        }
    }

    void spread(std::vector<C>& out, std::size_t w, double node_w,
                double va, double vb, std::size_t r, C m0, C m1) const
    {
        const C tau =
            std::polar(1.0, theta[r][oa] * va + theta[r][ob] * vb);
        for (int c = 0; c < 8; ++c) {
            const int b[3] = {c >> 2, (c >> 1) & 1, c & 1};
            const double ta = b[oa] ? va : 1.0 - va;
            const double tb = b[ob] ? vb : 1.0 - vb;
            const C tk = b[axis] ? m1 : m0 - m1;
            out[(r * 8 + c) * n_e + w] +=
                node_w * ta * tb * tau * back[r][c] * tk;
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
        std::vector<C> s0(kappas.size()), s1(kappas.size());
        for (std::size_t k = 0; k < kappas.size(); ++k)
            if (kappas[k] == 0.0) {
                s0[k] = t0;
                s1[k] = t1;
            }
            else
                f.moments_phase(W, kappas[k], lo_k, span, true, s0[k],
                                s1[k]);
        for (std::size_t r = 0; r < theta.size(); ++r) {
            const int k = kappa_of[r];
            spread(pv, w, node_w, va, vb, r, span * s0[k],
                   span * (lo_k * s0[k] + span * s1[k]));
        }
        return true;
    }
    void line(std::size_t w, const double A[4], double node_w,
              double va, double vb, double W, double lo_k, double hi_k,
              double)
    {
        const auto z = cardano_roots(A[3], A[2], A[1], A[0] - W);
        // the crossings (the criterion of dos_from_roots)
        double cr[3], inv[3];
        int n_cr = 0;
        for (const C& zi : z) {
            const bool real_ok = std::abs(zi.imag()) < 1e-6;
            const bool in_box =
                zi.real() > lo_k - 1e-9 && zi.real() < hi_k + 1e-9;
            if (real_ok && in_box) {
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
        std::vector<C> d0(nk), d1(nk), p0(nk), p1(nk);
        for (std::size_t k = 0; k < nk; ++k) {
            for (int i = 0; i < n_cr; ++i) {
                const C e = inv[i] * std::polar(1.0, kappas[k] * cr[i]);
                d0[k] += e;
                d1[k] += cr[i] * e;
            }
            if (!want_re_g)
                continue;
            if (kappas[k] == 0.0) {
                p0[k] =
                    regf_from_roots(z[0], z[1], z[2], A[3], lo_k, hi_k);
                p1[k] = regf1_from_roots(z[0], z[1], z[2], A[3], lo_k,
                                         hi_k);
            }
            else
                pv_phase_moments(z[0], z[1], z[2], A[3], lines[k],
                                 p0[k], p1[k]);
        }
        for (std::size_t r = 0; r < theta.size(); ++r) {
            const int k = kappa_of[r];
            spread(delta, w, node_w, va, vb, r, d0[k], d1[k]);
            if (want_re_g)
                spread(pv, w, node_w, va, vb, r, p0[k], p1[k]);
        }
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

class TurningCurves
{
public:
    // W at the family's points at outer position x, ordered by position
    using Slice = std::function<void(double, std::vector<double>&)>;

    explicit TurningCurves(Slice slice, int n_samples = 32)
        : slice_(std::move(slice))
    {
        std::vector<double> xs;
        for (int j = 0; j <= n_samples; ++j)
            xs.push_back(double(j) / n_samples);
        std::vector<std::vector<double>> ws(xs.size());
        for (std::size_t j = 0; j < xs.size(); ++j)
            slice_(xs[j], ws[j]);
        std::vector<double> extra;
        for (std::size_t j = 0; j + 1 < xs.size(); ++j)
            if (ws[j].size() != ws[j + 1].size()) {
                // the number of points changes: bracket where
                double a = xs[j], b = xs[j + 1];
                const std::size_t na = ws[j].size();
                std::vector<double> w;
                for (int it = 0; it < 50 && b - a > 1e-13; ++it) {
                    const double m = 0.5 * (a + b);
                    slice_(m, w);
                    (w.size() == na ? a : b) = m;
                }
                extra.push_back(a);
                extra.push_back(b);
            }
        for (std::size_t j = 1; j + 1 < xs.size(); ++j) {
            const auto &l = ws[j - 1], &m = ws[j], &r = ws[j + 1];
            if (l.size() != m.size() || m.size() != r.size())
                continue;
            for (std::size_t k = 0; k < m.size(); ++k)
                if ((m[k] - l[k]) * (r[k] - m[k]) < 0.0)
                    extra.push_back(extremum(xs[j - 1], xs[j + 1], k,
                                             m.size(), m[k] < l[k]));
        }
        x_ = xs;
        x_.insert(x_.end(), extra.begin(), extra.end());
        std::sort(x_.begin(), x_.end());
        x_.erase(std::unique(x_.begin(), x_.end()), x_.end());
        w_.resize(x_.size());
        for (std::size_t j = 0; j < x_.size(); ++j)
            slice_(x_[j], w_[j]);
    }

    bool empty() const
    {
        for (const auto& w : w_)
            if (!w.empty())
                return false;
        return true;
    }

    // the x where a branch's W crosses E, appended to `out`
    void breakpoints(double E, std::vector<double>& out) const
    {
        std::vector<double> w;
        for (std::size_t j = 0; j + 1 < x_.size(); ++j) {
            const auto &a = w_[j], &b = w_[j + 1];
            if (a.size() != b.size())
                continue;
            for (std::size_t k = 0; k < a.size(); ++k) {
                if (!((a[k] - E) * (b[k] - E) < 0.0))
                    continue;
                double lo = x_[j], hi = x_[j + 1];
                const bool rising = a[k] < E;
                for (int it = 0; it < 60 && hi - lo > 1e-14; ++it) {
                    const double m = 0.5 * (lo + hi);
                    slice_(m, w);
                    if (w.size() != a.size())
                        break;
                    ((w[k] < E) == rising ? lo : hi) = m;
                }
                out.push_back(0.5 * (lo + hi));
            }
        }
    }

private:
    // the extremum of branch k (minimum if `minimum`) on [a, b]
    double extremum(double a, double b, std::size_t k, std::size_t n,
                    bool minimum) const
    {
        const double g = 0.5 * (std::sqrt(5.0) - 1.0);
        std::vector<double> w;
        auto f = [&](double x) {
            slice_(x, w);
            if (w.size() != n)
                return minimum ? 1e300 : -1e300;
            return minimum ? w[k] : -w[k];
        };
        double c = b - g * (b - a), d = a + g * (b - a);
        double fc = f(c), fd = f(d);
        for (int it = 0; it < 80 && b - a > 1e-13; ++it) {
            if (fc < fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - g * (b - a);
                fc = f(c);
            }
            else {
                a = c;
                c = d;
                fc = fd;
                d = a + g * (b - a);
                fd = f(d);
            }
        }
        return 0.5 * (a + b);
    }

    Slice slice_;
    std::vector<double> x_;
    std::vector<std::vector<double>> w_;
};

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
TurningCurves face_turning(const LocalPatch& P, double t0)
{
    return TurningCurves([&P, t0](double x, std::vector<double>& w) {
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

// The 6-point Gauss-Legendre rule after the smoothstep substitution on
// [a, b] (x and w overwritten).
void smoothstep6(double a, double b, double x[6], double w[6])
{
    const double h = b - a;
    for (int i = 0; i < 6; ++i) {
        const double t = 0.5 * (line::GL6_X[i] + 1.0);
        x[i] = a + h * t * t * (3.0 - 2.0 * t);
        w[i] = 0.5 * line::GL6_W[i] * h * 6.0 * t * (1.0 - t);
    }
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

    // DOS path: energies outside the band's range on the leaf (rigorous
    // Bernstein bounds) need no lines: g = 0, N is 0 or the leaf's volume
    double leaf_lo = 0.0, leaf_hi = -1.0;
    if (!want_re_g) {
        const std::vector<double> b =
            Poly3::from_tricubic(c)
                .restricted(leaf.lo.data(), leaf.hi.data())
                .bernstein();
        const auto [mn, mx] = std::minmax_element(b.begin(), b.end());
        leaf_lo = *mn;
        leaf_hi = *mx;
    }
    const double leaf_volume = (leaf.hi[0] - leaf.lo[0]) *
                               (leaf.hi[1] - leaf.lo[1]) *
                               (leaf.hi[2] - leaf.lo[2]);
    // the face curves' turning points (energy-independent families)
    const LocalPatch local(c, leaf, axis, inner_global, outer_global);
    std::vector<TurningCurves> turning;
    for (double t0 : {0.0, 1.0}) {
        TurningCurves tc = face_turning(local, t0);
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

        double edge_bp[14]; // 2 + 3*4
        std::vector<double> outer_breakpoints(
            edge_bp, edge_bp + breakpoints_from_cubics(
                                   outer_edge_cubics, 4, outer_lo,
                                   outer_hi, W, edge_bp));
        if (!turning.empty()) {
            std::vector<double> tp;
            for (const TurningCurves& t : turning)
                t.breakpoints(W, tp);
            for (double x : tp)
                outer_breakpoints.push_back(outer_lo +
                                            x * (outer_hi - outer_lo));
            line::finish_breakpoints(outer_breakpoints, outer_lo,
                                     outer_hi);
        }
        const int n_obp = static_cast<int>(outer_breakpoints.size());
        TSRLS_COUNT(n_leaf_energies);

        // inner breakpoints at every outer node
        const int n_nodes = 6 * (n_obp - 1);
        std::vector<double> xo_all(n_nodes), wo_all(n_nodes);
        std::vector<std::array<double, 8>> bp_all(n_nodes);
        std::vector<int> n_bp_all(n_nodes);
        bool plain = n_obp == 2;
        for (int oseg = 0; oseg + 1 < n_obp; ++oseg) {
            // segment ends carry square-root (N, g) and log (Re G)
            // endpoints: the smoothstep substitution
            smoothstep6(outer_breakpoints[oseg],
                        outer_breakpoints[oseg + 1], &xo_all[6 * oseg],
                        &wo_all[6 * oseg]);
            for (int io = 0; io < 6; ++io) {
                const int node = 6 * oseg + io;
                double wlo_cubic[4], whi_cubic[4];
                contract_outer_axis(leaf.wtilde_lo_coeffs.data(),
                                    outer_local, xo_all[node],
                                    wlo_cubic);
                contract_outer_axis(leaf.wtilde_hi_coeffs.data(),
                                    outer_local, xo_all[node],
                                    whi_cubic);
                const double* inner_cubics[2] = {wlo_cubic, whi_cubic};
                n_bp_all[node] = breakpoints_from_cubics(
                    inner_cubics, 2, inner_lo, inner_hi, W,
                    bp_all[node].data());
                plain = plain && n_bp_all[node] == 2;
            }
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
            const double* breakpoints = bp_all[node].data();
            for (int seg = 0; seg + 1 < n_bp_all[node]; ++seg) {
                double xi[6], wi[6];
                smoothstep6(breakpoints[seg], breakpoints[seg + 1], xi,
                            wi);
                for (int ii = 0; ii < 6; ++ii) {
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

// The band at the fallback leaf's n_sample^3 sample points (cube-local
// coordinates in xyz when given).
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
        const double x = dlo[0] + span[0] * a / (n_sample - 1);
        const double xp[4] = {1.0, x, x * x, x * x * x};
        for (int b = 0; b < n_sample; ++b) {
            const double y = dlo[1] + span[1] * b / (n_sample - 1);
            const double yp[4] = {1.0, y, y * y, y * y * y};
            for (int cc = 0; cc < n_sample; ++cc) {
                const double z = dlo[2] + span[2] * cc / (n_sample - 1);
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

void fallback_contribution(const double c[64], const Leaf& leaf,
                           const std::vector<double>& W_query,
                           std::vector<double>& vol,
                           std::vector<double>& regf,
                           std::vector<double>& dos, bool want_re_g,
                           int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    std::vector<double> Wvals = fallback_samples(c, leaf, n_sample);
    std::sort(Wvals.begin(), Wvals.end());

    // DOS bandwidth: the sample array's own typical spacing along W, so
    // the finite difference below is local to this (rare, already-crude)
    // fallback leaf and does not depend on the global W_query grid at
    // all -- unlike differentiating a spline fit to N(W) would.
    const double w_range = Wvals.back() - Wvals.front();
    const double bw = w_range > 0.0 ? w_range / total : 1e-9;

    const double dv = box_vol / total;
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        double regf_sum = 0.0;
        if (want_re_g)
            for (double wv : Wvals) {
                const double diff = W - wv;
                if (std::abs(diff) > 1e-6)
                    regf_sum += 1.0 / diff;
            }
        const auto inside = static_cast<std::size_t>(
            std::lower_bound(Wvals.begin(), Wvals.end(), W) -
            Wvals.begin());
        const auto inside_hi = static_cast<std::size_t>(
            std::lower_bound(Wvals.begin(), Wvals.end(), W + 0.5 * bw) -
            Wvals.begin());
        const auto inside_lo = static_cast<std::size_t>(
            std::lower_bound(Wvals.begin(), Wvals.end(), W - 0.5 * bw) -
            Wvals.begin());

        vol[w] += (static_cast<double>(inside) / total) * box_vol;
        regf[w] += regf_sum * dv;
        dos[w] +=
            (static_cast<double>(inside_hi - inside_lo) / bw / total) *
            box_vol;
    }
}

// The fallback's corner weights: the same sample estimates as
// fallback_contribution, each sample weighted by the corner functions at
// its position (whose sum over corners is 1, so the corners add up to the
// fallback's Re G and g).
void fallback_corners(const double c[64], const Leaf& leaf,
                      const std::vector<double>& W_query,
                      CornerSink& sink, int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    std::vector<double> xyz;
    const std::vector<double> Wraw =
        fallback_samples(c, leaf, n_sample, &xyz);
    std::vector<int> order(static_cast<std::size_t>(total));
    for (int i = 0; i < total; ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return Wraw[a] < Wraw[b]; });
    // sorted values, and prefix sums of each corner function in that order
    std::vector<double> Wvals(total), prefix(8 * (total + 1), 0.0);
    std::vector<double> phi(8 * static_cast<std::size_t>(total));
    for (int s = 0; s < total; ++s) {
        const int i = order[s];
        Wvals[s] = Wraw[i];
        const double* x = &xyz[3 * i];
        for (int cc = 0; cc < 8; ++cc) {
            const double f = ((cc >> 2) ? x[0] : 1.0 - x[0]) *
                             (((cc >> 1) & 1) ? x[1] : 1.0 - x[1]) *
                             ((cc & 1) ? x[2] : 1.0 - x[2]);
            phi[8 * s + cc] = f;
            prefix[cc * (total + 1) + s + 1] =
                prefix[cc * (total + 1) + s] + f;
        }
    }
    const double w_range = Wvals.back() - Wvals.front();
    const double bw = w_range > 0.0 ? w_range / total : 1e-9;
    const double dv = box_vol / total;
    const std::size_t n_e = sink.n_e;
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        if (sink.want_re_g) {
            double sums[8] = {};
            for (int s = 0; s < total; ++s) {
                const double diff = W - Wvals[s];
                if (std::abs(diff) > 1e-6)
                    for (int cc = 0; cc < 8; ++cc)
                        sums[cc] += phi[8 * s + cc] / diff;
            }
            for (int cc = 0; cc < 8; ++cc)
                sink.pv[cc * n_e + w] += sums[cc] * dv;
        }
        const auto hi =
            std::lower_bound(Wvals.begin(), Wvals.end(), W + 0.5 * bw) -
            Wvals.begin();
        const auto lo =
            std::lower_bound(Wvals.begin(), Wvals.end(), W - 0.5 * bw) -
            Wvals.begin();
        for (int cc = 0; cc < 8; ++cc)
            sink.delta[cc * n_e + w] +=
                (prefix[cc * (total + 1) + hi] -
                 prefix[cc * (total + 1) + lo]) /
                bw / total * box_vol;
    }
}

// The fallback's quadrature points: the samples within half a bandwidth
// of W, each with the weight of the fallback's finite-difference g (so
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
    const auto [mn, mx] = std::minmax_element(Wraw.begin(), Wraw.end());
    const double w_range = *mx - *mn;
    const double bw = w_range > 0.0 ? w_range / total : 1e-9;
    const double weight = box_vol / (bw * total);
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        for (int s = 0; s < total; ++s)
            if (Wraw[s] >= W - 0.5 * bw && Wraw[s] < W + 0.5 * bw)
                emit(w, {xyz[3 * s], xyz[3 * s + 1], xyz[3 * s + 2]},
                     weight);
    }
}

// fallback_corners with the supercell phase: each sample's corner weights
// times e^{i theta.x} e^{-i theta.b_c}.
void fallback_phase_corners(const double c[64], const Leaf& leaf,
                            const std::vector<double>& W_query,
                            PhaseCornerSink& sink,
                            int n_sample = FALLBACK_SAMPLES)
{
    const double box_vol = (leaf.hi[0] - leaf.lo[0]) *
                           (leaf.hi[1] - leaf.lo[1]) *
                           (leaf.hi[2] - leaf.lo[2]);
    const int total = n_sample * n_sample * n_sample;
    const std::size_t n_r = sink.theta.size(), nf = 8 * n_r;
    std::vector<double> xyz;
    const std::vector<double> Wraw =
        fallback_samples(c, leaf, n_sample, &xyz);
    std::vector<int> order(static_cast<std::size_t>(total));
    for (int i = 0; i < total; ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return Wraw[a] < Wraw[b]; });
    std::vector<double> Wvals(total);
    // f[s * nf + r * 8 + c] = phi_c e^{i theta_r.x} e^{-i theta_r.b_c}
    std::vector<C> f(nf * total), prefix(nf * (total + 1), 0.0);
    for (int s = 0; s < total; ++s) {
        const int i = order[s];
        Wvals[s] = Wraw[i];
        const double* x = &xyz[3 * i];
        for (std::size_t r = 0; r < n_r; ++r) {
            const auto& th = sink.theta[r];
            const C ph = std::polar(1.0, th[0] * x[0] + th[1] * x[1] +
                                             th[2] * x[2]);
            for (int cc = 0; cc < 8; ++cc) {
                const double phi =
                    ((cc >> 2) ? x[0] : 1.0 - x[0]) *
                    (((cc >> 1) & 1) ? x[1] : 1.0 - x[1]) *
                    ((cc & 1) ? x[2] : 1.0 - x[2]);
                const std::size_t q = r * 8 + cc;
                f[s * nf + q] = phi * ph * sink.back[r][cc];
                prefix[q * (total + 1) + s + 1] =
                    prefix[q * (total + 1) + s] + f[s * nf + q];
            }
        }
    }
    const double w_range = Wvals.back() - Wvals.front();
    const double bw = w_range > 0.0 ? w_range / total : 1e-9;
    const double dv = box_vol / total;
    const std::size_t n_e = sink.n_e;
    std::vector<C> sums(nf);
    for (std::size_t w = 0; w < W_query.size(); ++w) {
        const double W = W_query[w];
        if (sink.want_re_g) {
            std::fill(sums.begin(), sums.end(), C(0.0));
            for (int s = 0; s < total; ++s) {
                const double diff = W - Wvals[s];
                if (std::abs(diff) > 1e-6)
                    for (std::size_t q = 0; q < nf; ++q)
                        sums[q] += f[s * nf + q] / diff;
            }
            for (std::size_t q = 0; q < nf; ++q)
                sink.pv[q * n_e + w] += sums[q] * dv;
        }
        const auto hi =
            std::lower_bound(Wvals.begin(), Wvals.end(), W + 0.5 * bw) -
            Wvals.begin();
        const auto lo =
            std::lower_bound(Wvals.begin(), Wvals.end(), W - 0.5 * bw) -
            Wvals.begin();
        for (std::size_t q = 0; q < nf; ++q)
            sink.delta[q * n_e + w] += (prefix[q * (total + 1) + hi] -
                                        prefix[q * (total + 1) + lo]) /
                                       bw / double(total) * box_vol;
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
    // the fallback's bandwidth is its sample range / total, or 1e-9 for a
    // constant band
    return {*mn, *mx, std::max((*mx - *mn) / total, 1e-9)};
}

void cube_scan(const double coeffs[64], const std::vector<Leaf>& leaves,
               const std::vector<double>& W_query,
               std::vector<double>& vol, std::vector<double>& regf,
               std::vector<double>& dos, bool want_re_g, bool far_rule)
{
    TotalSink sink{vol, regf, dos, want_re_g};
    for (const Leaf& leaf : leaves) {
        if (leaf.axis < 0) {
            TSRLS_LAP_START;
            fallback_contribution(coeffs, leaf, W_query, vol, regf, dos,
                                  want_re_g);
            TSRLS_LAP(fallback);
            TSRLS_COUNT(n_fallback_leaves);
        }
        else
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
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
    for (const Leaf& leaf : leaves) {
        int oa = 1, ob = 2;
        if (leaf.axis >= 0)
            other_axes(leaf.axis, oa, ob);
        CornerSink sink{leaf.axis, oa, ob, n_e, pv, delta, want_re_g};
        if (leaf.axis < 0)
            fallback_corners(coeffs, leaf, W_query, sink);
        else
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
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
    const std::size_t n_e = W_query.size();
    for (const Leaf& leaf : leaves) {
        int oa = 1, ob = 2;
        double lo_k = 0.0, hi_k = 1.0;
        if (leaf.axis >= 0) {
            other_axes(leaf.axis, oa, ob);
            lo_k = leaf.lo[leaf.axis];
            hi_k = leaf.hi[leaf.axis];
        }
        PhaseCornerSink sink(leaf.axis, oa, ob, n_e, theta, pv, delta,
                             want_re_g, lo_k, hi_k);
        if (leaf.axis < 0)
            fallback_phase_corners(coeffs, leaf, W_query, sink);
        else
            leaf_contribution(coeffs, leaf, W_query, sink, want_re_g,
                              far_rule);
    }
}

#ifdef TRES_SEROLS_PROFILE
QuadratureProfile& quadrature_profile()
{
    return profile;
}
#endif

} // namespace tres_serols
