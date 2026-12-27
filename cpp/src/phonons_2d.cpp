#include "tres_serols/phonons_2d.hpp"

#include "acoustic_2d.hpp"
#include "acoustic_at_gamma.hpp"
#include "anchored_fit.hpp"
#include "flexural.hpp"
#include "line_tools.hpp"
#include "lowdim_projected.hpp"
#include "pairs_2d.hpp"
#include "phonons_2d_plan.hpp"
#include "sectors_2d.hpp"
#include "patch_2d.hpp"
#include "phase_line.hpp"
#include "phase_moments.hpp"
#include "poly_interval.hpp"
#include "poly_roots.hpp"
#include "threads.hpp"
#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <set>
#include <vector>

using boost::math::double_constants::pi;
using boost::math::double_constants::two_pi;

namespace tres_serols
{

// (named, not anonymous: phonons_2d_plan.hpp declares some of these for
// the three-phonon weights)
namespace phonons2d
{

Index wrap(Index i, Index n)
{
    return ((i % n) + n) % n;
}

// --- the model -------------------------------------------------------
//
// W(x) = sum_k c_k x1^p_k x2^(d_k - p_k), the terms ordered by degree d =
// 2, 4, ... and, within a degree, by decreasing p.

struct Term
{
    int p, q;
};

std::vector<Term> terms(int degree)
{
    std::vector<Term> t;
    for (int d = 2; d <= degree; d += 2)
        for (int p = d; p >= 0; --p)
            t.push_back({p, d - p});
    return t;
}

double model_value(const AcousticModel2D& mo, double x1, double x2)
{
    const std::vector<Term> t = terms(mo.degree);
    double v = 0.0;
    for (std::size_t k = 0; k < t.size(); ++k)
        v += mo.c[k] * std::pow(x1, t[k].p) * std::pow(x2, t[k].q);
    return v;
}

// Along the ray x = sigma d: W = sum_j H_j s^j, s = sigma^2, j = 1 ...
// degree / 2 (H_j: the model's homogeneous part of degree 2 j at d); H[0]
// = 0.
void ray_coefficients(const AcousticModel2D& mo, double d1, double d2,
                      double* H)
{
    const std::vector<Term> t = terms(mo.degree);
    for (int j = 0; j <= mo.degree / 2; ++j)
        H[j] = 0.0;
    for (std::size_t k = 0; k < t.size(); ++k)
        H[(t[k].p + t[k].q) / 2] +=
            mo.c[k] * std::pow(d1, t[k].p) * std::pow(d2, t[k].q);
}

// The rays are labeled by where they end on the window's edge: on the side
// x1 = 1 at x2 = t (side 0) or on the side x2 = 1 at x1 = t (side 1), t in
// [-1, 1]; these cover half the window, the other half being its mirror
// image (the model is even). With x = sigma
// (1, t), d^2x = sigma dsigma dt = ds dt / 2 (s = sigma^2 in [0, 1]), and
// likewise on side 1.
void side_coefficients(const AcousticModel2D& mo, int side, double t,
                       double* H)
{
    if (side == 0)
        ray_coefficients(mo, 1.0, t, H);
    else
        ray_coefficients(mo, t, 1.0, H);
}

// Fit band b's model on the window of m squares on each side of the node
// (g0, g1): least squares on the values and the gradients (times the step
// 1/m in x) at the window's nodes, symmetrized over +-u (W is even about
// Gamma). A flexural band's terms of degree 2 are zero.
AcousticModel2D fit_model(const BandGrid2D& bands, Index b, Index g0,
                          Index g1, Index m, bool flexural)
{
    const Index na = bands.n_a(), nb = bands.n_b();
    AcousticModel2D out;
    out.band = b;
    out.flexural = flexural;
    out.degree = m == 1 ? 4 : 8;
    out.u_max = {double(m) / double(na), double(m) / double(nb)};
    const std::vector<Term> t = terms(out.degree);
    const Index n_terms = Index(t.size());
    std::vector<Eigen::RowVectorXd> rows;
    std::vector<double> rhs;
    std::vector<std::array<double, 3>> values; // x1, x2, W
    double edge = 0.0;
    for (Index i = -m; i <= m; ++i)
        for (Index j = -m; j <= m; ++j) {
            if (i < 0 || (i == 0 && j <= 0))
                continue; // each pair +-u once, Gamma itself is W = 0
            const Index pi = wrap(g0 + i, na), pj = wrap(g1 + j, nb),
                        mi = wrap(g0 - i, na), mj = wrap(g1 - j, nb);
            const double w =
                0.5 * (bands.value(b, pi, pj) + bands.value(b, mi, mj));
            double d[2];
            for (int a = 0; a < 2; ++a)
                d[a] = 0.5 *
                       (bands.gradient(b, pi, pj, a) -
                        bands.gradient(b, mi, mj, a)) *
                       out.u_max[a] / double(m);
            const double x1 = double(i) / double(m),
                         x2 = double(j) / double(m);
            Eigen::RowVectorXd rv(n_terms), r1(n_terms), r2(n_terms);
            for (Index k = 0; k < n_terms; ++k) {
                const int p = t[k].p, q = t[k].q;
                rv[k] = std::pow(x1, p) * std::pow(x2, q);
                r1[k] = p > 0 ? p * std::pow(x1, p - 1) *
                                    std::pow(x2, q) / double(m)
                              : 0.0;
                r2[k] = q > 0 ? q * std::pow(x1, p) *
                                    std::pow(x2, q - 1) / double(m)
                              : 0.0;
            }
            rows.push_back(rv);
            rhs.push_back(w);
            rows.push_back(r1);
            rhs.push_back(d[0]);
            rows.push_back(r2);
            rhs.push_back(d[1]);
            values.push_back({x1, x2, w});
            if (std::abs(i) == m || std::abs(j) == m)
                edge = std::max(edge, std::abs(w));
        }
    Eigen::MatrixXd A(Index(rows.size()), n_terms);
    Eigen::VectorXd y(Index(rows.size()));
    for (std::size_t r = 0; r < rows.size(); ++r) {
        A.row(Index(r)) = rows[r];
        y[Index(r)] = rhs[r];
    }
    // the terms of degree 2 come first
    const Index n_free = flexural ? n_terms - 3 : n_terms;
    Eigen::VectorXd c = Eigen::VectorXd::Zero(n_terms);
    c.tail(n_free) =
        A.rightCols(n_free).completeOrthogonalDecomposition().solve(y);
    out.c.assign(c.data(), c.data() + c.size());
    double sum = 0.0;
    for (const auto& v : values) {
        const double r = model_value(out, v[0], v[1]) - v[2];
        sum += r * r;
    }
    out.misfit = std::sqrt(sum / double(values.size())) /
                 std::max(edge, std::numeric_limits<double>::min());
    return out;
}

// --- the model's integrals -------------------------------------------

struct Sums
{
    double n = 0.0, g = 0.0, re = 0.0;
    // with the velocities: (00, 11, 01) of int (dW/du_a)(dW/du_b) delta
    double t[3] = {0.0, 0.0, 0.0};
};

Sums sum(const Sums& a, const Sums& b)
{
    Sums s{a.n + b.n, a.g + b.g, a.re + b.re};
    for (int k = 0; k < 3; ++k)
        s.t[k] = a.t[k] + b.t[k];
    return s;
}

// The model's gradient in the reduced coordinates u at x = u / u_max.
std::array<double, 2> model_gradient(const AcousticModel2D& mo,
                                     double x1, double x2)
{
    const std::vector<Term> t = terms(mo.degree);
    std::array<double, 2> g{0.0, 0.0};
    for (std::size_t k = 0; k < t.size(); ++k) {
        if (t[k].p > 0)
            g[0] += mo.c[k] * t[k].p * std::pow(x1, t[k].p - 1) *
                    std::pow(x2, t[k].q);
        if (t[k].q > 0)
            g[1] += mo.c[k] * t[k].q * std::pow(x1, t[k].p) *
                    std::pow(x2, t[k].q - 1);
    }
    return {g[0] / mo.u_max[0], g[1] / mo.u_max[1]};
}

// The relative tolerance and the maximum number of bisections of the
// integration across the rays.
constexpr double MODEL_TOL = 1e-7;
constexpr int MODEL_MAX_REFINE = 10;

// A ray's integrals in s in [0, 1]: the length below W, sum 1 / |dW/ds|
// and PV int ds / (W - W(s)).
Sums ray(const AcousticModel2D& mo, int side, double t, double W,
         bool want_re_g, bool want_velocity = false)
{
    double H[poly_interval::MAX_DEGREE + 1];
    side_coefficients(mo, side, t, H);
    Sums s;
    poly_interval::integrals(H, mo.degree / 2, 1.0, W, want_re_g, s.n,
                             s.g, s.re);
    if (want_velocity) {
        // at the crossings s of g: x = sigma (1, t) or sigma (t, 1)
        std::vector<double> xs, ws;
        poly_interval::crossings(H, mo.degree / 2, 1.0, W, xs, ws);
        for (std::size_t k = 0; k < xs.size(); ++k) {
            const double sigma = std::sqrt(xs[k]);
            const double x1 = side == 0 ? sigma : sigma * t,
                         x2 = side == 0 ? sigma * t : sigma;
            const std::array<double, 2> g = model_gradient(mo, x1, x2);
            s.t[0] += ws[k] * g[0] * g[0];
            s.t[1] += ws[k] * g[1] * g[1];
            s.t[2] += ws[k] * g[0] * g[1];
        }
    }
    return s;
}

// the rays across the interval by patch_2d::transverse_rule (graded toward
// a turning point of the isocontour just beyond an end)
Sums across(const AcousticModel2D& mo, int side,
            const patch_2d::Interval& iv, double W, bool want_re_g,
            bool want_velocity = false)
{
    Sums s;
    double xs[patch_2d::MAX_TRANSVERSE_NODES],
        ws[patch_2d::MAX_TRANSVERSE_NODES];
    const int nq = patch_2d::transverse_rule(iv, xs, ws);
    for (int i = 0; i < nq; ++i) {
        const double x = xs[i], w = ws[i];
        const Sums r = ray(mo, side, x, W, want_re_g, want_velocity);
        s.n += w * r.n;
        s.g += w * r.g;
        s.re += w * r.re;
        for (int k = 0; k < 3; ++k)
            s.t[k] += w * r.t[k];
    }
    return s;
}

// The rays' integrals across [t0, t1], refined by bisection until the
// halves agree with the whole to the relative tolerance `tol` in every
// quantity computed: the integrands, smooth between the cuts, still vary
// over the window by the anisotropy of the band and (Re G)
// logarithmically where the isocontour meets the window's edge.
// The final intervals are appended to `intervals` if given (the projected
// paths integrate their weights on the same ones); the halves keep the
// interval's turning points at its own ends.
Sums across_adaptive(
    const AcousticModel2D& mo, int side, const patch_2d::Interval& iv,
    double W, bool want_re_g, const Sums& whole, double tol, int depth,
    std::vector<patch_2d::Interval>* intervals = nullptr,
    bool want_velocity = false)
{
    // (refined by N, g and Re G only: the velocity tensor rides on the
    // points of g)
    const double tm = 0.5 * (iv.t0 + iv.t1);
    const patch_2d::Interval lo{iv.t0, tm, iv.below},
        hi{tm, iv.t1, patch_2d::Interval{}.below, iv.above};
    const Sums l = across(mo, side, lo, W, want_re_g, want_velocity),
               r = across(mo, side, hi, W, want_re_g, want_velocity);
    const Sums s = sum(l, r);
    auto close = [tol](double a, double b) {
        return std::abs(a - b) <=
               tol * std::max(std::abs(a), std::abs(b));
    };
    if (depth <= 0 || (close(s.n, whole.n) && close(s.g, whole.g) &&
                       (!want_re_g || close(s.re, whole.re)))) {
        if (intervals) {
            intervals->push_back(lo);
            intervals->push_back(hi);
        }
        return s;
    }
    const Sums a = across_adaptive(mo, side, lo, W, want_re_g, l, tol,
                                   depth - 1, intervals, want_velocity),
               b = across_adaptive(mo, side, hi, W, want_re_g, r, tol,
                                   depth - 1, intervals, want_velocity);
    return sum(a, b);
}

// Where the model equals W on the side, as values of t in (-1, 1).
std::vector<double> side_crossings(const AcousticModel2D& mo, int side,
                                   double W)
{
    const std::vector<Term> terms_ = terms(mo.degree);
    double a[poly_interval::MAX_DEGREE + 1] = {};
    for (std::size_t k = 0; k < terms_.size(); ++k)
        a[side == 0 ? terms_[k].q : terms_[k].p] += mo.c[k];
    a[0] -= W;
    std::complex<double> z[poly_interval::MAX_DEGREE];
    const int nz = poly_roots(a, mo.degree, z);
    std::vector<double> out;
    for (int k = 0; k < nz; ++k)
        if (std::abs(z[k].imag()) < 1e-9 && std::abs(z[k].real()) < 1.0)
            out.push_back(z[k].real());
    return out;
}

// The model's intervals in t on a side at W: between the window's corners
// (t = -1, 1) and where the model equals W on the side, each with how far
// beyond its ends the isocontour turns, i.e. reaches dW/ds = 0 along the
// rays (patch_2d::ray_turning_point; the coefficients' t-derivatives by
// central differences). At a side crossing the ray's root is its end, s =
// 1; at a corner, the ray's crossings.
std::vector<patch_2d::Interval> model_cuts(const AcousticModel2D& mo,
                                           int side, double W)
{
    std::vector<double> cuts = side_crossings(mo, side, W);
    cuts.push_back(-1.0);
    cuts.push_back(1.0);
    std::sort(cuts.begin(), cuts.end());
    const int n = mo.degree / 2 + 1;
    const double inf = std::numeric_limits<double>::infinity(),
                 dt = 1e-5;
    std::vector<double> below(cuts.size(), inf),
        above(cuts.size(), inf);
    for (std::size_t k = 0; k < cuts.size(); ++k) {
        const double t = cuts[k];
        double H[poly_interval::MAX_DEGREE +
                 1] = {},
                 Hp[poly_interval::MAX_DEGREE + 1] = {},
                 Hm[poly_interval::MAX_DEGREE + 1] = {},
                 dH[poly_interval::MAX_DEGREE + 1] = {};
        side_coefficients(mo, side, t, H);
        side_coefficients(mo, side, t + dt, Hp);
        side_coefficients(mo, side, t - dt, Hm);
        for (int j = 0; j < n; ++j)
            dH[j] = (Hp[j] - Hm[j]) / (2.0 * dt);
        if (std::abs(t) < 1.0) {
            patch_2d::ray_turning_point(H, dH, n, 1.0, below[k],
                                        above[k]);
            continue;
        }
        std::vector<double> xs, wts;
        poly_interval::crossings(H, n - 1, 1.0, W, xs, wts);
        for (double s : xs)
            patch_2d::ray_turning_point(H, dH, n, s, below[k],
                                        above[k]);
    }
    std::vector<patch_2d::Interval> out;
    for (std::size_t k = 0; k + 1 < cuts.size(); ++k)
        if (cuts[k + 1] - cuts[k] > 1e-14)
            out.push_back(
                {cuts[k], cuts[k + 1], below[k], above[k + 1]});
    return out;
}

// The model's N, g and PV int d^2u / (W - model) over its window.
Sums model_integrals(const AcousticModel2D& mo, double W,
                     bool want_re_g, bool want_velocity = false)
{
    Sums out;
    if (W == 0.0) {
        // the branch's bottom: no states below, and PV int d^2u / (0 -
        // W(u)) diverges (to -infinity) for a branch like q^2 or q^4
        if (want_re_g)
            out.re = -std::numeric_limits<double>::infinity();
        return out;
    }
    for (int side = 0; side < 2; ++side)
        for (const patch_2d::Interval& iv : model_cuts(mo, side, W)) {
            const Sums s = across_adaptive(
                mo, side, iv, W, want_re_g,
                across(mo, side, iv, W, want_re_g, want_velocity),
                MODEL_TOL, MODEL_MAX_REFINE, nullptr, want_velocity);
            out = sum(out, s);
        }
    // the two sides' rays cover half the window, d^2x = ds dt / 2, and the
    // other half is the same by evenness (W and so v_a v_b are even);
    // d^2u = u_max,1 u_max,2 d^2x
    const double area = mo.u_max[0] * mo.u_max[1];
    Sums scaled{area * out.n, area * out.g, area * out.re};
    for (int k = 0; k < 3; ++k)
        scaled.t[k] = area * out.t[k];
    return scaled;
}

std::array<double, 3> model_window_integrals(const AcousticModel2D& mo,
                                             double W, bool want_re_g)
{
    const Sums s = model_integrals(mo, W, want_re_g);
    return {s.n, s.g, s.re};
}

// --- the plan --------------------------------------------------------

namespace
{

// The node index of Gamma's neighbors, and the mask entry of a square.
struct GammaFrame
{
    const BandGrid2D& bands;
    Index nb, na, nbb, g0, g1;

    Index at0(Index i) const
    {
        return wrap(g0 + i, na);
    }
    Index at1(Index j) const
    {
        return wrap(g1 + j, nbb);
    }
    double value(Index b, Index i, Index j) const
    {
        return bands.value(b, at0(i), at1(j));
    }
    // the squares within m steps of Gamma, left to the band's model
    void unmask(Plan2D& p, Index b, Index m) const
    {
        for (Index i = -m; i < m; ++i)
            for (Index j = -m; j < m; ++j)
                p.mask[(b * na + at0(i)) * nbb + at1(j)] = 0;
    }
};

// The largest |W| on the grid.
double largest_value(const BandGrid2D& bands)
{
    double scale = 0.0;
    for (Index b = 0; b < bands.n_bands(); ++b)
        for (Index i = 0; i < bands.n_a(); ++i)
            for (Index j = 0; j < bands.n_b(); ++j)
                scale = std::max(scale, std::abs(bands.value(b, i, j)));
    return scale;
}

// A warning for each acoustic band negative (imaginary frequencies) on
// the nodes next to Gamma.
void warn_negative_near_gamma(const GammaFrame& f,
                              const std::vector<Index>& acoustic,
                              double tol, Plan2D& p)
{
    const Index reach = std::min<Index>(3, std::min(f.na, f.nbb) / 2);
    for (Index b : acoustic) {
        bool negative = false;
        for (Index i = -reach; i <= reach && !negative; ++i)
            for (Index j = -reach; j <= reach && !negative; ++j)
                negative = f.value(b, i, j) < -tol;
        if (negative)
            p.warnings.push_back(fmt::format(
                "band {} is negative (imaginary frequencies) next to "
                "Gamma: the force constants likely break rotational "
                "invariance (the Born-Huang sum rules and Huang "
                "invariances); correct them before integrating",
                b));
    }
}

// Without a model: a warning for each acoustic band whose bicubic patches
// around Gamma go negative.
void warn_negative_patches(const GammaFrame& f,
                           const std::vector<Index>& acoustic,
                           double scale, Plan2D& p)
{
    for (Index b : acoustic) {
        bool negative = false;
        for (Index i : {f.g0, wrap(f.g0 - 1, f.na)})
            for (Index j : {f.g1, wrap(f.g1 - 1, f.nbb)}) {
                const patch_2d::Coefficients c =
                    patch_2d::square_patch(f.bands, b, i, j);
                double corner = 0.0, lo = 0.0;
                for (int a = 0; a < 2; ++a)
                    for (int d = 0; d < 2; ++d)
                        corner =
                            std::max(corner, std::abs(f.bands.value(
                                                 b, wrap(i + a, f.na),
                                                 wrap(j + d, f.nbb))));
                for (int s = 0; s <= 32; ++s)
                    for (int t = 0; t <= 32; ++t)
                        lo = std::min(
                            lo, patch_2d::value(c, s / 32.0, t / 32.0));
                negative =
                    negative || lo < -(1e-3 * corner + 1e-12 * scale);
            }
        if (negative)
            p.warnings.push_back(fmt::format(
                "band {}'s bicubic patches next to Gamma go negative "
                "(a "
                "branch like q^4, which no cubic can follow): set "
                "gamma_acoustic_radius",
                b));
    }
}

// Each acoustic band's order at Gamma from the nodes next to it: x.grad W
// / W is 2 for a branch like q^2 and 4 for one like q^4 (Euler).
std::vector<double> orders_at_gamma(const GammaFrame& f,
                                    const std::vector<Index>& acoustic)
{
    std::vector<double> order;
    for (Index b : acoustic) {
        double sum = 0.0;
        int count = 0;
        for (Index i = -1; i <= 1; ++i)
            for (Index j = -1; j <= 1; ++j) {
                if (i == 0 && j == 0)
                    continue;
                const Index pi = f.at0(i), pj = f.at1(j);
                const double w = f.bands.value(b, pi, pj);
                if (!(w > 0.0))
                    continue;
                sum += (double(i) / double(f.na) *
                            f.bands.gradient(b, pi, pj, 0) +
                        double(j) / double(f.nbb) *
                            f.bands.gradient(b, pi, pj, 1)) /
                       w;
                ++count;
            }
        order.push_back(count > 0 ? sum / count : 0.0);
    }
    return order;
}

// The bands of the joint model, and whether it is their block. With the
// eigenvectors, the block of all the acoustic bands (which the projected
// paths need, for the polarizations' limit at Gamma); otherwise, for the
// scalar paths, the characteristic polynomial of the acoustic bands of
// order q^2 at Gamma. (With a flexural band among them the polynomial is
// ill-conditioned: its tiny eigenvalue is e_K / e_(K-1), with the
// relative error of e_K; the flexural bands, marked or growing like q^4
// between the first two rings, are decoupled at leading order and stay
// per band.) With sectors, the block is the one of the sector that holds
// most acoustic bands (a layer's in-plane TA and LA, its ZA alone in the
// other).
std::vector<Index> joint_group(const PhononGrid2D& grid,
                               const GammaFrame& f,
                               const std::vector<Index>& acoustic,
                               const std::vector<double>& order,
                               const std::set<Index>& flex, Index m,
                               bool projected, bool& block, Plan2D& p)
{
    const bool have_vectors = bool(grid.eigenvectors);
    std::vector<Index> candidates = acoustic;
    if (!grid.sectors.empty()) {
        std::map<Index, std::vector<Index>> by_sector;
        for (Index b : acoustic)
            by_sector[sectors2d::begin(grid.sectors, b)].push_back(b);
        candidates.clear();
        for (const auto& entry : by_sector)
            if (entry.second.size() > candidates.size())
                candidates = entry.second;
    }
    const std::string why_block =
        have_vectors
            ? acoustic2d::usable(grid, candidates, f.g0, f.g1, m, true)
            : "no eigenvectors";
    block = false;
    if (have_vectors && why_block.empty()) {
        block = true;
        return candidates;
    }
    std::vector<Index> group;
    if (!projected) {
        for (std::size_t k = 0; k < acoustic.size(); ++k)
            if (!flex.count(acoustic[k]) && !(order[k] > 3.0))
                group.push_back(acoustic[k]);
        if (group.size() >= 2) {
            const std::string why =
                acoustic2d::usable(grid, group, f.g0, f.g1, m, false);
            if (!why.empty()) {
                p.warnings.push_back(fmt::format(
                    "{}: the acoustic bands are modeled one by one "
                    "(anisotropic in-plane branches are then followed "
                    "only approximately)",
                    why));
                group.clear();
            }
        }
        else
            group.clear();
        if (have_vectors && !group.empty())
            p.warnings.push_back(fmt::format(
                "{}: the characteristic polynomial of the in-plane "
                "acoustic bands instead of the acoustic block",
                why_block));
    }
    else if (have_vectors)
        p.warnings.push_back(
            fmt::format("{}: the acoustic bands are modeled one by one",
                        why_block));
    return group;
}

// Whether the characteristic polynomial of the group fits the window's
// nodes better than the bands' own models. It pays off where the bands are
// not polynomial one by one (anisotropic branches); where they are, its
// higher coefficients (products of the bands, with their higher-order
// terms compounded) are harder to fit than the bands themselves.
bool invariants_fit_better(const GammaFrame& f,
                           const std::vector<Index>& group, Index m)
{
    const acoustic2d::Model inv =
        acoustic2d::fit_invariants(f.bands, group, f.g0, f.g1, m, {});
    double num = 0.0, den = 0.0;
    for (Index b : group) {
        const AcousticModel2D one =
            fit_model(f.bands, b, f.g0, f.g1, m, false);
        for (Index i = 0; i <= m; ++i)
            for (Index j = -m; j <= m; ++j) {
                if (i == 0 && j <= 0)
                    continue;
                const double w =
                    0.5 * (f.value(b, i, j) + f.value(b, -i, -j));
                const double v = model_value(one, double(i) / double(m),
                                             double(j) / double(m));
                num += (v - w) * (v - w);
                den += w * w;
            }
    }
    return inv.misfit <
           std::sqrt(num /
                     std::max(den, std::numeric_limits<double>::min()));
}

// The joint model of the group, with the warnings about it.
acoustic2d::Model joint_model(const PhononGrid2D& grid,
                              const GammaFrame& f,
                              const std::vector<Index>& group,
                              bool block, const std::set<Index>& flex,
                              Index m, Plan2D& p)
{
    const auto fit = [&](const std::set<Index>& flexural) {
        return block ? acoustic2d::fit_block(grid, group, f.g0, f.g1, m,
                                             flexural)
                     : acoustic2d::fit_invariants(f.bands, group, f.g0,
                                                  f.g1, m, flexural);
    };
    acoustic2d::Model mo = fit(flex);
    // the lowest eigenvalue along rays near Gamma (sigma on a geometric
    // scale), as the data have it (a free fit if some bands are
    // flexural), against the largest at the window's edge
    const acoustic2d::Model free = flex.empty() ? mo : fit({});
    double edge = 0.0, lowest = 0.0;
    bool complex = false;
    for (int k = 0; k < 64; ++k) {
        const double phi = 2.0 * pi * (k + 0.5) / 64.0;
        const double d1 = std::cos(phi), d2 = std::sin(phi),
                     sc = 1.0 / std::max(std::abs(d1), std::abs(d2));
        bool cx = false;
        const auto le =
            acoustic2d::eigenvalues(mo, sc * d1, sc * d2, &cx);
        complex = complex || cx;
        edge = std::max(edge, std::abs(le.back()));
        for (int s = 0; s <= 64; ++s) {
            const double sig = sc * std::pow(1e-8, 1.0 - s / 64.0);
            lowest = std::min(lowest, acoustic2d::eigenvalues(
                                          free, sig * d1, sig * d2)[0]);
        }
    }
    if (lowest < -1e-4 * edge)
        p.warnings.push_back(fmt::format(
            "the acoustic bands' model goes negative near Gamma (down "
            "to {:.3g}): imaginary frequencies at small q, the "
            "signature of force constants that break rotational "
            "invariance",
            lowest));
    if (complex)
        p.warnings.push_back(
            "the acoustic bands' characteristic polynomial has complex "
            "roots within the window (nearly degenerate branches the "
            "fit does not resolve): reduce gamma_acoustic_radius or "
            "give the eigenvectors");
    if (mo.misfit > 1e-2)
        p.warnings.push_back(fmt::format(
            "the acoustic bands' model misfits the window's "
            "nodes by {:.2g}: reduce gamma_acoustic_radius",
            mo.misfit));
    return mo;
}

// Along each ray: a band model's value at the window's edge, its lowest
// value (s on a geometric scale, down to where a small negative q^2 term
// would show) and whether it is monotonic.
struct Survey
{
    double edge = 0.0, lowest = 0.0;
    bool non_monotone = false;
};

Survey survey(const AcousticModel2D& mo)
{
    Survey out;
    for (int side = 0; side < 2; ++side)
        for (int k = 0; k <= 32; ++k) {
            double H[poly_interval::MAX_DEGREE + 1], v, dv;
            side_coefficients(mo, side, -1.0 + k / 16.0, H);
            poly_interval::eval(H, mo.degree / 2, 1.0, v, dv);
            out.edge = std::max(out.edge, std::abs(v));
            for (int s = 0; s <= 64; ++s) {
                poly_interval::eval(H, mo.degree / 2,
                                    std::pow(1e-8, 1.0 - s / 64.0), v,
                                    dv);
                out.lowest = std::min(out.lowest, v);
            }
            for (int s = 1; s <= 32 && !out.non_monotone; ++s) {
                poly_interval::eval(H, mo.degree / 2, s / 32.0, v, dv);
                out.non_monotone = dv <= 0.0;
            }
        }
    return out;
}

// Band b's own model, with the warnings about it.
AcousticModel2D band_model(const GammaFrame& f, Index b, bool is_flex,
                           Index m, Plan2D& p)
{
    AcousticModel2D mo = fit_model(f.bands, b, f.g0, f.g1, m, is_flex);
    const Survey s = survey(mo);
    double lowest = s.lowest;
    // a flexural band's model has no q^2 terms: take them as the data
    // have them
    if (is_flex)
        lowest = std::min(
            lowest,
            survey(fit_model(f.bands, b, f.g0, f.g1, m, false)).lowest);
    if (lowest < -1e-4 * s.edge)
        p.warnings.push_back(fmt::format(
            "band {}'s model goes negative near Gamma (down to "
            "{:.3g}): "
            "imaginary frequencies at small q, the signature of force "
            "constants that break rotational invariance",
            b, lowest));
    if (s.non_monotone)
        p.warnings.push_back(
            fmt::format("band {}'s model is not monotonic along every "
                        "ray within the "
                        "window: reduce gamma_acoustic_radius",
                        b));
    if (mo.misfit > 1e-2)
        p.warnings.push_back(fmt::format(
            "band {}'s model misfits the window's nodes by {:.2g} (a "
            "band crossing, or an angular dependence the polynomial "
            "cannot follow?): reduce gamma_acoustic_radius",
            b, mo.misfit));
    return mo;
}

} // namespace

Plan2D plan_gamma(const PhononGrid2D& grid,
                  const PhononOptions& options, bool projected)
{
    const BandGrid2D& bands = grid.bands;
    const Index nb = bands.n_bands(), na = bands.n_a(),
                nbb = bands.n_b();
    Plan2D p;
    p.mask.assign(nb * na * nbb, 1);
    flexural::check_options(options, nb);
    p.g0 = gamma_node(na, grid.offset[0]);
    p.g1 = gamma_node(nbb, grid.offset[1]);
    if (p.g0 < 0 || p.g1 < 0) {
        if (options.gamma_acoustic_radius)
            p.warnings.push_back(
                "Gamma is not a node of the grid: no acoustic model");
        return p;
    }
    const GammaFrame f{bands, nb, na, nbb, p.g0, p.g1};
    const double scale = largest_value(bands);
    const double tol = 1e-6 * scale;
    std::vector<Index> acoustic;
    for (Index b = 0; b < nb; ++b)
        if (std::abs(bands.value(b, p.g0, p.g1)) <= tol)
            acoustic.push_back(b);
    warn_negative_near_gamma(f, acoustic, tol, p);
    if (!options.gamma_acoustic_radius) {
        warn_negative_patches(f, acoustic, scale, p);
        return p;
    }
    const Index m = *options.gamma_acoustic_radius;
    if (m < 1 || 2 * m >= std::min(na, nbb))
        throw InvalidInput(fmt::format(
            "gamma_acoustic_radius must be between 1 and {}",
            (std::min(na, nbb) - 1) / 2));
    const std::vector<double> order = orders_at_gamma(f, acoustic);
    const std::set<Index> flex =
        flexural::resolve(options, acoustic, order);

    bool block = false;
    std::vector<Index> group = joint_group(
        grid, f, acoustic, order, flex, m, projected, block, p);
    if (!block && !group.empty() && !invariants_fit_better(f, group, m))
        group.clear();
    if (!group.empty()) {
        p.joint = joint_model(grid, f, group, block, flex, m, p);
        for (Index b : group)
            f.unmask(p, b, m);
    }

    // the other acoustic bands, one by one
    for (Index b : acoustic) {
        if (std::find(group.begin(), group.end(), b) != group.end())
            continue;
        p.models.push_back(band_model(f, b, flex.count(b) > 0, m, p));
        f.unmask(p, b, m);
        // the projected numerators are anchored at Gamma's node where its
        // eigenvector for the band is unique: the band alone at W = 0 in
        // its sector (a layer's flexural band in the odd sector)
        Index same = 0;
        for (Index a : acoustic)
            if (grid.sectors.empty() ||
                sectors2d::begin(grid.sectors, a) ==
                    sectors2d::begin(grid.sectors, b))
                ++same;
        p.anchored.push_back(same == 1);
        if (projected && same > 1)
            p.warnings.push_back(fmt::format(
                "band {} is degenerate with other acoustic bands at "
                "Gamma and modeled on its own: its projected "
                "numerators are not anchored at Gamma (operators that "
                "annihilate the rigid translations converge slowly at "
                "low frequency there)",
                b));
    }
    // the models are 0 at Gamma: what the input held there
    if (!acoustic.empty()) {
        std::vector<double> W_gamma;
        for (Index b : acoustic)
            W_gamma.push_back(bands.value(b, p.g0, p.g1));
        p.notes.push_back(acoustic_at_gamma::note(acoustic, W_gamma));
        if (auto w = acoustic_at_gamma::warning(W_gamma, scale))
            p.warnings.push_back(std::move(*w));
    }
    return p;
}

// The acoustic treatment at Gamma, then the touching pairs among the
// squares left to integrate per band.
Plan2D plan(const PhononGrid2D& grid, const PhononOptions& options,
            bool projected = false)
{
    Plan2D p = plan_gamma(grid, options, projected);
    const Index na = grid.bands.n_a(), nbb = grid.bands.n_b();
    const Index nb = grid.bands.n_bands();
    // non-analytic at Gamma: every band but the acoustic ones, in
    // the squares within two steps of Gamma
    std::vector<std::uint8_t> in_box(na * nbb, 0);
    if (options.nonanalytic_at_gamma) {
        if (p.g0 < 0 || p.g1 < 0)
            throw InvalidInput("nonanalytic_at_gamma needs Gamma as a "
                               "node of the grid");
        if (na < 7 || nbb < 7)
            throw InvalidInput("nonanalytic_at_gamma needs at least 7 "
                               "nodes along each axis");
        const int box = polar::HybridModel<2>::BOX;
        for (Index i = -box; i < box; ++i)
            for (Index j = -box; j < box; ++j)
                in_box[wrap(p.g0 + i, na) * nbb + wrap(p.g1 + j, nbb)] =
                    1;
        std::vector<std::uint8_t> modeled(nb, 0);
        for (const AcousticModel2D& mo : p.models)
            modeled[mo.band] = 1;
        if (p.joint)
            for (Index b : p.joint->bands)
                modeled[b] = 1;
        // the acoustic bands (zero at Gamma) stay with their models, or
        // with the squares without them: their value at Gamma is not
        // fitted, and a fit a hair below zero would make omega vanish
        // away from Gamma
        double scale = 0.0;
        for (Index b = 0; b < nb; ++b)
            for (Index i = 0; i < na; ++i)
                for (Index j = 0; j < nbb; ++j)
                    scale = std::max(
                        scale, std::abs(grid.bands.value(b, i, j)));
        for (Index b = 0; b < nb; ++b)
            if (std::abs(grid.bands.value(b, p.g0, p.g1)) <=
                1e-6 * scale)
                modeled[b] = 1;
        for (Index b = 0; b < nb; ++b)
            if (!modeled[b])
                p.treated.push_back(b);
        // more than two bands degenerate at Gamma stay with the squares
        std::vector<polar::GammaLimits> limits;
        std::vector<double> at_gamma;
        for (Index b : p.treated)
            limits.push_back(polar::gamma_limits(
                polar::band_model(grid.bands, b, {p.g0, p.g1})));
        for (Index b : p.treated)
            at_gamma.push_back(grid.bands.value(b, p.g0, p.g1));
        std::vector<std::uint8_t> crowded(nb, 0);
        for (const auto& group :
             polar::crowded_at_gamma(limits, at_gamma)) {
            std::vector<Index> members;
            for (std::size_t i : group) {
                members.push_back(p.treated[i]);
                crowded[p.treated[i]] = 1;
            }
            p.warnings.push_back(polar::crowded_warning(members));
        }
        p.treated.erase(
            std::remove_if(p.treated.begin(), p.treated.end(),
                           [&](Index b) { return crowded[b] != 0; }),
            p.treated.end());
    }
    // the pairs, from the masks before the box leaves them
    p.pairs = pairs2d::plan(grid, p.mask, options.alpha,
                            options.min_overlap, options.allowed_pairs);
    if (!p.treated.empty()) {
        auto is_treated = [&](Index b) {
            return std::count(p.treated.begin(), p.treated.end(), b) >
                   0;
        };
        // two adjacent treated bands through their block's model when it
        // follows them at the fit's nodes better than their own models do
        // (with eigenvectors, and a frame that holds over the fit's
        // nodes): the pairs disjoint, the largest gain first
        std::vector<std::uint8_t> in_pair(nb, 0);
        if (grid.eigenvectors) {
            const blocks::GradientOptions go{bool(grid.velocities),
                                             options.fd_order};
            std::vector<std::pair<
                double, polar::PairModelOf<polar::HybridModel<2>>>>
                candidates;
            for (Index b = 0; b + 1 < nb; ++b) {
                if (!is_treated(b) || !is_treated(b + 1))
                    continue;
                polar::PairModelOf<polar::HybridModel<2>> model =
                    polar::pair_model(grid, b, {p.g0, p.g1}, go);
                if (model.overlap < options.min_overlap)
                    continue;
                const double gain = polar::pair_gain(
                    model,
                    polar::band_model(grid.bands, b, {p.g0, p.g1}),
                    polar::band_model(grid.bands, b + 1, {p.g0, p.g1}));
                if (gain > 1.0)
                    candidates.push_back({gain, std::move(model)});
            }
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const auto& a, const auto& b) {
                                 return a.first > b.first;
                             });
            for (auto& [gain, model] : candidates) {
                const Index b = model.band;
                if (in_pair[b] || in_pair[b + 1])
                    continue;
                const polar::RangeCheck r = polar::check_range(model);
                if (!r.ok) {
                    p.warnings.push_back(polar::range_warning(
                        fmt::format("the pair ({}, {})", b, b + 1), r));
                    continue;
                }
                in_pair[b] = in_pair[b + 1] = 1;
                p.polar_pairs.push_back(std::move(model));
                // its channel, also where it touches nowhere else
                p.pairs.squares.try_emplace(
                    b, std::vector<std::uint8_t>(na * nbb, 0));
            }
            p.treated.erase(std::remove_if(p.treated.begin(),
                                           p.treated.end(),
                                           [&](Index b) {
                                               return in_pair[b] != 0;
                                           }),
                            p.treated.end());
        }
        // a band whose model fails the range check goes through the
        // patches near Gamma
        std::vector<Index> kept;
        for (Index b : p.treated) {
            polar::HybridModel<2> model =
                polar::band_model(grid.bands, b, {p.g0, p.g1});
            const polar::RangeCheck r = polar::check_range(model);
            if (!r.ok) {
                p.warnings.push_back(
                    polar::range_warning(fmt::format("band {}", b), r));
                continue;
            }
            kept.push_back(b);
            p.polar.push_back(std::move(model));
        }
        p.treated = std::move(kept);
        // the box leaves every other treatment of these bands; a pair
        // with one of them keeps its entry (and channel) without its
        // squares in the box
        for (Index b = 0; b < nb; ++b)
            if (is_treated(b) || in_pair[b])
                for (Index k = 0; k < na * nbb; ++k)
                    if (in_box[k])
                        p.mask[b * na * nbb + k] = 0;
        for (auto& [b, sq] : p.pairs.squares)
            if (is_treated(b) || is_treated(b + 1) || in_pair[b] ||
                in_pair[b + 1])
                for (Index k = 0; k < na * nbb; ++k)
                    if (in_box[k])
                        sq[k] = 0;
    }
    for (const auto& [b, sq] : p.pairs.squares)
        for (Index k = 0; k < na * nbb; ++k)
            if (sq[k])
                p.mask[b * na * nbb + k] =
                    p.mask[(b + 1) * na * nbb + k] = 0;
    return p;
}

// The pairs' patches, by pair and square.
struct PairSquare
{
    Index b, i, j;
    pairs2d::Patch patch;
};

std::vector<PairSquare> pair_squares(const PhononGrid2D& grid,
                                     const Plan2D& p,
                                     const PhononOptions& options)
{
    // serially: the frames go through LAPACK
    const Index na = grid.bands.n_a(), nbb = grid.bands.n_b();
    std::vector<PairSquare> out;
    for (const auto& [b, sq] : p.pairs.squares)
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nbb; ++j)
                if (sq[i * nbb + j])
                    out.push_back(
                        {b, i, j,
                         pairs2d::square_patch(grid, b, i, j,
                                               options.fd_order)});
    return out;
}

// The scan's rows: the bands' (where each is integrated alone), then the
// joint acoustic model's and each pair's (in its squares).
Index joint_row(Index n_bands)
{
    return n_bands;
}

Index pair_row(const Plan2D& p, Index n_bands, Index b)
{
    Index r = n_bands + (p.joint ? 1 : 0);
    for (const auto& entry : p.pairs.squares) {
        if (entry.first == b)
            return r;
        ++r;
    }
    return -1;
}

Index n_rows(const Plan2D& p, Index n_bands)
{
    return n_bands + (p.joint ? 1 : 0) + Index(p.pairs.squares.size());
}

// Per row, N, g and (with want_re_g) Re G at the energies W, unscaled.
void scan(const PhononGrid2D& grid, const Plan2D& p,
          const Eigen::VectorXd& W, const PhononOptions& options,
          bool want_re_g, BandArray& N, BandArray& g, BandArray& re)
{
    const BandGrid2D& bands = grid.bands;
    SpectraOptions so;
    so.max_depth = options.max_depth;
    so.num_threads = options.num_threads;
    const BandSquareMask mask = BandSquareMask::row_major(
        p.mask.data(), {bands.n_bands(), bands.n_a(), bands.n_b()});
    const Index nb = bands.n_bands(), rows = n_rows(p, nb);
    N = g = re = BandArray::Zero(rows, W.size());
    if (want_re_g) {
        const BandGreens s = band_greens(bands, W, so, &mask);
        re.topRows(nb) = s.re_g;
        g.topRows(nb) = -s.im_g / pi;
    }
    else {
        const BandDos s = band_dos(bands, W, so, &mask);
        N.topRows(nb) = s.N;
        g.topRows(nb) = s.dos;
    }
    if (!p.polar.empty() || !p.polar_pairs.empty()) {
        // the treated bands' and pairs' models over the box (in grid
        // steps)
        const double area = 1.0 / double(bands.n_a() * bands.n_b());
        const std::vector<double> e(W.data(), W.data() + W.size());
        auto add = [&](Index row, const polar::ModelIntegral& r) {
            for (Index w = 0; w < W.size(); ++w) {
                N(row, w) += area * r.N[w];
                g(row, w) += area * r.dos[w];
                re(row, w) += area * r.re_g[w];
            }
        };
        for (const polar::HybridModel<2>& mo : p.polar)
            add(mo.band, polar::integrate(mo, e, want_re_g,
                                          options.num_threads));
        for (const polar::PairModelOf<polar::HybridModel<2>>& mo :
             p.polar_pairs)
            add(pair_row(p, nb, mo.band),
                polar::integrate(mo, e, want_re_g,
                                 options.num_threads));
    }
    for (const AcousticModel2D& mo : p.models) {
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < W.size(); ++w) {
            const Sums s = model_integrals(mo, W[w], want_re_g);
            N(mo.band, w) += s.n;
            g(mo.band, w) += s.g;
            re(mo.band, w) += s.re;
        }
    }
    if (p.joint) {
        const Index b0 = joint_row(nb);
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < W.size(); ++w) {
            const acoustic2d::Sums s =
                acoustic2d::integrals(*p.joint, W[w], want_re_g);
            N(b0, w) += s.n;
            g(b0, w) += s.g;
            re(b0, w) += s.re;
        }
    }
    const std::vector<PairSquare> pairs =
        pair_squares(grid, p, options);
    if (!pairs.empty()) {
        const double area = 1.0 / double(bands.n_a() * bands.n_b());
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < W.size(); ++w)
            for (const PairSquare& ps : pairs) {
                const pairs2d::Sums s = pairs2d::square_integrals(
                    ps.patch, W[w], want_re_g);
                const Index r = pair_row(p, nb, ps.b);
                N(r, w) += area * s.n;
                g(r, w) += area * s.g;
                re(r, w) += area * s.re;
            }
    }
}

// Per row, g and the velocity tensor's (00, 11, 01) at the energies W in
// reduced coordinates, unscaled; rows as scan's.
void scan_velocity(const PhononGrid2D& grid, const Plan2D& p,
                   const Eigen::VectorXd& W,
                   const PhononOptions& options, BandArray& g,
                   std::array<BandArray, 3>& t)
{
    const BandGrid2D& bands = grid.bands;
    SpectraOptions so;
    so.max_depth = options.max_depth;
    so.num_threads = options.num_threads;
    const BandSquareMask mask = BandSquareMask::row_major(
        p.mask.data(), {bands.n_bands(), bands.n_a(), bands.n_b()});
    const Index nb = bands.n_bands(), rows = n_rows(p, nb);
    g = BandArray::Zero(rows, W.size());
    for (auto& x : t)
        x = BandArray::Zero(rows, W.size());
    {
        const BandVelocityDos s =
            band_velocity_dos(bands, W, so, &mask);
        g.topRows(nb) = s.dos;
        for (int k = 0; k < 3; ++k)
            t[k].topRows(nb) = s.tensor[k];
    }
    if (!p.polar.empty() || !p.polar_pairs.empty()) {
        // grid steps to reduced coordinates: d/du_a = N_a d/dx_a, d^2u =
        // d^2x / (Na Nb)
        const double na = double(bands.n_a()),
                     nbb = double(bands.n_b());
        const double area = 1.0 / (na * nbb);
        const double red[3] = {na * na, nbb * nbb, na * nbb};
        const std::vector<double> e(W.data(), W.data() + W.size());
        const Index n_e = W.size();
        auto add = [&](Index row, const polar::ModelVelocity& v) {
            for (Index w = 0; w < n_e; ++w) {
                g(row, w) += area * v.dos[w];
                for (int k = 0; k < 3; ++k)
                    t[k](row, w) +=
                        area * red[k] * v.tensor[k * n_e + w];
            }
        };
        for (const polar::HybridModel<2>& mo : p.polar)
            add(mo.band,
                polar::integrate_velocity(mo, e, options.num_threads));
        for (const polar::PairModelOf<polar::HybridModel<2>>& mo :
             p.polar_pairs)
            add(pair_row(p, nb, mo.band),
                polar::integrate_velocity(mo, e, options.num_threads));
    }
    for (const AcousticModel2D& mo : p.models) {
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < W.size(); ++w) {
            const Sums s = model_integrals(mo, W[w], false, true);
            g(mo.band, w) += s.g;
            for (int k = 0; k < 3; ++k)
                t[k](mo.band, w) += s.t[k];
        }
    }
    if (p.joint) {
        const Index b0 = joint_row(nb);
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < W.size(); ++w) {
            const acoustic2d::Sums s =
                acoustic2d::integrals(*p.joint, W[w], false, true);
            g(b0, w) += s.g;
            for (int k = 0; k < 3; ++k)
                t[k](b0, w) += s.t[k];
        }
    }
    const std::vector<PairSquare> pairs =
        pair_squares(grid, p, options);
    if (!pairs.empty()) {
        // the squares' coordinates: d/du_a = N_a d/dx_a, d^2u = d^2x / (Na Nb)
        const double na = double(bands.n_a()),
                     nbb = double(bands.n_b());
        const double area = 1.0 / (na * nbb);
        const double red[3] = {na * na, nbb * nbb, na * nbb};
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < W.size(); ++w)
            for (const PairSquare& ps : pairs) {
                const pairs2d::Sums s =
                    pairs2d::square_velocity(ps.patch, W[w]);
                const Index r = pair_row(p, nb, ps.b);
                g(r, w) += area * s.g;
                for (int k = 0; k < 3; ++k)
                    t[k](r, w) += area * red[k] * s.t[k];
            }
    }
}

// The channels, as in three dimensions: each band (where it is integrated
// alone), the jointly modeled acoustic bands (in their window at Gamma)
// and each touching pair (in its squares), sorted by (lowest band, size),
// with the scan's rows that make each up. The channels' rows are partial
// and add up to the totals.
std::vector<std::pair<Channel, std::vector<Index>>> channels_of(
    const Plan2D& p, Index n_bands)
{
    auto order = [](const Channel& a, const Channel& b) {
        if (a.front() != b.front())
            return a.front() < b.front();
        if (a.size() != b.size())
            return a.size() < b.size();
        return a < b;
    };
    std::map<Channel, std::vector<Index>, decltype(order)> out(order);
    for (Index b = 0; b < n_bands; ++b)
        out[{b}].push_back(b);
    if (p.joint)
        out[p.joint->bands].push_back(joint_row(n_bands));
    for (const auto& entry : p.pairs.squares)
        out[{entry.first, entry.first + 1}].push_back(
            pair_row(p, n_bands, entry.first));
    return {out.begin(), out.end()};
}

// The scan's rows summed into the channels' rows.
BandArray channel_rows(const Plan2D& p, Index n_bands,
                       const BandArray& a)
{
    const auto ch = channels_of(p, n_bands);
    BandArray out = BandArray::Zero(Index(ch.size()), a.cols());
    for (std::size_t c = 0; c < ch.size(); ++c)
        for (Index r : ch[c].second)
            out.row(Index(c)) += a.row(r);
    return out;
}

void check_grid(const PhononGrid2D& grid)
{
    const Index na = grid.bands.n_a(), nb = grid.bands.n_b(),
                n = grid.bands.n_bands();
    if (grid.eigenvectors && (grid.eigenvectors->shape(0) != na ||
                              grid.eigenvectors->shape(1) != nb ||
                              grid.eigenvectors->shape(2) != n ||
                              grid.eigenvectors->shape(3) != n))
        throw InvalidInput("the eigenvectors must have shape (Na, Nb, "
                           "n_bands, n_bands)");
    if (grid.velocities && (grid.velocities->shape(0) != na ||
                            grid.velocities->shape(1) != nb ||
                            grid.velocities->shape(2) != 2 ||
                            grid.velocities->shape(3) != n ||
                            grid.velocities->shape(4) != n))
        throw InvalidInput(
            "the velocity matrices must have shape (Na, Nb, "
            "2, n_bands, n_bands)");
}

Working working(const PhononGrid2D& input)
{
    check_grid(input);
    Working w;
    if (input.mirror) {
        w.sorted = sectors2d::by_mirror(input);
        w.grid = &w.sorted->grid.value();
    }
    else {
        sectors2d::check(input);
        w.grid = &input;
    }
    return w;
}

void fill_run(PhononRun2D& run, Plan2D& p, const Working& w)
{
    const Index n_bands = w.grid->bands.n_bands();
    run.channels.clear();
    for (const auto& c : channels_of(p, n_bands))
        run.channels.push_back(c.first);
    run.sectors = w.grid->sectors;
    if (w.sorted)
        p.warnings.insert(p.warnings.begin(),
                          w.sorted->warnings.begin(),
                          w.sorted->warnings.end());
    if (p.joint)
        run.joint = AcousticJoint2D{
            p.joint->bands,
            p.joint->kind == acoustic2d::Model::Kind::block,
            p.joint->u_max, p.joint->degree, p.joint->misfit};
    run.acoustic = p.models;
    for (const auto& [b, sq] : p.pairs.squares)
        run.pair_squares[{b, b + 1}] =
            Index(std::count(sq.begin(), sq.end(), 1));
    run.notes = std::move(p.notes);
    run.notes.insert(run.notes.end(), p.pairs.notes.begin(),
                     p.pairs.notes.end());
    run.warnings = std::move(p.warnings);
}

// --- the projected paths ---------------------------------------------

// A square's patch, its range and (if needed) its leaves.
struct SquarePatch
{
    bool active = false;
    patch_2d::Coefficients c;
    std::array<double, 2> range;
    std::vector<patch_2d::Leaf> leaves;
    std::vector<std::array<double, 2>> leaf_ranges;
};

// The weights of the square (i, j) of band b at energy W (bilinear corner
// functions, the phase exact along the leaves' lines).
void add_square(const SquarePatch& sq, Index i, Index j, Index b,
                double W, const std::vector<std::array<int, 2>>& Rs,
                const std::array<Index, 2>& shape,
                const std::array<double, 2>& offset, bool want_re_g,
                lowdim::NodeWeights& nw, Index e)
{
    const Index na = shape[0], nbb = shape[1], nb = nw.n_bands;
    const double area = 1.0 / double(na * nbb);
    std::vector<patch_2d::Leaf> whole;
    const std::vector<patch_2d::Leaf>* leaves = &sq.leaves;
    if (W < sq.range[0] || W > sq.range[1]) {
        // no crossing: g = 0, Re G along whole lines
        if (!want_re_g)
            return;
        // (no isocontour: no turning point to grade toward)
        whole.push_back({0.0, 1.0, 0.0, 1.0, 0, true,
                         std::numeric_limits<double>::infinity()});
        leaves = &whole;
    }
    const std::size_t n_R = Rs.size();
    // per R: e^{2 pi i R.u} at the square's lowest corner, and the
    // phase's rate per square-local unit along each axis
    std::vector<std::complex<double>> base(n_R);
    std::vector<std::array<double, 2>> kappa(n_R);
    for (std::size_t r = 0; r < n_R; ++r) {
        base[r] = std::polar(
            1.0,
            2.0 * pi *
                (Rs[r][0] * (offset[0] + double(i) / double(na)) +
                 Rs[r][1] * (offset[1] + double(j) / double(nbb))));
        kappa[r] = {2.0 * pi * Rs[r][0] / double(na),
                    2.0 * pi * Rs[r][1] / double(nbb)};
    }
    std::vector<PhaseLine> lines;
    for (std::size_t k = 0; k < leaves->size(); ++k) {
        const patch_2d::Leaf& leaf = (*leaves)[k];
        if (leaves == &sq.leaves && !want_re_g &&
            (W < sq.leaf_ranges[k][0] || W > sq.leaf_ranges[k][1]))
            continue;
        const patch_2d::LeafLines ll =
            patch_2d::leaf_lines(sq.c, leaf, W);
        const int a = ll.axis, t = 1 - a;
        lines.clear();
        for (std::size_t r = 0; r < n_R; ++r)
            lines.emplace_back(ll.lo_a, ll.lo_a + ll.L_a, kappa[r][a]);
        for (const auto& iv :
             patch_2d::leaf_intervals(sq.c, ll, W, want_re_g)) {
            // the rule of patch_2d::leaf_integrals and leaf_points, so
            // that the weights add up to the DOS
            double xs[patch_2d::MAX_TRANSVERSE_NODES],
                ws[patch_2d::MAX_TRANSVERSE_NODES];
            const int nq = patch_2d::transverse_rule(iv, xs, ws);
            for (int q = 0; q < nq; ++q) {
                double A[4];
                patch_2d::line_cubic(sq.c, a, xs[q], 0.0, 1.0, A);
                const phase_moments::Roots roots(A, 3, W, true);
                for (std::size_t r = 0; r < n_R; ++r) {
                    phase_moments::Values d, v;
                    phase_moments::moments(roots, lines[r], 1,
                                           want_re_g, d, v);
                    const std::complex<double> f =
                        area * ws[q] * base[r] *
                        std::polar(1.0, kappa[r][t] * xs[q]);
                    for (int part = 0; part < (want_re_g ? 2 : 1);
                         ++part) {
                        const phase_moments::Values& m = part ? v : d;
                        std::complex<double>* w =
                            nw.band_at(part, e, Index(r));
                        for (int ca = 0; ca < 2; ++ca)
                            for (int ct = 0; ct < 2; ++ct) {
                                const Index ni =
                                    wrap(i + (a == 0 ? ca : ct), na);
                                const Index nj =
                                    wrap(j + (a == 0 ? ct : ca), nbb);
                                const double tf =
                                    ct ? xs[q] : 1.0 - xs[q];
                                const std::complex<double> mk =
                                    ca ? m[1] : m[0] - m[1];
                                w[(ni * nbb + nj) * nb + b] +=
                                    f * tf * mk;
                            }
                    }
                }
            }
        }
    }
}

// The polar interpolation of the eigenvector products in an acoustic
// model's window of radius m (nodes max(|di|, |dj|) = 1 ... m, Gamma
// excluded): at x = sigma (cos phi, sin phi) / max(|cos phi|, |sin phi|)
// (sigma the max-norm radius in units of the window),
//   f(sigma, phi) = sum_{j < J} sigma^{2j} f_j(phi),
// f_j a trigonometric polynomial of 8 (m - j) terms (harmonics up to 4 (m
// - j), cos only for the last), J = min(m, MAX_ORDER): the products'
// expansion at small q, f_0(phi) + q^2 f_1(phi) + ..., whose limit at
// Gamma depends on the direction, as that of degenerate acoustic modes
// does. With J = m, there are as many terms as the window's 4 m (m + 1)
// nodes: f_0 gets the angular resolution of the outer ring, the radial
// terms what the inner rings add. The coefficients are the least-squares
// (here: interpolating) fit to the node values, so that f(sigma, phi) =
// sum_j sigma^{2j} sum_n weights(phi)[j][n] f_n.
//
// Anchored (a band alone at W = 0 in its sector, whose eigenvector at Gamma
// is unique), the limit at Gamma is Gamma's own value f_G, the same in
// every direction, and the radial terms fit the rest:
//   f(sigma, phi) = f_G + sum_{1 <= j <= J} sigma^{2j} f_j(phi),
// f_j of 8 (m - j + 1) terms, J = min(m, 2), fitted to f_n - f_G. An
// operator that annihilates the rigid translations then has f_G = 0 and
// numerators of order q^2, as it should (see anchored_fit.hpp).
struct PolarFit
{
    static constexpr Index MAX_ORDER = 3;
    std::vector<std::array<Index, 2>> nodes;
    std::vector<Index> sizes; // per order j, the number of terms
    Index first = 0; // order j's radial power: sigma^{2 (first + j)}
    Eigen::MatrixXd inverse; // coefficients from node values

    static Eigen::VectorXd basis(double phi, Index size)
    {
        Eigen::VectorXd out(size);
        out[0] = 1.0;
        for (Index h = 1; 2 * h - 1 < size; ++h) {
            out[2 * h - 1] = std::cos(double(h) * phi);
            if (2 * h < size)
                out[2 * h] = std::sin(double(h) * phi);
        }
        return out;
    }

    explicit PolarFit(Index m, bool anchored = false)
    {
        for (Index di = -m; di <= m; ++di)
            for (Index dj = -m; dj <= m; ++dj)
                if (di != 0 || dj != 0)
                    nodes.push_back({di, dj});
        first = anchored ? 1 : 0;
        const Index orders =
            std::min(m, anchored ? Index(2) : MAX_ORDER);
        for (Index j = 0; j < orders; ++j)
            sizes.push_back(8 * (m - j));
        Index n_terms = 0;
        for (Index s : sizes)
            n_terms += s;
        Eigen::MatrixXd B(Index(nodes.size()), n_terms);
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const double phi =
                std::atan2(double(nodes[i][1]), double(nodes[i][0]));
            const double s2 =
                std::pow(double(std::max(std::abs(nodes[i][0]),
                                         std::abs(nodes[i][1]))) /
                             double(m),
                         2);
            Index col = 0;
            double radial = first ? s2 : 1.0;
            for (Index s : sizes) {
                B.block(Index(i), col, 1, s) =
                    radial * basis(phi, s).transpose();
                col += s;
                radial *= s2;
            }
        }
        inverse = B.completeOrthogonalDecomposition().pseudoInverse();
    }

    Index orders() const
    {
        return Index(sizes.size());
    }

    // per order j, the weights of the nodes in f_j(phi)
    std::vector<Eigen::VectorXd> weights(double phi) const
    {
        std::vector<Eigen::VectorXd> out;
        Index row = 0;
        for (Index s : sizes) {
            out.push_back(inverse.middleRows(row, s).transpose() *
                          basis(phi, s));
            row += s;
        }
        return out;
    }
};

// The weights of an acoustic band's model in its window at energy W. Along
// each ray x = eps sigma d (d = (1, t) on side 0, (t, 1) on side 1, t in
// [-1, 1], eps = +-1, sigma in [0, 1]; d^2x = sigma dsigma dt), the
// eigenvector products are the window's polar interpolation (PolarFit);
// Gamma's own node, with arbitrary eigenvectors among degenerate bands,
// only anchors it where the band's is unique (`anchored`).
void add_model(const AcousticModel2D& mo, bool anchored, Index g0,
               Index g1, double W,
               const std::vector<std::array<int, 2>>& Rs,
               const std::array<Index, 2>& shape,
               const std::array<double, 2>& offset, bool want_re_g,
               lowdim::NodeWeights& nw, Index e)
{
    const Index na = shape[0], nbb = shape[1], nb = nw.n_bands;
    const Index m = Index(std::lround(mo.u_max[0] * double(na)));
    const std::size_t n_R = Rs.size();
    const int b = int(mo.band);
    auto node = [&](Index di, Index dj) {
        return (wrap(g0 + di, na) * nbb + wrap(g1 + dj, nbb)) * nb + b;
    };
    if (W == 0.0) {
        // the bottom of the branch: PV diverges
        if (want_re_g)
            for (std::size_t r = 0; r < n_R; ++r)
                for (Index di = -m; di <= m; ++di)
                    for (Index dj = -m; dj <= m; ++dj)
                        if (anchored || di != 0 || dj != 0)
                            nw.band_at(1, e, Index(r))[node(di, dj)] =
                                std::numeric_limits<
                                    double>::quiet_NaN();
        return;
    }
    // e^{2 pi i R.u_Gamma}, and the phase per unit of x along each axis
    std::vector<std::complex<double>> base(n_R);
    std::vector<std::array<double, 2>> theta(n_R);
    for (std::size_t r = 0; r < n_R; ++r) {
        base[r] = std::polar(
            1.0,
            2.0 * pi *
                (Rs[r][0] * (offset[0] + double(g0) / double(na)) +
                 Rs[r][1] * (offset[1] + double(g1) / double(nbb))));
        theta[r] = {2.0 * pi * Rs[r][0] * mo.u_max[0],
                    2.0 * pi * Rs[r][1] * mo.u_max[1]};
    }
    const double area = mo.u_max[0] * mo.u_max[1];
    const int deg = mo.degree;
    const PolarFit fit(m, anchored);
    const Index J = fit.orders(), j0 = fit.first;
    for (int side = 0; side < 2; ++side) {
        // the intervals of model_integrals' rule (cut where the isocontour
        // meets the side, graded toward turning points beyond the cuts)
        std::vector<patch_2d::Interval> intervals;
        for (const patch_2d::Interval& iv : model_cuts(mo, side, W))
            across_adaptive(mo, side, iv, W, want_re_g,
                            across(mo, side, iv, W, want_re_g),
                            MODEL_TOL, MODEL_MAX_REFINE, &intervals);
        for (const patch_2d::Interval& iv : intervals) {
            double ts[patch_2d::MAX_TRANSVERSE_NODES],
                ws[patch_2d::MAX_TRANSVERSE_NODES];
            const int nq = patch_2d::transverse_rule(iv, ts, ws);
            for (int q = 0; q < nq; ++q) {
                const double t = ts[q];
                const double d[2] = {side == 0 ? 1.0 : t,
                                     side == 0 ? t : 1.0};
                // W along the ray as a polynomial in sigma
                double H[poly_interval::MAX_DEGREE + 1];
                side_coefficients(mo, side, t, H);
                double A[phase_moments::MAX_DEGREE + 1] = {};
                for (int jj = 0; jj <= deg / 2; ++jj)
                    A[2 * jj] = H[jj];
                const phase_moments::Roots roots(A, deg, W);
                for (int eps : {1, -1}) {
                    // the fit's weights in the ray's direction
                    const std::vector<Eigen::VectorXd> fw =
                        fit.weights(std::atan2(eps * d[1], eps * d[0]));
                    for (std::size_t r = 0; r < n_R; ++r) {
                        const PhaseLine line(0.0, 1.0,
                                             eps *
                                                 (theta[r][0] * d[0] +
                                                  theta[r][1] * d[1]));
                        phase_moments::Values dd, vv;
                        phase_moments::moments(roots, line,
                                               int(2 * (J + j0) - 1),
                                               want_re_g, dd, vv);
                        const std::complex<double> f =
                            area * ws[q] * base[r];
                        for (int part = 0; part < (want_re_g ? 2 : 1);
                             ++part) {
                            // order j: int sigma^{2 (j0 + j)} sigma
                            // dsigma ...
                            const phase_moments::Values& mu =
                                part ? vv : dd;
                            std::complex<double>* w =
                                nw.band_at(part, e, Index(r));
                            // anchored: Gamma's value, and its share of
                            // the radial terms (fitted to f_n - f_G)
                            std::complex<double> gamma =
                                anchored ? f * mu[1]
                                         : std::complex<double>(0.0);
                            for (Index j = 0; j < J; ++j) {
                                const std::complex<double> c =
                                    f * mu[2 * (j0 + j) + 1];
                                for (std::size_t i = 0;
                                     i < fit.nodes.size(); ++i) {
                                    w[node(fit.nodes[i][0],
                                           fit.nodes[i][1])] +=
                                        c * fw[j][Index(i)];
                                    if (anchored)
                                        gamma -= c * fw[j][Index(i)];
                                }
                            }
                            if (anchored)
                                w[node(0, 0)] += gamma;
                        }
                    }
                }
            }
        }
    }
}

// The block's projected weights in the window: a projected operator A in
// the aligned frame, A~(x) = F^H A F, is smooth through Gamma, and is
// fitted over the window's nodes by a polynomial of total degree <=
// BLOCK_FIT_DEGREE (the fit operator L: monomial coefficients from node
// values, least squares anchored at Gamma; anchored_fit.hpp), so that
//   int e^{i theta.x} Tr[A~(x) K(W - H(x))] d^2x
//     = sum_m Tr[A~_m X_m],   X_m = sum_beta L(beta, m) M_beta,
// M_beta the moments of x^beta adj(W - H) / P (delta part: at P's roots,
// with sgn(P_W)); in the node's eigenvectors, Wt_m = S_m X_m S_m^H.
constexpr int BLOCK_FIT_DEGREE = 4;

struct BlockWindow
{
    std::vector<std::array<Index, 2>> nodes; // offsets from Gamma
    std::vector<Eigen::MatrixXcd> S;         // the frames
    std::vector<acoustic2d::Term> monomials;
    Eigen::MatrixXd L; // (n_monomials, n_nodes)
};

BlockWindow block_window(const PhononGrid2D& grid,
                         const acoustic2d::Model& mo)
{
    BlockWindow bw;
    const Index m = mo.radius;
    const int deg = int(std::min<Index>(BLOCK_FIT_DEGREE, 2 * m));
    for (int d = 0; d <= deg; ++d)
        for (int pp = d; pp >= 0; --pp)
            bw.monomials.push_back({pp, d - pp});
    for (Index i = -m; i <= m; ++i)
        for (Index j = -m; j <= m; ++j) {
            bw.nodes.push_back({i, j});
            bw.S.push_back(acoustic2d::frame(grid, mo, i, j));
        }
    Eigen::MatrixXd B(Index(bw.nodes.size()),
                      Index(bw.monomials.size()));
    for (std::size_t r = 0; r < bw.nodes.size(); ++r)
        for (std::size_t c = 0; c < bw.monomials.size(); ++c)
            B(Index(r), Index(c)) =
                std::pow(double(bw.nodes[r][0]) / double(m),
                         bw.monomials[c].p) *
                std::pow(double(bw.nodes[r][1]) / double(m),
                         bw.monomials[c].q);
    // anchored at Gamma, the window's center
    bw.L = anchored_fit_operator(B, Index(bw.nodes.size() / 2));
    return bw;
}

void add_block(const acoustic2d::Model& mo, const BlockWindow& bw,
               double W, const std::vector<std::array<int, 2>>& Rs,
               const std::array<Index, 2>& shape,
               const std::array<double, 2>& offset, bool want_re_g,
               lowdim::NodeWeights& nw, Index e)
{
    const Index na = shape[0], nbb = shape[1], K = mo.K(), KK = K * K;
    const std::size_t n_R = Rs.size(), nm = bw.monomials.size(),
                      nn = bw.nodes.size();
    auto node = [&](std::size_t k) {
        return wrap(mo.g0 + bw.nodes[k][0], na) * nbb +
               wrap(mo.g1 + bw.nodes[k][1], nbb);
    };
    if (W == 0.0) {
        if (want_re_g)
            for (std::size_t r = 0; r < n_R; ++r)
                for (std::size_t k = 0; k < nn; ++k)
                    for (Index c = 0; c < KK; ++c)
                        nw.block_at(1, e, Index(r))[node(k) * KK + c] =
                            std::numeric_limits<double>::quiet_NaN();
        return;
    }
    std::vector<std::complex<double>> base(n_R);
    std::vector<std::array<double, 2>> theta(n_R);
    for (std::size_t r = 0; r < n_R; ++r) {
        base[r] = std::polar(
            1.0,
            2.0 * pi *
                (Rs[r][0] * (offset[0] + double(mo.g0) / double(na)) +
                 Rs[r][1] * (offset[1] + double(mo.g1) / double(nbb))));
        theta[r] = {2.0 * pi * Rs[r][0] * mo.u_max[0],
                    2.0 * pi * Rs[r][1] * mo.u_max[1]};
    }
    const double area = mo.u_max[0] * mo.u_max[1];
    int max_s = 0;
    for (const auto& t : bw.monomials)
        max_s = std::max(max_s, t.p + t.q + 1);
    // X per part, R and window node, K x K
    std::vector<std::complex<double>> X[2];
    for (int part = 0; part < (want_re_g ? 2 : 1); ++part)
        X[part].assign(n_R * nn * KK, 0.0);
    for (int side = 0; side < 2; ++side)
        for (const auto& iv :
             acoustic2d::intervals(mo, side, W, want_re_g)) {
            // the rule of acoustic2d::integrals on its intervals, so that
            // the weights add up to its g
            double ts[patch_2d::MAX_TRANSVERSE_NODES],
                ws[patch_2d::MAX_TRANSVERSE_NODES];
            const int nq = patch_2d::transverse_rule(iv, ts, ws);
            for (int q = 0; q < nq; ++q) {
                const double t = ts[q];
                for (double eps : {1.0, -1.0}) {
                    const double d1 = eps * (side == 0 ? 1.0 : t),
                                 d2 = eps * (side == 0 ? t : 1.0);
                    const acoustic2d::RayPolys rp =
                        acoustic2d::ray_polys(mo, d1, d2, W, true);
                    const phase_moments::BlockRoots roots(rp.P);
                    // numerators sigma^s adj_ij, s = 1 ... max_s
                    std::vector<phase_moments::CPoly> num;
                    for (int s = 1; s <= max_s; ++s)
                        for (Index c = 0; c < KK; ++c) {
                            phase_moments::CPoly pl(s, 0.0);
                            pl.insert(pl.end(), rp.adj[c].begin(),
                                      rp.adj[c].end());
                            num.push_back(std::move(pl));
                        }
                    // the monomials' values along the direction
                    std::vector<double> dval(nm);
                    for (std::size_t k = 0; k < nm; ++k)
                        dval[k] = std::pow(d1, bw.monomials[k].p) *
                                  std::pow(d2, bw.monomials[k].q);
                    for (std::size_t r = 0; r < n_R; ++r) {
                        const PhaseLine line(0.0, 1.0,
                                             theta[r][0] * d1 +
                                                 theta[r][1] * d2);
                        std::vector<std::complex<double>> dd, vv;
                        phase_moments::block_moments(
                            roots, num, rp.PW, line, want_re_g, dd, vv);
                        const std::complex<double> f =
                            area * ws[q] * base[r];
                        for (int part = 0; part < (want_re_g ? 2 : 1);
                             ++part) {
                            const std::vector<std::complex<double>>&
                                mom = part ? vv : dd;
                            for (std::size_t k = 0; k < nm; ++k) {
                                const int s = bw.monomials[k].p +
                                              bw.monomials[k].q + 1;
                                const std::complex<double>* mk =
                                    &mom[(s - 1) * KK];
                                for (std::size_t nd = 0; nd < nn;
                                     ++nd) {
                                    const std::complex<double> lk =
                                        f * dval[k] *
                                        bw.L(Index(k), Index(nd));
                                    if (lk == 0.0)
                                        continue;
                                    std::complex<double>* x =
                                        &X[part][(r * nn + nd) * KK];
                                    for (Index c = 0; c < KK; ++c)
                                        x[c] += lk * mk[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    // into the nodes' eigenvectors: Wt = S X S^H (explicit loops: this runs
    // in parallel, and Eigen's products may go to BLAS, which must not be
    // called from several threads at once)
    for (int part = 0; part < (want_re_g ? 2 : 1); ++part)
        for (std::size_t r = 0; r < n_R; ++r)
            for (std::size_t nd = 0; nd < nn; ++nd) {
                const std::complex<double>* x =
                    &X[part][(r * nn + nd) * KK];
                const Eigen::MatrixXcd& S = bw.S[nd];
                std::complex<double>* out =
                    nw.block_at(part, e, Index(r)) + node(nd) * KK;
                for (Index i = 0; i < K; ++i)
                    for (Index j = 0; j < K; ++j) {
                        std::complex<double> s = 0.0;
                        for (Index a = 0; a < K; ++a)
                            for (Index b = 0; b < K; ++b)
                                s += S(i, a) * x[a * K + b] *
                                     std::conj(S(j, b));
                        out[i * K + j] += s;
                    }
            }
}

lowdim::Fill<2> weights_2d(const PhononGrid2D& grid, const Plan2D& p,
                           const PhononOptions& options)
{
    return [&grid, &p,
            &options](const Eigen::VectorXd& W,
                      const std::vector<std::array<int, 2>>& Rs,
                      lowdim::NodeWeights& nw) {
        const BandGrid2D& bands = grid.bands;
        const Index na = bands.n_a(), nbb = bands.n_b(),
                    nb = bands.n_bands();
        const std::array<Index, 2> shape{na, nbb};
        const bool want_re_g = nw.has(1);
        const int threads = thread_count(options.num_threads);
        // the acoustic block's window (frames and fit operator: LAPACK,
        // here, outside the parallel loops)
        std::optional<BlockWindow> bw;
        if (p.joint) {
            nw.set_block(p.joint->bands);
            bw = block_window(grid, *p.joint);
        }
        const std::vector<PairSquare> pairs =
            pair_squares(grid, p, options);
        if (!pairs.empty() || !p.polar_pairs.empty())
            nw.set_adjacent();
        // the bands and pairs treated at Gamma: their weights at the
        // fit's nodes for the chunk, with the whole phase (Gamma at q =
        // 0), and the pairs' frames at those nodes
        std::vector<polar::ProjectedWeights<2>> polar_w, pair_w;
        std::vector<std::vector<Eigen::Matrix2cd>> pair_Q;
        if (!p.polar.empty() || !p.polar_pairs.empty()) {
            std::vector<std::array<double, 2>> theta;
            for (const auto& R : Rs)
                theta.push_back({two_pi * R[0] / double(na),
                                 two_pi * R[1] / double(nbb)});
            const std::vector<double> e(W.data(), W.data() + W.size());
            for (const polar::HybridModel<2>& mo : p.polar)
                polar_w.push_back(polar::projected_weights(
                    mo, e, theta, want_re_g, options.num_threads));
            for (const polar::PairModelOf<polar::HybridModel<2>>& mo :
                 p.polar_pairs) {
                pair_w.push_back(polar::projected_weights(
                    mo, e, theta, want_re_g, options.num_threads));
                std::vector<Eigen::Matrix2cd> Q;
                for (const auto& o : pair_w.back().nodes) {
                    const Index i = wrap(p.g0 + o[0], na),
                                j = wrap(p.g1 + o[1], nbb);
                    blocks::Vectors<2> U(nb, 2);
                    blocks::Values<2> lam;
                    for (int c = 0; c < 2; ++c) {
                        for (Index a = 0; a < nb; ++a)
                            U(a, c) = (*grid.eigenvectors)(i, j, a,
                                                           mo.band + c);
                        lam[c] = bands.value(mo.band + c, i, j);
                    }
                    Q.push_back(
                        blocks::closest_frame<2>(U, lam, mo.reference)
                            .Q);
                }
                pair_Q.push_back(std::move(Q));
            }
        }
        const double area = 1.0 / double(na * nbb);
        auto add_polar = [&](Index e) {
            const Index n_e = W.size();
            for (std::size_t k = 0; k < p.polar.size(); ++k) {
                const polar::ProjectedWeights<2>& pw = polar_w[k];
                const Index n_nodes = pw.nodes.size(),
                            b = p.polar[k].band;
                for (int part = 0; part < (want_re_g ? 2 : 1); ++part)
                    for (std::size_t r = 0; r < Rs.size(); ++r) {
                        const std::complex<double>* src =
                            (part ? pw.pv : pw.delta).data();
                        std::complex<double>* w =
                            nw.band_at(part, e, Index(r));
                        for (Index m = 0; m < n_nodes; ++m) {
                            const Index node =
                                wrap(p.g0 + pw.nodes[m][0], na) * nbb +
                                wrap(p.g1 + pw.nodes[m][1], nbb);
                            w[node * nb + b] +=
                                area *
                                src[(Index(r) * n_nodes + m) * n_e + e];
                        }
                    }
            }
            for (std::size_t k = 0; k < p.polar_pairs.size(); ++k) {
                const polar::ProjectedWeights<2>& pw = pair_w[k];
                const Index n_nodes = pw.nodes.size(),
                            b = p.polar_pairs[k].band;
                for (int part = 0; part < (want_re_g ? 2 : 1); ++part)
                    for (std::size_t r = 0; r < Rs.size(); ++r) {
                        const std::vector<std::complex<double>>& src =
                            part ? pw.pv : pw.delta;
                        std::complex<double>* w =
                            nw.at(part, e, Index(r));
                        std::complex<double>* adj =
                            nw.adjacent_at(part, e, Index(r));
                        for (Index m = 0; m < n_nodes; ++m) {
                            auto mk = [&](int c) {
                                return area *
                                       src[((Index(r) * n_nodes + m) *
                                                4 +
                                            c) *
                                               n_e +
                                           e];
                            };
                            // C = m_0 1 + (m . sigma) / 2, into the node's
                            // eigenvectors: Q C Q^H (explicit products: this
                            // runs in parallel)
                            const std::complex<double> i1(0.0, 1.0);
                            const std::complex<double> Cm[2][2] = {
                                {mk(0) + 0.5 * mk(3),
                                 0.5 * (mk(1) - i1 * mk(2))},
                                {0.5 * (mk(1) + i1 * mk(2)),
                                 mk(0) - 0.5 * mk(3)}};
                            const Eigen::Matrix2cd& Q = pair_Q[k][m];
                            std::complex<double> wt[2][2];
                            for (int s = 0; s < 2; ++s)
                                for (int tt = 0; tt < 2; ++tt) {
                                    std::complex<double> sum = 0.0;
                                    for (int u = 0; u < 2; ++u)
                                        for (int v = 0; v < 2; ++v)
                                            sum += Q(s, u) * Cm[u][v] *
                                                   std::conj(Q(tt, v));
                                    wt[s][tt] = sum;
                                }
                            const Index node =
                                wrap(p.g0 + pw.nodes[m][0], na) * nbb +
                                wrap(p.g1 + pw.nodes[m][1], nbb);
                            w[node * nb + b] += wt[0][0];
                            w[node * nb + b + 1] += wt[1][1];
                            adj[2 * (node * nb + b)] += wt[0][1];
                            adj[2 * (node * nb + b) + 1] += wt[1][0];
                        }
                    }
            }
        };
        // the patches and their leaves, once for the chunk
        std::vector<SquarePatch> squares(nb * na * nbb);
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (Index flat = 0; flat < Index(squares.size()); ++flat) {
            if (!p.mask[flat])
                continue;
            const Index b = flat / (na * nbb), i = (flat / nbb) % na,
                        j = flat % nbb;
            SquarePatch& sq = squares[flat];
            sq.active = true;
            sq.c = patch_2d::square_patch(bands, b, i, j);
            sq.range = patch_2d::range(sq.c);
            bool inside = false;
            for (Index w = 0; w < W.size() && !inside; ++w)
                inside = W[w] >= sq.range[0] && W[w] <= sq.range[1];
            if (!inside)
                continue;
            patch_2d::decompose(sq.c, 0.0, 1.0, 0.0, 1.0, 0,
                                options.max_depth, sq.leaves);
            for (const auto& l : sq.leaves)
                sq.leaf_ranges.push_back(
                    patch_2d::range(patch_2d::restrict_2d(
                        sq.c, l.x0, l.x1 - l.x0, l.y0, l.y1 - l.y0)));
        }
#pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (Index e = 0; e < W.size(); ++e) {
            if (nw.progress && nw.progress->stopped())
                continue;
            for (Index flat = 0; flat < Index(squares.size()); ++flat)
                if (squares[flat].active)
                    add_square(squares[flat], (flat / nbb) % na,
                               flat % nbb, flat / (na * nbb), W[e], Rs,
                               shape, grid.offset, want_re_g, nw, e);
            for (std::size_t k = 0; k < p.models.size(); ++k)
                add_model(p.models[k], p.anchored[k] != 0, p.g0, p.g1,
                          W[e], Rs, shape, grid.offset, want_re_g, nw,
                          e);
            if (bw)
                add_block(*p.joint, *bw, W[e], Rs, shape, grid.offset,
                          want_re_g, nw, e);
            for (const PairSquare& ps : pairs)
                pairs2d::add_square_weights(
                    ps.patch, ps.b, ps.i, ps.j, W[e], Rs, shape,
                    grid.offset, want_re_g, nw, e);
            add_polar(e);
            if (nw.progress)
                nw.progress->advance();
        }
    };
}

Eigen::MatrixXcd stacked_eigenvectors(const PhononGrid2D& grid)
{
    if (!grid.eigenvectors)
        throw InvalidInput(
            "projected quantities need the eigenvectors");
    const Index na = grid.bands.n_a(), nbb = grid.bands.n_b(),
                n = grid.bands.n_bands();
    const auto& U = *grid.eigenvectors;
    Eigen::MatrixXcd out(n, n * na * nbb);
    for (Index i = 0; i < na; ++i)
        for (Index j = 0; j < nbb; ++j)
            for (Index b = 0; b < n; ++b)
                for (Index a = 0; a < n; ++a)
                    out(a, (i * nbb + j) * n + b) = U(i, j, a, b);
    return out;
}

// The bands' weights, averaged over the degenerate groups with
// PhononOptions::average_degenerate (node m = i n_b + j).
lowdim::Fill<2> projected_weights(const PhononGrid2D& grid,
                                  const Plan2D& p,
                                  const PhononOptions& options)
{
    std::shared_ptr<const detail::DegenerateGroups> groups;
    if (options.average_degenerate) {
        const BandGrid2D& bands = grid.bands;
        const Index nbb = bands.n_b();
        groups = std::make_shared<const detail::DegenerateGroups>(
            bands.n_a() * nbb, bands.n_bands(),
            options.degenerate_tolerance, [&](Index m, Index b) {
                return bands.value(b, m / nbb, m % nbb);
            });
        if (!groups->any())
            groups = nullptr;
    }
    return lowdim::averaging_degenerate<2>(weights_2d(grid, p, options),
                                           std::move(groups));
}

} // namespace phonons2d

using namespace phonons2d;

std::string PhononRun2D::summary() const
{
    // (the channels overlap: a band alone and in its pairs' channels)
    std::size_t n_bands = 0;
    for (const Channel& c : channels)
        for (Index b : c)
            n_bands = std::max(n_bands, std::size_t(b) + 1);
    std::string s = fmt::format("Two-dimensional grid, {} bands in {} "
                                "channels\n",
                                n_bands, channels.size());
    if (joint)
        s += fmt::format(
            "  acoustic bands {}-{} jointly ({}) for |u_a| <= ({:.4g}, "
            "{:.4g}), det(W - H) of degree {} along a ray (misfit "
            "{:.2g})\n",
            joint->bands.front(), joint->bands.back(),
            joint->block
                ? "their block, from the eigenvectors"
                : "the characteristic polynomial's coefficients",
            joint->u_max[0], joint->u_max[1], joint->degree,
            joint->misfit);
    else if (acoustic.empty())
        s += "  no acoustic model at Gamma\n";
    for (const AcousticModel2D& mo : acoustic) {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int k = 0; k < 64; ++k) {
            double H[poly_interval::MAX_DEGREE + 1];
            ray_coefficients(mo, std::cos(pi * k / 64.0),
                             std::sin(pi * k / 64.0), H);
            lo = std::min(lo, H[1]);
            hi = std::max(hi, H[1]);
        }
        s += fmt::format(
            "  acoustic band {}{}: degree-{} model for |u_a| <= "
            "({:.4g}, "
            "{:.4g}), q^2 coefficient in [{:.4g}, {:.4g}] (misfit "
            "{:.2g})\n",
            mo.band, mo.flexural ? " (flexural)" : "", mo.degree,
            mo.u_max[0], mo.u_max[1], lo, hi, mo.misfit);
    }
    if (!sectors.empty()) {
        s +=
            "  bands sorted within sectors (with a mirror: even, odd):";
        Index start = 0;
        for (std::size_t k = 0; k <= sectors.size(); ++k) {
            const Index stop =
                k < sectors.size() ? sectors[k] : Index(n_bands);
            s += fmt::format(" {}-{}", start, stop - 1);
            start = stop;
        }
        s += "\n";
    }
    for (const auto& [pair, n] : pair_squares)
        s += fmt::format("  bands {} and {} touch: {} squares through "
                         "their block\n",
                         pair[0], pair[1], n);
    for (const std::string& n : notes)
        s += "note: " + n + "\n";
    for (const std::string& w : warnings)
        s += "warning: " + w + "\n";
    return s;
}

PhononDos2D phonon_dos(const PhononGrid2D& input,
                       const Eigen::Ref<const Eigen::VectorXd>& omega,
                       const PhononOptions& options)
{
    const Working w = working(input);
    const PhononGrid2D& grid = *w.grid;
    Plan2D p = plan(grid, options);
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    PhononDos2D out;
    out.omega = omega;
    BandArray N, dos, re;
    scan(grid, p, W, options, false, N, dos, re);
    const Index nb = grid.bands.n_bands();
    out.N = channel_rows(p, nb, N);
    out.dos = channel_rows(p, nb, dos);
    // g(omega) = 2 |omega| g_W(omega^2)
    for (Index w = 0; w < omega.size(); ++w)
        out.dos.col(w) *= 2.0 * std::abs(omega[w]);
    out.N *= options.volume_prefactor;
    out.dos *= options.volume_prefactor;
    fill_run(out, p, w);
    return out;
}

PhononVelocityDos2D phonon_velocity_dos(
    const PhononGrid2D& input,
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const PhononOptions& options)
{
    const Working w = working(input);
    const PhononGrid2D& grid = *w.grid;
    Plan2D p = plan(grid, options);
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    PhononVelocityDos2D out;
    out.omega = omega;
    BandArray g;
    std::array<BandArray, 3> t;
    scan_velocity(grid, p, W, options, g, t);
    const Index nb = grid.bands.n_bands();
    out.dos = options.volume_prefactor * channel_rows(p, nb, g);
    for (int k = 0; k < 3; ++k)
        out.tensor.push_back(options.volume_prefactor *
                             channel_rows(p, nb, t[k]));
    // M(omega) = M_W(omega^2) / (2 |omega|), g(omega) = 2 |omega| g_W
    for (Index e = 0; e < omega.size(); ++e) {
        const double a = std::abs(omega[e]);
        out.dos.col(e) *= 2.0 * a;
        for (auto& x : out.tensor)
            x.col(e) = a > 0.0 ? (x.col(e) / (2.0 * a)).eval()
                               : Eigen::ArrayXd::Zero(x.rows()).eval();
    }
    fill_run(out, p, w);
    return out;
}

PhononGreens2D phonon_greens(const PhononGrid2D& input,
                             const Eigen::Ref<const Eigen::VectorXd>& W,
                             const PhononOptions& options)
{
    const Working w = working(input);
    const PhononGrid2D& grid = *w.grid;
    Plan2D p = plan(grid, options);
    PhononGreens2D out;
    out.W = W;
    BandArray N, g, re;
    scan(grid, p, out.W, options, true, N, g, re);
    const Index nb = grid.bands.n_bands();
    out.re_g = options.volume_prefactor * channel_rows(p, nb, re);
    out.im_g = -pi * options.volume_prefactor * channel_rows(p, nb, g);
    fill_run(out, p, w);
    return out;
}

PhononPdos2D phonon_pdos(const PhononGrid2D& input,
                         const Eigen::Ref<const Eigen::VectorXd>& omega,
                         const PhononOptions& options)
{
    detail::ProgressTracker progress(options, omega.size());
    progress.stage("setup", 0, 0, 0);
    const Working w = working(input);
    const PhononGrid2D& grid = *w.grid;
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Plan2D p = plan(grid, options, true);
    PhononPdos2D out;
    out.omega = omega;
    out.pdos = lowdim::pdos<2>(
        U, grid.bands.n_a() * grid.bands.n_b(), omega, options,
        projected_weights(grid, p, options), progress);
    fill_run(out, p, w);
    return out;
}

Eigen::MatrixXcd PhononGreensMatrix2D::greens(Index w) const
{
    return pv[w] - std::complex<double>(0.0, pi) * delta[w];
}

PhononGreensMatrix2D phonon_greens_matrix(
    const PhononGrid2D& input,
    const Eigen::Ref<const Eigen::VectorXd>& W,
    const std::array<int, 2>& supercell, const PhononOptions& options)
{
    detail::ProgressTracker progress(options, W.size());
    progress.stage("setup", 0, 0, 0);
    const Working w = working(input);
    const PhononGrid2D& grid = *w.grid;
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Plan2D p = plan(grid, options, true);
    lowdim::check_supercell<2>(
        supercell, {grid.bands.n_a(), grid.bands.n_b()}, p.warnings);
    const auto Rs = lowdim::half_differences<2>(supercell);
    std::vector<std::vector<Eigen::MatrixXcd>> per_R[2];
    lowdim::greens_per_R<2>(
        U, grid.bands.n_a() * grid.bands.n_b(), W, Rs, options,
        projected_weights(grid, p, options), per_R, progress);
    PhononGreensMatrix2D out;
    out.W = W;
    out.supercell = supercell;
    lowdim::supercell_matrices<2>(supercell, Rs, per_R,
                                  grid.bands.n_bands(), W.size(),
                                  out.pv, out.delta);
    fill_run(out, p, w);
    return out;
}

PhononDeltaWeights2D phonon_delta_weights(
    const PhononGrid2D& input,
    const Eigen::Ref<const Eigen::VectorXd>& W,
    const PhononOptions& options)
{
    detail::ProgressTracker progress(options, W.size());
    progress.stage("setup", 0, 0, 0);
    const Working w = working(input);
    const PhononGrid2D& grid = *w.grid;
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Plan2D p = plan(grid, options, true);
    PhononDeltaWeights2D out;
    lowdim::delta_weights<2>(
        U, grid.bands.n_a() * grid.bands.n_b(), W, options,
        projected_weights(grid, p, options), out, progress);
    fill_run(out, p, w);
    return out;
}

} // namespace tres_serols
