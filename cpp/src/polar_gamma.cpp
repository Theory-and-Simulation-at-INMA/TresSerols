#include "polar_gamma.hpp"

#include "cubic_line.hpp"
#include "hermite.hpp"
#include "patch_2d.hpp"
#include "line_tools.hpp"
#include "blocks_window.hpp"
#include "phase_line.hpp"
#include "segment_1d.hpp"
#include "rational_line.hpp"
#include "threads.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons_2d.hpp"

#include <Eigen/Core>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <boost/math/constants/constants.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

using boost::math::double_constants::pi;
using boost::math::double_constants::two_pi;

namespace tres_serols::polar
{

namespace
{

double power(double x, int n)
{
    double v = 1.0;
    for (int i = 0; i < n; ++i)
        v *= x;
    return v;
}

// u^alpha and its derivative d/du_a.
template<int D>
double monomial(const std::array<int, D>& al, const double* u)
{
    double v = 1.0;
    for (int a = 0; a < D; ++a)
        v *= power(u[a], al[a]);
    return v;
}
template<int D>
double monomial_derivative(const std::array<int, D>& al,
                           const double* u, int a)
{
    if (al[a] == 0)
        return 0.0;
    std::array<int, D> e = al;
    --e[a];
    return al[a] * monomial<D>(e, u);
}

// The crossings of W(rho) = W on [0, 1] (rational::Poles), with the PV
// part prepared when want_pv.
rational::Poles<3> ray_poles(
    const std::array<double, 4>& a, double W, double P[4], bool want_pv,
    rational::Ends ends = rational::Ends::closed)
{
    P[0] = W - a[0];
    P[1] = -a[1];
    P[2] = -a[2];
    P[3] = -a[3];
    rational::Poles<3> poles;
    if (want_pv || !rational::real_crossings<3>(P, 3, poles)) {
        cubic_line::LineRoots r =
            cubic_line::line_roots(a[3], a[2], a[1], a[0] - W);
        poles = rational::poles<3>(
            P, 3, r.z.data(), r.n, 0.0, 1.0, ends,
            rational::Form::partial_fractions, {true, want_pv});
    }
    return poles;
}

struct Sums
{
    std::vector<double> N, dos, re_g;
    explicit Sums(std::size_t n = 0)
        : N(n, 0.0), dos(n, 0.0), re_g(n, 0.0)
    {
    }
    void add(const Sums& o, double w)
    {
        for (std::size_t e = 0; e < N.size(); ++e) {
            N[e] += w * o.N[e];
            dos[e] += w * o.dos[e];
            re_g[e] += w * o.re_g[e];
        }
    }
};

// --- the band model: M + T -------------------------------------------

// Every offset in [-r, r]^D but the origin, lexicographic.
template<int D> std::vector<std::array<int, D>> offsets(int r)
{
    std::vector<std::array<int, D>> out;
    std::array<int, D> o;
    o.fill(-r);
    while (true) {
        bool origin = true;
        for (int a = 0; a < D; ++a)
            origin = origin && o[a] == 0;
        if (!origin)
            out.push_back(o);
        int a = D - 1;
        while (a >= 0 && o[a] == r) {
            o[a] = -r;
            --a;
        }
        if (a < 0)
            break;
        ++o[a];
    }
    return out;
}

// Bases of the harmonic homogeneous polynomials of the even degrees l <=
// DEGREE in D variables: per degree the monomials and the coefficients
// over them of 2l + 1 (D = 3) or 2 (D = 2, l > 0) harmonics, an
// orthonormal basis of the Laplacian's null space.
template<int D> struct Harmonics
{
    struct Degree
    {
        int l;
        std::vector<std::array<int, D>> mono;
        Eigen::MatrixXd H; // harmonics x monomials
        int offset;        // of its first harmonic in the flat list
    };
    std::vector<Degree> degrees;
    int count = 0;
};

template<int D> std::vector<std::array<int, D>> monomials_of(int l)
{
    std::vector<std::array<int, D>> out;
    if constexpr (D == 3) {
        for (int i = l; i >= 0; --i)
            for (int j = l - i; j >= 0; --j)
                out.push_back({i, j, l - i - j});
    }
    else {
        for (int i = l; i >= 0; --i)
            out.push_back({i, l - i});
    }
    return out;
}

template<int D> Harmonics<D> harmonics(int max_degree)
{
    Harmonics<D> out;
    for (int l = 0; l <= max_degree; l += 2) {
        typename Harmonics<D>::Degree d;
        d.l = l;
        d.mono = monomials_of<D>(l);
        const int n = static_cast<int>(d.mono.size());
        if (l == 0) {
            d.H = Eigen::MatrixXd::Ones(1, 1);
        }
        else {
            const std::vector<std::array<int, D>> low =
                monomials_of<D>(l - 2);
            Eigen::MatrixXd L =
                Eigen::MatrixXd::Zero(static_cast<int>(low.size()), n);
            for (int j = 0; j < n; ++j)
                for (int a = 0; a < D; ++a) {
                    const int p = d.mono[j][a];
                    if (p < 2)
                        continue;
                    std::array<int, D> t = d.mono[j];
                    t[a] -= 2;
                    const int row = static_cast<int>(
                        std::find(low.begin(), low.end(), t) -
                        low.begin());
                    L(row, j) += double(p) * (p - 1);
                }
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(L,
                                                  Eigen::ComputeFullV);
            const int n_null = n - static_cast<int>(low.size());
            d.H = svd.matrixV().rightCols(n_null).transpose();
        }
        d.offset = out.count;
        out.count += static_cast<int>(d.H.rows());
        out.degrees.push_back(std::move(d));
    }
    return out;
}

// The harmonics' values h(u) and, with gh, gradients (grad h)(u), [j * D
// + a], at a point u (the flat order of Harmonics).
template<int D>
void harmonic_values(const Harmonics<D>& hs, const double* u, double* h,
                     double* gh = nullptr)
{
    for (const auto& d : hs.degrees) {
        const int n = static_cast<int>(d.mono.size());
        double mv[128], md[128][D];
        for (int q = 0; q < n; ++q) {
            mv[q] = monomial<D>(d.mono[q], u);
            if (gh)
                for (int a = 0; a < D; ++a)
                    md[q][a] = monomial_derivative<D>(d.mono[q], u, a);
        }
        for (int j = 0; j < d.H.rows(); ++j) {
            double v = 0.0, g[D] = {};
            for (int q = 0; q < n; ++q) {
                v += d.H(j, q) * mv[q];
                if (gh)
                    for (int a = 0; a < D; ++a)
                        g[a] += d.H(j, q) * md[q][a];
            }
            h[d.offset + j] = v;
            if (gh)
                for (int a = 0; a < D; ++a)
                    gh[(d.offset + j) * D + a] = g[a];
        }
    }
}

// The band model's fit: its columns r^k h_j(u) (k, degree index, flat
// harmonic index), the polynomials first; the nodes (every offset within
// FIT_BOX but Gamma, lexicographic); the least-squares matrix (per node
// its value, then r times its gradient) and its QR.
template<int D> struct HybridDesign
{
    Harmonics<D> harm;
    std::vector<std::array<int, 3>> cols;
    int n_analytic = 0;
    std::vector<std::array<int, D>> nodes;
    Eigen::MatrixXd A;
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr;
};

template<int D> const HybridDesign<D>& hybrid_design()
{
    static const HybridDesign<D> d = [] {
        HybridDesign<D> out;
        out.harm = harmonics<D>(HybridModel<D>::DEGREE);
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k <= std::max(HybridModel<D>::ANALYTIC,
                                          HybridModel<D>::RADIAL);
                 ++k)
                for (int di = 0;
                     di < static_cast<int>(out.harm.degrees.size());
                     ++di) {
                    const auto& deg = out.harm.degrees[di];
                    const bool analytic = k % 2 == 0 && deg.l <= k;
                    const bool keep =
                        pass == 0
                            ? analytic && k <= HybridModel<D>::ANALYTIC
                            : !analytic &&
                                  k <= HybridModel<D>::RADIAL &&
                                  (HybridModel<D>::ODD || k % 2 == 0);
                    if (keep)
                        for (int j = 0; j < deg.H.rows(); ++j)
                            out.cols.push_back({k, di, deg.offset + j});
                    if (pass == 0 && keep)
                        out.n_analytic +=
                            static_cast<int>(deg.H.rows());
                }
        out.nodes = offsets<D>(HybridModel<D>::FIT_BOX);
        const int n_nodes = static_cast<int>(out.nodes.size());
        const int n_cols = static_cast<int>(out.cols.size());
        out.A = Eigen::MatrixXd::Zero((D + 1) * n_nodes, n_cols);
        std::vector<double> h(out.harm.count), gh(D * out.harm.count);
        for (int i = 0; i < n_nodes; ++i) {
            const int row = (D + 1) * i;
            double u[D], r2 = 0.0;
            for (int a = 0; a < D; ++a)
                r2 += double(out.nodes[i][a]) * out.nodes[i][a];
            const double r = std::sqrt(r2);
            for (int a = 0; a < D; ++a)
                u[a] = out.nodes[i][a] / r;
            harmonic_values<D>(out.harm, u, h.data(), gh.data());
            for (int c = 0; c < n_cols; ++c) {
                const int k = out.cols[c][0], j = out.cols[c][2];
                const int l = out.harm.degrees[out.cols[c][1]].l;
                const double rk = power(r, k);
                out.A(row, c) = rk * h[j];
                // r d/dx_a of r^(k - l) h(x) = r^k ((k - l) h u_a + dh/du_a)
                for (int a = 0; a < D; ++a)
                    out.A(row + 1 + a, c) =
                        rk * ((k - l) * h[j] * u[a] + gh[j * D + a]);
            }
        }
        out.qr.compute(out.A);
        return out;
    }();
    return d;
}

// M (the non-analytic columns) at x != 0, and its gradient.
template<int D>
double na_of(const HybridModel<D>& m, const double* x, double* g)
{
    const HybridDesign<D>& d = hybrid_design<D>();
    double r2 = 0.0;
    for (int a = 0; a < D; ++a)
        r2 += x[a] * x[a];
    const double r = std::sqrt(r2);
    double u[D];
    for (int a = 0; a < D; ++a) {
        u[a] = x[a] / r;
        if (g)
            g[a] = 0.0;
    }
    std::vector<double> h(d.harm.count), gh(D * d.harm.count);
    harmonic_values<D>(d.harm, u, h.data(), g ? gh.data() : nullptr);
    double v = 0.0;
    const int n_cols = static_cast<int>(d.cols.size());
    for (int c = d.n_analytic; c < n_cols; ++c) {
        const double coef = m.na[c - d.n_analytic];
        const int k = d.cols[c][0], j = d.cols[c][2];
        const int l = d.harm.degrees[d.cols[c][1]].l;
        v += coef * power(r, k) * h[j];
        if (g) {
            // grad r^(k - l) h(x) = r^(k - 1) ((k - l) h u + grad h)
            const double rk = std::pow(r, k - 1);
            for (int a = 0; a < D; ++a)
                g[a] +=
                    coef * rk * ((k - l) * h[j] * u[a] + gh[j * D + a]);
        }
    }
    return v;
}

// M along the ray x = rho BOX v: sum_k a_k rho^k (k <= RADIAL).
template<int D>
std::array<double, 4> na_ray(const HybridModel<D>& m, const double* v)
{
    const HybridDesign<D>& d = hybrid_design<D>();
    double len2 = 0.0;
    for (int a = 0; a < D; ++a)
        len2 += v[a] * v[a];
    const double len = std::sqrt(len2);
    double u[D];
    for (int a = 0; a < D; ++a)
        u[a] = v[a] / len;
    std::vector<double> h(d.harm.count);
    harmonic_values<D>(d.harm, u, h.data());
    const double scale = HybridModel<D>::BOX * len;
    std::array<double, 4> out{};
    const int n_cols = static_cast<int>(d.cols.size());
    for (int c = d.n_analytic; c < n_cols; ++c)
        out[d.cols[c][0]] += m.na[c - d.n_analytic] *
                             power(scale, d.cols[c][0]) *
                             h[d.cols[c][2]];
    return out;
}

// The cell of the box holding x (lowest corner, clamped to the box) and
// its index.
template<int D> int cell_of(const double* x, int* corner)
{
    constexpr int B = HybridModel<D>::BOX;
    int idx = 0;
    for (int a = 0; a < D; ++a) {
        int c = static_cast<int>(std::floor(x[a]));
        c = std::min(std::max(c, -B), B - 1);
        corner[a] = c;
        idx = idx * (2 * B) + (c + B);
    }
    return idx;
}

constexpr int N_COEF2 = 16, N_COEF3 = 64;

// A cell's patch at local coordinates t (in [0, 1]^D), with its gradient.
template<int D>
double patch_at(const double* c, const double* t, double* g)
{
    if constexpr (D == 3) {
        double value = 0.0;
        const std::array<double, 3> gr =
            line::patch_gradient(c, {t[0], t[1], t[2]}, &value);
        for (int a = 0; a < 3; ++a)
            g[a] = gr[a];
        return value;
    }
    else {
        double v = 0.0;
        g[0] = g[1] = 0.0;
        double px[4], py[4], dx[4], dy[4];
        px[0] = py[0] = 1.0;
        dx[0] = dy[0] = 0.0;
        for (int i = 1; i < 4; ++i) {
            px[i] = px[i - 1] * t[0];
            py[i] = py[i - 1] * t[1];
            dx[i] = i * px[i - 1];
            dy[i] = i * py[i - 1];
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                const double cij = c[4 * i + j];
                v += cij * px[i] * py[j];
                g[0] += cij * dx[i] * py[j];
                g[1] += cij * px[i] * dy[j];
            }
        return v;
    }
}

template<int D>
void residual_patches(HybridModel<D>& model,
                      const std::vector<double>& Wv,
                      const std::vector<double>& Gv);

// The fit and the residual's patches. node(off, W, g): a node's value and
// gradient (per grid step) at offset off from Gamma, for every offset of
// the design's nodes (within FIT_BOX steps, Gamma excluded).
template<int D, class Node>
void fit_hybrid(HybridModel<D>& model, Node node)
{
    constexpr int F = HybridModel<D>::FIT_BOX, B = HybridModel<D>::BOX,
                  W_SIDE = 2 * F + 1;
    const HybridDesign<D>& d = hybrid_design<D>();
    const int n_nodes = static_cast<int>(d.nodes.size());
    // the window of offsets [-F, F]^D: values and gradients
    int n_win = 1;
    for (int a = 0; a < D; ++a)
        n_win *= W_SIDE;
    auto win = [&](const int* o) {
        int idx = 0;
        for (int a = 0; a < D; ++a)
            idx = idx * W_SIDE + (o[a] + F);
        return idx;
    };
    std::vector<double> Wv(n_win, 0.0), Gv(D * n_win, 0.0);
    Eigen::VectorXd y((D + 1) * n_nodes);
    double scale = 0.0;
    for (int i = 0; i < n_nodes; ++i) {
        const int row = (D + 1) * i;
        double r2 = 0.0;
        for (int a = 0; a < D; ++a)
            r2 += double(d.nodes[i][a]) * d.nodes[i][a];
        const double r = std::sqrt(r2);
        double W, g[D];
        node(d.nodes[i], W, g);
        scale = std::max(scale, std::abs(W));
        y[row] = W;
        for (int a = 0; a < D; ++a)
            y[row + 1 + a] = r * g[a];
        const int w = win(d.nodes[i].data());
        Wv[w] = W;
        for (int a = 0; a < D; ++a)
            Gv[D * w + a] = g[a];
    }
    const Eigen::VectorXd c = d.qr.solve(y);
    const Eigen::VectorXd fit = d.A * c;
    model.residual =
        std::sqrt((fit - y).squaredNorm() / double(y.size())) /
        std::max(scale, std::numeric_limits<double>::min());
    model.sampled.resize(n_nodes);
    model.fitted.resize(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        model.sampled[i] = y[(D + 1) * i];
        model.fitted[i] = fit[(D + 1) * i];
    }
    model.na.assign(c.data() + d.n_analytic, c.data() + c.size());
    // the analytic part at Gamma: its constant column alone
    model.gamma_value = 0.0;
    for (int k = 0; k < d.n_analytic; ++k)
        if (d.cols[k][0] == 0)
            model.gamma_value += c[k] * d.harm.degrees[0].H(0, 0);
    // the residual W - M at the window's nodes; at Gamma the fit's value
    // and no gradient
    for (int i = 0; i < n_nodes; ++i) {
        double x[D], gm[D];
        for (int a = 0; a < D; ++a)
            x[a] = d.nodes[i][a];
        const double m = na_of<D>(model, x, gm);
        const int w = win(d.nodes[i].data());
        Wv[w] -= m;
        for (int a = 0; a < D; ++a)
            Gv[D * w + a] -= gm[a];
    }
    {
        const int zero[D] = {};
        Wv[win(zero)] = model.gamma_value;
    }
    residual_patches<D>(model, Wv, Gv);
}

// The patches of the residual from its values Wv and gradients Gv (per
// grid step) on the window of offsets [-FIT_BOX, FIT_BOX]^D
// (lexicographic), its mixed derivatives as the library's patches take
// them: symmetrized central differences of the gradients (and, in three
// dimensions, the third one a central difference of d2/dxdy along z).
template<int D>
void residual_patches(HybridModel<D>& model,
                      const std::vector<double>& Wv,
                      const std::vector<double>& Gv)
{
    constexpr int F = HybridModel<D>::FIT_BOX, B = HybridModel<D>::BOX,
                  W_SIDE = 2 * F + 1;
    auto win = [&](const int* o) {
        int idx = 0;
        for (int a = 0; a < D; ++a)
            idx = idx * W_SIDE + (o[a] + F);
        return idx;
    };
    auto dgrad = [&](const int* o, int comp, int axis) {
        int p[D], q[D];
        for (int a = 0; a < D; ++a)
            p[a] = q[a] = o[a];
        ++p[axis];
        --q[axis];
        return 0.5 * (Gv[D * win(p) + comp] - Gv[D * win(q) + comp]);
    };
    auto inside = [&](const int* o, int margin) {
        for (int a = 0; a < D; ++a)
            if (std::abs(o[a]) > F - margin)
                return false;
        return true;
    };
    const int n_cells = static_cast<int>(power(2.0 * B, D) + 0.5);
    model.patches.assign(n_cells * (D == 3 ? N_COEF3 : N_COEF2), 0.0);
    for (int cell = 0; cell < n_cells; ++cell) {
        int lo[D], rest = cell;
        for (int a = D - 1; a >= 0; --a) {
            lo[a] = rest % (2 * B) - B;
            rest /= 2 * B;
        }
        double* out =
            model.patches.data() + cell * (D == 3 ? N_COEF3 : N_COEF2);
        if constexpr (D == 3) {
            hermite::CornerData data;
            int row = 0;
            for (const auto& cc : hermite::CORNERS) {
                const int o[3] = {lo[0] + cc[0], lo[1] + cc[1],
                                  lo[2] + cc[2]};
                if (!inside(o, 1))
                    throw std::logic_error("polar: window too small");
                const int w = win(o);
                auto m0 = [&](const int* p) {
                    return 0.5 * (dgrad(p, 0, 1) + dgrad(p, 1, 0));
                };
                const int up[3] = {o[0], o[1], o[2] + 1},
                          dn[3] = {o[0], o[1], o[2] - 1};
                data[row++] = Wv[w];
                data[row++] = Gv[3 * w + 0];
                data[row++] = Gv[3 * w + 1];
                data[row++] = Gv[3 * w + 2];
                data[row++] = m0(o);
                data[row++] = 0.5 * (dgrad(o, 1, 2) + dgrad(o, 2, 1));
                data[row++] = 0.5 * (dgrad(o, 2, 0) + dgrad(o, 0, 2));
                data[row++] = 0.5 * (m0(up) - m0(dn));
            }
            const hermite::Coefficients co =
                hermite::coefficients(data);
            std::copy(co.begin(), co.end(), out);
        }
        else {
            double f[2][2], fx[2][2], fy[2][2], fxy[2][2];
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    const int o[2] = {lo[0] + a, lo[1] + b};
                    if (!inside(o, 1))
                        throw std::logic_error(
                            "polar: window too small");
                    const int w = win(o);
                    f[a][b] = Wv[w];
                    fx[a][b] = Gv[2 * w + 0];
                    fy[a][b] = Gv[2 * w + 1];
                    fxy[a][b] = 0.5 * (dgrad(o, 0, 1) + dgrad(o, 1, 0));
                }
            const patch_2d::Coefficients co =
                patch_2d::hermite(f, fx, fy, fxy);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    out[4 * i + j] = co[i][j];
        }
    }
}

template<int D>
double hybrid_value(const HybridModel<D>& m, const double* x, double* g)
{
    int corner[D];
    const int cell = cell_of<D>(x, corner);
    double t[D], gp[D], gm[D];
    for (int a = 0; a < D; ++a)
        t[a] = x[a] - corner[a];
    const double* c =
        m.patches.data() + cell * (D == 3 ? N_COEF3 : N_COEF2);
    const double p = patch_at<D>(c, t, gp);
    const double na = na_of<D>(m, x, gm);
    if (g)
        for (int a = 0; a < D; ++a)
            g[a] = gp[a] + gm[a];
    return p + na;
}

// The model along the ray x = rho BOX v, cell by cell: on segment s,
// [lo, hi] in rho, the polynomial P (degree MAXDEG) in t, rho = lo + (hi
// - lo) t.
template<int D> struct RaySegment
{
    static constexpr int MAXDEG = 3 * D;
    double lo, hi;
    double P[MAXDEG + 1];
};

template<int D>
int ray_segments(const HybridModel<D>& m, const double* v,
                 RaySegment<D>* out)
{
    constexpr int B = HybridModel<D>::BOX, MAXDEG = 3 * D;
    // breakpoints: where a coordinate crosses an integer
    double bp[D * B + 2];
    int n_bp = 0;
    bp[n_bp++] = 0.0;
    for (int a = 0; a < D; ++a) {
        const double s = std::abs(B * v[a]);
        for (int k = 1; k < B; ++k)
            if (s > k)
                bp[n_bp++] = k / s;
    }
    bp[n_bp++] = 1.0;
    std::sort(bp, bp + n_bp);
    const std::array<double, 4> a = na_ray<D>(m, v);
    int n = 0;
    for (int i = 0; i + 1 < n_bp; ++i) {
        const double lo = bp[i], hi = bp[i + 1], L = hi - lo;
        if (L <= 1e-12)
            continue;
        RaySegment<D>& s = out[n++];
        s.lo = lo;
        s.hi = hi;
        std::fill(s.P, s.P + MAXDEG + 1, 0.0);
        double mid[D];
        for (int b = 0; b < D; ++b)
            mid[b] = (lo + 0.5 * L) * B * v[b];
        int corner[D];
        const int cell = cell_of<D>(mid, corner);
        const double* c =
            m.patches.data() + cell * (D == 3 ? N_COEF3 : N_COEF2);
        // tau_b(t) = alpha_b + beta_b t, and its powers 0..3
        double pw[D][4][4] = {};
        for (int b = 0; b < D; ++b) {
            const double al = lo * B * v[b] - corner[b],
                         be = L * B * v[b];
            pw[b][0][0] = 1.0;
            for (int i2 = 1; i2 < 4; ++i2)
                for (int e = 0; e < i2; ++e) {
                    pw[b][i2][e] += al * pw[b][i2 - 1][e];
                    pw[b][i2][e + 1] += be * pw[b][i2 - 1][e];
                }
        }
        if constexpr (D == 3) {
            for (int i2 = 0; i2 < 4; ++i2)
                for (int j = 0; j < 4; ++j) {
                    double q[7] = {};
                    line::add_product(pw[0][i2], i2, pw[1][j], j, 1.0,
                                      q);
                    for (int k = 0; k < 4; ++k)
                        line::add_product(q, i2 + j, pw[2][k], k,
                                          c[16 * i2 + 4 * j + k], s.P);
                }
        }
        else {
            for (int i2 = 0; i2 < 4; ++i2)
                for (int j = 0; j < 4; ++j)
                    line::add_product(pw[0][i2], i2, pw[1][j], j,
                                      c[4 * i2 + j], s.P);
        }
        // M: sum_k a_k (lo + L t)^k
        double bin[4] = {1.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < 4; ++k) {
            if (k > 0) {
                // bin <- bin * (lo + L t)
                for (int e = k; e >= 1; --e)
                    bin[e] = bin[e] * lo + bin[e - 1] * L;
                bin[0] *= lo;
            }
            for (int e = 0; e <= k; ++e)
                s.P[e] += a[k] * bin[e];
        }
    }
    return n;
}

// Bounds of a polynomial of degree m on [0, 1] from its Bernstein
// coefficients.
inline void poly_range(const double* a, int m, double& lo, double& hi)
{
    double b[16];
    for (int j = 0; j <= m; ++j) {
        double s = 0.0, cji = 1.0, cmi = 1.0;
        for (int i = 0; i <= j; ++i) {
            if (i > 0) {
                cji = cji * (j - i + 1) / i;
                cmi = cmi * (m - i + 1) / i;
            }
            s += cji / cmi * a[i];
        }
        b[j] = s;
    }
    lo = *std::min_element(b, b + m + 1);
    hi = *std::max_element(b, b + m + 1);
}

// rho^(D - 1) on a segment as a polynomial in t.
template<int D> void jacobian_poly(double lo, double L, double* c)
{
    if constexpr (D == 3) {
        c[0] = lo * lo;
        c[1] = 2.0 * lo * L;
        c[2] = L * L;
    }
    else {
        c[0] = lo;
        c[1] = L;
    }
}

// One segment's poles at W (P = W - the model), from the warm-started
// roots in cache; real crossings alone where that settles the delta part
// and N.
template<int D>
rational::Poles<3 * D> segment_poles(const RaySegment<D>& s, double W,
                                     double* P, bool last, bool want_pv,
                                     line::RootCache<3 * D>& cache)
{
    constexpr int MAXDEG = 3 * D;
    for (int e = 0; e <= MAXDEG; ++e)
        P[e] = -s.P[e];
    P[0] += W;
    rational::Poles<MAXDEG> poles;
    if (want_pv ||
        !rational::real_crossings<MAXDEG>(P, MAXDEG, poles)) {
        const int n = line::roots_of<MAXDEG>(P, cache);
        poles = rational::poles<MAXDEG>(
            P, MAXDEG, cache.z, n, 0.0, 1.0,
            last ? rational::Ends::closed : rational::Ends::half_open,
            rational::Form::near_poles, {true, want_pv});
    }
    return poles;
}

// One ray's sums along the model's segments: N, g and Re G against the
// weight rho^(D - 1).
template<int D>
void ray_of(const HybridModel<D>& m, const double* v,
            const std::vector<double>& energies, bool want_re_g,
            Sums& out)
{
    constexpr int MAXDEG = 3 * D;
    RaySegment<D> seg[D + 2];
    const int n_seg = ray_segments<D>(m, v, seg);
    std::fill(out.N.begin(), out.N.end(), 0.0);
    std::fill(out.dos.begin(), out.dos.end(), 0.0);
    std::fill(out.re_g.begin(), out.re_g.end(), 0.0);
    for (int si = 0; si < n_seg; ++si) {
        const RaySegment<D>& s = seg[si];
        const double L = s.hi - s.lo;
        double lo, hi;
        poly_range(s.P, MAXDEG, lo, hi);
        const double margin = 1e-12 * (std::abs(lo) + std::abs(hi)) +
                              std::numeric_limits<double>::min();
        const double whole = (power(s.hi, D) - power(s.lo, D)) / D;
        rational::PolyNumerators<1, D - 1> num{};
        double jc[D];
        jacobian_poly<D>(s.lo, L, jc);
        for (int e = 0; e < D; ++e)
            num.c[0][e] = jc[e];
        const rational::PlainLine unit(0.0, 1.0);
        line::RootCache<MAXDEG> cache;
        for (std::size_t e = 0; e < energies.size(); ++e) {
            const double W = energies[e];
            if (!want_re_g && (W < lo - margin || W > hi + margin)) {
                if (W > hi)
                    out.N[e] += whole;
                continue;
            }
            double P[MAXDEG + 1];
            const rational::Poles<MAXDEG> poles = segment_poles<D>(
                s, W, P, si + 1 == n_seg, want_re_g, cache);
            std::complex<double> d[1] = {0.0};
            rational::delta<MAXDEG, 1>(
                poles, unit, num, [](double) { return 1.0; }, d);
            out.dos[e] += L * d[0].real();
            if (want_re_g) {
                const rational::NearPoles<MAXDEG, 1> f(
                    poles, rational::poly_values(num),
                    rational::poly_derivatives(num));
                std::complex<double> pv[1];
                f.pv(unit, pv);
                out.re_g[e] += L * pv[0].real();
            }
            double cross[MAXDEG];
            std::copy(poles.cross, poles.cross + poles.n_cross, cross);
            std::sort(cross, cross + poles.n_cross);
            double prev = 0.0;
            for (int i = 0; i <= poles.n_cross; ++i) {
                const double next = i < poles.n_cross ? cross[i] : 1.0;
                if (next > prev) {
                    const double t = 0.5 * (prev + next);
                    if (line::eval_real(P, MAXDEG, t) > 0.0)
                        out.N[e] += (power(s.lo + L * next, D) -
                                     power(s.lo + L * prev, D)) /
                                    D;
                }
                prev = next;
            }
        }
    }
}

// Where the model crosses W along the ray x = rho BOX v (as for the
// pairs below).
template<int D, class F>
void crossings_of(const HybridModel<D>& m, const double* v, double W,
                  F f)
{
    constexpr int MAXDEG = 3 * D, B = HybridModel<D>::BOX;
    RaySegment<D> seg[D + 2];
    const int n_seg = ray_segments<D>(m, v, seg);
    for (int si = 0; si < n_seg; ++si) {
        const RaySegment<D>& s = seg[si];
        double lo, hi;
        poly_range(s.P, MAXDEG, lo, hi);
        const double margin = 1e-12 * (std::abs(lo) + std::abs(hi));
        if (W < lo - margin || W > hi + margin)
            continue;
        const double L = s.hi - s.lo;
        double P[MAXDEG + 1];
        line::RootCache<MAXDEG> cache;
        const rational::Poles<MAXDEG> poles =
            segment_poles<D>(s, W, P, si + 1 == n_seg, false, cache);
        for (int r = 0; r < poles.n_cross; ++r) {
            if (poles.dP_cross[r] == 0.0)
                continue;
            const double rho = s.lo + L * poles.cross[r];
            double x[D], g[D];
            for (int a = 0; a < D; ++a)
                x[a] = rho * B * v[a];
            hybrid_value<D>(m, x, g);
            f(rho, L / std::abs(poles.dP_cross[r]), g);
        }
    }
}

// --- pairs through the band model's form -----------------------------

// A pair's components along the ray x = rho BOX v, segment by segment: S
// and the Pauli vector v, each a polynomial (degree 3 D) in t, rho = lo +
// (hi - lo) t.
template<int D> struct PairSegment
{
    static constexpr int MD = 3 * D;
    double lo, hi;
    double S[MD + 1], V[3][MD + 1];
};

template<int D>
int pair_segments(const PairModelOf<HybridModel<D>>& m, const double* v,
                  PairSegment<D>* out)
{
    constexpr int MD = 3 * D;
    RaySegment<D> seg[4][D + 2];
    int n = 0;
    for (int c = 0; c < 4; ++c)
        n = ray_segments<D>(m.comp[c], v, seg[c]);
    for (int s = 0; s < n; ++s) {
        out[s].lo = seg[0][s].lo;
        out[s].hi = seg[0][s].hi;
        std::copy(seg[0][s].P, seg[0][s].P + MD + 1, out[s].S);
        for (int c = 0; c < 3; ++c)
            std::copy(seg[c + 1][s].P, seg[c + 1][s].P + MD + 1,
                      out[s].V[c]);
    }
    return n;
}

// The pair's P = det(W - H) = a^2 - |v|^2 / 4, a = W - S/2 (degree 2 MD),
// and P_W = 2a (degree MD), on a segment.
template<int D>
void pair_segment_polynomial(const PairSegment<D>& s, double W,
                             double* P, double* PW)
{
    constexpr int MD = 3 * D;
    double a[MD + 1];
    for (int e = 0; e <= MD; ++e) {
        a[e] = -0.5 * s.S[e];
        PW[e] = -s.S[e];
    }
    a[0] += W;
    PW[0] += 2.0 * W;
    std::fill(P, P + 2 * MD + 1, 0.0);
    line::add_product(a, MD, a, MD, 1.0, P);
    for (int c = 0; c < 3; ++c)
        line::add_product(s.V[c], MD, s.V[c], MD, -0.25, P);
}

// Bounds of both sheets on a segment: S/2 -+ |v|/2 within [lo, hi].
template<int D>
void pair_segment_range(const PairSegment<D>& s, double& lo, double& hi)
{
    constexpr int MD = 3 * D;
    double slo, shi, d2 = 0.0;
    poly_range(s.S, MD, slo, shi);
    for (int c = 0; c < 3; ++c) {
        double vlo, vhi;
        poly_range(s.V[c], MD, vlo, vhi);
        const double m = std::max(std::abs(vlo), std::abs(vhi));
        d2 += m * m;
    }
    const double half = 0.5 * std::sqrt(d2);
    lo = 0.5 * slo - half;
    hi = 0.5 * shi + half;
}

template<int D>
rational::Poles<6 * D> pair_segment_poles(const PairSegment<D>& s,
                                          double W, double* P,
                                          double* PW, bool last,
                                          bool want_pv,
                                          line::RootCache<6 * D>& cache)
{
    constexpr int PD = 6 * D;
    pair_segment_polynomial<D>(s, W, P, PW);
    rational::Poles<PD> poles;
    if (want_pv || !rational::real_crossings<PD>(P, PD, poles)) {
        const int n = line::roots_of<PD>(P, cache);
        poles = rational::poles<PD>(
            P, PD, cache.z, n, 0.0, 1.0,
            last ? rational::Ends::closed : rational::Ends::half_open,
            rational::Form::near_poles, {true, want_pv});
    }
    return poles;
}

// One ray's sums for a pair: N counts both sheets, g = int delta(P)
// |P_W|, Re G = PV int P_W / P (with the Jacobian rho^(D - 1)).
template<int D>
void ray_of(const PairModelOf<HybridModel<D>>& m, const double* v,
            const std::vector<double>& energies, bool want_re_g,
            Sums& out)
{
    constexpr int MD = 3 * D, PD = 6 * D;
    PairSegment<D> seg[D + 2];
    const int n_seg = pair_segments<D>(m, v, seg);
    std::fill(out.N.begin(), out.N.end(), 0.0);
    std::fill(out.dos.begin(), out.dos.end(), 0.0);
    std::fill(out.re_g.begin(), out.re_g.end(), 0.0);
    for (int si = 0; si < n_seg; ++si) {
        const PairSegment<D>& s = seg[si];
        const double L = s.hi - s.lo;
        double lo, hi;
        pair_segment_range<D>(s, lo, hi);
        const double margin = 1e-12 * (std::abs(lo) + std::abs(hi)) +
                              std::numeric_limits<double>::min();
        const double whole = (power(s.hi, D) - power(s.lo, D)) / D;
        double jc[D];
        jacobian_poly<D>(s.lo, L, jc);
        const rational::PlainLine unit(0.0, 1.0);
        line::RootCache<PD> cache;
        for (std::size_t e = 0; e < energies.size(); ++e) {
            const double W = energies[e];
            if (!want_re_g && (W < lo - margin || W > hi + margin)) {
                if (W > hi)
                    out.N[e] += 2.0 * whole;
                continue;
            }
            double P[PD + 1], PW[MD + 1];
            const rational::Poles<PD> poles = pair_segment_poles<D>(
                s, W, P, PW, si + 1 == n_seg, want_re_g, cache);
            rational::PolyNumerators<1, MD + D - 1> num{};
            for (int i = 0; i <= MD; ++i)
                for (int j = 0; j < D; ++j)
                    num.c[0][i + j] += PW[i] * jc[j];
            std::complex<double> d[1] = {0.0};
            rational::delta<PD, 1>(
                poles, unit, num,
                [&](double t) {
                    const double x = line::eval_real(PW, MD, t);
                    return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
                },
                d);
            out.dos[e] += L * d[0].real();
            if (want_re_g) {
                const rational::NearPoles<PD, 1> f(
                    poles, rational::poly_values(num),
                    rational::poly_derivatives(num));
                std::complex<double> pv[1];
                f.pv(unit, pv);
                out.re_g[e] += L * pv[0].real();
            }
            double cross[PD];
            std::copy(poles.cross, poles.cross + poles.n_cross, cross);
            std::sort(cross, cross + poles.n_cross);
            double prev = 0.0;
            for (int i = 0; i <= poles.n_cross; ++i) {
                const double next = i < poles.n_cross ? cross[i] : 1.0;
                if (next > prev) {
                    const double t = 0.5 * (prev + next);
                    // P < 0: one sheet below W; P > 0: both if W > S/2
                    const int count =
                        line::eval_real(P, PD, t) < 0.0
                            ? 1
                            : (line::eval_real(PW, MD, t) > 0.0 ? 2
                                                                : 0);
                    out.N[e] += count *
                                (power(s.lo + L * next, D) -
                                 power(s.lo + L * prev, D)) /
                                D;
                }
                prev = next;
            }
        }
    }
}

// Where a pair crosses W along the ray: f(rho, weight, gradient), the
// weight that of delta(P) |P_W| along the ray; a sheet's gradient grad
// S / 2 +- (v . grad v) / (2 |v|).
template<int D, class F>
void crossings_of(const PairModelOf<HybridModel<D>>& m, const double* v,
                  double W, F f)
{
    constexpr int MD = 3 * D, PD = 6 * D, B = HybridModel<D>::BOX;
    PairSegment<D> seg[D + 2];
    const int n_seg = pair_segments<D>(m, v, seg);
    for (int si = 0; si < n_seg; ++si) {
        const PairSegment<D>& s = seg[si];
        double lo, hi;
        pair_segment_range<D>(s, lo, hi);
        const double margin = 1e-12 * (std::abs(lo) + std::abs(hi));
        if (W < lo - margin || W > hi + margin)
            continue;
        const double L = s.hi - s.lo;
        double P[PD + 1], PW[MD + 1];
        line::RootCache<PD> cache;
        const rational::Poles<PD> poles = pair_segment_poles<D>(
            s, W, P, PW, si + 1 == n_seg, false, cache);
        for (int r = 0; r < poles.n_cross; ++r) {
            if (poles.dP_cross[r] == 0.0)
                continue;
            const double t = poles.cross[r];
            const double pw = line::eval_real(PW, MD, t);
            if (pw == 0.0)
                continue;
            const double rho = s.lo + L * t;
            double x[D], g[D], gc[D], vv[3], norm2 = 0.0;
            for (int a = 0; a < D; ++a)
                x[a] = rho * B * v[a];
            hybrid_value<D>(m.comp[0], x, g);
            for (int a = 0; a < D; ++a)
                g[a] *= 0.5;
            for (int k = 0; k < 3; ++k) {
                vv[k] = hybrid_value<D>(m.comp[k + 1], x, nullptr);
                norm2 += vv[k] * vv[k];
            }
            const double sheet = pw > 0.0 ? 1.0 : -1.0;
            if (norm2 > 0.0) {
                const double sc = sheet / (2.0 * std::sqrt(norm2));
                for (int k = 0; k < 3; ++k) {
                    hybrid_value<D>(m.comp[k + 1], x, gc);
                    for (int a = 0; a < D; ++a)
                        g[a] += sc * vv[k] * gc[a];
                }
            }
            f(rho, L * std::abs(pw) / std::abs(poles.dP_cross[r]), g);
        }
    }
}

// The pair model from an accessor (blocks_window.hpp's, with offsets from
// Gamma, plus trace(o, S, g): the pair's trace and its gradient per grid
// step).
template<class Band, class Access>
PairModelOf<Band> fit_pair(const Access& acc, Index band,
                           const blocks::GradientOptions& options)
{
    constexpr int D = Band::DIM;
    const int m = Band::FIT_BOX;
    // every offset in [-r, r]^D but the origin, lexicographic
    auto for_box = [](int r, auto f) {
        std::array<int, D> o;
        o.fill(-r);
        while (true) {
            bool origin = true;
            for (int a = 0; a < D; ++a)
                origin = origin && o[a] == 0;
            if (!origin)
                f(o);
            int a = D - 1;
            while (a >= 0 && o[a] == r) {
                o[a] = -r;
                --a;
            }
            if (a < 0)
                break;
            ++o[a];
        }
    };
    // the reference: the neighbor of Gamma whose eigenvectors overlap
    // best with the subspace at every node of the fit
    std::vector<blocks::Vectors<2>> U;
    for_box(m, [&](const std::array<int, D>& o) {
        U.push_back(acc.vectors(o));
    });
    PairModelOf<Band> model;
    model.band = band;
    model.overlap = -1.0;
    blocks::Vectors<2> T;
    for_box(1, [&](const std::array<int, D>& o) {
        const blocks::Vectors<2> C = acc.vectors(o);
        double worst = 1.0;
        for (const auto& u : U) {
            const blocks::Small<2> ov = u.adjoint() * C;
            worst =
                std::min(worst, Eigen::JacobiSVD<blocks::Small<2>>(ov)
                                    .singularValues()[1]);
        }
        if (worst > model.overlap) {
            model.overlap = worst;
            T = C;
        }
    });
    // the block over the fit's nodes, with the margin its differences read
    const int margin = 2, o0 = m + margin;
    std::array<int, D> avoid;
    avoid.fill(o0);
    const blocks::WindowData<2, D> w =
        blocks::window_of<2, D>(acc, -o0, o0, options, T, &avoid);
    fit_hybrid<D>(model.comp[0],
                  [&](const std::array<int, D>& off, double& W,
                      double* g) { acc.trace(off, W, g); });
    for (int c = 0; c < 3; ++c)
        fit_hybrid<D>(
            model.comp[c + 1],
            [&](const std::array<int, D>& off, double& W, double* g) {
                std::array<int, D> idx;
                for (int a = 0; a < D; ++a)
                    idx[a] = off[a] + o0;
                const Index p = w.at(idx);
                W = w.value[p](c);
                for (int a = 0; a < D; ++a)
                    g[a] = w.gradient[a][p](c) * acc.spacing(a);
            });
    for (auto& comp : model.comp)
        comp.band = band;
    model.reference = T;
    return model;
}

// A region's estimate against its children's: N to 1e-8 of its measure,
// Re G to 1e-6 of its largest magnitude over the energies.
bool converged(const Sums& coarse, const Sums& fine, double measure)
{
    double re_scale = 0.0;
    for (double v : fine.re_g)
        re_scale = std::max(re_scale, std::abs(v));
    for (std::size_t e = 0; e < fine.N.size(); ++e) {
        if (std::abs(fine.N[e] - coarse.N[e]) > 1e-8 * measure)
            return false;
        if (std::abs(fine.re_g[e] - coarse.re_g[e]) >
            1e-6 * re_scale + 1e-8 * measure)
            return false;
    }
    return true;
}

constexpr int MAX_DEPTH = 4;

// The box's faces (edges): octant (quadrant) sigma and far face x_a =
// BOX sigma_a; the ray to the face's point (s, t) (to the edge's point s)
// is x = rho BOX v, v = sigma (x) (1, s, t) on the axes (a, a + 1, a + 2).
template<int D> struct Face
{
    std::array<int, D> sigma;
    int axis;

    void direction(const double* st, double* v) const
    {
        v[axis] = sigma[axis];
        for (int k = 1; k < D; ++k) {
            const int b = (axis + k) % D;
            v[b] = sigma[b] * st[k - 1];
        }
    }
};

template<int D> std::vector<Face<D>> faces()
{
    std::vector<Face<D>> out;
    for (int oct = 0; oct < (1 << D); ++oct) {
        std::array<int, D> sigma;
        for (int a = 0; a < D; ++a)
            sigma[a] = (oct >> (D - 1 - a)) & 1 ? 1 : -1;
        for (int a = 0; a < D; ++a)
            out.push_back({sigma, a});
    }
    return out;
}

// Bounds of a model's values over the box: the Bernstein bounds of its
// polynomials on the segments of the rays to a 9 x 9 (9) grid of points of
// each face (edge), its ends included. f(lo, hi) per segment, for a band;
// for a pair, of both sheets.
template<int D, class F> void model_bounds(const HybridModel<D>& m, F f)
{
    constexpr int NP = 9, MAXDEG = 3 * D;
    for (const Face<D>& face : faces<D>()) {
        const int n_pts = D == 3 ? NP * NP : NP;
        for (int p = 0; p < n_pts; ++p) {
            const double st[2] = {double(p % NP) / (NP - 1),
                                  double(p / NP) / (NP - 1)};
            double v[D];
            face.direction(st, v);
            RaySegment<D> seg[D + 2];
            const int n = ray_segments<D>(m, v, seg);
            for (int s = 0; s < n; ++s) {
                double lo, hi;
                poly_range(seg[s].P, MAXDEG, lo, hi);
                f(lo, hi);
            }
        }
    }
}

template<int D, class F>
void model_bounds(const PairModelOf<HybridModel<D>>& m, F f)
{
    constexpr int NP = 9;
    for (const Face<D>& face : faces<D>()) {
        const int n_pts = D == 3 ? NP * NP : NP;
        for (int p = 0; p < n_pts; ++p) {
            const double st[2] = {double(p % NP) / (NP - 1),
                                  double(p / NP) / (NP - 1)};
            double v[D];
            face.direction(st, v);
            PairSegment<D> seg[D + 2];
            const int n = pair_segments<D>(m, v, seg);
            for (int s = 0; s < n; ++s) {
                double lo, hi;
                pair_segment_range<D>(seg[s], lo, hi);
                f(lo, hi);
            }
        }
    }
}

// Whether the model stays within its data's range at the fit's nodes,
// widened by half that range on each side; extreme: the bound farthest
// outside it (lo, hi the data's range).
template<class Model>
bool within_range(const Model& m, double lo, double hi, double& extreme)
{
    const double margin =
        0.5 * (hi - lo) + 1e-9 * std::max(std::abs(lo), std::abs(hi));
    bool ok = true;
    double worst = 0.0;
    extreme = 0.5 * (lo + hi);
    model_bounds(m, [&](double a, double b) {
        const double below = (lo - margin) - a,
                     above = b - (hi + margin);
        if (below > worst) {
            worst = below;
            extreme = a;
            ok = false;
        }
        if (above > worst) {
            worst = above;
            extreme = b;
            ok = false;
        }
    });
    return ok;
}

template<int D>
bool band_within(const HybridModel<D>& m, double& lo, double& hi,
                 double& extreme)
{
    lo = *std::min_element(m.sampled.begin(), m.sampled.end());
    hi = *std::max_element(m.sampled.begin(), m.sampled.end());
    return within_range(m, lo, hi, extreme);
}

template<int D>
bool pair_within(const PairModelOf<HybridModel<D>>& m, double& lo,
                 double& hi, double& extreme)
{
    // the two bands at the fit's nodes: the sheets of the sampled block
    lo = std::numeric_limits<double>::infinity();
    hi = -lo;
    const std::size_t n = m.comp[0].sampled.size();
    for (std::size_t i = 0; i < n; ++i) {
        double v2 = 0.0;
        for (int c = 1; c < 4; ++c)
            v2 += m.comp[c].sampled[i] * m.comp[c].sampled[i];
        const double s = 0.5 * m.comp[0].sampled[i],
                     h = 0.5 * std::sqrt(v2);
        lo = std::min(lo, s - h);
        hi = std::max(hi, s + h);
    }
    return within_range(m, lo, hi, extreme);
}

// A face's integrals over the box [lo, hi] of its (s, t) (or s) by the
// tensor 4-point Gauss-Legendre rule.
template<class Model, int D>
Sums box_sums(const Model& m, const Face<D>& f, const double* lo,
              const double* hi, const std::vector<double>& energies,
              bool want_re_g, long long& n_rays)
{
    const line::GaussRule01& g = line::gauss_rule01(0);
    Sums total(energies.size()), ray(energies.size());
    double measure = 1.0;
    for (int k = 0; k < D - 1; ++k)
        measure *= hi[k] - lo[k];
    int idx[2] = {0, 0};
    const int n_pts = D == 3 ? 16 : 4;
    for (int p = 0; p < n_pts; ++p) {
        idx[0] = p % 4;
        idx[1] = p / 4;
        double st[2], w = measure, v[D];
        for (int k = 0; k < D - 1; ++k) {
            st[k] = lo[k] + (hi[k] - lo[k]) * g.x[idx[k]];
            w *= g.w[idx[k]];
        }
        f.direction(st, v);
        ray_of(m, v, energies, want_re_g, ray);
        ++n_rays;
        total.add(ray, w);
    }
    return total;
}

// leaves: where given, the regions the refinement settles on (lo_0, lo_1,
// hi_0, hi_1), whose 4-point rules make up the result.
template<class Model, int D>
Sums adaptive(const Model& m, const Face<D>& f, const double* lo,
              const double* hi, const Sums& estimate, int depth,
              const std::vector<double>& energies, bool want_re_g,
              long long& n_rays,
              std::vector<std::array<double, 4>>* leaves = nullptr)
{
    constexpr int n_child = 1 << (D - 1);
    double clo[n_child][2], chi[n_child][2];
    for (int c = 0; c < n_child; ++c)
        for (int k = 0; k < D - 1; ++k) {
            const double mid = 0.5 * (lo[k] + hi[k]);
            const bool upper = (c >> k) & 1;
            clo[c][k] = upper ? mid : lo[k];
            chi[c][k] = upper ? hi[k] : mid;
        }
    std::vector<Sums> child(n_child);
    Sums fine(energies.size());
    for (int c = 0; c < n_child; ++c) {
        child[c] = box_sums<Model, D>(m, f, clo[c], chi[c], energies,
                                      want_re_g, n_rays);
        fine.add(child[c], 1.0);
    }
    double measure = 1.0;
    for (int k = 0; k < D - 1; ++k)
        measure *= hi[k] - lo[k];
    if (depth >= MAX_DEPTH || converged(estimate, fine, measure)) {
        if (leaves)
            for (int c = 0; c < n_child; ++c)
                leaves->push_back({clo[c][0], D > 2 ? clo[c][1] : 0.0,
                                   chi[c][0], D > 2 ? chi[c][1] : 0.0});
        return fine;
    }
    Sums total(energies.size());
    for (int c = 0; c < n_child; ++c)
        total.add(adaptive<Model, D>(m, f, clo[c], chi[c], child[c],
                                     depth + 1, energies, want_re_g,
                                     n_rays, leaves),
                  1.0);
    return total;
}

// --- projected weights -----------------------------------------------


// The numerators' angular monomials: degrees NUM_DEGREE and NUM_DEGREE -
// 1.
template<int D> std::vector<std::array<int, D>> numerator_monomials()
{
    std::vector<std::array<int, D>> out;
    for (int deg = NUM_DEGREE; deg >= NUM_DEGREE - 1; --deg) {
        if constexpr (D == 3) {
            for (int i = deg; i >= 0; --i)
                for (int j = deg - i; j >= 0; --j)
                    out.push_back({i, j, deg - i - j});
        }
        else {
            for (int i = deg; i >= 0; --i)
                out.push_back({i, deg - i});
        }
    }
    return out;
}

// The numerators' fit operator L (n_par x n_nodes, parameter k * n_mono + q
// for r^k u^alpha_q): least squares on the values at the nodes.
template<int D>
const Eigen::MatrixXd& numerator_fit(
    const std::vector<std::array<int, D>>& nodes,
    const std::vector<std::array<int, D>>& monos)
{
    static const Eigen::MatrixXd L = [&] {
        const int n_mono = static_cast<int>(monos.size());
        const int n_par = (NUM_RADIAL + 1) * n_mono;
        const int n_nodes = static_cast<int>(nodes.size());
        Eigen::MatrixXd A(n_nodes, n_par);
        for (int i = 0; i < n_nodes; ++i) {
            double r2 = 0.0, u[D];
            for (int a = 0; a < D; ++a)
                r2 += double(nodes[i][a]) * nodes[i][a];
            const double r = std::sqrt(r2);
            for (int a = 0; a < D; ++a)
                u[a] = nodes[i][a] / r;
            for (int k = 0; k <= NUM_RADIAL; ++k)
                for (int q = 0; q < n_mono; ++q)
                    A(i, k * n_mono + q) =
                        power(r, k) * monomial<D>(monos[q], u);
        }
        return Eigen::MatrixXd(A.colPivHouseholderQr().solve(
            Eigen::MatrixXd::Identity(n_nodes, n_nodes)));
    }();
    return L;
}

template<class Band>
ProjectedWeights<Band::DIM> projected_weights_of(
    const Band& model, const std::vector<double>& energies,
    const std::vector<std::array<double, Band::DIM>>& theta,
    bool want_pv, int num_threads)
{
    constexpr int D = Band::DIM, KN = NUM_RADIAL + 1, MAXDEG = 3 * D;
    ProjectedWeights<D> out;
    out.nodes = offsets<D>(Band::FIT_BOX);
    const std::vector<std::array<int, D>> monos =
        numerator_monomials<D>();
    const Eigen::MatrixXd& L = numerator_fit<D>(out.nodes, monos);
    const Index n_e = energies.size(), n_R = theta.size(),
                n_mono = monos.size(), n_par = KN * n_mono,
                n_nodes = out.nodes.size();
    const std::vector<Face<D>> fs = faces<D>();
    const int n_f = static_cast<int>(fs.size());
    // across each face, the 4-point rules on the leaves of the scalar
    // paths' adaptive refinement for the same energies, so that the
    // weights of a constant numerator are the band's own g and Re G: the
    // delta weights on the DOS path's leaves (refined on N), the PV
    // weights on the Green's path's (refined on N and Re G)
    const double jac = power(double(Band::BOX), D);
    const int n_rule = D == 3 ? 16 : 4;
    // the moments of r^k u^alpha, per face: [(r * n_par + p) * n_e + w]
    std::vector<std::vector<std::complex<double>>> md(
        n_f, std::vector<std::complex<double>>(n_R * n_par * n_e, 0.0)),
        mp(want_pv ? n_f : 0,
           std::vector<std::complex<double>>(n_R * n_par * n_e, 0.0));
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(num_threads))
    for (int f = 0; f < n_f; ++f)
        for (int pass = 0; pass < (want_pv ? 2 : 1); ++pass) {
            const bool pv_pass = pass == 1;
            const line::GaussRule01& g = line::gauss_rule01(0);
            std::vector<std::array<double, 4>> leaves;
            {
                const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
                long long n_rays = 0;
                const Sums first = box_sums<Band, D>(
                    model, fs[f], lo, hi, energies, pv_pass, n_rays);
                adaptive<Band, D>(model, fs[f], lo, hi, first, 1,
                                  energies, pv_pass, n_rays, &leaves);
            }
            std::vector<double> ua(n_mono);
            const int n_pts = static_cast<int>(leaves.size()) * n_rule;
            for (int pt = 0; pt < n_pts; ++pt) {
                const std::array<double, 4>& leaf = leaves[pt / n_rule];
                const int idx[2] = {(pt % n_rule) % 4,
                                    (pt % n_rule) / 4};
                double st[2], w = jac;
                for (int c = 0; c < D - 1; ++c) {
                    const double l = leaf[c], h = leaf[2 + c];
                    st[c] = l + (h - l) * g.x[idx[c]];
                    w *= (h - l) * g.w[idx[c]];
                }
                double v[D], len2 = 0.0, u[D];
                fs[f].direction(st, v);
                for (int a = 0; a < D; ++a)
                    len2 += v[a] * v[a];
                const double len = std::sqrt(len2);
                for (int a = 0; a < D; ++a)
                    u[a] = v[a] / len;
                for (Index q = 0; q < n_mono; ++q)
                    ua[q] = monomial<D>(monos[q], u);
                // segment by segment (rho = lo + L t): the radial numerators
                // rho^(D - 1) r^k, r = BOX len rho, polynomials in t
                RaySegment<D> seg[D + 2];
                const int n_seg = ray_segments<D>(model, v, seg);
                for (int si = 0; si < n_seg; ++si) {
                    const RaySegment<D>& s = seg[si];
                    const double L = s.hi - s.lo;
                    rational::PolyNumerators<KN, D - 1 + NUM_RADIAL>
                        num{};
                    {
                        double jc[D];
                        jacobian_poly<D>(s.lo, L, jc);
                        // (c0 + c1 t)^k, k = 0 .. NUM_RADIAL
                        const double c0 = Band::BOX * len * s.lo,
                                     c1 = Band::BOX * len * L;
                        double rk[NUM_RADIAL + 1] = {1.0};
                        for (int k = 0; k < KN; ++k) {
                            if (k > 0) {
                                for (int e = k; e >= 1; --e)
                                    rk[e] = rk[e] * c0 + rk[e - 1] * c1;
                                rk[0] *= c0;
                            }
                            for (int i = 0; i < D; ++i)
                                for (int j = 0; j <= k; ++j)
                                    num.c[k][i + j] += jc[i] * rk[j];
                        }
                    }
                    double lo, hi;
                    poly_range(s.P, MAXDEG, lo, hi);
                    const double margin =
                        1e-12 * (std::abs(lo) + std::abs(hi)) +
                        std::numeric_limits<double>::min();
                    line::RootCache<MAXDEG> cache;
                    for (Index e = 0; e < n_e; ++e) {
                        const double W = energies[e];
                        if (!pv_pass &&
                            (W < lo - margin || W > hi + margin))
                            continue;
                        double P[MAXDEG + 1];
                        const rational::Poles<MAXDEG> poles =
                            segment_poles<D>(s, W, P, si + 1 == n_seg,
                                             pv_pass, cache);
                        if (!pv_pass && poles.n_cross == 0)
                            continue;
                        std::optional<rational::NearPoles<MAXDEG, KN>>
                            pf;
                        if (pv_pass)
                            pf.emplace(poles,
                                       rational::poly_values(num),
                                       rational::poly_derivatives(num));
                        for (Index r = 0; r < n_R; ++r) {
                            double kappa = 0.0;
                            for (int b = 0; b < D; ++b)
                                kappa += theta[r][b] * Band::BOX * v[b];
                            const PhaseLine line(0.0, 1.0, kappa * L);
                            const std::complex<double> shift =
                                L * std::exp(std::complex<double>(
                                        0.0, kappa * s.lo));
                            std::complex<double> d[KN] = {};
                            if (pf)
                                pf->pv(line, d);
                            else
                                rational::delta<MAXDEG, KN>(
                                    poles, line, num,
                                    [](double) { return 1.0; }, d);
                            std::vector<std::complex<double>>& m =
                                pv_pass ? mp[f] : md[f];
                            for (int k = 0; k < KN; ++k)
                                for (Index q = 0; q < n_mono; ++q) {
                                    const Index idx =
                                        (r * n_par + k * n_mono + q) *
                                            n_e +
                                        e;
                                    m[idx] += w * shift * ua[q] * d[k];
                                }
                        }
                    }
                }
            }
        }
    // the faces in a fixed order, then the fit operator: Wt_m = sum_p
    // L(p, m) M_p
    auto to_nodes =
        [&](const std::vector<std::vector<std::complex<double>>>& m,
            std::vector<std::complex<double>>& dst) {
            std::vector<std::complex<double>> total(n_R * n_par * n_e,
                                                    0.0);
            for (int f = 0; f < n_f; ++f)
                for (std::size_t i = 0; i < total.size(); ++i)
                    total[i] += m[f][i];
            dst.assign(n_R * n_nodes * n_e, 0.0);
            for (Index r = 0; r < n_R; ++r)
                for (Index node = 0; node < n_nodes; ++node)
                    for (Index p = 0; p < n_par; ++p) {
                        const double l = L(p, node);
                        const std::complex<double>* src =
                            total.data() + (r * n_par + p) * n_e;
                        std::complex<double>* to =
                            dst.data() + (r * n_nodes + node) * n_e;
                        for (Index e = 0; e < n_e; ++e)
                            to[e] += l * src[e];
                    }
        };
    to_nodes(md, out.delta);
    if (want_pv)
        to_nodes(mp, out.pv);
    return out;
}

template<class Band>
ProjectedWeights<Band::DIM> projected_weights_of(
    const PairModelOf<Band>& model, const std::vector<double>& energies,
    const std::vector<std::array<double, Band::DIM>>& theta,
    bool want_pv, int num_threads)
{
    constexpr int D = Band::DIM, KN = NUM_RADIAL + 1, NK = 4 * KN,
                  MD = 3 * D, PD = 6 * D;
    ProjectedWeights<D> out;
    out.nodes = offsets<D>(Band::FIT_BOX);
    const std::vector<std::array<int, D>> monos =
        numerator_monomials<D>();
    const Eigen::MatrixXd& L = numerator_fit<D>(out.nodes, monos);
    const Index n_e = energies.size(), n_R = theta.size(),
                n_mono = monos.size(), n_par = KN * n_mono,
                n_nodes = out.nodes.size();
    const std::vector<Face<D>> fs = faces<D>();
    const int n_f = static_cast<int>(fs.size());
    const double jac = power(double(Band::BOX), D);
    const int n_rule = D == 3 ? 16 : 4;
    // the moments of r^k u^alpha n_c, per face: [((r * 4 + c) * n_par +
    // p) * n_e + w]
    std::vector<std::vector<std::complex<double>>> md(
        n_f,
        std::vector<std::complex<double>>(n_R * 4 * n_par * n_e, 0.0)),
        mp(want_pv ? n_f : 0, std::vector<std::complex<double>>(
                                  n_R * 4 * n_par * n_e, 0.0));
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(num_threads))
    // as for a band: the delta weights on the DOS path's leaves, the PV
    // weights on the Green's path's
    for (int f = 0; f < n_f; ++f)
        for (int pass = 0; pass < (want_pv ? 2 : 1); ++pass) {
            const bool pv_pass = pass == 1;
            const line::GaussRule01& g = line::gauss_rule01(0);
            std::vector<std::array<double, 4>> leaves;
            {
                const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
                long long n_rays = 0;
                const Sums first = box_sums<PairModelOf<Band>, D>(
                    model, fs[f], lo, hi, energies, pv_pass, n_rays);
                adaptive<PairModelOf<Band>, D>(
                    model, fs[f], lo, hi, first, 1, energies, pv_pass,
                    n_rays, &leaves);
            }
            std::vector<double> ua(n_mono);
            const int n_pts = static_cast<int>(leaves.size()) * n_rule;
            for (int pt = 0; pt < n_pts; ++pt) {
                const std::array<double, 4>& leaf = leaves[pt / n_rule];
                const int idx[2] = {(pt % n_rule) % 4,
                                    (pt % n_rule) / 4};
                double st[2], w = jac;
                for (int c = 0; c < D - 1; ++c) {
                    const double l = leaf[c], h = leaf[2 + c];
                    st[c] = l + (h - l) * g.x[idx[c]];
                    w *= (h - l) * g.w[idx[c]];
                }
                double v[D], len2 = 0.0, u[D];
                fs[f].direction(st, v);
                for (int a = 0; a < D; ++a)
                    len2 += v[a] * v[a];
                const double len = std::sqrt(len2);
                for (int a = 0; a < D; ++a)
                    u[a] = v[a] / len;
                for (Index q = 0; q < n_mono; ++q)
                    ua[q] = monomial<D>(monos[q], u);
                // segment by segment (rho = lo + L t): rho^(D - 1) r^k
                // n_c(rho), r = BOX len rho, n_0 = W - S/2, n_j = v_j
                PairSegment<D> seg[D + 2];
                const int n_seg = pair_segments<D>(model, v, seg);
                for (int si = 0; si < n_seg; ++si) {
                    const PairSegment<D>& s = seg[si];
                    const double L = s.hi - s.lo;
                    // rho^(D - 1) r^k as polynomials in t
                    double rj[KN][D + NUM_RADIAL] = {};
                    {
                        double jc[D];
                        jacobian_poly<D>(s.lo, L, jc);
                        const double c0 = Band::BOX * len * s.lo,
                                     c1 = Band::BOX * len * L;
                        double rk[NUM_RADIAL + 1] = {1.0};
                        for (int k = 0; k < KN; ++k) {
                            if (k > 0) {
                                for (int e = k; e >= 1; --e)
                                    rk[e] = rk[e] * c0 + rk[e - 1] * c1;
                                rk[0] *= c0;
                            }
                            for (int i = 0; i < D; ++i)
                                for (int j = 0; j <= k; ++j)
                                    rj[k][i + j] += jc[i] * rk[j];
                        }
                    }
                    double lo, hi;
                    pair_segment_range<D>(s, lo, hi);
                    const double margin =
                        1e-12 * (std::abs(lo) + std::abs(hi)) +
                        std::numeric_limits<double>::min();
                    line::RootCache<PD> cache;
                    for (Index e = 0; e < n_e; ++e) {
                        const double W = energies[e];
                        if (!pv_pass &&
                            (W < lo - margin || W > hi + margin))
                            continue;
                        double P[PD + 1], PW[MD + 1];
                        const rational::Poles<PD> poles =
                            pair_segment_poles<D>(s, W, P, PW,
                                                  si + 1 == n_seg,
                                                  pv_pass, cache);
                        if (!pv_pass && poles.n_cross == 0)
                            continue;
                        rational::PolyNumerators<NK, MD + D - 1 +
                                                         NUM_RADIAL>
                            num{};
                        for (int c = 0; c < 4; ++c) {
                            double nc[MD + 1];
                            for (int i = 0; i <= MD; ++i)
                                nc[i] = c == 0 ? -0.5 * s.S[i]
                                               : s.V[c - 1][i];
                            if (c == 0)
                                nc[0] += W;
                            for (int k = 0; k < KN; ++k)
                                for (int i = 0; i <= MD; ++i)
                                    for (int j = 0; j < D + k; ++j)
                                        num.c[c * KN + k][i + j] +=
                                            nc[i] * rj[k][j];
                        }
                        std::optional<rational::NearPoles<PD, NK>> pf;
                        if (pv_pass)
                            pf.emplace(poles,
                                       rational::poly_values(num),
                                       rational::poly_derivatives(num));
                        auto sign = [&](double t) {
                            const double a = line::eval_real(PW, MD, t);
                            return a > 0.0 ? 1.0
                                           : (a < 0.0 ? -1.0 : 0.0);
                        };
                        for (Index r = 0; r < n_R; ++r) {
                            double kappa = 0.0;
                            for (int b = 0; b < D; ++b)
                                kappa += theta[r][b] * Band::BOX * v[b];
                            const PhaseLine line(0.0, 1.0, kappa * L);
                            const std::complex<double> shift =
                                L * std::exp(std::complex<double>(
                                        0.0, kappa * s.lo));
                            std::complex<double> d[NK] = {};
                            if (pf)
                                pf->pv(line, d);
                            else
                                rational::delta<PD, NK>(poles, line,
                                                        num, sign, d);
                            std::vector<std::complex<double>>& m =
                                pv_pass ? mp[f] : md[f];
                            for (int c = 0; c < 4; ++c)
                                for (int k = 0; k < KN; ++k)
                                    for (Index q = 0; q < n_mono; ++q) {
                                        const Index i =
                                            ((r * 4 + c) * n_par +
                                             k * n_mono + q) *
                                                n_e +
                                            e;
                                        m[i] += w * shift * ua[q] *
                                                d[c * KN + k];
                                    }
                        }
                    }
                }
            }
        }
    auto to_nodes =
        [&](const std::vector<std::vector<std::complex<double>>>& m,
            std::vector<std::complex<double>>& dst) {
            std::vector<std::complex<double>> total(
                n_R * 4 * n_par * n_e, 0.0);
            for (int f = 0; f < n_f; ++f)
                for (std::size_t i = 0; i < total.size(); ++i)
                    total[i] += m[f][i];
            dst.assign(n_R * n_nodes * 4 * n_e, 0.0);
            for (Index r = 0; r < n_R; ++r)
                for (int c = 0; c < 4; ++c)
                    for (Index node = 0; node < n_nodes; ++node)
                        for (Index p = 0; p < n_par; ++p) {
                            const double l = L(p, node);
                            const std::complex<double>* src =
                                total.data() +
                                ((r * 4 + c) * n_par + p) * n_e;
                            std::complex<double>* to =
                                dst.data() +
                                ((r * n_nodes + node) * 4 + c) * n_e;
                            for (Index e = 0; e < n_e; ++e)
                                to[e] += l * src[e];
                        }
        };
    to_nodes(md, out.delta);
    if (want_pv)
        to_nodes(mp, out.pv);
    return out;
}

template<class Model, int D>
ModelIntegral integrate_model(const Model& model,
                              const std::vector<double>& energies,
                              bool want_re_g, int num_threads)
{
    const std::size_t n_e = energies.size();
    const std::vector<Face<D>> fs = faces<D>();
    const int n_f = static_cast<int>(fs.size());
    std::vector<Sums> per(n_f);
    std::vector<long long> rays(n_f, 0);
    const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(num_threads))
    for (int k = 0; k < n_f; ++k) {
        // N and g refined on N (the DOS path's leaves, so that every path
        // gives the same g); Re G from its own refinement, on N and Re G
        const Sums first = box_sums<Model, D>(model, fs[k], lo, hi,
                                              energies, false, rays[k]);
        per[k] = adaptive<Model, D>(model, fs[k], lo, hi, first, 1,
                                    energies, false, rays[k]);
        if (want_re_g) {
            const Sums first_re = box_sums<Model, D>(
                model, fs[k], lo, hi, energies, true, rays[k]);
            per[k].re_g =
                adaptive<Model, D>(model, fs[k], lo, hi, first_re, 1,
                                   energies, true, rays[k])
                    .re_g;
        }
    }
    // the Jacobian BOX^D; summed in a fixed order, so that the result
    // does not depend on the threads
    const double jac = power(double(Model::BOX), D);
    ModelIntegral out;
    Sums total(n_e);
    for (int k = 0; k < n_f; ++k) {
        total.add(per[k], jac);
        out.n_rays += rays[k];
    }
    out.N = std::move(total.N);
    out.dos = std::move(total.dos);
    out.re_g = std::move(total.re_g);
    return out;
}

template<class Model, int D>
ModelVelocity velocity_model(const Model& model,
                             const std::vector<double>& energies,
                             int num_threads)
{
    constexpr int NQ = D == 3 ? 6 : 3;
    static constexpr int AB3[6][2] = {{0, 0}, {1, 1}, {2, 2},
                                      {1, 2}, {0, 2}, {0, 1}};
    static constexpr int AB2[3][2] = {{0, 0}, {1, 1}, {0, 1}};
    const std::size_t n_e = energies.size();
    const std::vector<Face<D>> fs = faces<D>();
    const int n_f = static_cast<int>(fs.size());
    // across each face, the 4-point rules on the leaves of the DOS path's
    // adaptive refinement for the same energies, so that the velocity
    // path's g is the DOS path's
    const double jac = power(double(Model::BOX), D);
    const int n_rule = D == 3 ? 16 : 4;
    std::vector<std::vector<double>> tensor(
        n_f, std::vector<double>(NQ * n_e, 0.0));
    std::vector<std::vector<double>> dos(n_f,
                                         std::vector<double>(n_e, 0.0));
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(num_threads))
    for (int k = 0; k < n_f; ++k) {
        const line::GaussRule01& g = line::gauss_rule01(0);
        std::vector<std::array<double, 4>> leaves;
        {
            const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
            long long n_rays = 0;
            const Sums first = box_sums<Model, D>(
                model, fs[k], lo, hi, energies, false, n_rays);
            adaptive<Model, D>(model, fs[k], lo, hi, first, 1, energies,
                               false, n_rays, &leaves);
        }
        const int n_pts = static_cast<int>(leaves.size()) * n_rule;
        for (int p = 0; p < n_pts; ++p) {
            const std::array<double, 4>& leaf = leaves[p / n_rule];
            const int idx[2] = {(p % n_rule) % 4, (p % n_rule) / 4};
            double st[2], w = jac;
            for (int c = 0; c < D - 1; ++c) {
                const double l = leaf[c], h = leaf[2 + c];
                st[c] = l + (h - l) * g.x[idx[c]];
                w *= (h - l) * g.w[idx[c]];
            }
            double v[D];
            fs[k].direction(st, v);
            for (std::size_t e = 0; e < n_e; ++e)
                crossings_of(
                    model, v, energies[e],
                    [&](double rho, double weight, const double* grad) {
                        if (rho <= 0.0)
                            return;
                        const double wd =
                            w * power(rho, D - 1) * weight;
                        for (int q = 0; q < NQ; ++q) {
                            const int qa = D == 3 ? AB3[q][0]
                                                  : AB2[q][0],
                                      qb = D == 3 ? AB3[q][1]
                                                  : AB2[q][1];
                            tensor[k][q * n_e + e] +=
                                wd * grad[qa] * grad[qb];
                        }
                        dos[k][e] += wd;
                    });
        }
    }
    ModelVelocity out;
    out.tensor.assign(NQ * n_e, 0.0);
    out.dos.assign(n_e, 0.0);
    for (int k = 0; k < n_f; ++k) {
        for (std::size_t q = 0; q < NQ * n_e; ++q)
            out.tensor[q] += tensor[k][q];
        for (std::size_t e = 0; e < n_e; ++e)
            out.dos[e] += dos[k][e];
    }
    return out;
}

} // namespace

template<int D> double HybridModel<D>::value(const double* x) const
{
    return hybrid_value<D>(*this, x, nullptr);
}
template<int D>
void HybridModel<D>::gradient(const double* x, double* g) const
{
    hybrid_value<D>(*this, x, g);
}
template<int D> double HybridModel<D>::na_value(const double* x) const
{
    return na_of<D>(*this, x, nullptr);
}
template<int D>
void HybridModel<D>::na_gradient(const double* x, double* g) const
{
    na_of<D>(*this, x, g);
}
template struct HybridModel<2>;
template struct HybridModel<3>;

namespace
{

template<int D>
double pair_gain_of(const PairModelOf<HybridModel<D>>& pair,
                    const HybridModel<D>& lower,
                    const HybridModel<D>& upper)
{
    double e_bands = 0.0, e_pair = 0.0;
    const std::size_t n = lower.fitted.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double dl = lower.fitted[i] - lower.sampled[i],
                     du = upper.fitted[i] - upper.sampled[i];
        e_bands += dl * dl + du * du;
        double v2 = 0.0;
        for (int c = 1; c < 4; ++c)
            v2 += pair.comp[c].fitted[i] * pair.comp[c].fitted[i];
        const double s = 0.5 * pair.comp[0].fitted[i],
                     half = 0.5 * std::sqrt(v2);
        const double pl = s - half - lower.sampled[i],
                     pu = s + half - upper.sampled[i];
        e_pair += pl * pl + pu * pu;
    }
    if (e_pair > 0.0)
        return e_bands / e_pair;
    return e_bands > 0.0 ? std::numeric_limits<double>::infinity()
                         : 1.0;
}

template<int D>
HybridModel<D> composite_of(const HybridModel<D>& b, double s,
                            const NodeData<D>& node)
{
    constexpr int F = HybridModel<D>::FIT_BOX, W_SIDE = 2 * F + 1;
    HybridModel<D> model;
    model.band = b.band;
    model.residual = b.residual;
    model.na = b.na;
    for (double& c : model.na)
        c *= s;
    int n_win = 1;
    for (int a = 0; a < D; ++a)
        n_win *= W_SIDE;
    std::vector<double> Wv(n_win), Gv(D * n_win);
    for (int w = 0; w < n_win; ++w) {
        std::array<int, D> o;
        int rest = w;
        for (int a = D - 1; a >= 0; --a) {
            o[a] = rest % W_SIDE - F;
            rest /= W_SIDE;
        }
        double W, g[D];
        node(o, W, g);
        bool origin = true;
        for (int a = 0; a < D; ++a)
            origin = origin && o[a] == 0;
        if (!origin) {
            double x[D], gm[D];
            for (int a = 0; a < D; ++a)
                x[a] = o[a];
            W -= na_of<D>(model, x, gm);
            for (int a = 0; a < D; ++a)
                g[a] -= gm[a];
        }
        else {
            model.gamma_value = W;
        }
        Wv[w] = W;
        for (int a = 0; a < D; ++a)
            Gv[D * w + a] = g[a];
    }
    residual_patches<D>(model, Wv, Gv);
    return model;
}

} // namespace

HybridModel<3> composite_model(const HybridModel<3>& b, double s,
                               const NodeData<3>& node)
{
    return composite_of<3>(b, s, node);
}

HybridModel<2> composite_model(const HybridModel<2>& b, double s,
                               const NodeData<2>& node)
{
    return composite_of<2>(b, s, node);
}

RangeCheck check_range(const HybridModel<3>& model)
{
    RangeCheck r;
    r.ok = band_within<3>(model, r.data_lo, r.data_hi, r.extreme);
    return r;
}

RangeCheck check_range(const HybridModel<2>& model)
{
    RangeCheck r;
    r.ok = band_within<2>(model, r.data_lo, r.data_hi, r.extreme);
    return r;
}

RangeCheck check_range(const PairModelOf<HybridModel<3>>& model)
{
    RangeCheck r;
    r.ok = pair_within<3>(model, r.data_lo, r.data_hi, r.extreme);
    return r;
}

RangeCheck check_range(const PairModelOf<HybridModel<2>>& model)
{
    RangeCheck r;
    r.ok = pair_within<2>(model, r.data_lo, r.data_hi, r.extreme);
    return r;
}

RangeCheck check_range(const BandModel1D& model)
{
    RangeCheck r;
    r.data_lo = model.data_lo;
    r.data_hi = model.data_hi;
    const double margin =
        0.5 * (r.data_hi - r.data_lo) +
        1e-9 * std::max(std::abs(r.data_lo), std::abs(r.data_hi));
    double worst = 0.0;
    r.extreme = 0.5 * (r.data_lo + r.data_hi);
    for (const auto& seg : model.segments) {
        double lo, hi;
        poly_range(seg.data(), 3, lo, hi);
        const double below = (r.data_lo - margin) - lo,
                     above = hi - (r.data_hi + margin);
        if (below > worst) {
            worst = below;
            r.extreme = lo;
            r.ok = false;
        }
        if (above > worst) {
            worst = above;
            r.extreme = hi;
            r.ok = false;
        }
    }
    return r;
}

std::string range_warning(const std::string& what, const RangeCheck& r)
{
    return fmt::format(
        "nonanalytic_at_gamma: the model of {} near Gamma reaches "
        "{:.6g}"
        ", outside the range of its data there ({:.6g} to {:.6g}); it "
        "goes"
        " through the patches near Gamma instead (bands that cross or "
        "crowd"
        " within three steps of Gamma, on too coarse a grid)",
        what, r.extreme, r.data_lo, r.data_hi);
}

namespace
{

template<int D> GammaLimits limits_of(const HybridModel<D>& model)
{
    constexpr int N_DIR = 256;
    constexpr double EPS = 1e-6;
    GammaLimits out{std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    for (int k = 0; k < N_DIR; ++k) {
        double u[D];
        if constexpr (D == 3) {
            // a Fibonacci lattice on the sphere
            const double z = 1.0 - (2.0 * k + 1.0) / N_DIR,
                         s = std::sqrt(1.0 - z * z),
                         phi = k * pi * (3.0 - std::sqrt(5.0));
            u[0] = s * std::cos(phi);
            u[1] = s * std::sin(phi);
            u[2] = z;
        }
        else {
            const double phi = two_pi * k / N_DIR;
            u[0] = std::cos(phi);
            u[1] = std::sin(phi);
        }
        double x[D];
        for (int a = 0; a < D; ++a)
            x[a] = EPS * u[a];
        const double w = model.value(x);
        out.lo = std::min(out.lo, w);
        out.hi = std::max(out.hi, w);
    }
    return out;
}

} // namespace

GammaLimits gamma_limits(const HybridModel<3>& model)
{
    return limits_of(model);
}

GammaLimits gamma_limits(const HybridModel<2>& model)
{
    return limits_of(model);
}

std::vector<std::vector<std::size_t>> crowded_at_gamma(
    const std::vector<GammaLimits>& limits,
    const std::vector<double>& at_gamma)
{
    // the bands continuous at Gamma: the node's value within the range of
    // their limits (widened by 1e-3 of its size), as without a
    // non-analytic correction; a band the correction splits off (an LO
    // band) jumps there, its node's value (the analytic part's) outside
    std::vector<std::size_t> order;
    double scale = 0.0;
    for (std::size_t i = 0; i < limits.size(); ++i) {
        const GammaLimits& l = limits[i];
        const double tol =
            1e-3 *
            std::max({std::abs(l.lo), std::abs(l.hi), l.hi - l.lo});
        if (at_gamma[i] >= l.lo - tol && at_gamma[i] <= l.hi + tol)
            order.push_back(i);
        scale = std::max(scale, std::abs(at_gamma[i]));
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) {
                  return at_gamma[a] < at_gamma[b];
              });
    // among them, three or more with the same value at the node (to 1e-6
    // of the largest): a degeneracy
    std::vector<std::vector<std::size_t>> out;
    std::vector<std::size_t> group;
    auto close = [&] {
        if (group.size() >= 3) {
            std::sort(group.begin(), group.end());
            out.push_back(group);
        }
        group.clear();
    };
    for (std::size_t i : order) {
        if (!group.empty() &&
            at_gamma[i] - at_gamma[group.front()] > 1e-6 * scale)
            close();
        group.push_back(i);
    }
    close();
    return out;
}

std::string crowded_warning(const std::vector<Index>& bands)
{
    return fmt::format(
        "nonanalytic_at_gamma: bands {} are degenerate at Gamma (more "
        "than two), with kinks that neither their own fits nor a "
        "pair's "
        "block follow; they go through the patches near Gamma instead",
        fmt::join(bands, ", "));
}

double pair_gain(const PairModelOf<HybridModel<3>>& pair,
                 const HybridModel<3>& lower,
                 const HybridModel<3>& upper)
{
    return pair_gain_of<3>(pair, lower, upper);
}

double pair_gain(const PairModelOf<HybridModel<2>>& pair,
                 const HybridModel<2>& lower,
                 const HybridModel<2>& upper)
{
    return pair_gain_of<2>(pair, lower, upper);
}

// --- three dimensions ------------------------------------------------

HybridModel<3> band_model(const BandGrid& bands, Index band,
                          const std::array<Index, 3>& gamma)
{
    const GridShape& s = bands.shape();
    const double h[3] = {s.spacing(0), s.spacing(1), s.spacing(2)};
    HybridModel<3> model;
    model.band = band;
    fit_hybrid<3>(model, [&](const std::array<int, 3>& off, double& W,
                             double* g) {
        const Index i = s.wrap(gamma[0] + off[0], 0),
                    j = s.wrap(gamma[1] + off[1], 1),
                    k = s.wrap(gamma[2] + off[2], 2);
        W = bands.value(band, i, j, k);
        for (int a = 0; a < 3; ++a)
            g[a] = bands.gradient(band, i, j, k, a) * h[a];
    });
    return model;
}

ModelIntegral integrate(const HybridModel<3>& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads)
{
    return integrate_model<HybridModel<3>, 3>(model, energies,
                                              want_re_g, num_threads);
}

ModelVelocity integrate_velocity(const HybridModel<3>& model,
                                 const std::vector<double>& energies,
                                 int num_threads)
{
    return velocity_model<HybridModel<3>, 3>(model, energies,
                                             num_threads);
}

namespace
{

// A pair of a three-dimensional grid, offsets from Gamma.
struct PairAccess3D
{
    const BandGrid& bands;
    blocks::BlockSource<2> src;
    std::array<Index, 3> gamma;
    Index band;

    std::array<Index, 3> node(const std::array<int, 3>& o) const
    {
        const GridShape& s = bands.shape();
        return {s.wrap(gamma[0] + o[0], 0), s.wrap(gamma[1] + o[1], 1),
                s.wrap(gamma[2] + o[2], 2)};
    }
    blocks::Vectors<2> vectors(const std::array<int, 3>& o) const
    {
        const auto [i, j, k] = node(o);
        return src.vectors(i, j, k);
    }
    blocks::Values<2> values(const std::array<int, 3>& o) const
    {
        const auto [i, j, k] = node(o);
        return src.values(i, j, k);
    }
    blocks::Small<2> velocity(const std::array<int, 3>& o,
                              int axis) const
    {
        const auto [i, j, k] = node(o);
        return src.velocity(i, j, k, axis);
    }
    double spacing(int axis) const
    {
        return bands.shape().spacing(axis);
    }
    void trace(const std::array<int, 3>& o, double& S, double* g) const
    {
        const auto [i, j, k] = node(o);
        S = bands.value(band, i, j, k) + bands.value(band + 1, i, j, k);
        for (int a = 0; a < 3; ++a)
            g[a] = (bands.gradient(band, i, j, k, a) +
                    bands.gradient(band + 1, i, j, k, a)) *
                   spacing(a);
    }
};

} // namespace

ProjectedWeights<3> projected_weights(
    const HybridModel<3>& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 3>>& theta, bool want_pv,
    int num_threads)
{
    return projected_weights_of(model, energies, theta, want_pv,
                                num_threads);
}

PairModelOf<HybridModel<3>> pair_model(
    const BandGrid& bands, const blocks::BlockInput& in, Index band,
    const std::array<Index, 3>& gamma,
    const blocks::GradientOptions& options)
{
    if (options.from_velocities && !in.velocities)
        throw InvalidInput(
            "gradients from velocity matrices need velocity matrices");
    return fit_pair<HybridModel<3>>(
        PairAccess3D{bands, blocks::BlockSource<2>(in, band), gamma,
                     band},
        band, options);
}

ModelIntegral integrate(const PairModelOf<HybridModel<3>>& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads)
{
    return integrate_model<PairModelOf<HybridModel<3>>, 3>(
        model, energies, want_re_g, num_threads);
}

ModelVelocity integrate_velocity(
    const PairModelOf<HybridModel<3>>& model,
    const std::vector<double>& energies, int num_threads)
{
    return velocity_model<PairModelOf<HybridModel<3>>, 3>(
        model, energies, num_threads);
}

ProjectedWeights<3> projected_weights(
    const PairModelOf<HybridModel<3>>& model,
    const std::vector<double>& energies,
    const std::vector<std::array<double, 3>>& theta, bool want_pv,
    int num_threads)
{
    return projected_weights_of(model, energies, theta, want_pv,
                                num_threads);
}

// --- two dimensions --------------------------------------------------

HybridModel<2> band_model(const BandGrid2D& bands, Index band,
                          const std::array<Index, 2>& gamma)
{
    const Index na = bands.n_a(), nbb = bands.n_b();
    const double h[2] = {1.0 / double(na), 1.0 / double(nbb)};
    auto wrap = [](Index i, Index n) { return ((i % n) + n) % n; };
    HybridModel<2> model;
    model.band = band;
    fit_hybrid<2>(model, [&](const std::array<int, 2>& off, double& W,
                             double* g) {
        const Index i = wrap(gamma[0] + off[0], na),
                    j = wrap(gamma[1] + off[1], nbb);
        W = bands.value(band, i, j);
        for (int a = 0; a < 2; ++a)
            g[a] = bands.gradient(band, i, j, a) * h[a];
    });
    return model;
}

ModelIntegral integrate(const HybridModel<2>& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads)
{
    return integrate_model<HybridModel<2>, 2>(model, energies,
                                              want_re_g, num_threads);
}

ModelVelocity integrate_velocity(const HybridModel<2>& model,
                                 const std::vector<double>& energies,
                                 int num_threads)
{
    return velocity_model<HybridModel<2>, 2>(model, energies,
                                             num_threads);
}

namespace
{

// A pair of a two-dimensional grid, offsets from Gamma.
struct PairAccess2D
{
    const PhononGrid2D& grid;
    std::array<Index, 2> gamma;
    Index band;

    std::array<Index, 2> node(const std::array<int, 2>& o) const
    {
        const Index na = grid.bands.n_a(), nb = grid.bands.n_b();
        return {((gamma[0] + o[0]) % na + na) % na,
                ((gamma[1] + o[1]) % nb + nb) % nb};
    }
    blocks::Vectors<2> vectors(const std::array<int, 2>& o) const
    {
        const auto [i, j] = node(o);
        const Index n = grid.bands.n_bands();
        blocks::Vectors<2> out(n, 2);
        for (Index a = 0; a < n; ++a)
            for (int c = 0; c < 2; ++c)
                out(a, c) = (*grid.eigenvectors)(i, j, a, band + c);
        return out;
    }
    blocks::Values<2> values(const std::array<int, 2>& o) const
    {
        const auto [i, j] = node(o);
        blocks::Values<2> out;
        for (int c = 0; c < 2; ++c)
            out[c] = grid.bands.value(band + c, i, j);
        return out;
    }
    blocks::Small<2> velocity(const std::array<int, 2>& o,
                              int axis) const
    {
        const auto [i, j] = node(o);
        blocks::Small<2> V;
        for (int r = 0; r < 2; ++r)
            for (int s = 0; s < 2; ++s)
                V(r, s) =
                    (*grid.velocities)(i, j, axis, band + r, band + s);
        return V;
    }
    double spacing(int axis) const
    {
        return 1.0 /
               double(axis == 0 ? grid.bands.n_a() : grid.bands.n_b());
    }
    void trace(const std::array<int, 2>& o, double& S, double* g) const
    {
        const auto [i, j] = node(o);
        S = grid.bands.value(band, i, j) +
            grid.bands.value(band + 1, i, j);
        for (int a = 0; a < 2; ++a)
            g[a] = (grid.bands.gradient(band, i, j, a) +
                    grid.bands.gradient(band + 1, i, j, a)) *
                   spacing(a);
    }
};

} // namespace

ProjectedWeights<2> projected_weights(
    const HybridModel<2>& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 2>>& theta, bool want_pv,
    int num_threads)
{
    return projected_weights_of(model, energies, theta, want_pv,
                                num_threads);
}

PairModelOf<HybridModel<2>> pair_model(
    const PhononGrid2D& grid, Index band,
    const std::array<Index, 2>& gamma,
    const blocks::GradientOptions& options)
{
    if (!grid.eigenvectors)
        throw InvalidInput("a pair's model needs the eigenvectors");
    if (options.from_velocities && !grid.velocities)
        throw InvalidInput(
            "gradients from velocity matrices need velocity matrices");
    return fit_pair<HybridModel<2>>(PairAccess2D{grid, gamma, band},
                                    band, options);
}

ModelIntegral integrate(const PairModelOf<HybridModel<2>>& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads)
{
    return integrate_model<PairModelOf<HybridModel<2>>, 2>(
        model, energies, want_re_g, num_threads);
}

ModelVelocity integrate_velocity(
    const PairModelOf<HybridModel<2>>& model,
    const std::vector<double>& energies, int num_threads)
{
    return velocity_model<PairModelOf<HybridModel<2>>, 2>(
        model, energies, num_threads);
}

ProjectedWeights<2> projected_weights(
    const PairModelOf<HybridModel<2>>& model,
    const std::vector<double>& energies,
    const std::vector<std::array<double, 2>>& theta, bool want_pv,
    int num_threads)
{
    return projected_weights_of(model, energies, theta, want_pv,
                                num_threads);
}

// --- one dimension ---------------------------------------------------

namespace
{

// The segment holding x (clamped to the box), its lowest node x0.
int segment_of(double x, double& x0)
{
    constexpr int B = BandModel1D::BOX;
    int s = static_cast<int>(std::floor(x));
    s = std::min(std::max(s, -B), B - 1);
    x0 = s;
    return s + B;
}

} // namespace

double BandModel1D::value(double x) const
{
    double x0;
    const auto& c = segments[segment_of(x, x0)];
    const double t = x - x0;
    return c[0] + t * (c[1] + t * (c[2] + t * c[3]));
}

double BandModel1D::derivative(double x) const
{
    double x0;
    const auto& c = segments[segment_of(x, x0)];
    const double t = x - x0;
    return c[1] + t * (2.0 * c[2] + 3.0 * t * c[3]);
}

BandModel1D band_model(const BandGrid1D& bands, Index band, Index gamma)
{
    constexpr int F = BandModel1D::FIT_BOX, B = BandModel1D::BOX;
    constexpr int N_ANA = BandModel1D::ANALYTIC / 2 + 1;
    const Index n = bands.n_nodes();
    const double h = 1.0 / double(n);
    BandModel1D model;
    model.band = band;
    // columns: x^0, x^2, .., x^ANALYTIC, then |x| and |x|^3; rows per node
    // its value and x times its derivative
    Eigen::MatrixXd A(4 * F, N_ANA + 2);
    Eigen::VectorXd y(4 * F);
    double W[2 * F + 1], G[2 * F + 1], scale = 0.0;
    int row = 0;
    for (int k = -F; k <= F; ++k) {
        if (k == 0)
            continue;
        const Index i = ((gamma + k) % n + n) % n;
        W[k + F] = bands.value(band, i);
        G[k + F] = bands.gradient(band, i) * h;
        scale = std::max(scale, std::abs(W[k + F]));
        const double x = k, r = std::abs(x);
        for (int p = 0; p < N_ANA; ++p) {
            A(row, p) = power(x, 2 * p);
            A(row + 1, p) = 2 * p * power(x, 2 * p);
        }
        A(row, N_ANA) = r;
        A(row + 1, N_ANA) = r;
        A(row, N_ANA + 1) = r * r * r;
        A(row + 1, N_ANA + 1) = 3.0 * r * r * r;
        y[row] = W[k + F];
        y[row + 1] = x * G[k + F];
        row += 2;
    }
    const Eigen::VectorXd c = A.colPivHouseholderQr().solve(y);
    model.residual =
        std::sqrt((A * c - y).squaredNorm() / double(y.size())) /
        std::max(scale, std::numeric_limits<double>::min());
    model.na = {c[N_ANA], c[N_ANA + 1]};
    model.data_lo = model.data_hi = W[0];
    for (int k = -F; k <= F; ++k)
        if (k != 0) {
            model.data_lo = std::min(model.data_lo, W[k + F]);
            model.data_hi = std::max(model.data_hi, W[k + F]);
        }
    const double a1 = c[N_ANA], a3 = c[N_ANA + 1];
    // the residual at the box's nodes; at Gamma the fit's value
    double R[2 * B + 1], dR[2 * B + 1];
    for (int k = -B; k <= B; ++k) {
        if (k == 0) {
            R[B] = c[0];
            dR[B] = 0.0;
            continue;
        }
        const double x = k, r = std::abs(x), s = x > 0 ? 1.0 : -1.0;
        R[k + B] = W[k + F] - (a1 * r + a3 * r * r * r);
        dR[k + B] = G[k + F] - s * (a1 + 3.0 * a3 * r * r);
    }
    for (int s = 0; s < 2 * B; ++s) {
        const double x0 = s - B;
        double H[4];
        segment_1d::hermite(R[s], R[s + 1], dR[s], dR[s + 1], H);
        // M on the segment: sgn (a1 x + a3 x^3), x = x0 + t
        const double sg = x0 >= 0.0 ? 1.0 : -1.0;
        const double m[4] = {sg * (a1 * x0 + a3 * x0 * x0 * x0),
                             sg * (a1 + 3.0 * a3 * x0 * x0),
                             sg * 3.0 * a3 * x0, sg * a3};
        for (int p = 0; p < 4; ++p)
            model.segments[s][p] = H[p] + m[p];
        // the segment starts exactly at its node's value (but Gamma's,
        // the fit's), as the plain segments do: an energy equal to it
        // then crosses at t = 0 exactly, in this segment alone
        if (x0 != 0.0)
            model.segments[s][0] = W[s - B + F];
    }
    return model;
}

ModelIntegral integrate(const BandModel1D& model,
                        const std::vector<double>& energies,
                        bool want_re_g)
{
    // segment by segment, a cubic in t = x - x0 over [0, 1], with the
    // plain segments' integrals (each node's crossing in one segment
    // alone)
    ModelIntegral out;
    const std::size_t n_e = energies.size();
    out.N.assign(n_e, 0.0);
    out.dos.assign(n_e, 0.0);
    out.re_g.assign(n_e, 0.0);
    const int n_seg = static_cast<int>(model.segments.size());
    for (int s = 0; s < n_seg; ++s) {
        const auto& seg = model.segments[s];
        const double* A = seg.data();
        cubic_line::FarLine far(A, 0.0, 1.0);
        for (std::size_t e = 0; e < n_e; ++e) {
            double sn, sg, sr;
            segment_1d::integrals(A, energies[e], want_re_g, far, sn,
                                  sg, sr);
            out.N[e] += sn;
            out.dos[e] += sg;
            out.re_g[e] += sr;
        }
        ++out.n_rays;
    }
    return out;
}

ModelVelocity integrate_velocity(const BandModel1D& model,
                                 const std::vector<double>& energies)
{
    const std::size_t n_e = energies.size();
    ModelVelocity out;
    out.tensor.assign(n_e, 0.0);
    out.dos.assign(n_e, 0.0);
    // the crossings as the scalar path takes them

    const int n_seg = static_cast<int>(model.segments.size());
    for (int s = 0; s < n_seg; ++s) {
        const auto& seg = model.segments[s];
        const double* a = seg.data();
        for (std::size_t e = 0; e < n_e; ++e) {
            std::complex<double> z[3];
            double x[3];
            const int nz = segment_1d::roots(a, energies[e], z);
            const int nx = segment_1d::crossings(z, nz, x);
            for (int r = 0; r < nx; ++r) {
                const double t = x[r];
                const double g =
                    a[1] + t * (2.0 * a[2] + 3.0 * t * a[3]);
                if (g == 0.0)
                    continue;
                const double wd = 1.0 / std::abs(g);
                out.tensor[e] += wd * g * g;
                out.dos[e] += wd;
            }
        }
    }
    return out;
}

ProjectedWeights<1> projected_weights(
    const BandModel1D& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 1>>& theta, bool want_pv)
{
    constexpr int KN = NUM_RADIAL + 1;
    const int m = BandModel1D::FIT_BOX;
    const double B = BandModel1D::BOX;
    const Index n_e = energies.size(), n_R = theta.size();
    ProjectedWeights<1> out;
    for (int k = -m; k <= m; ++k)
        if (k)
            out.nodes.push_back({k});
    const Index n_nodes = out.nodes.size();
    // per side, the least-squares fit of c_0 + c_1 |x| to the nodes 1 .. m
    Eigen::MatrixXd A(m, KN);
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < KN; ++k)
            A(i, k) = power(double(i + 1), k);
    const Eigen::MatrixXd L =
        A.colPivHouseholderQr().solve(Eigen::MatrixXd::Identity(m, m));
    out.delta.assign(n_R * n_nodes * n_e, 0.0);
    if (want_pv)
        out.pv.assign(out.delta.size(), 0.0);
    // segment by segment (x = x0 + t): the numerators |x|^k = (sgn (x0 +
    // t))^k, the side's sign sgn
    const int n_seg = 2 * BandModel1D::BOX;
    for (int s = 0; s < n_seg; ++s) {
        const double x0 = s - B;
        const int side = x0 >= 0.0 ? 0 : 1;
        const double sgn = side == 0 ? 1.0 : -1.0;
        rational::PolyNumerators<KN, NUM_RADIAL> num{};
        {
            double rk[NUM_RADIAL + 1] = {1.0};
            for (int k = 0; k < KN; ++k) {
                if (k > 0) {
                    for (int e = k; e >= 1; --e)
                        rk[e] = rk[e] * sgn * x0 + rk[e - 1] * sgn;
                    rk[0] *= sgn * x0;
                }
                for (int e = 0; e <= k; ++e)
                    num.c[k][e] = rk[e];
            }
        }
        const std::array<double, 4> a = model.segments[s];
        for (Index e = 0; e < n_e; ++e) {
            double P[4];
            const rational::Poles<3> poles = ray_poles(
                a, energies[e], P, want_pv, rational::Ends::half_open);
            if (!want_pv && poles.n_cross == 0)
                continue;
            std::optional<rational::PartialFractions<3, KN>> pf;
            if (want_pv)
                pf.emplace(poles, num);
            for (Index r = 0; r < n_R; ++r) {
                const PhaseLine line(0.0, 1.0, theta[r][0]);
                const std::complex<double> shift = std::exp(
                    std::complex<double>(0.0, theta[r][0] * x0));
                std::complex<double> d[KN] = {}, p[KN] = {};
                rational::delta<3, KN>(
                    poles, line, num, [](double) { return 1.0; }, d);
                if (pf)
                    pf->pv(line, p);
                // the side's nodes: offsets sgn * (i + 1)
                for (int i = 0; i < m; ++i) {
                    const Index node =
                        side == 0 ? Index(m + i) : Index(m - 1 - i);
                    std::complex<double> wd = 0.0, wp = 0.0;
                    for (int k = 0; k < KN; ++k) {
                        wd += L(k, i) * d[k];
                        wp += L(k, i) * p[k];
                    }
                    const Index idx = (r * n_nodes + node) * n_e + e;
                    out.delta[idx] += shift * wd;
                    if (want_pv)
                        out.pv[idx] += shift * wp;
                }
            }
        }
    }
    return out;
}

} // namespace tres_serols::polar
