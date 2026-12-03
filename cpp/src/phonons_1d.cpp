#include "tres_serols/phonons_1d.hpp"

#include "acoustic_at_gamma.hpp"
#include "cubic_line.hpp"
#include "flexural.hpp"
#include "lowdim_projected.hpp"
#include "phase_line.hpp"
#include "phase_moments.hpp"
#include "polar_gamma.hpp"
#include "poly_roots.hpp"
#include "segment_1d.hpp"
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
#include <memory>
#include <set>
#include <vector>

using boost::math::double_constants::pi;
using boost::math::double_constants::two_pi;

namespace tres_serols
{

namespace
{

using acoustic_at_gamma::gamma_node;

constexpr int K = 4; // the model's terms, u^2 ... u^8
using Coefficients = std::array<double, K>;

// The model's value, W(u) = sum_k a_k u^(2k), and derivative (also at
// complex u, for the partial fractions).
template<class T> T model(const Coefficients& a, T u)
{
    const T s = u * u;
    T out = 0.0;
    for (int k = K - 1; k >= 0; --k)
        out = s * (a[k] + out);
    return out;
}
template<class T> T model_derivative(const Coefficients& a, T u)
{
    const T s = u * u;
    T out = 0.0;
    for (int k = K - 1; k >= 0; --k)
        out = 2.0 * (k + 1) * a[k] + s * out;
    return u * out;
}

// Rows of u^(2k) and of h d/du u^(2k), k = 1 ... K.
Eigen::RowVectorXd value_row(double u)
{
    Eigen::RowVectorXd r(K);
    for (int k = 0; k < K; ++k)
        r[k] = std::pow(u, 2 * (k + 1));
    return r;
}
Eigen::RowVectorXd derivative_row(double u, double h)
{
    Eigen::RowVectorXd r(K);
    for (int k = 0; k < K; ++k)
        r[k] = h * 2.0 * (k + 1) * std::pow(u, 2 * k + 1);
    return r;
}

// Fit band b's model on the window of m segments on each side of the
// node i0: exact (value and derivative) at the window's edge; at the nodes
// inside, values and derivatives (times the spacing) exactly for m = 2 and
// by least squares beyond (for m = 1, only a1 and a2); the data
// symmetrized over +-u (each branch is even). A flexural band has a1 = 0
// (for m = 1, only a2 and a3; for m = 2, least squares too).
AcousticModel1D fit_model(const BandGrid1D& bands, Index b, Index i0,
                          Index m, bool flexural)
{
    const Index n = bands.n_nodes();
    const double h = 1.0 / double(n);
    auto w = [&](Index i) {
        return 0.5 * (bands.value(b, (i0 + i) % n) +
                      bands.value(b, ((i0 - i) % n + n) % n));
    };
    auto d = [&](Index i) {
        return 0.5 * (bands.gradient(b, (i0 + i) % n) -
                      bands.gradient(b, ((i0 - i) % n + n) % n));
    };
    AcousticModel1D out;
    out.band = b;
    const double um = double(m) * h;
    out.u_max = um;
    out.flexural = flexural;
    // the unknowns: a_first ... a_K
    const int first = flexural ? 1 : 0, J = K - first;
    // the edge's two conditions (the derivative's row times h)
    Eigen::MatrixXd Cm(2, J);
    Cm.row(0) = value_row(um).tail(J);
    Cm.row(1) = derivative_row(um, h).tail(J);
    const Eigen::Vector2d cm(w(m), h * d(m));
    Eigen::VectorXd a = Eigen::VectorXd::Zero(K);
    if (m == 1)
        a.segment<2>(first) = Cm.leftCols<2>().fullPivLu().solve(cm);
    else {
        // a = ap + Z t over the edge conditions' null space Z, t by least
        // squares at the inner nodes
        const Eigen::VectorXd ap =
            Cm.completeOrthogonalDecomposition().solve(cm);
        const Eigen::MatrixXd Z = Cm.fullPivLu().kernel();
        Eigen::MatrixXd R(2 * (m - 1), J);
        Eigen::VectorXd y(2 * (m - 1));
        for (Index i = 1; i < m; ++i) {
            const double u = double(i) * h;
            R.row(2 * (i - 1)) = value_row(u).tail(J);
            R.row(2 * (i - 1) + 1) = derivative_row(u, h).tail(J);
            y[2 * (i - 1)] = w(i);
            y[2 * (i - 1) + 1] = h * d(i);
        }
        const Eigen::VectorXd t =
            (R * Z).completeOrthogonalDecomposition().solve(y - R * ap);
        a.tail(J) = ap + Z * t;
    }
    for (int k = 0; k < K; ++k)
        out.a[k] = a[k];
    double sum = 0.0;
    for (Index i = 1; i < m; ++i) {
        const double r = model(out.a, double(i) * h) - w(i);
        sum += r * r;
    }
    out.misfit = m > 1
                     ? std::sqrt(sum / double(m - 1)) /
                           std::max(std::abs(w(m)),
                                    std::numeric_limits<double>::min())
                     : 0.0;
    return out;
}

// The model's N, g and PV int du / (W - model) over u in [0, u_max], from
// the roots of model(u) - W (a polynomial of degree <= 2 K in u); with `t`,
// also int (dW/du)^2 delta(W - model) du (|dW/du| at each crossing).
void model_integrals(const AcousticModel1D& mo, double W,
                     bool want_re_g, double& n, double& g, double& re,
                     double* t = nullptr)
{
    n = g = re = 0.0;
    if (t)
        *t = 0.0;
    if (W == 0.0) {
        // the branch's bottom, a multiple root at Gamma: no states below,
        // and PV int du / (0 - W(u)) diverges (to -infinity) in one
        // dimension
        if (want_re_g)
            re = -std::numeric_limits<double>::infinity();
        return;
    }
    double c[2 * K + 1] = {};
    c[0] = -W;
    for (int k = 0; k < K; ++k)
        c[2 * (k + 1)] = mo.a[k];
    std::complex<double> z[2 * K];
    const int nz = poly_roots(c, 2 * K, z);
    if (nz == 0) // a flat zero model: W constant 0
        return;
    double x[2 * K];
    int nx = 0;
    for (int k = 0; k < nz; ++k)
        if (std::abs(z[k].imag()) < 1e-9 * mo.u_max &&
            z[k].real() > 0.0 && z[k].real() < mo.u_max)
            x[nx++] = z[k].real();
    std::sort(x, x + nx);
    // below W at u = 0 iff W > model(0) = 0
    bool below = W > 0.0;
    double start = 0.0;
    for (int k = 0; k < nx; ++k) {
        if (below)
            n += x[k] - start;
        start = x[k];
        below = !below;
        const double dd = std::abs(model_derivative(mo.a, x[k]));
        if (dd > 0.0) {
            g += 1.0 / dd;
            if (t)
                *t += dd;
        }
    }
    if (below)
        n += mo.u_max - start;
    if (!want_re_g)
        return;
    // 1 / (W - model) = -1 / (model - W) = -sum_k 1 / (P'(z_k) (u - z_k))
    std::complex<double> sum = 0.0;
    for (int k = 0; k < nz; ++k)
        sum += cubic_line::clog(z[k], 0.0, mo.u_max) /
               model_derivative<std::complex<double>>(mo.a, z[k]);
    re = -std::real(sum);
}

struct Plan1D
{
    Index gamma = -1;
    Index radius = 0;
    std::vector<Index> acoustic; // W = 0 at Gamma
    std::vector<AcousticModel1D> models;
    std::vector<std::uint8_t>
        mask; // (n_bands, N): segments to integrate
    std::vector<std::string> warnings;
    std::vector<std::string> notes;
    // the projected paths' numerators of the acoustic bands next to Gamma
    // (anchor_1d): their window (0: none), the closest frames' Q at its
    // nodes gamma - m ... gamma + m, and per side (0: +u, 1: -u) and
    // acoustic band the coefficients of its projector in the frame, a
    // polynomial in u / h
    Index anchor_window = 0;
    std::vector<Eigen::MatrixXcd> anchor_frames;
    std::vector<std::vector<Eigen::MatrixXcd>> anchor_projector[2];
    // with options.nonanalytic_at_gamma, the bands treated (every band
    // but the acoustic ones) and their models over the segments
    // within polar::BandModel1D::BOX steps of Gamma
    std::vector<Index> treated;
    std::vector<polar::BandModel1D> polar;
};

Plan1D plan_gamma(const PhononGrid1D& grid,
                  const PhononOptions& options)
{
    const BandGrid1D& bands = grid.bands;
    const Index nb = bands.n_bands(), n = bands.n_nodes();
    Plan1D p;
    p.mask.assign(nb * n, 1);
    flexural::check_options(options, nb);
    p.gamma = gamma_node(n, grid.offset);
    if (p.gamma < 0) {
        if (options.gamma_acoustic_radius)
            p.warnings.push_back(
                "Gamma is not a node of the grid: no acoustic model");
        return p;
    }
    double scale = 0.0;
    for (Index b = 0; b < nb; ++b)
        for (Index i = 0; i < n; ++i)
            scale = std::max(scale, std::abs(bands.value(b, i)));
    const double tol = 1e-6 * scale;
    std::vector<Index>& acoustic = p.acoustic;
    for (Index b = 0; b < nb; ++b)
        if (std::abs(bands.value(b, p.gamma)) <= tol)
            acoustic.push_back(b);
    const double h = 1.0 / double(n);
    // imaginary acoustic frequencies near Gamma in the data itself
    for (Index b : acoustic)
        for (Index i = 1; i <= std::min<Index>(3, n / 2); ++i)
            for (Index j :
                 {(p.gamma + i) % n, (p.gamma - i % n + n) % n})
                if (bands.value(b, j) < -tol) {
                    p.warnings.push_back(fmt::format(
                        "band {} is negative (imaginary frequencies) "
                        "next "
                        "to Gamma: the force constants likely break "
                        "rotational invariance (the Born-Huang sum "
                        "rules "
                        "and Huang invariances); correct them before "
                        "integrating",
                        b));
                    i = n; // one warning per band
                    break;
                }
    if (!options.gamma_acoustic_radius) {
        // the plain segments next to Gamma: negative somewhere?
        for (Index b : acoustic)
            for (Index i : {p.gamma, (p.gamma + n - 1) % n}) {
                const Index j = (i + 1) % n;
                double A[4];
                segment_1d::hermite(bands.value(b, i),
                                    bands.value(b, j),
                                    h * bands.gradient(b, i),
                                    h * bands.gradient(b, j), A);
                // relative to the segment's own scale (through a u^4
                // branch the cubic dips to -1/27 of W at the next node)
                const double seg = std::max(
                    std::abs(A[0]), std::abs(bands.value(b, j)));
                const double seg_tol = 1e-3 * seg + 1e-12 * scale;
                const auto r = line::bernstein_range01(A, 3);
                if (r[0] < -seg_tol) {
                    double lo = 0.0;
                    for (int s = 0; s <= 64; ++s)
                        lo = std::min(lo,
                                      line::eval_real(A, 3, s / 64.0));
                    if (lo < -seg_tol) {
                        p.warnings.push_back(fmt::format(
                            "band {}'s cubic segments next to Gamma go "
                            "negative (a branch like q^4, which no "
                            "cubic "
                            "can follow): set gamma_acoustic_radius",
                            b));
                        break;
                    }
                }
            }
        return p;
    }
    const Index m = *options.gamma_acoustic_radius;
    if (m < 1 || 2 * m >= n)
        throw InvalidInput(fmt::format(
            "gamma_acoustic_radius must be between 1 and {}",
            (n - 1) / 2));
    p.radius = m;
    // each acoustic band's order at Gamma from the nodes +-1: u W' / W is 2
    // for a branch like u^2 and 4 for one like u^4 (Euler)
    std::vector<double> order;
    for (Index b : acoustic) {
        double sum = 0.0;
        int count = 0;
        for (Index i : {Index(1), Index(-1)}) {
            const Index j = ((p.gamma + i) % n + n) % n;
            const double w = bands.value(b, j);
            if (!(w > 0.0))
                continue;
            sum += double(i) * h * bands.gradient(b, j) / w;
            ++count;
        }
        order.push_back(count > 0 ? sum / count : 0.0);
    }
    const std::set<Index> flexural_set =
        flexural::resolve(options, acoustic, order);
    for (Index b : acoustic) {
        const bool flex = flexural_set.count(b) > 0;
        AcousticModel1D mo = fit_model(bands, b, p.gamma, m, flex);
        // the u^2 term as the data have it (a flexural band's model has
        // none)
        const AcousticModel1D free =
            flex ? fit_model(bands, b, p.gamma, m, false) : mo;
        if (free.a[0] < -1e-6 * std::abs(model(free.a, free.u_max)) /
                            (free.u_max * free.u_max))
            p.warnings.push_back(fmt::format(
                "band {}'s model has a negative u^2 term (a1 = "
                "{:.3g}): "
                "imaginary frequencies at small q, the signature of "
                "force "
                "constants that break rotational invariance",
                b, free.a[0]));
        for (int s = 1; s <= 64; ++s)
            if (model_derivative(mo.a, mo.u_max * s / 64.0) <= 0.0) {
                p.warnings.push_back(
                    fmt::format("band {}'s model is not monotonic "
                                "within the window: "
                                "reduce gamma_acoustic_radius",
                                b));
                break;
            }
        if (mo.misfit > 1e-2)
            p.warnings.push_back(
                fmt::format("band {}'s model misfits the nodes inside "
                            "the window by "
                            "{:.2g} (a band crossing?): reduce "
                            "gamma_acoustic_radius",
                            b, mo.misfit));
        for (Index i = -m; i < m; ++i)
            p.mask[b * n + ((p.gamma + i) % n + n) % n] = 0;
        p.models.push_back(mo);
    }
    // the models are 0 at Gamma: what the input held there
    if (!acoustic.empty()) {
        std::vector<double> W_gamma;
        for (Index b : acoustic)
            W_gamma.push_back(bands.value(b, p.gamma));
        p.notes.push_back(acoustic_at_gamma::note(acoustic, W_gamma));
        if (auto w = acoustic_at_gamma::warning(W_gamma, scale))
            p.warnings.push_back(std::move(*w));
    }
    return p;
}

// The acoustic treatment, then, with options.nonanalytic_at_gamma, every
// other band through its model over the segments next to Gamma.
Plan1D plan(const PhononGrid1D& grid, const PhononOptions& options,
            bool projected = false)
{
    Plan1D p = plan_gamma(grid, options);
    if (!options.nonanalytic_at_gamma)
        return p;
    const BandGrid1D& bands = grid.bands;
    const Index nb = bands.n_bands(), n = bands.n_nodes();
    const Index g = gamma_node(n, grid.offset);
    if (g < 0)
        throw InvalidInput(
            "nonanalytic_at_gamma needs Gamma as a node of the grid");
    if (n < 7)
        throw InvalidInput(
            "nonanalytic_at_gamma needs at least 7 nodes");
    // the acoustic bands (zero at Gamma, even and analytic there) stay
    // with their models or the segments, whose projected numerators are
    // anchored at Gamma
    std::vector<std::uint8_t> modeled(nb, 0);
    for (const AcousticModel1D& mo : p.models)
        modeled[mo.band] = 1;
    for (Index b : p.acoustic)
        modeled[b] = 1;
    const Index box = polar::BandModel1D::BOX;
    for (Index b = 0; b < nb; ++b) {
        if (modeled[b])
            continue;
        // a band whose model fails the range check goes through the
        // segments near Gamma
        polar::BandModel1D model = polar::band_model(bands, b, g);
        const polar::RangeCheck r = polar::check_range(model);
        if (!r.ok) {
            p.warnings.push_back(
                polar::range_warning(fmt::format("band {}", b), r));
            continue;
        }
        p.treated.push_back(b);
        p.polar.push_back(std::move(model));
        for (Index i = -box; i < box; ++i)
            p.mask[b * n + ((g + i) % n + n) % n] = 0;
    }
    return p;
}

// The projected numerators of the acoustic bands next to Gamma, as in the
// model boxes of two and three dimensions (anchored_fit.hpp). A band's
// numerator f_b(u) = e_b^H A e_b is Tr[Pi_b(u) A~(u)], with A~ = F^H A F
// in the acoustic frame F closest to Gamma's eigenvectors T (smooth through
// Gamma, A~(0) = T^H A T) and Pi_b the band's polarization projector in
// that frame (smooth on either side of Gamma, with a limit there that
// depends on the side when the acoustic bands are degenerate). An operator
// that annihilates Gamma's acoustic subspace (the rigid translations, under
// the acoustic sum rule) has A~(0) = 0, and its numerators grow like u^2;
// the bands' own node values, interpolated linearly or extrapolated to
// Gamma, leave an error of lower order, which dominates at low frequency.
// Within the window |u| <= m h (m = ANCHOR_WINDOW nodes), A~ is instead
// the polynomial through the window's nodes, Gamma's own value included,
// and Pi_b the polynomial through the side's nodes 1 ... m + 1; both are
// linear in A (block weights at the window's nodes, in their
// eigenvectors), and f_b(0+-) = Tr[Pi_b(0+-) A~(0)] vanishes for such
// operators. (The degrees: 2 m for A~, m for Pi_b, so that an even
// quadratic Pi_b is exact; their product within phase_moments::MAX_POWER.)
constexpr Index ANCHOR_WINDOW = 2;

void anchor_1d(const PhononGrid1D& grid, Plan1D& p)
{
    const Index n = grid.bands.n_nodes(), K = Index(p.acoustic.size());
    const Index m = ANCHOR_WINDOW,
                M = m + 1; // M: the projectors' nodes
    static_assert(3 * ANCHOR_WINDOW <= phase_moments::MAX_POWER);
    if (!grid.eigenvectors || p.gamma < 0 || K == 0 || 2 * M >= n)
        return;
    const auto& U = *grid.eigenvectors;
    auto acoustic_vectors = [&](Index node) {
        Eigen::MatrixXcd A(grid.bands.n_bands(), K);
        for (Index a = 0; a < A.rows(); ++a)
            for (Index k = 0; k < K; ++k)
                A(a, k) = U(node, a, p.acoustic[k]);
        return A;
    };
    const Eigen::MatrixXcd T = acoustic_vectors(p.gamma);
    // the closest frames F = U_A Q at the nodes gamma - M ... gamma + M
    std::vector<Eigen::MatrixXcd> Q(2 * M + 1);
    for (Index k = -M; k <= M; ++k) {
        const Index node = ((p.gamma + k) % n + n) % n;
        const Eigen::MatrixXcd overlap =
            acoustic_vectors(node).adjoint() * T;
        const Eigen::JacobiSVD<Eigen::MatrixXcd> svd(
            overlap, Eigen::ComputeFullU | Eigen::ComputeFullV);
        if (svd.singularValues().minCoeff() < 0.5) {
            p.warnings.push_back(fmt::format(
                "the acoustic bands' subspace turns too fast next to "
                "Gamma (a band crossing within {} nodes?): their "
                "projected numerators are not anchored at Gamma",
                M));
            return;
        }
        Q[k + M] = svd.matrixU() * svd.matrixV().adjoint();
    }
    // per side, band k's projector Pi(y) = sum_t P_t y^t (y = u / h) through
    // the side's nodes, from its coordinates in the frame, Q^H e_k
    for (int side = 0; side < 2; ++side) {
        const double s = side ? -1.0 : 1.0;
        p.anchor_projector[side].assign(
            K, std::vector<Eigen::MatrixXcd>(
                   M, Eigen::MatrixXcd::Zero(K, K)));
        for (Index j = 1; j <= M; ++j) {
            // the Lagrange basis polynomial of node y = s j
            std::vector<double> l(M, 0.0);
            l[0] = 1.0;
            Index deg = 0;
            for (Index i = 1; i <= M; ++i) {
                if (i == j)
                    continue;
                // times (y - s i) / (s (j - i))
                const double d = s * double(j - i);
                for (Index t = deg + 1; t >= 1; --t)
                    l[t] = (l[t - 1] - s * double(i) * l[t]) / d;
                l[0] = -s * double(i) * l[0] / d;
                ++deg;
            }
            const Eigen::MatrixXcd& Qj = Q[(side ? -j : j) + M];
            for (Index b = 0; b < K; ++b) {
                const Eigen::VectorXcd q = Qj.row(b).adjoint();
                for (Index t = 0; t < M; ++t)
                    p.anchor_projector[side][b][t] +=
                        l[t] * (q * q.adjoint());
            }
        }
    }
    // A~'s frames: the nodes gamma - m ... gamma + m
    p.anchor_frames.assign(Q.begin() + (M - m), Q.end() - (M - m));
    p.anchor_window = m;
}

// Per band, N, g and (with want_re_g) Re G at the energies W, unscaled.
void scan(const PhononGrid1D& grid, const Plan1D& p,
          const Eigen::VectorXd& W, const PhononOptions& options,
          bool want_re_g, BandArray& N, BandArray& g, BandArray& re)
{
    const BandGrid1D& bands = grid.bands;
    SpectraOptions so;
    so.num_threads = options.num_threads;
    const BandSegmentMask mask = BandSegmentMask::row_major(
        p.mask.data(), {bands.n_bands(), bands.n_nodes()});
    if (want_re_g) {
        const BandGreens s = band_greens(bands, W, so, &mask);
        re = s.re_g;
        g = -s.im_g / pi;
        N = BandArray::Zero(re.rows(), re.cols());
    }
    else {
        const BandDos s = band_dos(bands, W, so, &mask);
        N = s.N;
        g = s.dos;
        re = BandArray::Zero(N.rows(), N.cols());
    }
    if (!p.polar.empty()) {
        // the treated bands' models (in grid steps)
        const double h = 1.0 / double(bands.n_nodes());
        const std::vector<double> e(W.data(), W.data() + W.size());
        for (const polar::BandModel1D& mo : p.polar) {
            const polar::ModelIntegral r =
                polar::integrate(mo, e, want_re_g);
            for (Index w = 0; w < W.size(); ++w) {
                N(mo.band, w) += h * r.N[w];
                g(mo.band, w) += h * r.dos[w];
                re(mo.band, w) += h * r.re_g[w];
            }
        }
    }
    for (const AcousticModel1D& mo : p.models)
        for (Index w = 0; w < W.size(); ++w) {
            double n, gg, r;
            model_integrals(mo, W[w], want_re_g, n, gg, r);
            // both sides of Gamma
            N(mo.band, w) += 2.0 * n;
            g(mo.band, w) += 2.0 * gg;
            re(mo.band, w) += 2.0 * r;
        }
}

void check_grid(const PhononGrid1D& grid)
{
    const Index n = grid.bands.n_nodes(), nb = grid.bands.n_bands();
    if (grid.eigenvectors && (grid.eigenvectors->shape(0) != n ||
                              grid.eigenvectors->shape(1) != nb ||
                              grid.eigenvectors->shape(2) != nb))
        throw InvalidInput(
            "the eigenvectors must have shape (N, n_bands, n_bands)");
}

void fill_run(PhononRun1D& run, Plan1D& p, Index n_bands)
{
    for (Index b = 0; b < n_bands; ++b)
        run.channels.push_back({b});
    run.acoustic = p.models;
    run.warnings = std::move(p.warnings);
    run.notes = std::move(p.notes);
}

// --- the projected paths ---------------------------------------------

// The model on the segment from node gamma + k to gamma + k + 1, in its
// local x in [0, 1] (u - u_Gamma = (k + x) h): degree 8.
void model_on_segment(const AcousticModel1D& mo, Index k, double h,
                      double out[9])
{
    // y = (k + x) h, powers of y as polynomials in x
    double y[9] = {double(k) * h, h}, pw[9] = {1.0};
    int deg = 0;
    for (int e = 0; e <= 8; ++e)
        out[e] = 0.0;
    for (int j = 1; j <= 8; ++j) {
        double next[9] = {};
        for (int e = 0; e <= deg; ++e) {
            next[e] += pw[e] * y[0];
            next[e + 1] += pw[e] * y[1];
        }
        ++deg;
        std::copy(next, next + 9, pw);
        if (j % 2 == 0)
            for (int e = 0; e <= deg; ++e)
                out[e] += mo.a[j / 2 - 1] * pw[e];
    }
}

// The weights of one segment (local x in [0, 1], the band A(x) of degree
// `degree`) at energy W: into nodes i0 and i1 = i0 + 1, per R.
void add_segment(const double* A, int degree, double W,
                 const std::vector<PhaseLine>& lines,
                 const std::vector<std::complex<double>>& phase_i0,
                 double h, bool want_re_g, lowdim::NodeWeights& nw,
                 Index e, Index i0, Index i1, Index b)
{
    const phase_moments::Roots roots(A, degree, W);
    for (std::size_t r = 0; r < lines.size(); ++r) {
        phase_moments::Values d, v;
        phase_moments::moments(roots, lines[r], 1, want_re_g, d, v);
        const Index nb = nw.n_bands;
        for (int part = 0; part < (want_re_g ? 2 : 1); ++part) {
            const phase_moments::Values& m = part ? v : d;
            std::complex<double>* w = nw.band_at(part, e, Index(r));
            const std::complex<double> f = h * phase_i0[r];
            w[i0 * nb + b] += f * (m[0] - m[1]);
            w[i1 * nb + b] += f * m[1];
        }
    }
}

// The weights of the segment from node gamma + k to gamma + k + 1 of an
// acoustic band (index ib among p.acoustic) within the anchored window (see
// anchor_1d): the numerator Tr[Pi_b(y) A~(y)] (y = u / h from Gamma), A~
// the polynomial through the window's nodes y = -m ... m and Pi_b the
// side's, as block weights Q X Q^H at the window's nodes (Q their frames,
// the weights in their eigenvectors).
void add_anchored_segment(
    const double* A, int degree, double W,
    const std::vector<PhaseLine>& lines,
    const std::vector<std::complex<double>>& phase_i0, double h,
    bool want_re_g, lowdim::NodeWeights& nw, Index e, const Plan1D& p,
    Index k, Index ib, Index n)
{
    const Index m = p.anchor_window, K = nw.K();
    const int side = k < 0 ? 1 : 0;
    // A~'s Lagrange basis on the nodes y = -m ... m, as polynomials in the
    // segment's x (y = k + x)
    std::vector<std::array<double, phase_moments::MAX_POWER + 1>> basis(
        2 * m + 1);
    for (Index j = -m; j <= m; ++j) {
        auto& l = basis[j + m];
        l.fill(0.0);
        l[0] = 1.0;
        Index deg = 0;
        for (Index i = -m; i <= m; ++i) {
            if (i == j)
                continue;
            // times (x + k - i) / (j - i)
            const double a = double(k - i), d = double(j - i);
            for (Index t = deg + 1; t >= 1; --t)
                l[t] = (l[t - 1] + a * l[t]) / d;
            l[0] = a * l[0] / d;
            ++deg;
        }
    }
    // the projector in x: Pi(k + x) = sum_u R_u x^u
    const auto& P = p.anchor_projector[side][ib];
    const Index np = Index(P.size());
    std::vector<Eigen::MatrixXcd> R(np, Eigen::MatrixXcd::Zero(K, K));
    for (Index t = 0; t < np; ++t) {
        // (k + x)^t = sum_u binom(t, u) k^(t - u) x^u
        double binom = 1.0;
        for (Index u = 0; u <= t; ++u) {
            R[u] += binom * std::pow(double(k), double(t - u)) * P[t];
            binom = binom * double(t - u) / double(u + 1);
        }
    }
    const phase_moments::Roots roots(A, degree, W);
    for (std::size_t r = 0; r < lines.size(); ++r) {
        phase_moments::Values d, v;
        phase_moments::moments(roots, lines[r], int(2 * m + np - 1),
                               want_re_g, d, v);
        for (int part = 0; part < (want_re_g ? 2 : 1); ++part) {
            const phase_moments::Values& mom = part ? v : d;
            const std::complex<double> f = h * phase_i0[r];
            for (Index j = -m; j <= m; ++j) {
                Eigen::MatrixXcd X = Eigen::MatrixXcd::Zero(K, K);
                for (Index u = 0; u < np; ++u) {
                    std::complex<double> c = 0.0;
                    for (Index t = 0; t <= 2 * m; ++t)
                        c += basis[j + m][t] * mom[u + t];
                    X += c * R[u];
                }
                const Eigen::MatrixXcd& Q = p.anchor_frames[j + m];
                const Eigen::MatrixXcd Wt = f * (Q * X * Q.adjoint());
                std::complex<double>* blk =
                    nw.block_at(part, e, Index(r)) +
                    ((p.gamma + j) % n + n) % n * K * K;
                for (Index i1 = 0; i1 < K; ++i1)
                    for (Index i2 = 0; i2 < K; ++i2)
                        blk[i1 * K + i2] += Wt(i1, i2);
            }
        }
    }
}

lowdim::Fill<1> weights_1d(const PhononGrid1D& grid, const Plan1D& p,
                           const PhononOptions& options)
{
    return [&grid, &p,
            &options](const Eigen::VectorXd& W,
                      const std::vector<std::array<int, 1>>& Rs,
                      lowdim::NodeWeights& nw) {
        const BandGrid1D& bands = grid.bands;
        const Index n = bands.n_nodes(), nb = bands.n_bands();
        const double h = 1.0 / double(n);
        const bool want_re_g = nw.has(1);
        // per R: the phase along a segment, e^{2 pi i R h x}
        std::vector<PhaseLine> lines;
        for (const auto& R : Rs)
            lines.emplace_back(0.0, 1.0, 2.0 * pi * R[0] * h);
        // e^{2 pi i R u_i} per node and R
        std::vector<std::vector<std::complex<double>>> node_phase(
            n, std::vector<std::complex<double>>(Rs.size()));
        for (Index i = 0; i < n; ++i)
            for (std::size_t r = 0; r < Rs.size(); ++r)
                node_phase[i][r] =
                    std::polar(1.0, 2.0 * pi * Rs[r][0] *
                                        (grid.offset + double(i) * h));
        // the bands treated at Gamma: their weights at the fit's nodes for
        // the chunk, with the whole phase (Gamma at u = 0)
        std::vector<polar::ProjectedWeights<1>> polar_w;
        if (!p.polar.empty()) {
            std::vector<std::array<double, 1>> theta;
            for (const auto& R : Rs)
                theta.push_back({two_pi * R[0] * h});
            const std::vector<double> e(W.data(), W.data() + W.size());
            for (const polar::BandModel1D& mo : p.polar)
                polar_w.push_back(
                    polar::projected_weights(mo, e, theta, want_re_g));
        }
        // the anchored window's segments of the acoustic bands (anchor_1d;
        // not at W = 0, where the plain treatment applies)
        const Index window = p.anchor_window;
        if (window > 0)
            nw.set_block(p.acoustic);
        std::vector<std::uint8_t> windowed(nb * n, 0);
        for (Index ib = 0; window > 0 && ib < Index(p.acoustic.size());
             ++ib)
            for (Index k = -window; k < window; ++k)
                windowed[p.acoustic[ib] * n +
                         ((p.gamma + k) % n + n) % n] = 1;
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index e = 0; e < W.size(); ++e) {
            if (nw.progress && nw.progress->stopped())
                continue;
            const detail::ProgressStep step{nw.progress};
            const bool anchored = window > 0 && W[e] != 0.0;
            for (Index b = 0; b < nb; ++b)
                for (Index i = 0; i < n; ++i) {
                    if (!p.mask[b * n + i] ||
                        (anchored && windowed[b * n + i]))
                        continue;
                    const Index j = (i + 1) % n;
                    double A[4];
                    segment_1d::hermite(bands.value(b, i),
                                        bands.value(b, j),
                                        h * bands.gradient(b, i),
                                        h * bands.gradient(b, j), A);
                    add_segment(A, 3, W[e], lines, node_phase[i], h,
                                want_re_g, nw, e, i, j, b);
                }
            for (std::size_t k = 0; k < p.polar.size(); ++k) {
                const polar::ProjectedWeights<1>& pw = polar_w[k];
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
                                ((p.gamma + pw.nodes[m][0]) % n + n) %
                                n;
                            w[node * nb + b] +=
                                h * src[(Index(r) * n_nodes + m) *
                                            W.size() +
                                        e];
                        }
                    }
            }
            if (anchored) {
                for (Index ib = 0; ib < Index(p.acoustic.size());
                     ++ib) {
                    const Index b = p.acoustic[ib];
                    const AcousticModel1D* mo = nullptr;
                    for (const AcousticModel1D& x : p.models)
                        if (x.band == b)
                            mo = &x;
                    for (Index k = -window; k < window; ++k) {
                        const Index i = ((p.gamma + k) % n + n) % n,
                                    j = (i + 1) % n;
                        // the band: its model, or the cubic segment
                        double A[9];
                        int degree = 8;
                        if (mo && k >= -p.radius && k < p.radius)
                            model_on_segment(*mo, k, h, A);
                        else {
                            segment_1d::hermite(
                                bands.value(b, i), bands.value(b, j),
                                h * bands.gradient(b, i),
                                h * bands.gradient(b, j), A);
                            degree = 3;
                        }
                        add_anchored_segment(
                            A, degree, W[e], lines, node_phase[i], h,
                            want_re_g, nw, e, p, k, ib, n);
                    }
                }
                continue;
            }
            for (const AcousticModel1D& mo : p.models) {
                for (Index k = -p.radius; k < p.radius; ++k) {
                    const Index i = ((p.gamma + k) % n + n) % n,
                                j = (i + 1) % n;
                    if (W[e] == 0.0) {
                        // the bottom of the branch: PV diverges, at every
                        // node of the model's window but Gamma's (whose
                        // weight is spread onto +-1 and +-2 below; as in
                        // two dimensions)
                        if (want_re_g)
                            for (std::size_t r = 0; r < Rs.size(); ++r)
                                for (Index m : {i, j})
                                    if (m != p.gamma)
                                        nw.band_at(
                                            1, e,
                                            Index(
                                                r))[m * nb + mo.band] =
                                            std::numeric_limits<
                                                double>::quiet_NaN();
                        continue;
                    }
                    double A[9];
                    model_on_segment(mo, k, h, A);
                    add_segment(A, 8, W[e], lines, node_phase[i], h,
                                want_re_g, nw, e, i, j, mo.band);
                }
            }
            // the acoustic bands at Gamma: the node's value extrapolated
            // from +-1 and +-2 (an even function: (4 f1 - f2) / 3, f_k
            // the mean of the nodes +-k)
            if (p.gamma < 0)
                continue;
            auto at = [&](Index k) {
                return ((p.gamma + k) % n + n) % n;
            };
            for (int part = 0; part < (want_re_g ? 2 : 1); ++part)
                for (std::size_t r = 0; r < Rs.size(); ++r) {
                    std::complex<double>* w =
                        nw.band_at(part, e, Index(r));
                    for (Index b : p.acoustic) {
                        const std::complex<double> w0 =
                            w[p.gamma * nb + b];
                        w[p.gamma * nb + b] = 0.0;
                        if (n >= 5) {
                            for (Index k : {Index(1), Index(-1)})
                                w[at(k) * nb + b] += 2.0 / 3.0 * w0;
                            for (Index k : {Index(2), Index(-2)})
                                w[at(k) * nb + b] -= 1.0 / 6.0 * w0;
                        }
                        else
                            for (Index k : {Index(1), Index(-1)})
                                w[at(k) * nb + b] += 0.5 * w0;
                    }
                }
        }
    };
}

Eigen::MatrixXcd stacked_eigenvectors(const PhononGrid1D& grid)
{
    if (!grid.eigenvectors)
        throw InvalidInput(
            "projected quantities need the eigenvectors");
    const Index n = grid.bands.n_bands(),
                n_nodes = grid.bands.n_nodes();
    const auto& U = *grid.eigenvectors;
    Eigen::MatrixXcd out(n, n * n_nodes);
    for (Index m = 0; m < n_nodes; ++m)
        for (Index b = 0; b < n; ++b)
            for (Index a = 0; a < n; ++a)
                out(a, m * n + b) = U(m, a, b);
    return out;
}

// The bands' weights, averaged over the degenerate groups with
// PhononOptions::average_degenerate.
lowdim::Fill<1> projected_weights(const PhononGrid1D& grid,
                                  const Plan1D& p,
                                  const PhononOptions& options)
{
    std::shared_ptr<const detail::DegenerateGroups> groups;
    if (options.average_degenerate) {
        const BandGrid1D& bands = grid.bands;
        groups = std::make_shared<const detail::DegenerateGroups>(
            bands.n_nodes(), bands.n_bands(),
            options.degenerate_tolerance,
            [&](Index m, Index b) { return bands.value(b, m); });
        if (!groups->any())
            groups = nullptr;
    }
    return lowdim::averaging_degenerate<1>(weights_1d(grid, p, options),
                                           std::move(groups));
}

} // namespace

std::string PhononRun1D::summary() const
{
    std::string s = fmt::format("One-dimensional grid, {} bands\n",
                                channels.size());
    if (acoustic.empty())
        s += "  no acoustic model at Gamma\n";
    for (const AcousticModel1D& mo : acoustic)
        s += fmt::format(
            "  acoustic band {}{}: W(u) = {:.6g} u^2 + {:.6g} u^4 + "
            "{:.6g} u^6 "
            "+ {:.6g} u^8 for |u| <= {:.4g} (misfit {:.2g})\n",
            mo.band, mo.flexural ? " (flexural)" : "", mo.a[0], mo.a[1],
            mo.a[2], mo.a[3], mo.u_max, mo.misfit);
    for (const std::string& note : notes)
        s += "note: " + note + "\n";
    for (const std::string& w : warnings)
        s += "warning: " + w + "\n";
    return s;
}

PhononDos1D phonon_dos(const PhononGrid1D& grid,
                       const Eigen::Ref<const Eigen::VectorXd>& omega,
                       const PhononOptions& options)
{
    check_grid(grid);
    Plan1D p = plan(grid, options);
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    PhononDos1D out;
    out.omega = omega;
    BandArray re;
    scan(grid, p, W, options, false, out.N, out.dos, re);
    // g(omega) = 2 |omega| g_W(omega^2)
    for (Index w = 0; w < omega.size(); ++w)
        out.dos.col(w) *= 2.0 * std::abs(omega[w]);
    out.N *= options.volume_prefactor;
    out.dos *= options.volume_prefactor;
    fill_run(out, p, grid.bands.n_bands());
    return out;
}

PhononVelocityDos1D phonon_velocity_dos(
    const PhononGrid1D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const PhononOptions& options)
{
    check_grid(grid);
    Plan1D p = plan(grid, options);
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    const BandGrid1D& bands = grid.bands;
    SpectraOptions so;
    so.num_threads = options.num_threads;
    const BandSegmentMask mask = BandSegmentMask::row_major(
        p.mask.data(), {bands.n_bands(), bands.n_nodes()});
    const BandVelocityDos s = band_velocity_dos(bands, W, so, &mask);
    BandArray t = s.tensor[0], g = s.dos;
    if (!p.polar.empty()) {
        // grid steps to the reduced coordinate: d/du = N d/dx, du = dx / N
        const double nn = double(bands.n_nodes());
        const std::vector<double> e(W.data(), W.data() + W.size());
        for (const polar::BandModel1D& mo : p.polar) {
            const polar::ModelVelocity v =
                polar::integrate_velocity(mo, e);
            for (Index w = 0; w < W.size(); ++w) {
                g(mo.band, w) += v.dos[w] / nn;
                t(mo.band, w) += nn * v.tensor[w];
            }
        }
    }
    for (const AcousticModel1D& mo : p.models)
        for (Index w = 0; w < W.size(); ++w) {
            double n, gg, r, tt;
            model_integrals(mo, W[w], false, n, gg, r, &tt);
            // both sides of Gamma
            g(mo.band, w) += 2.0 * gg;
            t(mo.band, w) += 2.0 * tt;
        }
    PhononVelocityDos1D out;
    out.omega = omega;
    // M(omega) = M_W(omega^2) / (2 |omega|), g(omega) = 2 |omega| g_W
    for (Index e = 0; e < omega.size(); ++e) {
        const double a = std::abs(omega[e]);
        g.col(e) *= 2.0 * a;
        t.col(e) = a > 0.0 ? (t.col(e) / (2.0 * a)).eval()
                           : Eigen::ArrayXd::Zero(t.rows()).eval();
    }
    out.dos = options.volume_prefactor * g;
    out.tensor.push_back(options.volume_prefactor * t);
    fill_run(out, p, bands.n_bands());
    return out;
}

PhononGreens1D phonon_greens(const PhononGrid1D& grid,
                             const Eigen::Ref<const Eigen::VectorXd>& W,
                             const PhononOptions& options)
{
    check_grid(grid);
    Plan1D p = plan(grid, options);
    PhononGreens1D out;
    out.W = W;
    BandArray N, g;
    scan(grid, p, out.W, options, true, N, g, out.re_g);
    out.re_g *= options.volume_prefactor;
    out.im_g = -pi * options.volume_prefactor * g;
    fill_run(out, p, grid.bands.n_bands());
    return out;
}

PhononPdos1D phonon_pdos(const PhononGrid1D& grid,
                         const Eigen::Ref<const Eigen::VectorXd>& omega,
                         const PhononOptions& options)
{
    detail::ProgressTracker progress(options, omega.size());
    progress.stage("setup", 0, 0, 0);
    check_grid(grid);
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Plan1D p = plan(grid, options, true);
    anchor_1d(grid, p);
    PhononPdos1D out;
    out.omega = omega;
    out.pdos =
        lowdim::pdos<1>(U, grid.bands.n_nodes(), omega, options,
                        projected_weights(grid, p, options), progress);
    fill_run(out, p, grid.bands.n_bands());
    return out;
}

Eigen::MatrixXcd PhononGreensMatrix1D::greens(Index w) const
{
    return pv[w] - std::complex<double>(0.0, pi) * delta[w];
}

PhononGreensMatrix1D phonon_greens_matrix(
    const PhononGrid1D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& W, int supercell,
    const PhononOptions& options)
{
    detail::ProgressTracker progress(options, W.size());
    progress.stage("setup", 0, 0, 0);
    check_grid(grid);
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Plan1D p = plan(grid, options, true);
    anchor_1d(grid, p);
    lowdim::check_supercell<1>({supercell}, {grid.bands.n_nodes()},
                               p.warnings);
    const auto Rs = lowdim::half_differences<1>({supercell});
    std::vector<std::vector<Eigen::MatrixXcd>> per_R[2];
    lowdim::greens_per_R<1>(U, grid.bands.n_nodes(), W, Rs, options,
                            projected_weights(grid, p, options), per_R,
                            progress);
    PhononGreensMatrix1D out;
    out.W = W;
    out.supercell = supercell;
    lowdim::supercell_matrices<1>({supercell}, Rs, per_R,
                                  grid.bands.n_bands(), W.size(),
                                  out.pv, out.delta);
    fill_run(out, p, grid.bands.n_bands());
    return out;
}

PhononDeltaWeights1D phonon_delta_weights(
    const PhononGrid1D& grid,
    const Eigen::Ref<const Eigen::VectorXd>& W,
    const PhononOptions& options)
{
    detail::ProgressTracker progress(options, W.size());
    progress.stage("setup", 0, 0, 0);
    check_grid(grid);
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Plan1D p = plan(grid, options, true);
    anchor_1d(grid, p);
    PhononDeltaWeights1D out;
    lowdim::delta_weights<1>(U, grid.bands.n_nodes(), W, options,
                             projected_weights(grid, p, options), out,
                             progress);
    fill_run(out, p, grid.bands.n_bands());
    return out;
}

} // namespace tres_serols
