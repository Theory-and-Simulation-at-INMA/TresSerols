// The delta-function weights of three-phonon processes in two dimensions
// (three_phonon.hpp): the three-dimensional algorithm on a layer's grid,
// with triangles instead of pyramids around the cones, the acoustic
// branches there from the two-dimensional model at Gamma (phonons_2d), and,
// with a mirror, the composite bands built from the bands sorted within its
// sectors.
#include "tres_serols/three_phonon.hpp"

#include "acoustic_2d.hpp"
#include "patch_2d.hpp"
#include "phonons_2d_plan.hpp"
#include "tres_serols/bands_2d.hpp"
#include "tres_serols/errors.hpp"

#include <Eigen/Dense>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

namespace
{

using Complex = std::complex<double>;

int thread_count(int requested)
{
#ifdef _OPENMP
    return requested > 0 ? requested : omp_get_max_threads();
#else
    (void)requested;
    return 1;
#endif
}

int thread_id()
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

Index wrap(Index i, Index n)
{
    return ((i % n) + n) % n;
}

// The power-basis coefficients of the cubic through the values at 0, 1/3,
// 2/3 and 1: c = M f.
Eigen::Matrix4d samples_to_power()
{
    Eigen::Matrix4d V;
    for (int i = 0; i < 4; ++i)
        for (int p = 0; p < 4; ++p)
            V(i, p) = std::pow(i / 3.0, p);
    return V.inverse();
}

// The bicubic through the 4 x 4 values f[4 a + b] at (a/3, b/3).
patch_2d::Coeffs bicubic_from_samples(const double f[16],
                                      const Eigen::Matrix4d& M)
{
    double t[4][4];
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 4; ++b) {
            double s = 0.0;
            for (int a = 0; a < 4; ++a)
                s += M(i, a) * f[4 * a + b];
            t[i][b] = s;
        }
    patch_2d::Coeffs c;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0.0;
            for (int b = 0; b < 4; ++b)
                s += M(j, b) * t[i][b];
            c[i][j] = s;
        }
    return c;
}

bool reaches_any(const std::vector<double>& sorted,
                 const std::array<double, 2>& range)
{
    const auto it =
        std::lower_bound(sorted.begin(), sorted.end(), range[0]);
    return it != sorted.end() && *it <= range[1];
}

struct Entry
{
    Index w, second, third, node, source;
    double value;
};

} // namespace

struct ThreePhononIntegrator2D::Impl
{
    Index na, nb, n;
    Index g0, g1, radius;
    ThreePhononOptions options;
    // the input's band of each working band, node by node (identity
    // without a mirror)
    std::vector<Index> order;
    // the working bands' frequencies and their gradients
    std::vector<double> omega, grad_omega;
    std::unique_ptr<BandGrid2D> omega_grid;
    // the acoustic bands (working numbering) and their models
    std::vector<std::uint8_t> acoustic;
    std::optional<acoustic2d::Model> joint;
    std::vector<AcousticModel2D> models;
    double model_residual = 0.0;
    std::vector<std::string> warnings;

    Impl(const PhononGrid2D& grid,
         const StridedView<const Complex, 5>& acoustic_velocities,
         const ThreePhononOptions& o);

    // the frequency of acoustic band b at (d1, d2) steps from Gamma
    double acoustic_omega(Index b, double d1, double d2) const;

    ThreePhononWeights weights(
        const std::array<Index, 2>& q, int sign,
        const Eigen::Ref<const Eigen::VectorXd>& energies) const;
};

ThreePhononIntegrator2D::Impl::Impl(
    const PhononGrid2D& grid,
    const StridedView<const Complex, 5>& acoustic_velocities,
    const ThreePhononOptions& o)
    : na(grid.bands.n_a()),
      nb(grid.bands.n_b()),
      n(grid.bands.n_bands()),
      options(o)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    if (options.cone_panels < 1)
        throw InvalidInput("cone_panels must be >= 1");
    if (!grid.eigenvectors)
        throw InvalidInput(
            "three-phonon weights need the eigenvectors (for the "
            "acoustic bands around Gamma)");
    if (n < 3)
        throw InvalidInput("phonons need at least three bands");
    const Index box = acoustic_velocities.shape(0);
    radius = (box - 1) / 2;
    if (box % 2 != 1 || radius < 1 ||
        acoustic_velocities.shape(1) != box ||
        acoustic_velocities.shape(2) != 2 ||
        acoustic_velocities.shape(3) != 3 ||
        acoustic_velocities.shape(4) != 3)
        throw InvalidInput(
            "the acoustic velocity matrices must have shape (2r + 1, "
            "2r + "
            "1, 2, 3, 3), r >= 1: the nodes within r steps of Gamma");
    if (2 * radius >= std::min(na, nb))
        throw InvalidInput(fmt::format(
            "the acoustic window (r = {}) does not fit in the grid",
            radius));

    // --- the working grid: with a mirror, sorted within its sectors -------
    // (the velocity matrices are not read, as in three dimensions: at nodes
    // where bands of the two sectors are degenerate, the sorted bands'
    // gradients come from finite differences)
    PhononGrid2D input = grid;
    input.velocities.reset();
    const phonons2d::Working work = phonons2d::working(input);
    const PhononGrid2D& sg = *work.grid;
    if (work.sorted) {
        order = work.sorted->order;
        warnings = work.sorted->warnings;
    }
    else {
        order.resize(n * na * nb);
        for (Index p = 0; p < na * nb; ++p)
            for (Index k = 0; k < n; ++k)
                order[p * n + k] = k;
    }
    g0 = phonons2d::gamma_node(na, grid.offset[0]);
    g1 = phonons2d::gamma_node(nb, grid.offset[1]);
    if (g0 < 0 || g1 < 0)
        throw InvalidInput("Gamma must be a node of the grid (offset)");

    // --- the frequencies: W >= 0, the acoustic bands 0 at Gamma -----------
    const BandGrid2D& bands = sg.bands;
    double w_max = 0.0;
    for (Index b = 0; b < n; ++b)
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nb; ++j)
                w_max = std::max(w_max, std::abs(bands.value(b, i, j)));
    acoustic.assign(n, 0);
    for (Index b = 0; b < n; ++b)
        acoustic[b] = std::abs(bands.value(b, g0, g1)) <= 1e-6 * w_max;
    if (std::count(acoustic.begin(), acoustic.end(), 1) != 3)
        throw InvalidInput(fmt::format(
            "{} bands are ~0 at the node taken as Gamma ({}, {}), not "
            "three: is the grid offset right?",
            std::count(acoustic.begin(), acoustic.end(), 1), g0, g1));
    omega.assign(n * na * nb, 0.0);
    grad_omega.assign(2 * n * na * nb, 0.0);
    for (Index b = 0; b < n; ++b)
        for (Index i = 0; i < na; ++i)
            for (Index j = 0; j < nb; ++j) {
                const Index r = (b * na + i) * nb + j;
                const bool zero = acoustic[b] && i == g0 && j == g1;
                const double w = zero ? 0.0 : bands.value(b, i, j);
                if (w < -1e-6 * w_max)
                    throw InvalidInput(fmt::format(
                        "imaginary frequency (W = {:.6g}) of band {} "
                        "at "
                        "node ({}, {}): three-phonon processes need a "
                        "stable crystal",
                        w, b, i, j));
                omega[r] = std::sqrt(std::max(w, 0.0));
                for (int a = 0; a < 2; ++a)
                    grad_omega[2 * r + a] =
                        omega[r] > 0.0 && !zero
                            ? bands.gradient(b, i, j, a) /
                                  (2.0 * omega[r])
                            : 0.0;
            }
    omega_grid = std::make_unique<BandGrid2D>(
        StridedView<const double, 3>::row_major(omega.data(),
                                                {n, na, nb}),
        StridedView<const double, 4>::row_major(grad_omega.data(),
                                                {n, na, nb, 2}));

    // --- the acoustic models at Gamma, as the phonon paths fit them -------
    // The block's sector (the one holding most acoustic bands, as in
    // plan_gamma), whose velocity matrices the fit reads, in the working
    // basis: V_s = S^H V S with S = U^H U_s over the acoustic subspace (the
    // input's three lowest bands within the window).
    std::vector<Index> group;
    {
        std::map<Index, std::vector<Index>> by_sector;
        for (Index b = 0; b < n; ++b)
            if (acoustic[b])
                by_sector[sectors2d::begin(sg.sectors, b)].push_back(b);
        for (const auto& entry : by_sector)
            if (entry.second.size() > group.size())
                group = entry.second;
    }
    const Index nv = group.back() + 1, K = Index(group.size());
    std::vector<Complex> vbuf(na * nb * 2 * nv * nv, Complex(0.0));
    for (Index di = -radius; di <= radius; ++di)
        for (Index dj = -radius; dj <= radius; ++dj) {
            const Index i = wrap(g0 + di, na), j = wrap(g1 + dj, nb);
            Eigen::MatrixXcd S(3, K);
            for (Index m = 0; m < 3; ++m)
                for (Index t = 0; t < K; ++t) {
                    Complex s = 0.0;
                    for (Index a = 0; a < n; ++a)
                        s += std::conj(
                                 (*grid.eigenvectors)(i, j, a, m)) *
                             (*sg.eigenvectors)(i, j, a, group[t]);
                    S(m, t) = s;
                }
            for (int a = 0; a < 2; ++a) {
                Eigen::Matrix3cd V;
                for (Index m = 0; m < 3; ++m)
                    for (Index c = 0; c < 3; ++c)
                        V(m, c) = acoustic_velocities(
                            di + radius, dj + radius, a, m, c);
                const Eigen::MatrixXcd Vs = S.adjoint() * V * S;
                for (Index s = 0; s < K; ++s)
                    for (Index t = 0; t < K; ++t)
                        vbuf[(((i * nb + j) * 2 + a) * nv + group[s]) *
                                 nv +
                             group[t]] = Vs(s, t);
            }
        }
    PhononGrid2D fit = sg;
    fit.mirror.reset();
    fit.velocities = StridedView<const Complex, 5>::row_major(
        vbuf.data(), {na, nb, 2, nv, nv});
    PhononOptions po;
    po.gamma_acoustic_radius = int(radius);
    po.n_flexural = options.n_flexural;
    po.num_threads = options.num_threads;
    phonons2d::Plan2D plan = phonons2d::plan_gamma(fit, po, false);
    joint = plan.joint;
    models = plan.models;
    warnings.insert(warnings.end(), plan.warnings.begin(),
                    plan.warnings.end());
    std::vector<std::uint8_t> covered(n, 0);
    if (joint) {
        model_residual = joint->misfit;
        for (Index b : joint->bands)
            covered[b] = 1;
    }
    for (const AcousticModel2D& mo : models) {
        model_residual = std::max(model_residual, mo.misfit);
        covered[mo.band] = 1;
    }
    for (Index b = 0; b < n; ++b)
        if (acoustic[b] && !covered[b])
            throw InvalidInput(fmt::format(
                "no model of acoustic band {} at Gamma", b));
}

double ThreePhononIntegrator2D::Impl::acoustic_omega(Index b, double d1,
                                                     double d2) const
{
    const double x1 = d1 / double(radius), x2 = d2 / double(radius);
    double W = 0.0;
    bool found = false;
    if (joint) {
        const auto it =
            std::find(joint->bands.begin(), joint->bands.end(), b);
        if (it != joint->bands.end()) {
            W = acoustic2d::eigenvalues(
                *joint, x1, x2)[std::size_t(it - joint->bands.begin())];
            found = true;
        }
    }
    if (!found)
        for (const AcousticModel2D& mo : models)
            if (mo.band == b)
                W = phonons2d::model_value(mo, x1, x2);
    return std::sqrt(std::max(W, 0.0));
}

ThreePhononWeights ThreePhononIntegrator2D::Impl::weights(
    const std::array<Index, 2>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies) const
{
    const Index n_nodes = na * nb, n_e = energies.size();
    if (sign != 1 && sign != -1)
        throw InvalidInput("the sign must be +1 or -1");
    if (q[0] < 0 || q[0] >= na || q[1] < 0 || q[1] >= nb)
        throw InvalidInput("the incoming node is outside the grid");
    const Index g_flat = g0 * nb + g1;
    auto flat = [&](Index i, Index j) {
        return wrap(i, na) * nb + wrap(j, nb);
    };
    // q' at node m, the third phonon at q + s (m - g); the cone of an
    // acoustic third phonon at m_k = g + s (g - q)
    auto third_node = [&](Index p) {
        return flat(q[0] + sign * (p / nb - g0),
                    q[1] + sign * (p % nb - g1));
    };
    const Index m_k_flat =
        flat(g0 + sign * (g0 - q[0]), g1 + sign * (g1 - q[1]));
    // the corner c = 2 a + b of square s at the given node, or -1
    auto corner_at = [&](Index s, Index node) -> int {
        for (int c = 0; c < 4; ++c)
            if (flat(s / nb + (c >> 1), s % nb + (c & 1)) == node)
                return c;
        return -1;
    };
    std::vector<int> cone_j(n_nodes), cone_k(n_nodes);
    for (Index s = 0; s < n_nodes; ++s) {
        cone_j[s] = corner_at(s, g_flat);
        cone_k[s] = corner_at(s, m_k_flat);
    }
    auto has_cone = [&](Index j, Index k, Index s) {
        return (acoustic[j] && cone_j[s] >= 0) ||
               (acoustic[k] && cone_k[s] >= 0);
    };

    const std::vector<double> e(energies.data(), energies.data() + n_e);
    std::vector<double> sorted_e(e);
    std::sort(sorted_e.begin(), sorted_e.end());
    const double scale = options.volume_prefactor / double(n_nodes);
    std::vector<Entry> entries;

    // --- the squares without a cone: band by band, one second band at a
    // time
    {
        SpectraOptions so;
        so.max_depth = options.max_depth;
        so.volume_prefactor = options.volume_prefactor;
        so.num_threads = options.num_threads;
        std::vector<double> values(n * n_nodes),
            gradients(2 * n * n_nodes);
        std::vector<std::uint8_t> mask(n * n_nodes);
        for (Index j = 0; j < n; ++j) {
            for (Index k = 0; k < n; ++k)
                for (Index p = 0; p < n_nodes; ++p) {
                    const Index pj = j * n_nodes + p;
                    const Index pk = k * n_nodes + third_node(p);
                    values[k * n_nodes + p] =
                        omega[pk] - sign * omega[pj];
                    for (int a = 0; a < 2; ++a)
                        gradients[2 * (k * n_nodes + p) + a] =
                            sign * grad_omega[2 * pk + a] -
                            sign * grad_omega[2 * pj + a];
                }
            for (Index k = 0; k < n; ++k)
                for (Index s = 0; s < n_nodes; ++s)
                    mask[k * n_nodes + s] = has_cone(j, k, s) ? 0 : 1;
            const BandGrid2D composite(
                StridedView<const double, 3>::row_major(values.data(),
                                                        {n, na, nb}),
                StridedView<const double, 4>::row_major(
                    gradients.data(), {n, na, nb, 2}));
            const BandSquareMask m =
                BandSquareMask::row_major(mask.data(), {n, na, nb});
            const BandDeltaWeights w =
                band_delta_weights(composite, energies, so, &m);
            for (Index ew = 0; ew < n_e; ++ew)
                for (Index p = w.start[ew]; p < w.start[ew + 1]; ++p)
                    entries.push_back(
                        {ew, j, w.band[p], w.node[p], -1, w.value[p]});
        }
    }

    // --- the squares with a cone: triangle cells ---------------------------
    std::vector<std::array<Index, 3>> tasks; // (j, k, square)
    for (Index j = 0; j < n; ++j)
        for (Index k = 0; k < n; ++k)
            for (Index s = 0; s < n_nodes; ++s)
                if (has_cone(j, k, s))
                    tasks.push_back({j, k, s});
    const Eigen::Matrix4d M = samples_to_power();
    std::vector<double> edges(options.cone_panels + 2);
    edges[0] = 0.0;
    for (int i = 1; i <= options.cone_panels + 1; ++i)
        edges[i] = std::ldexp(1.0, i - 1 - options.cone_panels);
    const int nthreads = thread_count(options.num_threads);
    std::vector<std::vector<Entry>> per_thread(nthreads);
    long long n_cells = 0, n_integrated = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)                             \
    reduction(+ : n_cells, n_integrated)
#endif
    {
        std::vector<Entry>& mine = per_thread[thread_id()];
        std::vector<double> acc(4 * n_e);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (std::size_t t = 0; t < tasks.size(); ++t) {
            // plain variables, not a structured binding: the lambdas below
            // capture j and k (a C++20 feature for bindings)
            const Index j = tasks[t][0], k = tasks[t][1],
                        s = tasks[t][2];
            const Index c[2] = {s / nb, s % nb};
            // the third phonon's square and the map of local coordinates
            Index c2[2];
            const Index gg[2] = {g0, g1};
            const Index nn[2] = {na, nb};
            for (int a = 0; a < 2; ++a)
                c2[a] = wrap(sign > 0 ? q[a] - gg[a] + c[a]
                                      : q[a] + gg[a] - c[a] - 1,
                             nn[a]);
            const Index s2 = c2[0] * nb + c2[1];
            const int gj = acoustic[j] ? cone_j[s] : -1;
            const int gk = acoustic[k] ? corner_at(s2, g_flat) : -1;
            patch_2d::Coeffs pj{}, pk{};
            if (gj < 0)
                pj = patch_2d::square_patch(*omega_grid, j, c[0], c[1]);
            if (gk < 0)
                pk = patch_2d::square_patch(*omega_grid, k, c2[0],
                                            c2[1]);
            // the composite band at y in the square (local coordinates)
            auto composite = [&](double y0, double y1) {
                const double oj =
                    gj >= 0 ? acoustic_omega(j, y0 - (gj >> 1),
                                             y1 - (gj & 1))
                            : patch_2d::value(pj, y0, y1);
                const double z0 = sign > 0 ? y0 : 1.0 - y0,
                             z1 = sign > 0 ? y1 : 1.0 - y1;
                const double ok =
                    gk >= 0 ? acoustic_omega(k, z0 - (gk >> 1),
                                             z1 - (gk & 1))
                            : patch_2d::value(pk, z0, z1);
                return ok - sign * oj;
            };
            // the square's cones (corners), and its boxes: the whole square
            // for one cone, quadrants for two
            std::vector<int> cones;
            if (acoustic[j] && cone_j[s] >= 0)
                cones.push_back(cone_j[s]);
            if (acoustic[k] && cone_k[s] >= 0 &&
                std::find(cones.begin(), cones.end(), cone_k[s]) ==
                    cones.end())
                cones.push_back(cone_k[s]);
            struct Box
            {
                double o0, o1, size;
                int apex; // the corner of the box at a cone, or -1
            };
            std::vector<Box> boxes;
            if (cones.size() == 1)
                boxes.push_back({0.0, 0.0, 1.0, cones[0]});
            else
                for (int o = 0; o < 4; ++o) {
                    const bool at_cone =
                        std::find(cones.begin(), cones.end(), o) !=
                        cones.end();
                    boxes.push_back({0.5 * (o >> 1), 0.5 * (o & 1), 0.5,
                                     at_cone ? o : -1});
                }
            std::fill(acc.begin(), acc.end(), 0.0);

            // one cell: y(x) and its Jacobian for x in [0, 1]^2
            auto integrate_cell = [&](const auto& map) {
                ++n_cells;
                double f[16];
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) {
                        const auto [y0, y1, jac] =
                            map(a / 3.0, b / 3.0);
                        (void)jac;
                        f[4 * a + b] = composite(y0, y1);
                    }
                const patch_2d::Coeffs cell =
                    bicubic_from_samples(f, M);
                if (!reaches_any(sorted_e, patch_2d::range(cell)))
                    return;
                ++n_integrated;
                const patch_2d::SquareLeaves sl =
                    patch_2d::square_leaves(cell, options.max_depth);
                patch_2d::square_points(
                    cell, sl, e.data(), e.size(),
                    [&](std::size_t w, double x0, double x1,
                        double weight) {
                        const auto [y0, y1, jac] = map(x0, x1);
                        const double v = weight * jac;
                        acc[0 * n_e + w] += v * (1.0 - y0) * (1.0 - y1);
                        acc[1 * n_e + w] += v * (1.0 - y0) * y1;
                        acc[2 * n_e + w] += v * y0 * (1.0 - y1);
                        acc[3 * n_e + w] += v * y0 * y1;
                    });
            };
            for (const Box& box : boxes) {
                const double L = box.size;
                if (box.apex < 0) {
                    integrate_cell([&](double x0, double x1) {
                        return std::make_tuple(box.o0 + L * x0,
                                               box.o1 + L * x1, L * L);
                    });
                    continue;
                }
                const int b[2] = {box.apex >> 1, box.apex & 1};
                for (int axis = 0; axis < 2; ++axis)
                    for (int panel = 0; panel + 1 < int(edges.size());
                         ++panel) {
                        const double r0 = edges[panel],
                                     r1 = edges[panel + 1];
                        integrate_cell([&](double x0, double x1) {
                            const double rho = r0 + (r1 - r0) * x0;
                            double d[2];
                            d[axis] = 1.0;
                            d[1 - axis] = x1;
                            return std::make_tuple(
                                box.o0 + L * (b[0] + (1 - 2 * b[0]) *
                                                         rho * d[0]),
                                box.o1 + L * (b[1] + (1 - 2 * b[1]) *
                                                         rho * d[1]),
                                L * L * rho * (r1 - r0));
                        });
                    }
            }
            for (int cc = 0; cc < 4; ++cc) {
                const Index node =
                    flat(c[0] + (cc >> 1), c[1] + (cc & 1));
                for (Index w = 0; w < n_e; ++w)
                    if (acc[cc * n_e + w] != 0.0)
                        mine.push_back({w, j, k, node, s,
                                        scale * acc[cc * n_e + w]});
            }
        }
    }
    for (std::vector<Entry>& v : per_thread) {
        entries.insert(entries.end(), v.begin(), v.end());
        std::vector<Entry>().swap(v);
    }

    // --- in the input's band numbering, merged in a fixed order ------------
    for (Entry& en : entries) {
        en.second = order[en.node * n + en.second];
        en.third = order[third_node(en.node) * n + en.third];
    }
    std::sort(
        entries.begin(), entries.end(),
        [](const Entry& a, const Entry& b) {
            return std::tie(a.w, a.second, a.third, a.node, a.source) <
                   std::tie(b.w, b.second, b.third, b.node, b.source);
        });
    ThreePhononWeights out;
    out.energies = energies;
    out.start.assign(1, 0);
    out.n_cone_cells = n_cells;
    out.n_cone_cells_integrated = n_integrated;
    out.model_residual = model_residual;
    std::size_t p = 0;
    for (Index w = 0; w < n_e; ++w) {
        while (p < entries.size() && entries[p].w == w) {
            const Entry& first = entries[p];
            double sum = 0.0;
            for (; p < entries.size() && entries[p].w == w &&
                   entries[p].second == first.second &&
                   entries[p].third == first.third &&
                   entries[p].node == first.node;
                 ++p)
                sum += entries[p].value;
            out.second.push_back(first.second);
            out.third.push_back(first.third);
            out.node.push_back(first.node);
            out.value.push_back(sum);
        }
        out.start.push_back(static_cast<Index>(out.value.size()));
    }
    return out;
}

ThreePhononIntegrator2D::ThreePhononIntegrator2D(
    const PhononGrid2D& grid,
    StridedView<const std::complex<double>, 5> acoustic_velocities,
    const ThreePhononOptions& options)
    : impl_(std::make_unique<Impl>(grid, acoustic_velocities, options))
{
}

ThreePhononIntegrator2D::~ThreePhononIntegrator2D() = default;
ThreePhononIntegrator2D::ThreePhononIntegrator2D(
    ThreePhononIntegrator2D&&) noexcept = default;
ThreePhononIntegrator2D& ThreePhononIntegrator2D::operator=(
    ThreePhononIntegrator2D&&) noexcept = default;

ThreePhononWeights ThreePhononIntegrator2D::weights(
    const std::array<Index, 2>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies) const
{
    return impl_->weights(q, sign, energies);
}

double ThreePhononIntegrator2D::model_residual() const
{
    return impl_->model_residual;
}

const std::vector<std::string>& ThreePhononIntegrator2D::warnings()
    const
{
    return impl_->warnings;
}

std::vector<std::complex<double>> acoustic_velocity_box(
    const PhononGrid2D& grid, int radius)
{
    if (!grid.velocities)
        throw InvalidInput("the velocity matrices are needed");
    if (radius < 1)
        throw InvalidInput("the radius must be >= 1");
    const Index na = grid.bands.n_a(), nb = grid.bands.n_b();
    const Index g0 = phonons2d::gamma_node(na, grid.offset[0]),
                g1 = phonons2d::gamma_node(nb, grid.offset[1]);
    if (g0 < 0 || g1 < 0)
        throw InvalidInput("Gamma must be a node of the grid (offset)");
    const Index box = 2 * radius + 1;
    std::vector<std::complex<double>> out(
        static_cast<std::size_t>(box * box) * 18);
    std::size_t p = 0;
    for (Index i = 0; i < box; ++i)
        for (Index j = 0; j < box; ++j) {
            const Index n0 = wrap(g0 + i - radius, na),
                        n1 = wrap(g1 + j - radius, nb);
            for (int a = 0; a < 2; ++a)
                for (int m = 0; m < 3; ++m)
                    for (int c = 0; c < 3; ++c)
                        out[p++] = (*grid.velocities)(n0, n1, a, m, c);
        }
    return out;
}

ThreePhononWeights three_phonon_weights(
    const PhononGrid2D& grid, const std::array<Index, 2>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const ThreePhononOptions& options)
{
    if (!grid.eigenvectors || !grid.velocities)
        throw InvalidInput(
            "three_phonon_weights needs the eigenvectors and the "
            "velocity matrices (for the acoustic bands around Gamma)");
    const int r = options.gamma_acoustic_radius;
    const std::vector<std::complex<double>> v =
        acoustic_velocity_box(grid, r);
    const ThreePhononIntegrator2D integrator(
        grid,
        StridedView<const std::complex<double>, 5>::row_major(
            v.data(), {2 * r + 1, 2 * r + 1, 2, 3, 3}),
        options);
    return integrator.weights(q, sign, energies);
}

} // namespace tres_serols
