#include "tres_serols/three_phonon.hpp"

#include "band_patches.hpp"
#include "bernstein_bridge.hpp"
#include "blocks.hpp"
#include "gamma.hpp"
#include "quadrature.hpp"
#include "tres_serols/errors.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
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

// Whether any of the (sorted) energies falls within a patch's range widened
// by its margin (see PatchRange).
bool reaches_any(const std::vector<double>& sorted, const PatchRange& r)
{
    const auto it =
        std::lower_bound(sorted.begin(), sorted.end(), r.lo - r.margin);
    return it != sorted.end() && *it <= r.hi + r.margin;
}

double eval_patch(const hermite::Coefficients& c, double x, double y,
                  double z)
{
    double v = 0.0;
    for (int i = 3; i >= 0; --i) {
        double vy = 0.0;
        for (int j = 3; j >= 0; --j) {
            double vz = 0.0;
            for (int k = 3; k >= 0; --k)
                vz = vz * z + c[16 * i + 4 * j + k];
            vy = vy * y + vz;
        }
        v = v * x + vy;
    }
    return v;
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

// The tricubic through the 4 x 4 x 4 values f[16 a + 4 b + c] at (a/3,
// b/3, c/3), in the layout of the patches (c[16 i + 4 j + k] x^i y^j z^k).
hermite::Coefficients tricubic_from_samples(const double f[64],
                                            const Eigen::Matrix4d& M)
{
    double t1[64], t2[64];
    hermite::Coefficients c;
    for (int b = 0; b < 4; ++b)
        for (int cc = 0; cc < 4; ++cc)
            for (int i = 0; i < 4; ++i) {
                double s = 0.0;
                for (int a = 0; a < 4; ++a)
                    s += M(i, a) * f[16 * a + 4 * b + cc];
                t1[16 * i + 4 * b + cc] = s;
            }
    for (int i = 0; i < 4; ++i)
        for (int cc = 0; cc < 4; ++cc)
            for (int j = 0; j < 4; ++j) {
                double s = 0.0;
                for (int b = 0; b < 4; ++b)
                    s += M(j, b) * t1[16 * i + 4 * b + cc];
                t2[16 * i + 4 * j + cc] = s;
            }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) {
                double s = 0.0;
                for (int cc = 0; cc < 4; ++cc)
                    s += M(k, cc) * t2[16 * i + 4 * j + cc];
                c[16 * i + 4 * j + k] = s;
            }
    return c;
}

// The frequencies of the three acoustic branches from the model of the
// acoustic block, at index offsets x from Gamma.
class AcousticModel
{
public:
    explicit AcousticModel(const gamma::Model& m) : model_(m)
    {
        const int D = m.degree;
        for (int i = 0; i <= D; ++i)
            for (int j = 0; i + j <= D; ++j)
                for (int k = 0; i + j + k <= D; ++k)
                    if (i + j + k >= 2)
                        monomials_.push_back({i, j, k});
    }

    Eigen::Vector3d omega(const std::array<double, 3>& x) const
    {
        const int D1 = model_.degree + 1;
        double comps[9] = {};
        for (const auto& [i, j, k] : monomials_) {
            const double m = std::pow(x[0], i) * std::pow(x[1], j) *
                             std::pow(x[2], k);
            for (int c = 0; c < 9; ++c)
                comps[c] +=
                    model_.coeffs
                        [((static_cast<std::size_t>(c) * D1 + i) * D1 +
                          j) *
                             D1 +
                         k] *
                    m;
        }
        Eigen::Matrix3cd H;
        H << comps[0], Complex(comps[3], comps[4]),
            Complex(comps[5], comps[6]), Complex(comps[3], -comps[4]),
            comps[1], Complex(comps[7], comps[8]),
            Complex(comps[5], -comps[6]), Complex(comps[7], -comps[8]),
            comps[2];
        const Eigen::Vector3d W =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd>(
                H, Eigen::EigenvaluesOnly)
                .eigenvalues();
        return W.cwiseMax(0.0).cwiseSqrt();
    }

private:
    gamma::Model model_;
    std::vector<std::array<int, 3>> monomials_;
};

struct Entry
{
    Index w, second, third, node, source;
    double value;
};

} // namespace

// The prepared grid: the frequencies, their patches and the acoustic
// block's model, shared by the queries.
struct ThreePhononIntegrator::Impl
{
    GridShape shape;
    Index nb;
    std::array<Index, 3> g;
    ThreePhononOptions options;
    std::vector<double> omega, grad_omega;
    std::unique_ptr<BandGrid> omega_grid;
    std::unique_ptr<BandPatches> omega_patches;
    double model_residual = 0.0;
    std::unique_ptr<AcousticModel> acoustic;

    Impl(const PhononGrid& grid,
         const StridedView<const Complex, 6>& acoustic_velocities,
         const ThreePhononOptions& o);
    ThreePhononWeights weights(
        const std::array<Index, 3>& q, int sign,
        const Eigen::Ref<const Eigen::VectorXd>& energies) const;
};

ThreePhononIntegrator::Impl::Impl(
    const PhononGrid& grid,
    const StridedView<const Complex, 6>& acoustic_velocities,
    const ThreePhononOptions& o)
    : shape(grid.bands.shape()),
      nb(grid.bands.n_bands()),
      g(gamma::gamma_node(grid.bands.shape(), grid.offset)),
      options(o)
{
    const BandGrid& bands = grid.bands;
    const Index n_nodes = shape.n_nodes();
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    if (options.cone_panels < 1)
        throw InvalidInput("cone_panels must be >= 1");
    if (!grid.eigenvectors)
        throw InvalidInput(
            "three-phonon weights need the eigenvectors (for the "
            "acoustic block around Gamma)");
    if (nb < 3)
        throw InvalidInput("phonons need at least three bands");
    const int box = 2 * gamma::BOX + 1;
    if (acoustic_velocities.shape(0) != box ||
        acoustic_velocities.shape(1) != box ||
        acoustic_velocities.shape(2) != box ||
        acoustic_velocities.shape(3) != 3 ||
        acoustic_velocities.shape(4) != 3 ||
        acoustic_velocities.shape(5) != 3)
        throw InvalidInput(fmt::format(
            "the acoustic velocity matrices must have shape ({0}, {0}, "
            "{0}, 3, 3, 3): the nodes within {1} steps of Gamma",
            box, gamma::BOX));

    // --- the frequencies: W >= 0, the acoustic bands 0 at Gamma -----------
    double w_max = 0.0;
    for (Index b = 0; b < nb; ++b)
        for (Index p = 0; p < n_nodes; ++p) {
            const auto [i, j, k] = shape.unflat(p);
            w_max = std::max(w_max, std::abs(bands.value(b, i, j, k)));
        }
    const Index g_flat = shape.flat(g[0], g[1], g[2]);
    std::vector<double> W(nb * n_nodes), grad_W(3 * nb * n_nodes);
    omega.assign(nb * n_nodes, 0.0);
    grad_omega.assign(3 * nb * n_nodes, 0.0);
    for (Index b = 0; b < nb; ++b)
        for (Index p = 0; p < n_nodes; ++p) {
            const auto [i, j, k] = shape.unflat(p);
            const Index r = b * n_nodes + p;
            double w = bands.value(b, i, j, k);
            const bool zero = b < 3 && p == g_flat;
            if (zero && std::abs(w) > 1e-6 * w_max)
                throw InvalidInput(fmt::format(
                    "the acoustic bands are not ~0 at the node taken "
                    "as "
                    "Gamma ({}, {}, {}): is the grid offset right?",
                    g[0], g[1], g[2]));
            if (!zero && w < -1e-6 * w_max)
                throw InvalidInput(
                    fmt::format("imaginary frequency (W = {:.6g}) of "
                                "band {} at node "
                                "({}, {}, {}): three-phonon processes "
                                "need a stable "
                                "crystal",
                                w, b, i, j, k));
            if (zero)
                w = 0.0;
            W[r] = w;
            omega[r] = std::sqrt(std::max(w, 0.0));
            for (int a = 0; a < 3; ++a) {
                const double gw =
                    zero ? 0.0 : bands.gradient(b, i, j, k, a);
                grad_W[3 * r + a] = gw;
                grad_omega[3 * r + a] =
                    omega[r] > 0.0 ? gw / (2.0 * omega[r]) : 0.0;
            }
        }

    // --- the acoustic block's model around Gamma (rule 4 checked) ---------
    // The acoustic velocity blocks over the whole grid, read only within
    // the box around Gamma (zero elsewhere).
    std::vector<Complex> velocities(27 * n_nodes, Complex(0.0));
    for (int i = 0; i < box; ++i)
        for (int j = 0; j < box; ++j)
            for (int k = 0; k < box; ++k) {
                const Index node = shape.flat(g[0] + i - gamma::BOX,
                                              g[1] + j - gamma::BOX,
                                              g[2] + k - gamma::BOX);
                for (int a = 0; a < 3; ++a)
                    for (int m = 0; m < 3; ++m)
                        for (int n = 0; n < 3; ++n)
                            velocities[((node * 3 + a) * 3 + m) * 3 +
                                       n] =
                                acoustic_velocities(i, j, k, a, m, n);
            }
    const auto W_view = StridedView<const double, 4>::row_major(
        W.data(), {nb, shape[0], shape[1], shape[2]});
    const blocks::BlockInput block_in{
        W_view, *grid.eigenvectors,
        StridedView<const Complex, 6>::row_major(
            velocities.data(),
            {shape[0], shape[1], shape[2], 3, 3, 3})};
    gamma::check_isolation(block_in, g, gamma::BOX);
    const gamma::Model model = gamma::fit_model(block_in, g);
    model_residual = model.residual;
    acoustic = std::make_unique<AcousticModel>(model);

    omega_grid = std::make_unique<BandGrid>(
        StridedView<const double, 4>::row_major(
            omega.data(), {nb, shape[0], shape[1], shape[2]}),
        StridedView<const double, 5>::row_major(
            grad_omega.data(), {nb, shape[0], shape[1], shape[2], 3}));
    omega_patches =
        std::make_unique<BandPatches>(*omega_grid, options.num_threads);
}

ThreePhononWeights ThreePhononIntegrator::Impl::weights(
    const std::array<Index, 3>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies) const
{
    const Index n_nodes = shape.n_nodes();
    const Index n_cubes = shape.n_cubes();
    const Index n_e = energies.size();
    const Index g_flat = shape.flat(g[0], g[1], g[2]);
    if (sign != 1 && sign != -1)
        throw InvalidInput("the sign must be +1 or -1");
    for (int a = 0; a < 3; ++a)
        if (q[a] < 0 || q[a] >= shape[a])
            throw InvalidInput("the incoming node is outside the grid");

    // nodes: q' at m; the third phonon at q + s (m - g) + g - ... in index
    // terms q'' = q + s m - s g (mod N); the cone of an acoustic third
    // phonon sits at m_k = g + s (g - q)
    auto third_node = [&](Index p) {
        const auto m = shape.unflat(p);
        return shape.flat(q[0] + sign * (m[0] - g[0]),
                          q[1] + sign * (m[1] - g[1]),
                          q[2] + sign * (m[2] - g[2]));
    };
    const std::array<Index, 3> m_k = {
        shape.wrap(g[0] + sign * (g[0] - q[0]), 0),
        shape.wrap(g[1] + sign * (g[1] - q[1]), 1),
        shape.wrap(g[2] + sign * (g[2] - q[2]), 2)};
    const Index m_k_flat = shape.flat(m_k[0], m_k[1], m_k[2]);
    // the corner b of cube c at the given node, or -1
    auto corner_at = [&](Index cube, Index node) -> int {
        const auto c = shape.unflat(cube);
        for (int b = 0; b < 8; ++b)
            if (shape.flat(c[0] + (b >> 2), c[1] + ((b >> 1) & 1),
                           c[2] + (b & 1)) == node)
                return b;
        return -1;
    };
    // the cubes with a cone of a second (around g) or a third (around m_k)
    // acoustic phonon
    std::vector<int> cone_j(n_cubes), cone_k(n_cubes);
    for (Index p = 0; p < n_cubes; ++p) {
        cone_j[p] = corner_at(p, g_flat);
        cone_k[p] = corner_at(p, m_k_flat);
    }
    auto has_cone = [&](Index j, Index k, Index cube) {
        return (j < 3 && cone_j[cube] >= 0) ||
               (k < 3 && cone_k[cube] >= 0);
    };

    const std::vector<double> e(energies.data(), energies.data() + n_e);
    std::vector<double> sorted_e(e);
    std::sort(sorted_e.begin(), sorted_e.end());
    const double scale = shape.cube_volume() * options.volume_prefactor;
    std::vector<Entry> entries;

    // --- the cubes without a cone: band by band, one second band at a time
    {
        SpectraOptions so;
        so.max_depth = options.max_depth;
        so.volume_prefactor = options.volume_prefactor;
        so.num_threads = options.num_threads;
        std::vector<double> values(nb * n_nodes),
            gradients(3 * nb * n_nodes);
        std::vector<std::uint8_t> mask(nb * n_cubes);
        for (Index j = 0; j < nb; ++j) {
            for (Index k = 0; k < nb; ++k)
                for (Index p = 0; p < n_nodes; ++p) {
                    const Index pj = j * n_nodes + p;
                    const Index pk = k * n_nodes + third_node(p);
                    values[k * n_nodes + p] =
                        omega[pk] - sign * omega[pj];
                    for (int a = 0; a < 3; ++a)
                        gradients[3 * (k * n_nodes + p) + a] =
                            sign * grad_omega[3 * pk + a] -
                            sign * grad_omega[3 * pj + a];
                }
            for (Index k = 0; k < nb; ++k)
                for (Index p = 0; p < n_cubes; ++p)
                    mask[k * n_cubes + p] = has_cone(j, k, p) ? 0 : 1;
            const BandGrid composite(
                StridedView<const double, 4>::row_major(
                    values.data(), {nb, shape[0], shape[1], shape[2]}),
                StridedView<const double, 5>::row_major(
                    gradients.data(),
                    {nb, shape[0], shape[1], shape[2], 3}));
            const BandCubeMask m = BandCubeMask::row_major(
                mask.data(), {nb, shape[0], shape[1], shape[2]});
            const BandDeltaWeights w =
                band_delta_weights(composite, energies, so, &m);
            for (Index ew = 0; ew < n_e; ++ew)
                for (Index p = w.start[ew]; p < w.start[ew + 1]; ++p)
                    entries.push_back(
                        {ew, j, w.band[p], w.node[p], -1, w.value[p]});
        }
    }

    // --- the cubes with a cone: pyramid cells ------------------------------
    std::vector<std::array<Index, 3>> tasks; // (j, k, cube)
    for (Index j = 0; j < nb; ++j)
        for (Index k = 0; k < nb; ++k)
            for (Index p = 0; p < n_cubes; ++p)
                if (has_cone(j, k, p))
                    tasks.push_back({j, k, p});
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
        std::vector<double> acc(8 * n_e);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (std::size_t t = 0; t < tasks.size(); ++t) {
            // plain variables, not a structured binding: the lambdas below
            // capture j and k (a C++20 feature for bindings)
            const Index j = tasks[t][0], k = tasks[t][1],
                        cube = tasks[t][2];
            const auto c = shape.unflat(cube);
            // the third phonon's cube and the map of local coordinates
            std::array<Index, 3> c2;
            for (int a = 0; a < 3; ++a)
                c2[a] = shape.wrap(sign > 0 ? q[a] - g[a] + c[a]
                                            : q[a] + g[a] - c[a] - 1,
                                   a);
            const Index cube2 = shape.flat(c2[0], c2[1], c2[2]);
            const int gj = j < 3 ? cone_j[cube] : -1;
            const int gk = k < 3 ? corner_at(cube2, g_flat) : -1;
            hermite::Coefficients pj{}, pk{};
            if (gj < 0)
                pj = omega_patches->patch(j, cube);
            if (gk < 0)
                pk = omega_patches->patch(k, cube2);
            // the composite band at y in the cube (local coordinates)
            auto composite = [&](const std::array<double, 3>& y) {
                double oj, ok;
                if (gj >= 0)
                    oj = acoustic->omega({y[0] - (gj >> 2),
                                          y[1] - ((gj >> 1) & 1),
                                          y[2] - (gj & 1)})(j);
                else
                    oj = eval_patch(pj, y[0], y[1], y[2]);
                std::array<double, 3> y2;
                for (int a = 0; a < 3; ++a)
                    y2[a] = sign > 0 ? y[a] : 1.0 - y[a];
                if (gk >= 0)
                    ok = acoustic->omega({y2[0] - (gk >> 2),
                                          y2[1] - ((gk >> 1) & 1),
                                          y2[2] - (gk & 1)})(k);
                else
                    ok = eval_patch(pk, y2[0], y2[1], y2[2]);
                return ok - sign * oj;
            };
            // the cube's cones (corners), and its boxes: the whole cube for
            // one cone, octants for two
            std::vector<int> cones;
            if (j < 3 && cone_j[cube] >= 0)
                cones.push_back(cone_j[cube]);
            if (k < 3 && cone_k[cube] >= 0 &&
                std::find(cones.begin(), cones.end(), cone_k[cube]) ==
                    cones.end())
                cones.push_back(cone_k[cube]);
            struct Box
            {
                std::array<double, 3> origin;
                double size;
                int apex; // the corner of the box at a cone, or -1
            };
            std::vector<Box> boxes;
            if (cones.size() == 1)
                boxes.push_back({{0.0, 0.0, 0.0}, 1.0, cones[0]});
            else
                for (int o = 0; o < 8; ++o) {
                    const bool at_cone =
                        std::find(cones.begin(), cones.end(), o) !=
                        cones.end();
                    boxes.push_back(
                        {{0.5 * (o >> 2), 0.5 * ((o >> 1) & 1),
                          0.5 * (o & 1)},
                         0.5,
                         at_cone ? o : -1});
                }
            std::fill(acc.begin(), acc.end(), 0.0);

            // one cell: y(x) and its Jacobian for x in [0, 1]^3
            auto integrate_cell = [&](const auto& map) {
                ++n_cells;
                double f[64];
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b)
                        for (int cc = 0; cc < 4; ++cc) {
                            const auto [y, jac] =
                                map({a / 3.0, b / 3.0, cc / 3.0});
                            (void)jac;
                            f[16 * a + 4 * b + cc] = composite(y);
                        }
                const hermite::Coefficients cell =
                    tricubic_from_samples(f, M);
                if (!reaches_any(sorted_e, patch_range(cell.data())))
                    return;
                ++n_integrated;
                const std::vector<Leaf> leaves =
                    build_leaf_decomposition(cell.data(),
                                             options.max_depth);
                cube_scan_points(
                    cell.data(), leaves, e,
                    [&](std::size_t w, const std::array<double, 3>& x,
                        double weight) {
                        const auto [y, jac] = map(x);
                        for (int cc = 0; cc < 8; ++cc) {
                            const double phi =
                                ((cc >> 2) ? y[0] : 1.0 - y[0]) *
                                (((cc >> 1) & 1) ? y[1] : 1.0 - y[1]) *
                                ((cc & 1) ? y[2] : 1.0 - y[2]);
                            acc[cc * n_e + w] += weight * jac * phi;
                        }
                    });
            };
            for (const Box& box : boxes) {
                const double L = box.size;
                if (box.apex < 0) {
                    integrate_cell([&](const std::array<double, 3>& x) {
                        std::array<double, 3> y;
                        for (int a = 0; a < 3; ++a)
                            y[a] = box.origin[a] + L * x[a];
                        return std::make_pair(y, L * L * L);
                    });
                    continue;
                }
                const int b[3] = {box.apex >> 2, (box.apex >> 1) & 1,
                                  box.apex & 1};
                for (int axis = 0; axis < 3; ++axis) {
                    const int other[2] = {(axis + 1) % 3,
                                          (axis + 2) % 3};
                    for (int panel = 0; panel + 1 < int(edges.size());
                         ++panel) {
                        const double r0 = edges[panel],
                                     r1 = edges[panel + 1];
                        integrate_cell(
                            [&](const std::array<double, 3>& x) {
                                const double rho =
                                    r0 + (r1 - r0) * x[0];
                                double d[3];
                                d[axis] = 1.0;
                                d[other[0]] = x[1];
                                d[other[1]] = x[2];
                                std::array<double, 3> y;
                                for (int a = 0; a < 3; ++a)
                                    y[a] = box.origin[a] +
                                           L * (b[a] + (1 - 2 * b[a]) *
                                                           rho * d[a]);
                                return std::make_pair(y, L * L * L *
                                                             rho * rho *
                                                             (r1 - r0));
                            });
                    }
                }
            }
            for (int cc = 0; cc < 8; ++cc) {
                const Index node =
                    shape.flat(c[0] + (cc >> 2), c[1] + ((cc >> 1) & 1),
                               c[2] + (cc & 1));
                for (Index w = 0; w < n_e; ++w)
                    if (acc[cc * n_e + w] != 0.0)
                        mine.push_back({w, j, k, node, cube,
                                        scale * acc[cc * n_e + w]});
            }
        }
    }
    for (std::vector<Entry>& v : per_thread) {
        entries.insert(entries.end(), v.begin(), v.end());
        std::vector<Entry>().swap(v);
    }

    // --- merged in a fixed order --------------------------------------------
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

ThreePhononIntegrator::ThreePhononIntegrator(
    const PhononGrid& grid,
    StridedView<const std::complex<double>, 6> acoustic_velocities,
    const ThreePhononOptions& options)
    : impl_(std::make_unique<Impl>(grid, acoustic_velocities, options))
{
}

ThreePhononIntegrator::~ThreePhononIntegrator() = default;
ThreePhononIntegrator::ThreePhononIntegrator(
    ThreePhononIntegrator&&) noexcept = default;
ThreePhononIntegrator& ThreePhononIntegrator::operator=(
    ThreePhononIntegrator&&) noexcept = default;

ThreePhononWeights ThreePhononIntegrator::weights(
    const std::array<Index, 3>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies) const
{
    return impl_->weights(q, sign, energies);
}

double ThreePhononIntegrator::model_residual() const
{
    return impl_->model_residual;
}

std::vector<std::complex<double>> acoustic_velocity_box(
    const PhononGrid& grid)
{
    if (!grid.velocities)
        throw InvalidInput("the velocity matrices are needed");
    const GridShape& shape = grid.bands.shape();
    const std::array<Index, 3> g =
        gamma::gamma_node(shape, grid.offset);
    const int box = 2 * gamma::BOX + 1;
    std::vector<std::complex<double>> out(
        static_cast<std::size_t>(box * box * box) * 27);
    std::size_t p = 0;
    for (int i = 0; i < box; ++i)
        for (int j = 0; j < box; ++j)
            for (int k = 0; k < box; ++k) {
                const Index n0 = shape.wrap(g[0] + i - gamma::BOX, 0),
                            n1 = shape.wrap(g[1] + j - gamma::BOX, 1),
                            n2 = shape.wrap(g[2] + k - gamma::BOX, 2);
                for (int a = 0; a < 3; ++a)
                    for (int m = 0; m < 3; ++m)
                        for (int n = 0; n < 3; ++n)
                            out[p++] =
                                (*grid.velocities)(n0, n1, n2, a, m, n);
            }
    return out;
}

ThreePhononWeights three_phonon_weights(
    const PhononGrid& grid, const std::array<Index, 3>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const ThreePhononOptions& options)
{
    if (!grid.eigenvectors || !grid.velocities)
        throw InvalidInput(
            "three_phonon_weights needs the eigenvectors and the "
            "velocity matrices (for the acoustic block around Gamma)");
    const int box = 2 * gamma::BOX + 1;
    const std::vector<std::complex<double>> v =
        acoustic_velocity_box(grid);
    const ThreePhononIntegrator integrator(
        grid,
        StridedView<const std::complex<double>, 6>::row_major(
            v.data(), {box, box, box, 3, 3, 3}),
        options);
    return integrator.weights(q, sign, energies);
}

} // namespace tres_serols
