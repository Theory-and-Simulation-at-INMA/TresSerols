#include "tres_serols/bands.hpp"

#include "band_integrals.hpp"
#include "band_patches.hpp"
#include "bernstein_bridge.hpp"
#include "line_tools.hpp"
#include "progress.hpp"
#include "quadrature.hpp"
#include "tres_serols/errors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

namespace
{

GridShape shape_of(const StridedView<const double, 4>& values)
{
    return GridShape(values.shape(1), values.shape(2), values.shape(3));
}

} // namespace

// The cubes in colour classes that share no node (along each axis:
// alternate cubes, plus a third colour for the last cube of an odd axis,
// which wraps around to the first), so the cubes of a class can add to
// their nodes in parallel, without locks and in a fixed order.
std::vector<std::vector<Index>> colour_classes(const GridShape& shape)
{
    auto colour = [&](int a, Index i) -> int {
        return (shape[a] % 2 == 1 && i == shape[a] - 1) ? 2
                                                        : int(i % 2);
    };
    std::vector<std::vector<Index>> by_colour(27);
    for (Index cube = 0; cube < shape.n_cubes(); ++cube) {
        const auto [i, j, k] = shape.unflat(cube);
        by_colour[9 * colour(0, i) + 3 * colour(1, j) + colour(2, k)]
            .push_back(cube);
    }
    return by_colour;
}

namespace
{

void check_mask(const BandCubeMask* mask, Index n_bands,
                const GridShape& shape)
{
    if (mask &&
        (mask->shape(0) != n_bands || mask->shape(1) != shape[0] ||
         mask->shape(2) != shape[1] || mask->shape(3) != shape[2]))
        throw InvalidInput(
            "the mask must have shape (n_bands, Na, Nb, Nc)");
}

std::vector<double> sorted_copy(const std::vector<double>& e)
{
    std::vector<double> s(e);
    std::sort(s.begin(), s.end());
    return s;
}

// Whether any of the (sorted) energies falls within a patch's range widened
// by its margin (see PatchRange): if none does, the DOS path gets nothing
// from the cube but N.
bool reaches_any(const std::vector<double>& sorted, const PatchRange& r)
{
    const auto it =
        std::lower_bound(sorted.begin(), sorted.end(), r.lo - r.margin);
    return it != sorted.end() && *it <= r.hi + r.margin;
}

} // namespace

BandGrid::BandGrid(StridedView<const double, 4> values,
                   StridedView<const double, 5> gradients)
    : values_(values), gradients_(gradients), shape_(shape_of(values))
{
    if (values.shape(0) < 1)
        throw InvalidInput(
            "the band structure needs at least one band");
    for (int a = 0; a < 4; ++a)
        if (gradients.shape(a) != values.shape(a))
            throw InvalidInput(
                "the gradients must have shape (n_bands, Na, Nb, Nc, "
                "3) "
                "matching the values' (n_bands, Na, Nb, Nc)");
    if (gradients.shape(4) != 3)
        throw InvalidInput(
            "the gradients' last axis must have length 3");
    for (Index b = 0; b < n_bands(); ++b)
        for (Index i = 0; i < shape_[0]; ++i)
            for (Index j = 0; j < shape_[1]; ++j)
                for (Index k = 0; k < shape_[2]; ++k) {
                    if (!std::isfinite(values_(b, i, j, k)))
                        throw InvalidInput(
                            "the values contain non-finite entries");
                    for (int a = 0; a < 3; ++a)
                        if (!std::isfinite(gradients_(b, i, j, k, a)))
                            throw InvalidInput("the gradients contain "
                                               "non-finite entries");
                }
}

BandIntegrals band_integrals(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask,
    bool want_re_g, bool range_filter)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands();
    const Index n_cubes = shape.n_cubes();
    const Index n_e = energies.size();
    if (mask) {
        if (mask->shape(0) != n_bands || mask->shape(1) != shape[0] ||
            mask->shape(2) != shape[1] || mask->shape(3) != shape[2])
            throw InvalidInput(
                "the mask must have shape (n_bands, Na, Nb, Nc)");
    }

    const BandPatches patches(bands, options.num_threads);
    const std::vector<double> e(energies.data(), energies.data() + n_e);
    const std::vector<double> sorted_e = sorted_copy(e);
    BandArray N = BandArray::Zero(n_bands, n_e);
    BandArray dos = BandArray::Zero(n_bands, n_e);
    BandArray re_g = BandArray::Zero(n_bands, n_e);

#ifdef _OPENMP
    const int nthreads = options.num_threads > 0
                             ? options.num_threads
                             : omp_get_max_threads();
#else
    const int nthreads = 1;
#endif
    const Index total = n_bands * n_cubes;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        BandArray local_N = BandArray::Zero(n_bands, n_e);
        BandArray local_dos = BandArray::Zero(n_bands, n_e);
        BandArray local_re_g = BandArray::Zero(n_bands, n_e);
        std::vector<double> vol(n_e), regf(n_e), g(n_e);
        std::vector<std::size_t> near;
        std::vector<double> e_near, v_near, r_near, g_near;
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (Index flat = 0; flat < total; ++flat) {
            const Index band = flat / n_cubes;
            const Index cube = flat % n_cubes;
            if (mask) {
                const auto [i, j, k] = shape.unflat(cube);
                if (!(*mask)(band, i, j, k))
                    continue;
            }
            const hermite::Coefficients c = patches.patch(band, cube);
            if (!want_re_g && range_filter) {
                const PatchRange r = patch_range(c.data());
                if (!reaches_any(sorted_e, r)) {
                    // N only: 0 below the cube's range, the whole cube
                    // above (the sum of the leaves' dyadic volumes, 1
                    // exactly)
                    for (Index w = 0; w < n_e; ++w)
                        if (e[w] > r.hi)
                            local_N(band, w) += 1.0;
                    continue;
                }
            }
            std::fill(vol.begin(), vol.end(), 0.0);
            std::fill(regf.begin(), regf.end(), 0.0);
            std::fill(g.begin(), g.end(), 0.0);
            if (want_re_g) {
                // the energies far from the whole cube by one tensor rule;
                // only the others go through the leaves
                cube_far_energies(c.data(), e, vol, regf, near);
                if (!near.empty()) {
                    e_near.resize(near.size());
                    for (std::size_t i = 0; i < near.size(); ++i)
                        e_near[i] = e[near[i]];
                    v_near.assign(near.size(), 0.0);
                    r_near.assign(near.size(), 0.0);
                    g_near.assign(near.size(), 0.0);
                    cube_scan(c.data(),
                              build_leaf_decomposition(
                                  c.data(), options.max_depth),
                              e_near, v_near, r_near, g_near, true);
                    for (std::size_t i = 0; i < near.size(); ++i) {
                        vol[near[i]] += v_near[i];
                        regf[near[i]] += r_near[i];
                        g[near[i]] += g_near[i];
                    }
                }
            }
            else
                cube_scan(c.data(),
                          build_leaf_decomposition(c.data(),
                                                   options.max_depth),
                          e, vol, regf, g, false);
            for (Index w = 0; w < n_e; ++w) {
                local_N(band, w) += vol[w];
                local_re_g(band, w) += regf[w];
                local_dos(band, w) += g[w];
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            N += local_N;
            dos += local_dos;
            re_g += local_re_g;
        }
    }

    const double scale = shape.cube_volume() *
                         options.volume_prefactor * options.degeneracy;
    return {scale * N, scale * dos, scale * re_g};
}

BandNodeWeights band_node_weights(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask,
    bool want_re_g, bool range_filter)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands();
    const Index n_nodes = shape.n_nodes();
    const Index n_e = energies.size();
    check_mask(mask, n_bands, shape);
    const BandPatches patches(bands, options.num_threads);
    const std::vector<double> e(energies.data(), energies.data() + n_e);
    const std::vector<double> sorted_e = sorted_copy(e);
    const double scale = shape.cube_volume() *
                         options.volume_prefactor * options.degeneracy;
    BandNodeWeights out{
        Eigen::MatrixXd::Zero(n_bands * n_nodes, n_e),
        want_re_g ? Eigen::MatrixXd::Zero(n_bands * n_nodes, n_e)
                  : Eigen::MatrixXd()};
    const std::vector<std::vector<Index>> by_colour =
        colour_classes(shape);

#ifdef _OPENMP
    const int nthreads = options.num_threads > 0
                             ? options.num_threads
                             : omp_get_max_threads();
#else
    const int nthreads = 1;
#endif
    for (const std::vector<Index>& cubes : by_colour) {
        const Index total = n_bands * static_cast<Index>(cubes.size());
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<double> pv(8 * n_e), delta(8 * n_e);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
            for (Index flat = 0; flat < total; ++flat) {
                const Index band = flat / Index(cubes.size());
                const Index cube = cubes[flat % Index(cubes.size())];
                const auto [i, j, k] = shape.unflat(cube);
                if (mask && !(*mask)(band, i, j, k))
                    continue;
                const hermite::Coefficients c =
                    patches.patch(band, cube);
                if (!want_re_g && range_filter &&
                    !reaches_any(sorted_e, patch_range(c.data())))
                    continue;
                const std::vector<Leaf> leaves =
                    build_leaf_decomposition(c.data(),
                                             options.max_depth);
                std::fill(pv.begin(), pv.end(), 0.0);
                std::fill(delta.begin(), delta.end(), 0.0);
                cube_scan_corners(c.data(), leaves, e, pv, delta,
                                  want_re_g);
                for (int cc = 0; cc < 8; ++cc) {
                    const Index row =
                        band * n_nodes + shape.flat(i + (cc >> 2),
                                                    j + ((cc >> 1) & 1),
                                                    k + (cc & 1));
                    for (Index w = 0; w < n_e; ++w) {
                        out.delta(row, w) +=
                            scale * delta[cc * n_e + w];
                        if (want_re_g)
                            out.pv(row, w) += scale * pv[cc * n_e + w];
                    }
                }
            }
        }
    }
    return out;
}

void band_cube_phase_corners(
    const BandGrid& bands, const BandPatches& patches,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const std::vector<std::array<int, 3>>& lattice_vectors,
    const SpectraOptions& options, const BandCubeMask* mask,
    const std::vector<Index>* subset, bool want_re_g,
    detail::ProgressTracker* progress, const BandCubeSink& add)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands();
    const Index n_e = energies.size();
    const std::size_t n_r = lattice_vectors.size();
    check_mask(mask, n_bands, shape);
    const std::vector<double> e(energies.data(), energies.data() + n_e);
    const std::vector<double> sorted_e = sorted_copy(e);
    std::vector<std::array<double, 3>> theta(n_r);
    for (std::size_t r = 0; r < n_r; ++r)
        for (int a = 0; a < 3; ++a)
            theta[r][a] = 2.0 * M_PI * lattice_vectors[r][a] /
                          static_cast<double>(shape[a]);
    const box::PhaseTables tables(theta);
    std::vector<std::vector<Index>> by_colour = colour_classes(shape);
    if (subset) {
        std::vector<std::uint8_t> in(shape.n_cubes(), 0);
        for (Index p : *subset)
            in[p] = 1;
        for (std::vector<Index>& cls : by_colour)
            cls.erase(std::remove_if(cls.begin(), cls.end(),
                                     [&](Index p) { return !in[p]; }),
                      cls.end());
    }
#ifdef _OPENMP
    const int nthreads = options.num_threads > 0
                             ? options.num_threads
                             : omp_get_max_threads();
#else
    const int nthreads = 1;
#endif
    using Cx = std::complex<double>;
    for (const std::vector<Index>& cubes : by_colour) {
        if (cubes.empty())
            continue;
        const Index total = n_bands * static_cast<Index>(cubes.size());
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
        {
            std::vector<Cx> pv(n_r * 8 * n_e), delta(n_r * 8 * n_e);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
            for (Index flat = 0; flat < total; ++flat) {
                const Index band = flat / Index(cubes.size());
                const Index cube = cubes[flat % Index(cubes.size())];
                const auto [i, j, k] = shape.unflat(cube);
                if ((mask && !(*mask)(band, i, j, k)) ||
                    (progress && progress->stopped()))
                    continue;
                const hermite::Coefficients c =
                    patches.patch(band, cube);
                if (!want_re_g &&
                    !reaches_any(sorted_e, patch_range(c.data()))) {
                    if (progress)
                        progress->advance();
                    continue;
                }
                std::fill(pv.begin(), pv.end(), Cx(0.0));
                std::fill(delta.begin(), delta.end(), Cx(0.0));
                cube_phase_corners(c.data(), options.max_depth, e,
                                   tables, pv, delta, want_re_g);
                add(band, cube, pv, delta);
                if (progress)
                    progress->advance();
            }
        }
        if (progress)
            progress->check();
    }
}

std::vector<BandNodePhaseWeights> band_node_phase_weights(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const std::vector<std::array<int, 3>>& lattice_vectors,
    const SpectraOptions& options, const BandCubeMask* mask,
    bool want_re_g, detail::ProgressTracker* progress)
{
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands();
    const Index n_nodes = shape.n_nodes();
    const Index n_e = energies.size();
    const std::size_t n_r = lattice_vectors.size();
    const BandPatches patches(bands, options.num_threads);
    const double scale = shape.cube_volume() *
                         options.volume_prefactor * options.degeneracy;
    std::vector<BandNodePhaseWeights> out(n_r);
    for (auto& o : out) {
        o.delta = Eigen::MatrixXcd::Zero(n_bands * n_nodes, n_e);
        if (want_re_g)
            o.pv = Eigen::MatrixXcd::Zero(n_bands * n_nodes, n_e);
    }
    band_cube_phase_corners(
        bands, patches, energies, lattice_vectors, options, mask,
        nullptr, want_re_g, progress,
        [&](Index band, Index cube,
            const std::vector<std::complex<double>>& pv,
            const std::vector<std::complex<double>>& delta) {
            const auto [i, j, k] = shape.unflat(cube);
            for (std::size_t r = 0; r < n_r; ++r)
                for (int cc = 0; cc < 8; ++cc) {
                    const Index row =
                        band * n_nodes + shape.flat(i + (cc >> 2),
                                                    j + ((cc >> 1) & 1),
                                                    k + (cc & 1));
                    const std::size_t base = (r * 8 + cc) * n_e;
                    for (Index w = 0; w < n_e; ++w) {
                        out[r].delta(row, w) += scale * delta[base + w];
                        if (want_re_g)
                            out[r].pv(row, w) += scale * pv[base + w];
                    }
                }
        });
    return out;
}

BandDos band_dos(const BandGrid& bands,
                 const Eigen::Ref<const Eigen::VectorXd>& energies,
                 const SpectraOptions& options,
                 const BandCubeMask* mask)
{
    BandIntegrals r =
        band_integrals(bands, energies, options, mask, false);
    return {energies, std::move(r.N), std::move(r.dos)};
}

BandGreens band_greens(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask)
{
    BandIntegrals r =
        band_integrals(bands, energies, options, mask, true);
    return {energies, std::move(r.re_g), -M_PI * r.dos};
}

BandDeltaWeights band_delta_weights(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands();
    const Index n_cubes = shape.n_cubes();
    const Index n_e = energies.size();
    check_mask(mask, n_bands, shape);
    const BandPatches patches(bands, options.num_threads);
    const std::vector<double> e(energies.data(), energies.data() + n_e);
    const std::vector<double> sorted_e = sorted_copy(e);
    const double scale = shape.cube_volume() *
                         options.volume_prefactor * options.degeneracy;

    // One entry per (energy, band, node, cube): each cube's share of a
    // node's weight. They are sorted and summed in a fixed order below, so
    // that the result does not depend on the threads.
    struct Entry
    {
        Index w, band, node, cube;
        double value;
    };
    std::vector<std::vector<Entry>> per_thread;
#ifdef _OPENMP
    const int nthreads = options.num_threads > 0
                             ? options.num_threads
                             : omp_get_max_threads();
#else
    const int nthreads = 1;
#endif
    per_thread.resize(nthreads);
    const Index total = n_bands * n_cubes;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
#ifdef _OPENMP
        std::vector<Entry>& mine = per_thread[omp_get_thread_num()];
#else
        std::vector<Entry>& mine = per_thread[0];
#endif
        std::vector<double> pv(8 * n_e), delta(8 * n_e);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (Index flat = 0; flat < total; ++flat) {
            const Index band = flat / n_cubes;
            const Index cube = flat % n_cubes;
            const auto [i, j, k] = shape.unflat(cube);
            if (mask && !(*mask)(band, i, j, k))
                continue;
            const hermite::Coefficients c = patches.patch(band, cube);
            if (!reaches_any(sorted_e, patch_range(c.data())))
                continue;
            const std::vector<Leaf> leaves =
                build_leaf_decomposition(c.data(), options.max_depth);
            std::fill(delta.begin(), delta.end(), 0.0);
            cube_scan_corners(c.data(), leaves, e, pv, delta, false);
            for (int cc = 0; cc < 8; ++cc) {
                const Index node = shape.flat(
                    i + (cc >> 2), j + ((cc >> 1) & 1), k + (cc & 1));
                for (Index w = 0; w < n_e; ++w)
                    if (delta[cc * n_e + w] != 0.0)
                        mine.push_back(
                            {w, band, node, cube, delta[cc * n_e + w]});
            }
        }
    }

    std::vector<Entry> all;
    for (std::vector<Entry>& v : per_thread) {
        all.insert(all.end(), v.begin(), v.end());
        std::vector<Entry>().swap(v);
    }
    std::sort(all.begin(), all.end(),
              [](const Entry& a, const Entry& b) {
                  return std::tie(a.w, a.band, a.node, a.cube) <
                         std::tie(b.w, b.band, b.node, b.cube);
              });
    BandDeltaWeights out;
    out.energies = energies;
    out.start.assign(1, 0);
    std::size_t p = 0;
    for (Index w = 0; w < n_e; ++w) {
        while (p < all.size() && all[p].w == w) {
            double sum = 0.0;
            const Index band = all[p].band, node = all[p].node;
            for (; p < all.size() && all[p].w == w &&
                   all[p].band == band && all[p].node == node;
                 ++p)
                sum += all[p].value;
            out.band.push_back(band);
            out.node.push_back(node);
            out.value.push_back(scale * sum);
        }
        out.start.push_back(static_cast<Index>(out.band.size()));
    }
    return out;
}

BandVelocityDos band_velocity_dos(
    const BandGrid& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandCubeMask* mask)
{
    if (options.max_depth < 0)
        throw InvalidInput("max_depth must be >= 0");
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands();
    const Index n_cubes = shape.n_cubes();
    const Index n_e = energies.size();
    check_mask(mask, n_bands, shape);
    const BandPatches patches(bands, options.num_threads);
    const std::vector<double> e(energies.data(), energies.data() + n_e);
    const std::vector<double> sorted_e = sorted_copy(e);
    // dE/du_a = N_a dP/dx_a: the patch is in cube-local coordinates
    const double n_a[3] = {double(shape[0]), double(shape[1]),
                           double(shape[2])};
    // the components (00, 11, 22, 12, 02, 01)
    static constexpr int A_[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int B_[6] = {0, 1, 2, 2, 2, 1};

    std::vector<BandArray> tensor(6, BandArray::Zero(n_bands, n_e));
    BandArray dos = BandArray::Zero(n_bands, n_e);
#ifdef _OPENMP
    const int nthreads = options.num_threads > 0
                             ? options.num_threads
                             : omp_get_max_threads();
#endif
    const Index total = n_bands * n_cubes;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<BandArray> local_t(6,
                                       BandArray::Zero(n_bands, n_e));
        BandArray local_dos = BandArray::Zero(n_bands, n_e);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (Index flat = 0; flat < total; ++flat) {
            const Index band = flat / n_cubes;
            const Index cube = flat % n_cubes;
            if (mask) {
                const auto [i, j, k] = shape.unflat(cube);
                if (!(*mask)(band, i, j, k))
                    continue;
            }
            const hermite::Coefficients c = patches.patch(band, cube);
            if (!reaches_any(sorted_e, patch_range(c.data())))
                continue;
            const std::vector<Leaf> leaves =
                build_leaf_decomposition(c.data(), options.max_depth);
            cube_scan_points(
                c.data(), leaves, e,
                [&](std::size_t w, const std::array<double, 3>& x,
                    double weight) {
                    const std::array<double, 3> gx =
                        line::patch_gradient(c.data(), x);
                    const double gu[3] = {
                        n_a[0] * gx[0], n_a[1] * gx[1], n_a[2] * gx[2]};
                    for (int q = 0; q < 6; ++q)
                        local_t[q](band, Index(w)) +=
                            weight * gu[A_[q]] * gu[B_[q]];
                    local_dos(band, Index(w)) += weight;
                });
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (int q = 0; q < 6; ++q)
                tensor[q] += local_t[q];
            dos += local_dos;
        }
    }
    const double scale = shape.cube_volume() *
                         options.volume_prefactor * options.degeneracy;
    BandVelocityDos out;
    out.energies = energies;
    for (BandArray& t : tensor)
        out.tensor.push_back(scale * t);
    out.dos = scale * dos;
    return out;
}

} // namespace tres_serols
