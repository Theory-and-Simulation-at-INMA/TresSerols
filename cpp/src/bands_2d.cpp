#include "tres_serols/bands_2d.hpp"

#include "band_integrals.hpp"
#include "chunks.hpp"
#include "patch_2d.hpp"
#include "threads.hpp"
#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

using boost::math::double_constants::pi;

namespace tres_serols
{

BandGrid2D::BandGrid2D(StridedView<const double, 3> values,
                       StridedView<const double, 4> gradients)
    : values_(values), gradients_(gradients)
{
    if (gradients.shape(0) != values.shape(0) ||
        gradients.shape(1) != values.shape(1) ||
        gradients.shape(2) != values.shape(2) ||
        gradients.shape(3) != 2)
        throw InvalidInput(
            "gradients must have shape (n_bands, Na, Nb, 2)");
    if (values.shape(0) < 1)
        throw InvalidInput("there must be at least one band");
    if (values.shape(1) < 2 || values.shape(2) < 2)
        throw InvalidInput(
            "the grid must have at least 2 nodes per axis");
    for (Index b = 0; b < values.shape(0); ++b)
        for (Index i = 0; i < values.shape(1); ++i)
            for (Index j = 0; j < values.shape(2); ++j)
                if (!std::isfinite(values(b, i, j)) ||
                    !std::isfinite(gradients(b, i, j, 0)) ||
                    !std::isfinite(gradients(b, i, j, 1)))
                    throw InvalidInput(
                        "the values and gradients must be finite");
}

namespace
{

using patch_2d::square_patch;

// N, g and (with want_re_g) Re G of every band at every energy, unscaled
// (one state per band over the zone).
void scan(const BandGrid2D& bands, const Eigen::VectorXd& energies,
          const SpectraOptions& options, const BandSquareMask* mask,
          bool want_re_g, BandArray& N, BandArray& dos, BandArray& re_g)
{
    const Index n_bands = bands.n_bands(), na = bands.n_a(),
                nb = bands.n_b(), n_e = energies.size();
    if (mask && (mask->shape(0) != n_bands || mask->shape(1) != na ||
                 mask->shape(2) != nb))
        throw InvalidInput(
            "the mask must have shape (n_bands, Na, Nb)");
    N = BandArray::Zero(n_bands, n_e);
    dos = BandArray::Zero(n_bands, n_e);
    re_g = BandArray::Zero(n_bands, n_e);
    const double area = 1.0 / double(na * nb);
    // per chunk of a band's squares, its N, g and Re G (chunks.hpp)
    const Chunks chunks(n_bands, na * nb, 3 * n_e * sizeof(double));
    std::vector<double> sums(3 * chunks.size() * n_e, 0.0);
#pragma omp parallel num_threads(thread_count(options.num_threads))
    {
        std::vector<patch_2d::Leaf> leaves;
        std::vector<std::array<double, 2>> ranges;
#pragma omp for schedule(dynamic)
        for (Index ch = 0; ch < chunks.size(); ++ch) {
            const Index b = chunks.group(ch);
            double* const tN = &sums[3 * ch * n_e];
            double* const tg = tN + n_e;
            double* const tr = tg + n_e;
            for (Index s = chunks.begin(ch); s < chunks.end(ch); ++s) {
                const Index i = s / nb, j = s % nb;
                if (mask && !(*mask)(b, i, j))
                    continue;
                const patch_2d::Coefficients c =
                    square_patch(bands, b, i, j);
                const auto range = patch_2d::range(c);
                // the leaves, only if some energy falls inside the
                // range
                bool inside = false;
                for (Index w = 0; w < n_e && !inside; ++w)
                    inside = energies[w] >= range[0] &&
                             energies[w] <= range[1];
                leaves.clear();
                ranges.clear();
                if (inside) {
                    patch_2d::decompose(c, 0.0, 1.0, 0.0, 1.0, 0,
                                        options.max_depth, leaves);
                    for (const auto& l : leaves)
                        ranges.push_back(patch_2d::range(
                            patch_2d::restrict_2d(c, l.x0, l.x1 - l.x0,
                                                  l.y0, l.y1 - l.y0)));
                }
                for (Index w = 0; w < n_e; ++w) {
                    const double W = energies[w];
                    double sn = 0.0, sg = 0.0, sr = 0.0;
                    if (W < range[0] || W > range[1]) {
                        // no crossing: N a step, g = 0, Re G along whole
                        // lines
                        if (W > range[1])
                            sn = 1.0;
                        if (want_re_g) {
                            double n, g;
                            patch_2d::leaf_integrals(
                                c,
                                {0.0, 1.0, 0.0, 1.0, 0, true,
                                 std::numeric_limits<
                                     double>::infinity()},
                                W, true, n, g, sr);
                        }
                    }
                    else
                        for (std::size_t k = 0; k < leaves.size();
                             ++k) {
                            const auto& l = leaves[k];
                            const double la =
                                (l.x1 - l.x0) * (l.y1 - l.y0);
                            if (!want_re_g && (W < ranges[k][0] ||
                                               W > ranges[k][1])) {
                                if (W > ranges[k][1])
                                    sn += la;
                                continue;
                            }
                            double n, g, r;
                            patch_2d::leaf_integrals(c, l, W, want_re_g,
                                                     n, g, r);
                            sn += n;
                            sg += g;
                            sr += r;
                        }
                    tN[w] += area * sn;
                    tg[w] += area * sg;
                    tr[w] += area * sr;
                }
            }
        }
    }
    for (Index ch = 0; ch < chunks.size(); ++ch) {
        const Index b = chunks.group(ch);
        const double* const s = &sums[3 * ch * n_e];
        for (Index w = 0; w < n_e; ++w) {
            N(b, w) += s[w];
            dos(b, w) += s[n_e + w];
            re_g(b, w) += s[2 * n_e + w];
        }
    }
}

} // namespace

BandDos band_dos(const BandGrid2D& bands,
                 const Eigen::Ref<const Eigen::VectorXd>& energies,
                 const SpectraOptions& options,
                 const BandSquareMask* mask)
{
    check_spectra_options(options);
    BandDos out;
    out.energies = energies;
    BandArray re_g;
    scan(bands, out.energies, options, mask, false, out.N, out.dos,
         re_g);
    const double scale = options.volume_prefactor * options.degeneracy;
    out.N *= scale;
    out.dos *= scale;
    return out;
}

BandGreens band_greens(
    const BandGrid2D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandSquareMask* mask)
{
    check_spectra_options(options);
    BandGreens out;
    out.energies = energies;
    BandArray N, dos;
    scan(bands, out.energies, options, mask, true, N, dos, out.re_g);
    const double scale = options.volume_prefactor * options.degeneracy;
    out.re_g *= scale;
    out.im_g = -pi * scale * dos;
    return out;
}

BandDeltaWeights band_delta_weights(
    const BandGrid2D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandSquareMask* mask)
{
    check_spectra_options(options);
    const Index n_bands = bands.n_bands(), na = bands.n_a(),
                nb = bands.n_b(), n_e = energies.size();
    if (mask && (mask->shape(0) != n_bands || mask->shape(1) != na ||
                 mask->shape(2) != nb))
        throw InvalidInput(
            "the mask must have shape (n_bands, Na, Nb)");
    const std::vector<double> e(energies.data(), energies.data() + n_e);
    const double scale =
        options.volume_prefactor * options.degeneracy / double(na * nb);

    // One entry per (energy, band, node, square): each square's share of a
    // node's weight, sorted and summed in a fixed order below, so that the
    // result does not depend on the threads.
    struct Entry
    {
        Index w, band, node, square;
        double value;
    };
    const int nthreads = thread_count(options.num_threads);
    std::vector<std::vector<Entry>> per_thread(nthreads);
    const Index total = n_bands * na * nb;
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<Entry>& mine = per_thread[thread_id()];
        std::vector<double> acc(4 * n_e);
#pragma omp for schedule(dynamic)
        for (Index flat = 0; flat < total; ++flat) {
            const Index b = flat / (na * nb), i = (flat / nb) % na,
                        j = flat % nb;
            if (mask && !(*mask)(b, i, j))
                continue;
            const patch_2d::Coefficients c =
                square_patch(bands, b, i, j);
            const auto range = patch_2d::range(c);
            bool inside = false;
            for (Index w = 0; w < n_e && !inside; ++w)
                inside = e[w] >= range[0] && e[w] <= range[1];
            if (!inside)
                continue;
            const patch_2d::SquareLeaves sl =
                patch_2d::square_leaves(c, options.max_depth);
            std::fill(acc.begin(), acc.end(), 0.0);
            patch_2d::square_points(
                c, sl, e.data(), e.size(),
                [&](std::size_t w, double x, double y, double weight) {
                    // corner (a, b) = (cc >> 1, cc & 1)
                    acc[0 * n_e + w] += weight * (1.0 - x) * (1.0 - y);
                    acc[1 * n_e + w] += weight * (1.0 - x) * y;
                    acc[2 * n_e + w] += weight * x * (1.0 - y);
                    acc[3 * n_e + w] += weight * x * y;
                });
            for (int cc = 0; cc < 4; ++cc) {
                const Index node =
                    ((i + (cc >> 1)) % na) * nb + (j + (cc & 1)) % nb;
                for (Index w = 0; w < n_e; ++w)
                    if (acc[cc * n_e + w] != 0.0)
                        mine.push_back({w, b, node, flat % (na * nb),
                                        acc[cc * n_e + w]});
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
                  return std::tie(a.w, a.band, a.node, a.square) <
                         std::tie(b.w, b.band, b.node, b.square);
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
    const BandGrid2D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandSquareMask* mask)
{
    check_spectra_options(options);
    const Index n_bands = bands.n_bands(), na = bands.n_a(),
                nb = bands.n_b(), n_e = energies.size();
    if (mask && (mask->shape(0) != n_bands || mask->shape(1) != na ||
                 mask->shape(2) != nb))
        throw InvalidInput(
            "the mask must have shape (n_bands, Na, Nb)");
    const std::vector<double> e(energies.data(), energies.data() + n_e);

    // the components (00, 11, 01) and g, per chunk of a band's squares
    // (chunks.hpp)
    const Chunks chunks(n_bands, na * nb, 4 * n_e * sizeof(double));
    std::vector<double> sums(4 * chunks.size() * n_e, 0.0);
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
    for (Index ch = 0; ch < chunks.size(); ++ch) {
        const Index b = chunks.group(ch);
        double* const local_t = &sums[4 * ch * n_e];
        double* const local_dos = local_t + 3 * n_e;
        for (Index s = chunks.begin(ch); s < chunks.end(ch); ++s) {
            const Index i = s / nb, j = s % nb;
            if (mask && !(*mask)(b, i, j))
                continue;
            const patch_2d::Coefficients c =
                square_patch(bands, b, i, j);
            const auto range = patch_2d::range(c);
            bool inside = false;
            for (Index w = 0; w < n_e && !inside; ++w)
                inside = e[w] >= range[0] && e[w] <= range[1];
            if (!inside)
                continue;
            const patch_2d::SquareLeaves sl =
                patch_2d::square_leaves(c, options.max_depth);
            patch_2d::square_points(
                c, sl, e.data(), e.size(),
                [&](std::size_t w, double x, double y, double weight) {
                    // the patch's gradient in square-local coordinates,
                    // then dE/du_a = N_a dP/dx_a
                    double px[4] = {1.0, x, x * x, x * x * x};
                    double py[4] = {1.0, y, y * y, y * y * y};
                    double gx = 0.0, gy = 0.0;
                    for (int m = 0; m < 4; ++m)
                        for (int n = 0; n < 4; ++n) {
                            if (m > 0)
                                gx += c[m][n] * m * px[m - 1] * py[n];
                            if (n > 0)
                                gy += c[m][n] * px[m] * n * py[n - 1];
                        }
                    const double ga = double(na) * gx,
                                 gb = double(nb) * gy;
                    local_t[w] += weight * ga * ga;
                    local_t[n_e + Index(w)] += weight * gb * gb;
                    local_t[2 * n_e + Index(w)] += weight * ga * gb;
                    local_dos[w] += weight;
                });
        }
    }
    std::vector<BandArray> tensor(3, BandArray::Zero(n_bands, n_e));
    BandArray dos = BandArray::Zero(n_bands, n_e);
    for (Index ch = 0; ch < chunks.size(); ++ch) {
        const Index b = chunks.group(ch);
        const double* const s = &sums[4 * ch * n_e];
        for (int q = 0; q < 3; ++q)
            for (Index w = 0; w < n_e; ++w)
                tensor[q](b, w) += s[q * n_e + w];
        for (Index w = 0; w < n_e; ++w)
            dos(b, w) += s[3 * n_e + w];
    }
    const double scale =
        options.volume_prefactor * options.degeneracy / double(na * nb);
    BandVelocityDos out;
    out.energies = energies;
    for (BandArray& t : tensor)
        out.tensor.push_back(scale * t);
    out.dos = scale * dos;
    return out;
}

} // namespace tres_serols
