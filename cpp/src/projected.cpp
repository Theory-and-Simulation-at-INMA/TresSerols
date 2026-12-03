// Projected quantities of the phonon bands (phonon_pdos,
// phonon_greens_matrix): every channel's weights are gathered at the grid
// nodes as band-space matrices (banded: the bands' own diagonal, the
// touching pairs' adjacent entries and the acoustic block's 3x3), rotated
// from the blocks' frames into each node's eigenvectors, and contracted
//   Gamma(R, E) = sum_m e^{2 pi i q_m.R} U_m Wt_m(R, E) U_m^H.
#include "tres_serols/phonons.hpp"

#include "band_integrals.hpp"
#include "band_patches.hpp"
#include "block3_quadrature.hpp"
#include "blocks.hpp"
#include "degenerate_groups.hpp"
#include "gamma.hpp"
#include "pair_quadrature.hpp"
#include "phonon_setup.hpp"
#include "progress.hpp"
#include "threads.hpp"
#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

using boost::math::double_constants::pi;
using boost::math::double_constants::two_pi;

namespace tres_serols
{

Eigen::MatrixXcd PhononGreensMatrix::greens(Index w) const
{
    return pv[w] - std::complex<double>(0.0, pi) * delta[w];
}

namespace
{

// The band-space weights at the nodes for a chunk of energies, per R:
// banded slots (the diagonal, the entries next to it, and (0, 2), (2, 0)
// of the acoustic block), part 0 the delta part, part 1 the PV part. They
// are kept per node plane (the nodes (i, ., .), contiguous in the flat
// order): a plane is allocated while the cubes around it are integrated
// and released once contracted.
class NodeWeights
{
public:
    NodeWeights(Index n_R, const GridShape& shape, Index n_bands,
                Index n_e, bool want_re_g)
        : n_R_(n_R),
          plane_(shape[1] * shape[2]),
          n_b_(n_bands),
          n_e_(n_e),
          want_re_g_(want_re_g),
          planes_(shape[0])
    {
    }

    // with the degenerate groups' averaging: the single bands' weights
    // kept apart (per node and band, laid out as the diagonal slots),
    // until fold_single adds their group means to the diagonal
    void keep_single_apart()
    {
        single_.resize(planes_.size());
    }
    bool single_apart() const
    {
        return !single_.empty();
    }

    // the plane's weights, zero (if not yet allocated)
    void allocate(Index p)
    {
        std::array<std::vector<std::complex<double>>, 2>& d =
            planes_[p];
        if (!d[0].empty())
            return;
        const std::size_t size = n_R_ * plane_ * slots() * n_e_;
        for (int part = 0; part < 2; ++part)
            if (has(part)) {
                d[part].assign(size, 0.0);
                if (single_apart())
                    single_[p][part].assign(n_R_ * plane_ * n_b_ * n_e_,
                                            0.0);
            }
    }
    void release(Index p)
    {
        for (std::vector<std::complex<double>>& d : planes_[p])
            std::vector<std::complex<double>>().swap(d);
        if (single_apart())
            for (std::vector<std::complex<double>>& d : single_[p])
                std::vector<std::complex<double>>().swap(d);
    }

    // a single band's weights at a node, as `at` for its diagonal slot
    std::complex<double>* single_at(int part, Index r, Index node,
                                    Index band)
    {
        return single_[node / plane_][part].data() +
               (((node % plane_) * n_b_ + band) * n_R_ + r) * n_e_;
    }
    // plane p's single-band weights into its diagonal slots, each band's
    // replaced by the mean over its degenerate group at the node
    void fold_single(Index p, const detail::DegenerateGroups& groups)
    {
        const Index len = n_R_ * n_e_;
        for (int part = 0; part < 2; ++part) {
            if (!has(part))
                continue;
            const std::complex<double>* src = single_[p][part].data();
            std::complex<double>* dst = planes_[p][part].data();
            for (Index l = 0; l < plane_; ++l)
                groups.add_means(p * plane_ + l, src + l * n_b_ * len,
                                 dst + l * slots() * len, len, len);
        }
    }

    Index slots() const
    {
        return 3 * n_b_;
    }
    Index n_e() const
    {
        return n_e_;
    }
    bool has(int part) const
    {
        return part == 0 || want_re_g_;
    }
    // the nodes of plane p: plane_size() of them from p plane_size()
    Index plane_size() const
    {
        return plane_;
    }

    // the slot of band-space entry (i, j)
    Index slot(Index i, Index j) const
    {
        if (i == j)
            return i;
        if (j == i + 1)
            return n_b_ + i;
        if (i == j + 1)
            return 2 * n_b_ - 1 + j;
        if (i == 0 && j == 2)
            return 3 * n_b_ - 2;
        if (i == 2 && j == 0)
            return 3 * n_b_ - 1;
        throw std::logic_error("NodeWeights: entry outside the band");
    }
    // the band-space entry (i, j) of a slot (the inverse of `slot`)
    std::array<Index, 2> entry(Index s) const
    {
        if (s < n_b_)
            return {s, s};
        if (s < 2 * n_b_ - 1)
            return {s - n_b_, s - n_b_ + 1};
        if (s < 3 * n_b_ - 2)
            return {s - (2 * n_b_ - 1) + 1, s - (2 * n_b_ - 1)};
        return s == 3 * n_b_ - 2 ? std::array<Index, 2>{0, 2}
                                 : std::array<Index, 2>{2, 0};
    }

    // (the node's plane must be allocated). Node-major, then slot, then
    // lattice vector: a cube's weights over the R are contiguous.
    std::complex<double>* at(int part, Index r, Index node, Index slot)
    {
        return planes_[node / plane_][part].data() +
               (((node % plane_) * slots() + slot) * n_R_ + r) * n_e_;
    }
    const std::complex<double>* at(int part, Index r, Index node,
                                   Index slot) const
    {
        return planes_[node / plane_][part].data() +
               (((node % plane_) * slots() + slot) * n_R_ + r) * n_e_;
    }

    // Adds the M x M block X (per R and energy, X[(r n_e + w) M^2 + M i +
    // j]) at bands b0 .. b0 + M - 1 of a node.
    // (the lattice vectors r0 <= r < r1 only)
    template<int M>
    void add_block(int part, Index node, Index b0,
                   const std::complex<double>* X, Index r0 = 0,
                   Index r1 = -1)
    {
        if (r1 < 0)
            r1 = n_R_;
        for (Index r = r0; r < r1; ++r)
            for (int i = 0; i < M; ++i)
                for (int j = 0; j < M; ++j) {
                    std::complex<double>* dst =
                        at(part, r, node, slot(b0 + i, b0 + j));
                    for (Index w = 0; w < n_e_; ++w)
                        dst[w] += X[(r * n_e_ + w) * M * M + M * i + j];
                }
    }

private:
    Index n_R_, plane_, n_b_, n_e_;
    bool want_re_g_;
    std::vector<std::array<std::vector<std::complex<double>>, 2>>
        planes_, single_;
};

std::vector<std::array<double, 3>> phases_of(
    const std::vector<std::array<int, 3>>& Rs, const GridShape& shape)
{
    std::vector<std::array<double, 3>> theta;
    for (const auto& R : Rs)
        theta.push_back({2.0 * pi * R[0] / double(shape[0]),
                         2.0 * pi * R[1] / double(shape[1]),
                         2.0 * pi * R[2] / double(shape[2])});
    return theta;
}

// Q C Q^H per R and energy for the corner moments C of a block, into X.
template<int M, class Moments>
void rotate(const blocks::Small<M>& Q, Index n_R, Index n_e,
            const Moments& C, std::vector<std::complex<double>>& X)
{
    X.resize(n_R * n_e * M * M);
    for (Index r = 0; r < n_R; ++r)
        for (Index w = 0; w < n_e; ++w) {
            const blocks::Small<M> Y = Q * C(r, w) * Q.adjoint();
            for (int i = 0; i < M; ++i)
                for (int j = 0; j < M; ++j)
                    X[(r * n_e + w) * M * M + M * i + j] = Y(i, j);
        }
}


// The blocks' leaf decompositions, per cube: they do not depend on the
// energies, so each is built once per run, on the first chunk that needs
// it (each cube is scanned by one thread at a time).
struct LeafCache
{
    std::map<BandPair,
             std::vector<std::optional<std::vector<PairLeaf>>>>
        pair;
    std::vector<std::optional<std::vector<Block3Leaf>>> acoustic;
};

// The bands' degenerate groups at the nodes, with
// PhononOptions::average_degenerate and some group of two bands or more;
// null otherwise.
std::shared_ptr<const detail::DegenerateGroups> degenerate_groups(
    const PhononGrid& grid, const PhononOptions& options)
{
    if (!options.average_degenerate)
        return nullptr;
    const BandGrid& bands = grid.bands;
    const GridShape& shape = bands.shape();
    auto groups = std::make_shared<const detail::DegenerateGroups>(
        shape.n_nodes(), bands.n_bands(), options.degenerate_tolerance,
        [&](Index m, Index b) {
            const auto [i, j, k] = shape.unflat(m);
            return bands.value(b, i, j, k);
        });
    return groups->any() ? groups : nullptr;
}

struct Context
{
    const detail::PhononSetup& setup;
    const PhononGrid& grid;
    const PhononOptions& options;
    std::vector<std::array<int, 3>> Rs;
    std::vector<std::array<double, 3>> theta;
    bool want_re_g;
    detail::ProgressTracker& progress;
    std::shared_ptr<LeafCache> leaves = std::make_shared<LeafCache>();
    std::shared_ptr<const detail::DegenerateGroups> groups =
        degenerate_groups(grid, options);
};

// --- the channels' weights -------------------------------------------

// The single bands on the cubes of a slab, straight into the nodes.
void add_single_bands(const Context& ctx, const BandPatches& patches,
                      const Eigen::VectorXd& E,
                      const std::vector<Index>& cubes, NodeWeights& nw)
{
    const BandGrid& bands = *ctx.setup.bands;
    const GridShape& shape = bands.shape();
    const Index n_bands = bands.n_bands(), n_e = nw.n_e();
    const Index n_R = ctx.Rs.size();
    const BandCubeMask single = BandCubeMask::row_major(
        ctx.setup.run.plan.single_cubes.data(),
        {n_bands, shape[0], shape[1], shape[2]});
    SpectraOptions so;
    so.max_depth = ctx.options.max_depth;
    so.volume_prefactor = ctx.options.volume_prefactor;
    so.num_threads = ctx.options.num_threads;
    const double scale =
        shape.cube_volume() * so.volume_prefactor * so.degeneracy;
    band_cube_phase_corners(
        bands, patches, E, ctx.Rs, so, &single, &cubes, ctx.want_re_g,
        &ctx.progress,
        [&](Index band, Index cube,
            const std::vector<std::complex<double>>& pv,
            const std::vector<std::complex<double>>& delta) {
            const auto [i, j, k] = shape.unflat(cube);
            for (int c = 0; c < 8; ++c) {
                const Index node = shape.flat(
                    i + (c >> 2), j + ((c >> 1) & 1), k + (c & 1));
                for (int part = 0; part < 2; ++part) {
                    if (!nw.has(part))
                        continue;
                    const std::complex<double>* src =
                        (part ? pv : delta).data();
                    // apart, for the degenerate groups' means
                    std::complex<double>* dst =
                        nw.single_apart()
                            ? nw.single_at(part, 0, node, band)
                            : nw.at(part, 0, node, band);
                    for (Index r = 0; r < n_R; ++r)
                        for (Index w = 0; w < n_e; ++w)
                            dst[r * n_e + w] +=
                                scale * src[(r * 8 + c) * n_e + w];
                }
            }
        });
}

// A block's corner moments (per cube, from `scan`) rotated into its nodes'
// eigenvectors: the cube's frame is the one closest to the block's
// eigenvectors at its first corner, corner c's to its own (Q_c).
template<int M, class Scan, class Moments>
void add_block_cubes(const Context& ctx, Index b0,
                     const std::vector<Index>& cubes, NodeWeights& nw,
                     Scan&& scan, Moments&& moments)
{
    const GridShape& shape = ctx.grid.bands.shape();
    const blocks::BlockSource<M> block(*ctx.setup.block_in, b0);
    const Index n_R = ctx.Rs.size(), n_e = nw.n_e();
    const double scale =
        shape.cube_volume() * ctx.options.volume_prefactor;
    const int nthreads = thread_count(ctx.options.num_threads);
    // The cubes in batches: each cube's scan and rotation in parallel,
    // then the rotated blocks added to the nodes in the cubes' order (so
    // that the sums do not depend on the threads).
    struct Rotated
    {
        bool done = false;
        std::array<Index, 8> node;
        std::array<std::array<std::vector<std::complex<double>>, 2>, 8>
            X;
    };
    // as many cubes per batch as about 256 MB of rotated blocks hold, at
    // least four per thread
    const double per_cube =
        8.0 * 2 * n_R * n_e * M * M * sizeof(std::complex<double>);
    const Index batch = std::max<Index>(4 * Index(nthreads),
                                        Index((256 << 20) / per_cube));
    std::vector<Rotated> out(
        std::min<Index>(batch, Index(cubes.size())));
    for (Index first = 0; first < Index(cubes.size()); first += batch) {
        const Index nb = std::min(batch, Index(cubes.size()) - first);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
        for (Index idx = 0; idx < nb; ++idx) {
            Rotated& o = out[idx];
            o.done = false;
            if (ctx.progress.stopped())
                continue;
            const Index p = cubes[first + idx];
            const auto [i, j, k] = shape.unflat(p);
            std::vector<std::complex<double>> pv, delta;
            scan(p, pv, delta);
            const blocks::Vectors<M> T = block.vectors(i, j, k);
            for (int c = 0; c < 8; ++c) {
                const Index ni = i + (c >> 2), nj = j + ((c >> 1) & 1),
                            nk = k + (c & 1);
                const blocks::Small<M> Q =
                    blocks::closest_frame<M>(block.vectors(ni, nj, nk),
                                             block.values(ni, nj, nk),
                                             T)
                        .Q;
                o.node[c] = shape.flat(ni, nj, nk);
                for (int part = 0; part < 2; ++part) {
                    if (!nw.has(part))
                        continue;
                    const std::vector<std::complex<double>>& src =
                        part ? pv : delta;
                    rotate<M>(
                        Q, n_R, n_e,
                        [&](Index r, Index w) {
                            return blocks::Small<M>(
                                scale * moments(src, r, c, w, n_e));
                        },
                        o.X[c][part]);
                }
            }
            o.done = true;
            ctx.progress.advance();
        }
        // in parallel over the lattice vectors, each in the cubes' order
        const Index n_chunks =
            std::min<Index>(4 * Index(nthreads), n_R);
#pragma omp parallel for schedule(dynamic) num_threads(nthreads)
        for (Index rc = 0; rc < n_chunks; ++rc) {
            const Index r0 = rc * n_R / n_chunks,
                        r1 = (rc + 1) * n_R / n_chunks;
            for (Index idx = 0; idx < nb; ++idx) {
                const Rotated& o = out[idx];
                if (!o.done)
                    continue;
                for (int c = 0; c < 8; ++c)
                    for (int part = 0; part < 2; ++part)
                        if (nw.has(part))
                            nw.add_block<M>(part, o.node[c], b0,
                                            o.X[c][part].data(), r0,
                                            r1);
            }
        }
        ctx.progress.check();
    }
}

void add_pairs(const Context& ctx, const Eigen::VectorXd& E,
               const std::vector<Index>& slab, NodeWeights& nw)
{
    const std::vector<double> e(E.data(), E.data() + E.size());
    const Index n_R = ctx.Rs.size();
    for (const auto& [pair, pp] : ctx.setup.pair_patches) {
        const GridMask& mask = ctx.setup.run.plan.pair_cubes.at(pair);
        std::vector<Index> cubes;
        for (Index p : slab)
            if (mask[p])
                cubes.push_back(p);
        auto& cached = ctx.leaves->pair[pair];
        if (cached.empty())
            cached.resize(ctx.grid.bands.shape().n_cubes());
        auto scan = [&, &pp = pp](
                        Index p, std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta) {
            const PairPatch patch{pp.S[p].data(),
                                  {pp.v[p][0].data(), pp.v[p][1].data(),
                                   pp.v[p][2].data()}};
            if (!cached[p])
                cached[p] = build_pair_leaf_decomposition(
                    patch, ctx.options.pair_max_depth);
            const std::vector<PairLeaf>& leaves = *cached[p];
            pv.assign(n_R * 8 * 4 * e.size(), 0.0);
            delta.assign(pv.size(), 0.0);
            pair_cube_scan_phase_corners(patch, leaves, e, ctx.theta,
                                         pv, delta, ctx.want_re_g);
        };
        // C_c = m0 1 + (m . sigma) / 2
        auto moments = [](const std::vector<std::complex<double>>& s,
                          Index r, int c, Index w, Index n_e) {
            auto m = [&](int k) {
                return s[((r * 8 + c) * 4 + k) * n_e + w];
            };
            const std::complex<double> i1(0.0, 1.0);
            blocks::Small<2> C;
            C << m(0) + 0.5 * m(3), 0.5 * (m(1) - i1 * m(2)),
                0.5 * (m(1) + i1 * m(2)), m(0) - 0.5 * m(3);
            return C;
        };
        add_block_cubes<2>(ctx, pair[0], cubes, nw, scan, moments);
    }
}

void add_acoustic_patches(const Context& ctx, const Eigen::VectorXd& E,
                          Index slab, NodeWeights& nw)
{
    const detail::PhononSetup& s = ctx.setup;
    const GridShape& shape = ctx.grid.bands.shape();
    const std::vector<double> e(E.data(), E.data() + E.size());
    const Index n_R = ctx.Rs.size();
    std::vector<Index> cubes;
    std::vector<Index> list_of(shape.n_cubes(), -1);
    for (std::size_t c = 0; c < s.acoustic_list.size(); ++c) {
        const auto& q = s.acoustic_list[c];
        const Index p = shape.flat(q[0], q[1], q[2]);
        if (shape.wrap(q[0], 0) == slab &&
            (*s.run.plan.acoustic_cubes)[p]) {
            cubes.push_back(p);
            list_of[p] = c;
        }
    }
    auto& cached = ctx.leaves->acoustic;
    if (cached.empty())
        cached.resize(s.acoustic_list.size());
    auto scan = [&](Index p, std::vector<std::complex<double>>& pv,
                    std::vector<std::complex<double>>& delta) {
        Block3Patch patch;
        for (int k = 0; k < BLOCK3_COMPONENTS; ++k)
            patch.H[k] = s.acoustic.coeffs[list_of[p]][k].data();
        auto& slot = cached[list_of[p]];
        if (!slot)
            slot = build_block3_leaf_decomposition(
                patch, ctx.options.acoustic_max_depth);
        const std::vector<Block3Leaf>& leaves = *slot;
        pv.assign(n_R * 8 * 9 * e.size(), 0.0);
        delta.assign(pv.size(), 0.0);
        block3_cube_scan_phase_corners(patch, leaves, e, ctx.theta, pv,
                                       delta, ctx.want_re_g);
    };
    auto moments = [](const std::vector<std::complex<double>>& src,
                      Index r, int c, Index w, Index n_e) {
        blocks::Small<3> C;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                C(i, j) = src[((r * 8 + c) * 9 + 3 * i + j) * n_e + w];
        return C;
    };
    add_block_cubes<3>(ctx, gamma::FIRST_BAND, cubes, nw, scan,
                       moments);
}

// the model's box, in cubes (for the progress)
constexpr double GAMMA_BOX_CUBES = 64.0;

// The model's weights at its box's nodes for the energies.
gamma::ModelNodeWeights gamma_model_weights(const Context& ctx,
                                            const Eigen::VectorXd& E)
{
    const detail::PhononSetup& s = ctx.setup;
    gamma::ModelNodeWeights mw = gamma::model_node_weights(
        *s.model, ctx.grid.bands.shape(), E, ctx.theta, 4,
        ctx.options.volume_prefactor, gamma::BOX, 24,
        ctx.options.num_threads, ctx.want_re_g);
    ctx.progress.advance(GAMMA_BOX_CUBES);
    return mw;
}

// The model's box nodes in plane p: their weights are in the frame at
// Gamma (closest frames Q_m) and carry the whole phase e^{2 pi i q.R} (the
// node phase at Gamma is 1), so the contraction's node phase is taken out
// here.
void add_gamma_model(const Context& ctx,
                     const gamma::ModelNodeWeights& mw, Index p,
                     NodeWeights& nw)
{
    const detail::PhononSetup& s = ctx.setup;
    const GridShape& shape = ctx.grid.bands.shape();
    const Index n_R = ctx.Rs.size(), n_e = nw.n_e();
    const blocks::BlockSource<3> block(*s.block_in, gamma::FIRST_BAND);
    const auto& g = *s.gamma_node;
    const blocks::Vectors<3> T0 = block.vectors(g[0], g[1], g[2]);
    const Index n_box = mw.nodes.size();
    std::vector<std::complex<double>> X;
    for (Index m = 0; m < n_box; ++m) {
        const Index i = g[0] + mw.nodes[m][0],
                    j = g[1] + mw.nodes[m][1],
                    k = g[2] + mw.nodes[m][2];
        if (shape.wrap(i, 0) != p)
            continue;
        const blocks::Small<3> Q =
            blocks::closest_frame<3>(block.vectors(i, j, k),
                                     block.values(i, j, k), T0)
                .Q;
        const Index node = shape.flat(i, j, k);
        std::vector<std::complex<double>> back(n_R);
        for (Index r = 0; r < n_R; ++r) {
            double q_R = 0.0;
            const Index idx[3] = {i, j, k};
            for (int a = 0; a < 3; ++a)
                q_R += (double(idx[a]) / double(shape[a]) +
                        ctx.grid.offset[a]) *
                       ctx.Rs[r][a];
            back[r] = std::polar(1.0, -2.0 * pi * q_R);
        }
        for (int part = 0; part < 2; ++part) {
            if (!nw.has(part))
                continue;
            const std::vector<std::complex<double>>& src =
                part ? mw.pv : mw.delta;
            rotate<3>(
                Q, n_R, n_e,
                [&](Index r, Index w) {
                    blocks::Small<3> C;
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                            C(a, b) =
                                src[((r * n_box + m) * 9 + 3 * a + b) *
                                        n_e +
                                    w];
                    return blocks::Small<3>(back[r] * C);
                },
                X);
            nw.add_block<3>(part, node, gamma::FIRST_BAND, X.data());
        }
    }
}

// The bands treated at Gamma (nonanalytic_at_gamma): their models'
// weights at the fit's nodes in plane p, with the whole phase e^{2 pi i
// q.R} (the node phase at Gamma is 1), so the contraction's node phase is
// taken out here, as for the acoustic model.
void add_polar(const Context& ctx,
               const std::vector<polar::HybridModel<3>>& models,
               const std::vector<polar::ProjectedWeights<3>>& weights,
               Index p, NodeWeights& nw)
{
    const GridShape& shape = ctx.grid.bands.shape();
    const Index n_R = ctx.Rs.size(), n_e = nw.n_e();
    const auto& g = *ctx.setup.polar_node;
    const double scale =
        shape.cube_volume() * ctx.options.volume_prefactor;
    for (std::size_t b = 0; b < models.size(); ++b) {
        const polar::ProjectedWeights<3>& pw = weights[b];
        const Index band = models[b].band, n_nodes = pw.nodes.size();
        for (Index m = 0; m < n_nodes; ++m) {
            const Index i = g[0] + pw.nodes[m][0],
                        j = g[1] + pw.nodes[m][1],
                        k = g[2] + pw.nodes[m][2];
            if (shape.wrap(i, 0) != p)
                continue;
            const Index node = shape.flat(i, j, k);
            std::vector<std::complex<double>> back(n_R);
            for (Index r = 0; r < n_R; ++r) {
                double q_R = 0.0;
                const Index idx[3] = {i, j, k};
                for (int a = 0; a < 3; ++a)
                    q_R += (double(idx[a]) / double(shape[a]) +
                            ctx.grid.offset[a]) *
                           ctx.Rs[r][a];
                back[r] = std::polar(scale, -two_pi * q_R);
            }
            for (int part = 0; part < 2; ++part) {
                if (!nw.has(part))
                    continue;
                const std::complex<double>* src =
                    (part ? pw.pv : pw.delta).data();
                std::complex<double>* dst =
                    nw.single_apart()
                        ? nw.single_at(part, 0, node, band)
                        : nw.at(part, 0, node, band);
                for (Index r = 0; r < n_R; ++r)
                    for (Index w = 0; w < n_e; ++w)
                        dst[r * n_e + w] +=
                            back[r] * src[(r * n_nodes + m) * n_e + w];
            }
        }
    }
}

// The pairs treated at Gamma: per node of plane p, the moments' 2 x 2
// C_m = m_0 1 + (m . sigma) / 2 in the frame closest to the model's
// reference, rotated into the node's eigenvectors, the node phase taken
// out as for the single bands.
void add_polar_pairs(
    const Context& ctx,
    const std::vector<polar::PairModelOf<polar::HybridModel<3>>>&
        models,
    const std::vector<polar::ProjectedWeights<3>>& weights, Index p,
    NodeWeights& nw)
{
    const GridShape& shape = ctx.grid.bands.shape();
    const Index n_R = ctx.Rs.size(), n_e = nw.n_e();
    const auto& g = *ctx.setup.polar_node;
    const double scale =
        shape.cube_volume() * ctx.options.volume_prefactor;
    std::vector<std::complex<double>> X;
    for (std::size_t b = 0; b < models.size(); ++b) {
        const polar::PairModelOf<polar::HybridModel<3>>& model =
            models[b];
        const polar::ProjectedWeights<3>& pw = weights[b];
        const blocks::BlockSource<2> block(*ctx.setup.block_in,
                                           model.band);
        const Index n_nodes = pw.nodes.size();
        for (Index m = 0; m < n_nodes; ++m) {
            const Index i = g[0] + pw.nodes[m][0],
                        j = g[1] + pw.nodes[m][1],
                        k = g[2] + pw.nodes[m][2];
            if (shape.wrap(i, 0) != p)
                continue;
            const Index node = shape.flat(i, j, k);
            const blocks::Small<2> Q =
                blocks::closest_frame<2>(block.vectors(i, j, k),
                                         block.values(i, j, k),
                                         model.reference)
                    .Q;
            std::vector<std::complex<double>> back(n_R);
            for (Index r = 0; r < n_R; ++r) {
                double q_R = 0.0;
                const Index idx[3] = {i, j, k};
                for (int a = 0; a < 3; ++a)
                    q_R += (double(idx[a]) / double(shape[a]) +
                            ctx.grid.offset[a]) *
                           ctx.Rs[r][a];
                back[r] = std::polar(scale, -two_pi * q_R);
            }
            for (int part = 0; part < 2; ++part) {
                if (!nw.has(part))
                    continue;
                const std::vector<std::complex<double>>& src =
                    part ? pw.pv : pw.delta;
                rotate<2>(
                    Q, n_R, n_e,
                    [&](Index r, Index w) {
                        auto mk = [&](int c) {
                            return src[((r * n_nodes + m) * 4 + c) *
                                           n_e +
                                       w];
                        };
                        const std::complex<double> i1(0.0, 1.0);
                        blocks::Small<2> C;
                        C << mk(0) + 0.5 * mk(3),
                            0.5 * (mk(1) - i1 * mk(2)),
                            0.5 * (mk(1) + i1 * mk(2)),
                            mk(0) - 0.5 * mk(3);
                        return blocks::Small<2>(back[r] * C);
                    },
                    X);
                nw.add_block<2>(part, node, model.band, X.data());
            }
        }
    }
}

// --- the contraction -------------------------------------------------

// The eigenvectors at the nodes side by side: column m n + b is U_m[:, b].
Eigen::MatrixXcd stacked_eigenvectors(const PhononGrid& grid)
{
    const GridShape& shape = grid.bands.shape();
    const Index n = grid.bands.n_bands(), n_nodes = shape.n_nodes();
    const auto& U = *grid.eigenvectors;
    Eigen::MatrixXcd out(n, n * n_nodes);
    for (Index m = 0; m < n_nodes; ++m) {
        const auto [i, j, k] = shape.unflat(m);
        for (Index b = 0; b < n; ++b)
            for (Index a = 0; a < n; ++a)
                out(a, m * n + b) = U(i, j, k, a, b);
    }
    return out;
}

// e^{2 pi i q_m.R} per node of plane p (nodes (p, j, k), in order), as
// the product of one factor per axis
std::vector<std::complex<double>> plane_phases(
    const PhononGrid& grid, const std::array<int, 3>& R, Index p)
{
    const GridShape& shape = grid.bands.shape();
    auto factor = [&](int a, Index i) {
        return std::polar(
            1.0, 2.0 * pi *
                     (double(i) / double(shape[a]) + grid.offset[a]) *
                     R[a]);
    };
    std::vector<std::complex<double>> fb(shape[1]), fc(shape[2]);
    for (Index j = 0; j < shape[1]; ++j)
        fb[j] = factor(1, j);
    for (Index k = 0; k < shape[2]; ++k)
        fc[k] = factor(2, k);
    const std::complex<double> fa = factor(0, p);
    std::vector<std::complex<double>> out(shape[1] * shape[2]);
    for (Index j = 0; j < shape[1]; ++j) {
        const std::complex<double> ab = fa * fb[j];
        for (Index k = 0; k < shape[2]; ++k)
            out[j * shape[2] + k] = ab * fc[k];
    }
    return out;
}

// Column b of U_m Wt_m (Wt banded) at energy w, times `phase`, into y.
void times_weights(const Eigen::MatrixXcd& U, Index m, Index n,
                   const NodeWeights& nw, int part, Index r, Index w,
                   std::complex<double> phase,
                   std::complex<double>* y /* n x n column-major */)
{
    auto u = [&](Index a, Index b) { return U(a, m * n + b); };
    auto wt = [&](Index i, Index j) {
        return nw.at(part, r, m, nw.slot(i, j))[w];
    };
    for (Index b = 0; b < n; ++b) {
        std::complex<double> c0 = phase * wt(b, b), cm = 0.0, cp = 0.0,
                             cx = 0.0;
        if (b > 0)
            cm = phase * wt(b - 1, b);
        if (b + 1 < n)
            cp = phase * wt(b + 1, b);
        Index bx = -1; // the acoustic block's (0, 2) and (2, 0)
        if (n >= 3 && b == 2) {
            bx = 0;
            cx = phase * wt(0, 2);
        }
        else if (n >= 3 && b == 0) {
            bx = 2;
            cx = phase * wt(2, 0);
        }
        for (Index a = 0; a < n; ++a) {
            std::complex<double> v = u(a, b) * c0;
            if (b > 0)
                v += u(a, b - 1) * cm;
            if (b + 1 < n)
                v += u(a, b + 1) * cp;
            if (bx >= 0)
                v += u(a, bx) * cx;
            y[b * n + a] = v;
        }
    }
}

// Plane p's share of Gamma(R_r, E_w) for the chunk, full matrices, added
// to out[part][r][w0 + w] (zero n x n matrices to begin with)
void contract_full(const PhononGrid& grid, const Eigen::MatrixXcd& U,
                   const std::vector<std::array<int, 3>>& Rs,
                   const NodeWeights& nw, Index w0, Index p,
                   std::vector<std::vector<Eigen::MatrixXcd>>* out,
                   int num_threads)
{
    const Index n = grid.bands.n_bands(), n_p = nw.plane_size(),
                m0 = p * n_p, n_e = nw.n_e();
    // energies per GEMM: the threads' Y (n bw x n n_p, 8 per thread) of
    // about 64 MB together
    const Index bw = std::clamp<Index>(
        Index((64 << 20) /
              (16 * 8 * n * n * n_p * std::max(num_threads, 1))),
        1, n_e);
    const auto Up = U.middleCols(m0 * n, n_p * n);
    // blocks of consecutive R per task (the weights of a node and slot are
    // contiguous over R): their phases, products and matrix products
    constexpr Index R_BLOCK = 8;
    const Index n_R = Index(Rs.size());
    const Index n_blocks = (n_R + R_BLOCK - 1) / R_BLOCK;
    // few blocks (a single R, as for the delta weights): the nodes in
    // parallel instead
    const bool by_nodes = n_blocks < Index(num_threads);
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(num_threads) if (!by_nodes)
    for (Index rb = 0; rb < n_blocks; ++rb) {
        const Index r0 = rb * R_BLOCK, r1 = std::min(n_R, r0 + R_BLOCK);
        std::vector<std::vector<std::complex<double>>> ph(r1 - r0);
        for (Index r = r0; r < r1; ++r)
            ph[r - r0] = plane_phases(grid, Rs[r], p);
        std::vector<std::complex<double>> y(n * n);
        std::vector<Eigen::MatrixXcd> Y(r1 - r0);
        for (int part = 0; part < 2; ++part) {
            if (!nw.has(part))
                continue;
            for (Index e0 = 0; e0 < n_e; e0 += bw) {
                const Index nb = std::min(bw, n_e - e0);
                for (Eigen::MatrixXcd& Yr : Y)
                    Yr.resize(n * nb, n * n_p);
#pragma omp parallel for schedule(static)                              \
    num_threads(num_threads) if (by_nodes) firstprivate(y)
                for (Index l = 0; l < n_p; ++l)
                    for (Index r = r0; r < r1; ++r)
                        for (Index w = 0; w < nb; ++w) {
                            times_weights(U, m0 + l, n, nw, part, r,
                                          e0 + w, ph[r - r0][l],
                                          y.data());
                            for (Index b = 0; b < n; ++b)
                                for (Index a = 0; a < n; ++a)
                                    Y[r - r0](w * n + a, l * n + b) =
                                        y[b * n + a];
                        }
                for (Index r = r0; r < r1; ++r) {
                    const Eigen::MatrixXcd G = Y[r - r0] * Up.adjoint();
                    for (Index w = 0; w < nb; ++w)
                        out[part][r][w0 + e0 + w] +=
                            G.middleRows(w * n, n);
                }
            }
        }
    }
}

// Plane p's share of the diagonal of Gamma(0, E_w), delta part, for the
// chunk, added to pdos (n, n_e)
void contract_diagonal(const PhononGrid& grid,
                       const Eigen::MatrixXcd& U, const NodeWeights& nw,
                       Index w0, Index p, Eigen::MatrixXd& pdos,
                       int num_threads)
{
    const Index n = grid.bands.n_bands(), n_p = nw.plane_size(),
                m0 = p * n_p, n_e = nw.n_e();
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for (Index w = 0; w < n_e; ++w) {
        std::vector<std::complex<double>> y(n * n);
        Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
        for (Index m = m0; m < m0 + n_p; ++m) {
            times_weights(U, m, n, nw, 0, 0, w, 1.0, y.data());
            for (Index b = 0; b < n; ++b)
                for (Index a = 0; a < n; ++a)
                    d[a] += (y[b * n + a] * std::conj(U(a, m * n + b)))
                                .real();
        }
        pdos.col(w0 + w) += d;
    }
}

// --- the driver ------------------------------------------------------

std::vector<Channel> channels_of(const detail::PhononSetup& s,
                                 Index n_bands)
{
    std::vector<Channel> out;
    for (Index b = 0; b < n_bands; ++b)
        out.push_back({b});
    for (const auto& [pair, pp] : s.pair_patches)
        out.push_back({pair[0], pair[1]});
    if (s.gamma_node)
        out.push_back({0, 1, 2});
    std::sort(out.begin(), out.end(),
              [](const Channel& a, const Channel& b) {
                  return std::make_pair(a.front(), a.size()) <
                         std::make_pair(b.front(), b.size());
              });
    return out;
}

// The cubes integrated per chunk of energies (the progress's unit of work).
double cubes_per_chunk(const Context& ctx)
{
    const auto& plan = ctx.setup.run.plan;
    double n = std::count_if(plan.single_cubes.begin(),
                             plan.single_cubes.end(),
                             [](std::uint8_t f) { return f != 0; });
    for (const auto& [pair, pp] : ctx.setup.pair_patches) {
        const GridMask& mask = plan.pair_cubes.at(pair);
        n += std::count_if(mask.begin(), mask.end(),
                           [](std::uint8_t f) { return f != 0; });
    }
    if (ctx.setup.gamma_node) {
        const GridShape& shape = ctx.grid.bands.shape();
        for (const auto& q : ctx.setup.acoustic_list)
            n += (*plan.acoustic_cubes)[shape.flat(q[0], q[1], q[2])] !=
                 0;
        n += GAMMA_BOX_CUBES;
    }
    return n;
}

// The weights of every channel for the energies, chunked. Within a chunk
// the cubes go slab by slab (the cubes (s, ., .)); a slab adds to the node
// planes s and s + 1, so plane s is complete after slab s (plane 0 after
// the last one, around the periodic grid), and is then contracted by
// `contract(nw, w0, s)` and released: at most three planes are held at a
// time (plane 0 and the current slab's two).
template<class Contract>
void projected(const Context& ctx, const Eigen::VectorXd& energies,
               Contract&& contract)
{
    const GridShape& shape = ctx.grid.bands.shape();
    const Index n_bands = ctx.grid.bands.n_bands();
    const Index n_R = ctx.Rs.size(), n_e = energies.size();
    const Index n_planes = shape[0], plane = shape[1] * shape[2];
    const int parts = ctx.want_re_g ? 2 : 1;
    // per energy: three planes of node weights (and of the single bands'
    // apart, with the degenerate groups), and the model's box
    const double box = std::pow(2.0 * gamma::BOX + 1.0, 3);
    const double slots = ctx.groups ? 4 * n_bands : 3 * n_bands;
    const double per_energy =
        16.0 * parts * n_R *
        (3.0 * plane * slots + (ctx.setup.gamma_node ? 9 * box : 0));
    const Index chunk = std::clamp<Index>(
        Index(ctx.options.projected_memory_mb * (1 << 20) / per_energy),
        1, std::max<Index>(n_e, 1));
    const Index n_chunks = (n_e + chunk - 1) / chunk;
    ctx.progress.set_total(n_chunks * cubes_per_chunk(ctx));
    const BandPatches patches(*ctx.setup.bands,
                              ctx.options.num_threads);
    // the bands treated at Gamma, through their models in its box
    std::vector<polar::HybridModel<3>> polar_models;
    for (Index b : ctx.setup.polar_bands)
        polar_models.push_back(polar::band_model(
            *ctx.setup.bands, b, *ctx.setup.polar_node));
    for (Index w0 = 0, c = 0; w0 < n_e; w0 += chunk, ++c) {
        const Index nc = std::min(chunk, n_e - w0);
        const Eigen::VectorXd E = energies.segment(w0, nc);
        NodeWeights nw(n_R, shape, n_bands, nc, ctx.want_re_g);
        if (ctx.groups)
            nw.keep_single_apart();
        auto stage = [&](const char* name) {
            ctx.progress.stage(name, c, n_chunks, w0);
        };
        gamma::ModelNodeWeights model;
        if (ctx.setup.gamma_node) {
            stage("Gamma model");
            model = gamma_model_weights(ctx, E);
        }
        std::vector<polar::ProjectedWeights<3>> polar_weights;
        std::vector<polar::ProjectedWeights<3>> pair_weights;
        const auto& polar_pairs = ctx.setup.polar_pairs;
        if (!polar_models.empty() || !polar_pairs.empty()) {
            stage("Gamma box");
            const std::vector<double> e(E.data(), E.data() + nc);
            for (const polar::HybridModel<3>& m : polar_models)
                polar_weights.push_back(polar::projected_weights(
                    m, e, ctx.theta, ctx.want_re_g,
                    ctx.options.num_threads));
            for (const polar::PairModelOf<polar::HybridModel<3>>& m :
                 polar_pairs)
                pair_weights.push_back(polar::projected_weights(
                    m, e, ctx.theta, ctx.want_re_g,
                    ctx.options.num_threads));
        }
        auto finish = [&](Index p) {
            if (!polar_models.empty())
                add_polar(ctx, polar_models, polar_weights, p, nw);
            if (!polar_pairs.empty())
                add_polar_pairs(ctx, polar_pairs, pair_weights, p, nw);
            if (ctx.groups)
                nw.fold_single(p, *ctx.groups);
            if (ctx.setup.gamma_node)
                add_gamma_model(ctx, model, p, nw);
            contract(nw, w0, p);
            nw.release(p);
        };
        stage("cubes");
        nw.allocate(0);
        std::vector<Index> slab(plane);
        for (Index s = 0; s < n_planes; ++s) {
            nw.allocate((s + 1) % n_planes);
            for (Index l = 0; l < plane; ++l)
                slab[l] = s * plane + l;
            add_single_bands(ctx, patches, E, slab, nw);
            add_pairs(ctx, E, slab, nw);
            if (ctx.setup.gamma_node)
                add_acoustic_patches(ctx, E, s, nw);
            if (s > 0)
                finish(s);
        }
        finish(0);
    }
    ctx.progress.finish(n_chunks);
}

void check_projected_input(const PhononGrid& grid)
{
    if (!grid.eigenvectors)
        throw InvalidInput(
            "projected quantities need the eigenvectors");
}

} // namespace

PhononPdos phonon_pdos(const PhononGrid& grid,
                       const Eigen::Ref<const Eigen::VectorXd>& omega,
                       const PhononOptions& options)
{
    check_projected_input(grid);
    detail::ProgressTracker progress(options, omega.size());
    progress.stage("setup", 0, 0, 0);
    detail::PhononSetup setup = detail::phonon_setup(grid, options);
    const Index n = grid.bands.n_bands();
    // W = omega^2 (-omega^2 for imaginary modes, as negative frequencies)
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    const std::vector<std::array<int, 3>> R0(1, {0, 0, 0});
    const Context ctx{
        setup, grid,    options, R0, phases_of(R0, grid.bands.shape()),
        false, progress};
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    Eigen::MatrixXd pdos = Eigen::MatrixXd::Zero(n, W.size());
    projected(ctx, W, [&](const NodeWeights& nw, Index w0, Index p) {
        contract_diagonal(grid, U, nw, w0, p, pdos,
                          thread_count(options.num_threads));
    });
    // g(omega) = g_W(W) |dW/domega| = 2 |omega| g_W(omega^2)
    for (Index e = 0; e < omega.size(); ++e)
        pdos.col(e) *= 2.0 * std::abs(omega[e]);
    PhononPdos out{std::move(setup.run), omega, std::move(pdos)};
    out.channels = channels_of(setup, n);
    return out;
}

PhononGreensMatrix phonon_greens_matrix(
    const PhononGrid& grid, const Eigen::Ref<const Eigen::VectorXd>& W,
    const std::array<int, 3>& supercell, const PhononOptions& options)
{
    check_projected_input(grid);
    for (int a = 0; a < 3; ++a)
        if (supercell[a] < 1)
            throw InvalidInput("the supercell's sizes must be >= 1");
    detail::ProgressTracker progress(options, W.size());
    progress.stage("setup", 0, 0, 0);
    detail::PhononSetup setup = detail::phonon_setup(grid, options);
    const GridShape& shape = grid.bands.shape();
    const Index n = grid.bands.n_bands(), n_e = W.size();
    for (int a = 0; a < 3; ++a)
        if (4 * (supercell[a] - 1) > shape[a])
            detail::add_warning(
                setup.run,
                fmt::format(
                    "the supercell spans {} cells along axis {} on a "
                    "grid "
                    "of {}: lattice vectors beyond N/4 = {:.3g} are "
                    "resolved poorly, and beyond N/2 they alias",
                    supercell[a], a, shape[a], shape[a] / 4.0));

    // the lattice vectors between the supercell's cells, half of them
    // (Gamma(-R) = Gamma(R)^H)
    std::vector<std::array<int, 3>> Rs;
    auto key = [&](const std::array<int, 3>& d) {
        return ((d[0] + supercell[0] - 1) * (2 * supercell[1] - 1) +
                d[1] + supercell[1] - 1) *
                   (2 * supercell[2] - 1) +
               d[2] + supercell[2] - 1;
    };
    std::vector<int> index_of((2 * supercell[0] - 1) *
                                  (2 * supercell[1] - 1) *
                                  (2 * supercell[2] - 1),
                              -1);
    for (int a = 1 - supercell[0]; a < supercell[0]; ++a)
        for (int b = 1 - supercell[1]; b < supercell[1]; ++b)
            for (int c = 1 - supercell[2]; c < supercell[2]; ++c) {
                const std::array<int, 3> d{a, b, c};
                if (d >= std::array<int, 3>{0, 0, 0}) {
                    index_of[key(d)] = static_cast<int>(Rs.size());
                    Rs.push_back(d);
                }
            }
    const Context ctx{setup, grid,    options, Rs, phases_of(Rs, shape),
                      true,  progress};
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    std::vector<std::vector<Eigen::MatrixXcd>> per_R[2];
    for (auto& p : per_R)
        p.assign(Rs.size(), std::vector<Eigen::MatrixXcd>(
                                n_e, Eigen::MatrixXcd::Zero(n, n)));
    projected(ctx, W, [&](const NodeWeights& nw, Index w0, Index p) {
        contract_full(grid, U, Rs, nw, w0, p, per_R,
                      thread_count(options.num_threads));
    });
    // Gamma(0) is Hermitian up to rounding in the weights: made exactly so
    const int r0 = index_of[key({0, 0, 0})];
    for (auto& p : per_R)
        for (Eigen::MatrixXcd& G : p[r0])
            G = 0.5 * (G + G.adjoint()).eval();

    // the supercell's matrices: block (c, c') = Gamma(R_c - R_c')
    std::vector<std::array<int, 3>> cells;
    for (int a = 0; a < supercell[0]; ++a)
        for (int b = 0; b < supercell[1]; ++b)
            for (int c = 0; c < supercell[2]; ++c)
                cells.push_back({a, b, c});
    const Index n_cells = cells.size(), dim = n * n_cells;
    PhononGreensMatrix out{std::move(setup.run), W, supercell, {}, {}};
    out.channels = channels_of(setup, n);
    for (int part = 0; part < 2; ++part) {
        auto& dst = part ? out.pv : out.delta;
        dst.assign(n_e, Eigen::MatrixXcd(dim, dim));
        for (Index c = 0; c < n_cells; ++c)
            for (Index c2 = 0; c2 < n_cells; ++c2) {
                std::array<int, 3> d;
                for (int a = 0; a < 3; ++a)
                    d[a] = cells[c][a] - cells[c2][a];
                const int r = index_of[key(d)];
                const std::array<int, 3> md{-d[0], -d[1], -d[2]};
                const int rm = r >= 0 ? r : index_of[key(md)];
                for (Index w = 0; w < n_e; ++w) {
                    auto block = dst[w].block(c * n, c2 * n, n, n);
                    if (r >= 0)
                        block = per_R[part][r][w];
                    else
                        block = per_R[part][rm][w].adjoint();
                }
            }
    }
    return out;
}

PhononDeltaWeights phonon_delta_weights(
    const PhononGrid& grid, const Eigen::Ref<const Eigen::VectorXd>& W,
    const PhononOptions& options)
{
    check_projected_input(grid);
    detail::ProgressTracker progress(options, W.size());
    progress.stage("setup", 0, 0, 0);
    detail::PhononSetup setup = detail::phonon_setup(grid, options);
    const GridShape& shape = grid.bands.shape();
    const Index n = grid.bands.n_bands(), n_e = W.size();
    const std::vector<std::array<int, 3>> R0(1, {0, 0, 0});
    const Context ctx{setup, grid,    options, R0, phases_of(R0, shape),
                      true,  progress};
    const Eigen::MatrixXcd U = stacked_eigenvectors(grid);
    std::vector<std::vector<Eigen::MatrixXcd>> per_R[2];
    for (auto& p : per_R)
        p.assign(1, std::vector<Eigen::MatrixXcd>(
                        n_e, Eigen::MatrixXcd::Zero(n, n)));
    struct Entry
    {
        Index node, row, col;
        std::complex<double> value;
    };
    std::vector<std::vector<Entry>> entries(n_e);
    projected(ctx, W, [&](const NodeWeights& nw, Index w0, Index p) {
        contract_full(grid, U, R0, nw, w0, p, per_R,
                      thread_count(options.num_threads));
        // the delta part's nonzero entries, made Hermitian as Gamma(0)
        const Index m0 = p * nw.plane_size();
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(thread_count(options.num_threads))
        for (Index w = 0; w < nw.n_e(); ++w) {
            std::vector<Entry>& out = entries[w0 + w];
            for (Index m = m0; m < m0 + nw.plane_size(); ++m)
                for (Index s = 0; s < nw.slots(); ++s) {
                    const auto [i, j] = nw.entry(s);
                    if (i >= n || j >= n)
                        continue;
                    const std::complex<double> v =
                        0.5 *
                        (nw.at(0, 0, m, s)[w] +
                         std::conj(nw.at(0, 0, m, nw.slot(j, i))[w]));
                    if (v != 0.0)
                        out.push_back({m, i, j, v});
                }
        }
    });
    for (auto& p : per_R)
        for (Eigen::MatrixXcd& G : p[0])
            G = 0.5 * (G + G.adjoint()).eval();

    PhononDeltaWeights out{{std::move(setup.run),
                            W,
                            {1, 1, 1},
                            std::move(per_R[1][0]),
                            std::move(per_R[0][0])},
                           {},
                           {},
                           {},
                           {},
                           {}};
    out.channels = channels_of(setup, n);
    out.start.assign(1, 0);
    for (std::vector<Entry>& es : entries) {
        // by node (plane 0 was contracted last)
        std::stable_sort(es.begin(), es.end(),
                         [](const Entry& a, const Entry& b) {
                             return a.node < b.node;
                         });
        for (const Entry& e : es) {
            out.node.push_back(e.node);
            out.row.push_back(e.row);
            out.col.push_back(e.col);
            out.value.push_back(e.value);
        }
        out.start.push_back(static_cast<Index>(out.node.size()));
    }
    return out;
}

} // namespace tres_serols
