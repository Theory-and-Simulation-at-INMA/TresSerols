// The projected quantities in one and two dimensions (phonon_pdos,
// phonon_greens_matrix, phonon_delta_weights on PhononGrid1D and
// PhononGrid2D), from per-band node weights: for a chunk of energies and
// a set of lattice vectors R, complex weights w(e, R, m, b) such that
//   sum_m w(e, R, m, b) f_b(m) = int e^{2 pi i q.R} f_b(q) K(W_e - W_b(q)) dq
// for a quantity f_b interpolated from its node values (K = delta or PV
// 1/x; the phase is in the weights), and from them
//   Gamma(R, W_e) = sum_m U_m diag(w(e, R, m, .)) U_m^H.
// The dimension-specific part (the weights) is a callback.
#pragma once

#include "degenerate_groups.hpp"
#include "progress.hpp"
#include "threads.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"

#include <Eigen/Core>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <complex>
#include <functional>
#include <map>
#include <memory>
#include <vector>


namespace tres_serols::lowdim
{

// The weights of a chunk of energies, part 0 the delta part and part 1
// the PV part: per band, [((e * n_R + r) * n_nodes + m) * n_bands + b];
// and, for a block of bands integrated jointly (block_bands, K of them),
// K x K band-space matrices per node in the basis of the node's
// eigenvectors, [(((e * n_R + r) * n_nodes + m) * K + i) * K + j] (entry
// (i, j) between block_bands[i] and block_bands[j]).
struct NodeWeights
{
    Index n_e = 0, n_R = 0, n_nodes = 0, n_bands = 0;
    std::vector<std::complex<double>> part[2];
    std::vector<Index> block_bands;
    std::vector<std::complex<double>> block[2];
    // the call's progress: a fill advances it by one per energy done, and
    // skips its remaining energies once it has stopped
    detail::ProgressTracker* progress = nullptr;

    NodeWeights(Index n_e_, Index n_R_, Index n_nodes_, Index n_bands_,
                bool want_re_g)
        : n_e(n_e_), n_R(n_R_), n_nodes(n_nodes_), n_bands(n_bands_)
    {
        part[0].assign(n_e * n_R * n_nodes * n_bands, 0.0);
        if (want_re_g)
            part[1].assign(part[0].size(), 0.0);
    }
    bool has(int p) const
    {
        return !part[p].empty();
    }
    // the n_nodes x n_bands weights of energy e and lattice vector r
    std::complex<double>* at(int p, Index e, Index r)
    {
        return part[p].data() + (e * n_R + r) * n_nodes * n_bands;
    }
    // The bands integrated one by one write through band_at: into `part`,
    // or, with the degenerate groups' averaging, into `single`, laid out
    // alike, until fold_single adds their group means to `part`.
    std::vector<std::complex<double>> single[2];
    void keep_single_apart()
    {
        for (int p = 0; p < 2; ++p)
            if (has(p))
                single[p].assign(part[p].size(), 0.0);
    }
    std::complex<double>* band_at(int p, Index e, Index r)
    {
        std::vector<std::complex<double>>& d =
            single[0].empty() ? part[p] : single[p];
        return d.data() + (e * n_R + r) * n_nodes * n_bands;
    }
    void fold_single(const detail::DegenerateGroups& groups)
    {
        for (int p = 0; p < 2; ++p) {
            if (single[p].empty())
                continue;
            for (Index er = 0; er < n_e * n_R; ++er)
                for (Index m = 0; m < n_nodes; ++m) {
                    const Index o = (er * n_nodes + m) * n_bands;
                    groups.add_means(m, single[p].data() + o,
                                     part[p].data() + o, 1, 1);
                }
            std::vector<std::complex<double>>().swap(single[p]);
        }
    }
    const std::complex<double>* at(int p, Index e, Index r) const
    {
        return part[p].data() + (e * n_R + r) * n_nodes * n_bands;
    }
    // the entries between adjacent bands (pairs integrated jointly): per
    // node and band b, (b, b + 1) and (b + 1, b),
    // [(((e * n_R + r) * n_nodes + m) * n_bands + b) * 2 + {0, 1}]
    std::vector<std::complex<double>> adjacent[2];
    void set_adjacent()
    {
        for (int p = 0; p < 2; ++p)
            if (has(p))
                adjacent[p].assign(2 * part[p].size(), 0.0);
    }
    bool has_adjacent() const
    {
        return !adjacent[0].empty();
    }
    std::complex<double>* adjacent_at(int p, Index e, Index r)
    {
        return adjacent[p].data() +
               2 * (e * n_R + r) * n_nodes * n_bands;
    }
    const std::complex<double>* adjacent_at(int p, Index e,
                                            Index r) const
    {
        return adjacent[p].data() +
               2 * (e * n_R + r) * n_nodes * n_bands;
    }
    // the block's storage (zero), for the bands given
    void set_block(const std::vector<Index>& bands)
    {
        block_bands = bands;
        const Index K = Index(bands.size());
        for (int p = 0; p < 2; ++p)
            if (has(p))
                block[p].assign(n_e * n_R * n_nodes * K * K, 0.0);
    }
    Index K() const
    {
        return Index(block_bands.size());
    }
    // the n_nodes x K x K block weights of energy e and lattice vector r
    std::complex<double>* block_at(int p, Index e, Index r)
    {
        return block[p].data() + (e * n_R + r) * n_nodes * K() * K();
    }
    const std::complex<double>* block_at(int p, Index e, Index r) const
    {
        return block[p].data() + (e * n_R + r) * n_nodes * K() * K();
    }
};

// fill(W chunk, R list, weights): the dimension-specific weights
template<int D>
using Fill = std::function<void(const Eigen::VectorXd&,
                                const std::vector<std::array<int, D>>&,
                                NodeWeights&)>;

// The functions below take the eigenvectors stacked in a matrix U:
// column m n + b of U is band b's at node m.

// fill with the degenerate groups' averaging (PhononOptions::
// average_degenerate; groups null: fill unchanged): the bands integrated
// one by one kept apart, then their means over each group added.
template<int D>
Fill<D> averaging_degenerate(
    Fill<D> fill,
    std::shared_ptr<const detail::DegenerateGroups> groups)
{
    if (!groups)
        return fill;
    return [fill = std::move(fill), groups = std::move(groups)](
               const Eigen::VectorXd& W,
               const std::vector<std::array<int, D>>& Rs,
               NodeWeights& nw) {
        nw.keep_single_apart();
        fill(W, Rs, nw);
        nw.fold_single(*groups);
    };
}

// The memory for the weights of a chunk: with the degenerate groups'
// averaging the single bands' weights are held twice.
inline double weights_memory_mb(const PhononOptions& options)
{
    return options.projected_memory_mb /
           (options.average_degenerate ? 2.0 : 1.0);
}

// Calls fill on chunks of energies within about `memory_mb` of weights
// (the progress: stages "weights" and "contraction" per chunk, the work
// counted in energies).
template<int D>
void chunks(const Eigen::VectorXd& W,
            const std::vector<std::array<int, D>>& Rs, Index n_nodes,
            Index n_bands, bool want_re_g, double memory_mb,
            const Fill<D>& fill,
            const std::function<void(const NodeWeights&, Index)>& use,
            detail::ProgressTracker& progress)
{
    const double per_energy =
        double(Rs.size()) * double(n_nodes) * double(n_bands) *
        sizeof(std::complex<double>) * (want_re_g ? 2.0 : 1.0);
    const Index chunk = std::clamp<Index>(
        Index(memory_mb * 1024.0 * 1024.0 / std::max(per_energy, 1.0)),
        1, std::max<Index>(W.size(), 1));
    const Index n_chunks = (W.size() + chunk - 1) / chunk;
    progress.set_total(double(W.size()));
    for (Index w0 = 0, c = 0; w0 < W.size(); w0 += chunk, ++c) {
        const Index n_e = std::min(chunk, W.size() - w0);
        NodeWeights nw(n_e, Index(Rs.size()), n_nodes, n_bands,
                       want_re_g);
        nw.progress = &progress;
        progress.stage("weights", c, n_chunks, w0);
        fill(W.segment(w0, n_e), Rs, nw);
        progress.stage("contraction", c, n_chunks, w0);
        use(nw, w0);
    }
    progress.finish(n_chunks);
}

// sum_m U_m diag(w_m) U_m^H for the chunk's energies, one part and one
// R: out[w0 + e]. The products go to BLAS (Eigen with EIGEN_USE_BLAS),
// which must not be called from several threads at once: the scaled
// eigenvectors of a block of energies are stacked (in parallel) into one
// matrix Y, and Y U^H is a single product.
inline void contract(const Eigen::MatrixXcd& U, const NodeWeights& nw,
                     int part, Index r, Index w0, double scale,
                     std::vector<Eigen::MatrixXcd>& out,
                     int num_threads)
{
    const Index n = U.rows(), cols = U.cols();
    // energies per product: Y of about 64 MB
    const Index bw = std::clamp<Index>(
        Index((64 << 20) / (16 * n * std::max<Index>(cols, 1))), 1,
        std::max<Index>(nw.n_e, 1));
    for (Index e0 = 0; e0 < nw.n_e; e0 += bw) {
        const Index nb = std::min(bw, nw.n_e - e0);
        Eigen::MatrixXcd Y(n * nb, cols);
#pragma omp parallel for schedule(static) num_threads(num_threads)
        for (Index c = 0; c < cols; ++c)
            for (Index e = 0; e < nb; ++e)
                Y.block(e * n, c, n, 1) =
                    U.col(c) * (scale * nw.at(part, e0 + e, r)[c]);
        // adjacent bands: column b + 1 gains U(:, b) Wt(b, b + 1), column b
        // gains U(:, b + 1) Wt(b + 1, b)
        if (nw.has_adjacent()) {
#pragma omp parallel for schedule(static) num_threads(num_threads)
            for (Index c = 0; c < cols; ++c)
                // column c = m n + b: from b - 1 (if any) and b + 1 (if any)
                for (Index e = 0; e < nb; ++e) {
                    const std::complex<double>* a =
                        nw.adjacent_at(part, e0 + e, r);
                    if (c % n != 0)
                        Y.block(e * n, c, n, 1) +=
                            U.col(c - 1) * (scale * a[2 * (c - 1)]);
                    if ((c + 1) % n != 0)
                        Y.block(e * n, c, n, 1) +=
                            U.col(c + 1) * (scale * a[2 * c + 1]);
                }
        }
        // the block: column j of U_m Wt_m gains sum_i U_m(:, i) Wt_m(i, j)
        const Index K = nw.K();
        if (K > 0) {
            const Index n_nodes = cols / n;
#pragma omp parallel for schedule(static) num_threads(num_threads)
            for (Index m = 0; m < n_nodes; ++m)
                for (Index e = 0; e < nb; ++e) {
                    const std::complex<double>* wt =
                        nw.block_at(part, e0 + e, r) + m * K * K;
                    for (Index j = 0; j < K; ++j)
                        for (Index i = 0; i < K; ++i)
                            Y.block(e * n, m * n + nw.block_bands[j], n,
                                    1) +=
                                U.col(m * n + nw.block_bands[i]) *
                                (scale * wt[i * K + j]);
                }
        }
        const Eigen::MatrixXcd G = Y * U.adjoint();
        for (Index e = 0; e < nb; ++e)
            out[w0 + e0 + e] = G.middleRows(e * n, n);
    }
}

// The diagonal of the delta part at R = 0 (pdos): (n, n_e) into
// out.middleCols(w0, n_e)
inline void contract_diagonal(const Eigen::MatrixXcd& U,
                              const NodeWeights& nw, Index w0,
                              Eigen::MatrixXd& out, int num_threads)
{
    const Index n = U.rows(), cols = U.cols();
    const Eigen::MatrixXd U2 = U.cwiseAbs2();
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for (Index e = 0; e < nw.n_e; ++e) {
        const std::complex<double>* w = nw.at(0, e, 0);
        Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
        for (Index c = 0; c < cols; ++c)
            d += U2.col(c) * w[c].real();
        // the block: sum_ij U(a, i) Wt(i, j) conj(U(a, j))
        const Index K = nw.K();
        for (Index m = 0; K > 0 && m < cols / n; ++m) {
            const std::complex<double>* wt =
                nw.block_at(0, e, 0) + m * K * K;
            for (Index i = 0; i < K; ++i)
                for (Index j = 0; j < K; ++j)
                    d += (U.col(m * n + nw.block_bands[i]).array() *
                          U.col(m * n + nw.block_bands[j])
                              .conjugate()
                              .array() *
                          wt[i * K + j])
                             .real()
                             .matrix();
        }
        // adjacent bands: U(a, b) Wt(b, b + 1) conj(U(a, b + 1)) + c.c.
        if (nw.has_adjacent()) {
            const std::complex<double>* adj = nw.adjacent_at(0, e, 0);
            for (Index c = 0; c < cols; ++c) {
                if ((c + 1) % n == 0)
                    continue;
                d +=
                    (U.col(c).array() *
                         U.col(c + 1).conjugate().array() * adj[2 * c] +
                     U.col(c + 1).array() *
                         U.col(c).conjugate().array() * adj[2 * c + 1])
                        .real()
                        .matrix();
            }
        }
        out.col(w0 + e) = d;
    }
}

// The lattice vectors between the cells of a supercell, half of them
// (Gamma(-R) = Gamma(R)^H): those >= 0 lexicographically.
template<int D>
std::vector<std::array<int, D>> half_differences(
    const std::array<int, D>& supercell)
{
    std::vector<std::array<int, D>> out;
    std::array<int, D> d;
    std::function<void(int)> rec = [&](int a) {
        if (a == D) {
            if (d >= std::array<int, D>{})
                out.push_back(d);
            return;
        }
        for (int v = 1 - supercell[a]; v < supercell[a]; ++v) {
            d[a] = v;
            rec(a + 1);
        }
    };
    rec(0);
    return out;
}

// The supercell's Gamma^PV and Gamma^delta: block (c, c') = Gamma(R_c -
// R_c'), cells in C order; per_R[part][r][w] as from half_differences.
template<int D>
void supercell_matrices(
    const std::array<int, D>& supercell,
    const std::vector<std::array<int, D>>& Rs,
    std::vector<std::vector<Eigen::MatrixXcd>> (&per_R)[2], Index n,
    Index n_e, std::vector<Eigen::MatrixXcd>& pv,
    std::vector<Eigen::MatrixXcd>& delta)
{
    std::map<std::array<int, D>, int> index_of;
    for (std::size_t r = 0; r < Rs.size(); ++r)
        index_of[Rs[r]] = int(r);
    // Gamma(0) is Hermitian up to rounding in the weights: made exactly so
    const int r0 = index_of.at(std::array<int, D>{});
    for (auto& p : per_R)
        if (!p.empty())
            for (Eigen::MatrixXcd& G : p[r0])
                G = 0.5 * (G + G.adjoint()).eval();
    std::vector<std::array<int, D>> cells;
    std::array<int, D> c{};
    std::function<void(int)> rec = [&](int a) {
        if (a == D) {
            cells.push_back(c);
            return;
        }
        for (int v = 0; v < supercell[a]; ++v) {
            c[a] = v;
            rec(a + 1);
        }
    };
    rec(0);
    const Index n_cells = Index(cells.size()), dim = n * n_cells;
    for (int part = 0; part < 2; ++part) {
        auto& dst = part ? pv : delta;
        if (per_R[part].empty()) {
            dst.clear();
            continue;
        }
        dst.assign(n_e, Eigen::MatrixXcd(dim, dim));
        for (Index a = 0; a < n_cells; ++a)
            for (Index b = 0; b < n_cells; ++b) {
                std::array<int, D> d, md;
                for (int k = 0; k < D; ++k) {
                    d[k] = cells[a][k] - cells[b][k];
                    md[k] = -d[k];
                }
                const auto it = index_of.find(d);
                for (Index w = 0; w < n_e; ++w) {
                    auto block = dst[w].block(a * n, b * n, n, n);
                    if (it != index_of.end())
                        block = per_R[part][it->second][w];
                    else
                        block =
                            per_R[part][index_of.at(md)][w].adjoint();
                }
            }
    }
}

// The projected DOS (n_modes, n_omega) at the frequencies omega.
template<int D>
Eigen::MatrixXd pdos(const Eigen::MatrixXcd& U, Index n_nodes,
                     const Eigen::VectorXd& omega,
                     const PhononOptions& options, const Fill<D>& fill,
                     detail::ProgressTracker& progress)
{
    const Index n = U.rows();
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    const std::vector<std::array<int, D>> R0(1, std::array<int, D>{});
    Eigen::MatrixXd out(n, W.size());
    chunks<D>(
        W, R0, n_nodes, n, false, weights_memory_mb(options), fill,
        [&](const NodeWeights& nw, Index w0) {
            contract_diagonal(U, nw, w0, out,
                              thread_count(options.num_threads));
        },
        progress);
    // g(omega) = 2 |omega| g_W(omega^2)
    for (Index e = 0; e < omega.size(); ++e)
        out.col(e) *=
            2.0 * std::abs(omega[e]) * options.volume_prefactor;
    return out;
}

// Gamma(R, W) for the lattice vectors Rs: per_R[part][r][w].
template<int D>
void greens_per_R(
    const Eigen::MatrixXcd& U, Index n_nodes, const Eigen::VectorXd& W,
    const std::vector<std::array<int, D>>& Rs,
    const PhononOptions& options, const Fill<D>& fill,
    std::vector<std::vector<Eigen::MatrixXcd>> (&per_R)[2],
    detail::ProgressTracker& progress,
    const std::function<void(const NodeWeights&, Index)>& extra =
        nullptr)
{
    const Index n = U.rows(), n_e = W.size();
    for (auto& p : per_R)
        p.assign(Rs.size(), std::vector<Eigen::MatrixXcd>(n_e));
    chunks<D>(
        W, Rs, n_nodes, n, true, weights_memory_mb(options), fill,
        [&](const NodeWeights& nw, Index w0) {
            const int threads = thread_count(options.num_threads);
            for (Index r = 0; r < nw.n_R; ++r)
                for (int part = 0; part < 2; ++part)
                    contract(U, nw, part, r, w0,
                             options.volume_prefactor, per_R[part][r],
                             threads);
            if (extra)
                extra(nw, w0);
        },
        progress);
}

// The delta weights (per band: diagonal entries) and the one-cell
// matrices, into out (a PhononDeltaWeights1D or 2D).
template<int D, class Out>
void delta_weights(const Eigen::MatrixXcd& U, Index n_nodes,
                   const Eigen::VectorXd& W,
                   const PhononOptions& options, const Fill<D>& fill,
                   Out& out, detail::ProgressTracker& progress)
{
    const Index n = U.rows();
    const std::vector<std::array<int, D>> R0(1, std::array<int, D>{});
    std::vector<std::vector<Eigen::MatrixXcd>> per_R[2];
    out.start.assign(1, 0);
    greens_per_R<D>(
        U, n_nodes, W, R0, options, fill, per_R, progress,
        [&](const NodeWeights& nw, Index) {
            const Index K = nw.K();
            for (Index e = 0; e < nw.n_e; ++e) {
                const std::complex<double>* w = nw.at(0, e, 0);
                for (Index m = 0; m < n_nodes; ++m) {
                    // the node's band-space matrix: the
                    // diagonal, plus the block (made Hermitian,
                    // as Gamma(0))
                    Eigen::MatrixXcd Wt = Eigen::MatrixXcd::Zero(n, n);
                    for (Index b = 0; b < n; ++b)
                        Wt(b, b) = w[m * n + b].real();
                    if (nw.has_adjacent()) {
                        const std::complex<double>* a =
                            nw.adjacent_at(0, e, 0) + 2 * m * n;
                        for (Index b = 0; b + 1 < n; ++b) {
                            const std::complex<double> h =
                                0.5 *
                                (a[2 * b] + std::conj(a[2 * b + 1]));
                            Wt(b, b + 1) += h;
                            Wt(b + 1, b) += std::conj(h);
                        }
                    }
                    if (K > 0) {
                        const std::complex<double>* wb =
                            nw.block_at(0, e, 0) + m * K * K;
                        for (Index i = 0; i < K; ++i)
                            for (Index j = 0; j < K; ++j)
                                Wt(nw.block_bands[i],
                                   nw.block_bands[j]) +=
                                    0.5 * (wb[i * K + j] +
                                           std::conj(wb[j * K + i]));
                    }
                    for (Index a = 0; a < n; ++a)
                        for (Index b = 0; b < n; ++b) {
                            const std::complex<double> v =
                                options.volume_prefactor * Wt(a, b);
                            if (v == 0.0)
                                continue;
                            out.node.push_back(m);
                            out.row.push_back(a);
                            out.col.push_back(b);
                            out.value.push_back(v);
                        }
                }
                out.start.push_back(Index(out.node.size()));
            }
        });
    for (auto& p : per_R)
        for (Eigen::MatrixXcd& G : p[0])
            G = 0.5 * (G + G.adjoint()).eval();
    out.W = W;
    out.pv = std::move(per_R[1][0]);
    out.delta = std::move(per_R[0][0]);
}

// The aliasing warning of a supercell on the grid.
template<int D>
void check_supercell(const std::array<int, D>& supercell,
                     const std::array<Index, D>& shape,
                     std::vector<std::string>& warnings)
{
    for (int a = 0; a < D; ++a) {
        if (supercell[a] < 1)
            throw InvalidInput("the supercell's sizes must be >= 1");
        if (4 * (supercell[a] - 1) > shape[a])
            warnings.push_back(fmt::format(
                "the supercell spans {} cells along axis {} on a grid "
                "of "
                "{}: lattice vectors beyond N/4 = {:.3g} are resolved "
                "poorly, and beyond N/2 they alias",
                supercell[a], a, shape[a], shape[a] / 4.0));
    }
}

} // namespace tres_serols::lowdim
