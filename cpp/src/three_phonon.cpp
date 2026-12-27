#include "tres_serols/three_phonon.hpp"

#include "acoustic_at_gamma.hpp"
#include "band_patches.hpp"
#include "bernstein_bridge.hpp"
#include "blocks.hpp"
#include "gamma.hpp"
#include "polar_gamma.hpp"
#include "quadrature.hpp"
#include "three_phonon_common.hpp"
#include "threads.hpp"
#include "tres_serols/errors.hpp"

#include <Eigen/Eigenvalues>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>


namespace tres_serols
{

namespace
{

using three_phonon::Entry;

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
        H << comps[0], std::complex<double>(comps[3], comps[4]),
            std::complex<double>(comps[5], comps[6]),
            std::complex<double>(comps[3], -comps[4]), comps[1],
            std::complex<double>(comps[7], comps[8]),
            std::complex<double>(comps[5], -comps[6]),
            std::complex<double>(comps[7], -comps[8]), comps[2];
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

// The model of the acoustic block around Gamma, at node g (isolation
// checked): W are the bands' values, row-major, and v the acoustic velocity
// blocks at the nodes within gamma::BOX steps.
gamma::Model fit_acoustic_block(
    const PhononGrid& grid, const std::vector<double>& W,
    const StridedView<const std::complex<double>, 6>& v,
    const std::array<Index, 3>& g)
{
    const GridShape& shape = grid.bands.shape();
    // over the whole grid, as fit_model takes them; it reads only the box
    std::vector<std::complex<double>> velocities(27 * shape.n_nodes());
    const int box = 2 * gamma::BOX + 1;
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
                                       n] = v(i, j, k, a, m, n);
            }
    const blocks::BlockInput input{
        StridedView<const double, 4>::row_major(
            W.data(),
            {grid.bands.n_bands(), shape[0], shape[1], shape[2]}),
        *grid.eigenvectors,
        StridedView<const std::complex<double>, 6>::row_major(
            velocities.data(),
            {shape[0], shape[1], shape[2], 3, 3, 3})};
    gamma::check_isolation(input, g, gamma::BOX);
    return gamma::fit_model(input, g);
}

} // namespace

namespace
{

// One query's geometry. The second phonon is at node m, the third at q'' =
// q + s (m - g) (mod N), s the sign; the cone of an acoustic third phonon
// sits at m_k = g + s (g - q). cone_j and cone_k give, per cube, its
// corner at Gamma and at m_k, or -1 (for every cube if cones is false).
struct Query
{
    const GridShape& shape;
    std::array<Index, 3> q, g;
    int sign;
    Index g_flat, m_k_flat;
    std::vector<int> cone_j, cone_k;

    Query(const GridShape& s, const std::array<Index, 3>& q_,
          const std::array<Index, 3>& g_, int sign_, bool cones)
        : shape(s),
          q(q_),
          g(g_),
          sign(sign_),
          g_flat(s.flat(g_[0], g_[1], g_[2])),
          m_k_flat(s.flat(s.wrap(g_[0] + sign_ * (g_[0] - q_[0]), 0),
                          s.wrap(g_[1] + sign_ * (g_[1] - q_[1]), 1),
                          s.wrap(g_[2] + sign_ * (g_[2] - q_[2]), 2))),
          cone_j(s.n_cubes(), -1),
          cone_k(s.n_cubes(), -1)
    {
        if (!cones)
            return;
        for (Index p = 0; p < s.n_cubes(); ++p) {
            cone_j[p] = corner_at(p, g_flat);
            cone_k[p] = corner_at(p, m_k_flat);
        }
    }

    Index third_node(Index p) const
    {
        const auto m = shape.unflat(p);
        return shape.flat(q[0] + sign * (m[0] - g[0]),
                          q[1] + sign * (m[1] - g[1]),
                          q[2] + sign * (m[2] - g[2]));
    }

    // the corner b of cube c at the given node, or -1
    int corner_at(Index cube, Index node) const
    {
        const auto c = shape.unflat(cube);
        for (int b = 0; b < 8; ++b)
            if (shape.flat(c[0] + (b >> 2), c[1] + ((b >> 1) & 1),
                           c[2] + (b & 1)) == node)
                return b;
        return -1;
    }

    // whether the cube holds a cone of the second band j (around Gamma)
    // or of the third band k (around m_k)
    bool has_cone(Index j, Index k, Index cube) const
    {
        return (j < 3 && cone_j[cube] >= 0) ||
               (k < 3 && cone_k[cube] >= 0);
    }
};

// What the cells at the cones share: the energies (as given and sorted),
// the cubic fit's matrix, the radial panels and the cube's weight.
struct ConeRule
{
    std::vector<double> e, sorted_e;
    Eigen::Matrix4d M;
    std::vector<double> edges;
    double scale;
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
    // nonanalytic_at_gamma: the models (fitted to omega) around Gamma of
    // the bands outside the acoustic block
    std::vector<polar::HybridModel<3>> omega_models;
    std::vector<std::uint8_t> omega_model_ok; // its range check
    double model_residual = 0.0;
    std::unique_ptr<AcousticModel> acoustic;
    std::vector<std::string> warnings, notes;

    Impl(const PhononGrid& grid,
         const StridedView<const std::complex<double>, 6>&
             acoustic_velocities,
         const ThreePhononOptions& o);
    ThreePhononWeights weights(
        const std::array<Index, 3>& q, int sign,
        const Eigen::Ref<const Eigen::VectorXd>& energies) const;

private:
    void add_plain_cubes(
        const Query& query,
        const Eigen::Ref<const Eigen::VectorXd>& energies,
        std::vector<Entry>& entries) const;
    void add_cone_cube(const Query& query, const ConeRule& rule,
                       Index j, Index k, Index cube,
                       std::vector<double>& acc,
                       std::vector<Entry>& out, long long& n_cells,
                       long long& n_integrated) const;
};

ThreePhononIntegrator::Impl::Impl(
    const PhononGrid& grid,
    const StridedView<const std::complex<double>, 6>&
        acoustic_velocities,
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
    if (options.nonanalytic_at_gamma &&
        (shape[0] < 7 || shape[1] < 7 || shape[2] < 7))
        throw InvalidInput("nonanalytic_at_gamma needs at least 7 "
                           "nodes along each axis");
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

    // --- the frequencies: W >= 0, the acoustic bands 0 at Gamma ------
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
    // what the input held at Gamma, where the acoustic bands are set to
    // 0
    {
        std::vector<double> W_gamma;
        for (Index b = 0; b < 3; ++b)
            W_gamma.push_back(bands.value(b, g[0], g[1], g[2]));
        notes.push_back(acoustic_at_gamma::note({0, 1, 2}, W_gamma));
        if (auto w = acoustic_at_gamma::warning(W_gamma, w_max))
            warnings.push_back(std::move(*w));
    }

    if (options.acoustic_block) {
        const gamma::Model model =
            fit_acoustic_block(grid, W, acoustic_velocities, g);
        model_residual = model.residual;
        acoustic = std::make_unique<AcousticModel>(model);
    }

    omega_grid = std::make_unique<BandGrid>(
        StridedView<const double, 4>::row_major(
            omega.data(), {nb, shape[0], shape[1], shape[2]}),
        StridedView<const double, 5>::row_major(
            grad_omega.data(), {nb, shape[0], shape[1], shape[2], 3}));
    omega_patches =
        std::make_unique<BandPatches>(*omega_grid, options.num_threads);
    if (options.nonanalytic_at_gamma) {
        omega_models.resize(nb);
        omega_model_ok.assign(nb, 0);
        std::vector<polar::GammaLimits> limits;
        std::vector<double> at_gamma;
        for (Index b = 3; b < nb; ++b) {
            omega_models[b] = polar::band_model(*omega_grid, b, g);
            omega_model_ok[b] = polar::check_range(omega_models[b]).ok;
            limits.push_back(polar::gamma_limits(omega_models[b]));
            at_gamma.push_back(omega_grid->value(b, g[0], g[1], g[2]));
        }
        // more than two bands degenerate at Gamma: the patches
        for (const auto& group :
             polar::crowded_at_gamma(limits, at_gamma))
            for (std::size_t i : group)
                omega_model_ok[3 + Index(i)] = 0;
    }
}

// The cubes without a cone: one second band j at a time, the composite
// bands omega_k(q'') - s omega_j(m) for every k through the per-band
// delta weights.
void ThreePhononIntegrator::Impl::add_plain_cubes(
    const Query& query,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    std::vector<Entry>& entries) const
{
    const Index n_nodes = shape.n_nodes(), n_cubes = shape.n_cubes();
    const int sign = query.sign;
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
                const Index pk = k * n_nodes + query.third_node(p);
                values[k * n_nodes + p] = omega[pk] - sign * omega[pj];
                for (int a = 0; a < 3; ++a)
                    gradients[3 * (k * n_nodes + p) + a] =
                        sign * grad_omega[3 * pk + a] -
                        sign * grad_omega[3 * pj + a];
            }
        for (Index k = 0; k < nb; ++k)
            for (Index p = 0; p < n_cubes; ++p)
                mask[k * n_cubes + p] = query.has_cone(j, k, p) ? 0 : 1;
        // nonanalytic_at_gamma: the composite near each node where a band
        // outside the acoustic block has Gamma as its argument (Gamma for
        // j, m_k for k), with that band's non-analytic part (fitted to its
        // frequency around Gamma); a box that meets an acoustic cone or
        // the other box is left to the patches
        struct Box
        {
            Index k;
            std::array<Index, 3> c;
            Index b;            // the band whose argument is Gamma
            double coef, chain; // E = coef omega_b(chain x) + smooth
        };
        std::vector<Box> boxes;
        if (options.nonanalytic_at_gamma)
            for (Index k = 0; k < nb; ++k) {
                // E = omega_k(m_k + sign x) - sign omega_j(x) near Gamma
                std::vector<Box> centers;
                if (j >= 3 && omega_model_ok[j])
                    centers.push_back({k, g, j, -double(sign), 1.0});
                if (k >= 3 && omega_model_ok[k])
                    centers.push_back({k, shape.unflat(query.m_k_flat),
                                       k, 1.0, double(sign)});
                std::vector<GridMask> taken;
                for (const Box& cand : centers) {
                    const auto& c = cand.c;
                    const GridMask box = gamma::box_cubes(shape, c);
                    bool clash = false;
                    for (Index p = 0; p < n_cubes && !clash; ++p) {
                        if (!box[p])
                            continue;
                        clash = query.has_cone(j, k, p);
                        for (const GridMask& o : taken)
                            clash = clash || o[p];
                    }
                    if (clash)
                        continue;
                    for (Index p = 0; p < n_cubes; ++p)
                        if (box[p])
                            mask[k * n_cubes + p] = 0;
                    taken.push_back(box);
                    boxes.push_back(cand);
                }
            }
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
        for (Index ew = 0; ew < energies.size(); ++ew)
            for (Index p = w.start[ew]; p < w.start[ew + 1]; ++p)
                entries.push_back(
                    {ew, j, w.band[p], w.node[p], -1, w.value[p]});
        if (!boxes.empty()) {
            const std::vector<double> e(
                energies.data(), energies.data() + energies.size());
            const std::vector<std::array<double, 3>> theta0(
                1, {0.0, 0.0, 0.0});
            const double scale =
                shape.cube_volume() * options.volume_prefactor;
            const Index n_e = energies.size();
            const double h[3] = {shape.spacing(0), shape.spacing(1),
                                 shape.spacing(2)};
            const Index g_flat = shape.flat(g[0], g[1], g[2]);
            for (const Box& bx : boxes) {
                const Index k = bx.k;
                const auto& c = bx.c;
                // the composite's data around c; at c, b's grid value and
                // gradient give way to its model's value
                const Index pb = bx.b * n_nodes + g_flat;
                const polar::HybridModel<3>& mb = omega_models[bx.b];
                const polar::NodeData<3> node =
                    [&](const std::array<int, 3>& o, double& W,
                        double* gr) {
                        const Index i = shape.wrap(c[0] + o[0], 0),
                                    jj = shape.wrap(c[1] + o[1], 1),
                                    kk = shape.wrap(c[2] + o[2], 2);
                        W = composite.value(k, i, jj, kk);
                        for (int a = 0; a < 3; ++a)
                            gr[a] =
                                composite.gradient(k, i, jj, kk, a) *
                                h[a];
                        if (o[0] == 0 && o[1] == 0 && o[2] == 0) {
                            W += bx.coef * (mb.gamma_value - omega[pb]);
                            for (int a = 0; a < 3; ++a)
                                gr[a] -= bx.coef * bx.chain *
                                         grad_omega[3 * pb + a] * h[a];
                        }
                    };
                const polar::ProjectedWeights<3> pw =
                    polar::projected_weights(
                        polar::composite_model(mb, bx.coef, node), e,
                        theta0, false, options.num_threads);
                const Index n_m = pw.nodes.size();
                for (Index ew = 0; ew < n_e; ++ew)
                    for (Index mm = 0; mm < n_m; ++mm) {
                        const double v =
                            scale * pw.delta[mm * n_e + ew].real();
                        if (v == 0.0)
                            continue;
                        const Index node =
                            shape.flat(c[0] + pw.nodes[mm][0],
                                       c[1] + pw.nodes[mm][1],
                                       c[2] + pw.nodes[mm][2]);
                        entries.push_back({ew, j, k, node, -1, v});
                    }
            }
        }
    }
}

// One cube with a cone, for the second band j and the third band k: the
// composite band from the patches and, at a cone, the acoustic model, over
// pyramid cells around each cone (the whole cube for one cone, octants for
// two), its weights at the cube's corners appended to out.
void ThreePhononIntegrator::Impl::add_cone_cube(
    const Query& query, const ConeRule& rule, Index j, Index k,
    Index cube, std::vector<double>& acc, std::vector<Entry>& out,
    long long& n_cells, long long& n_integrated) const
{
    const int sign = query.sign;
    const Index n_e = Index(rule.e.size());
    const auto c = shape.unflat(cube);
    // the third phonon's cube and the map of local coordinates
    std::array<Index, 3> c2;
    for (int a = 0; a < 3; ++a)
        c2[a] = shape.wrap(sign > 0 ? query.q[a] - g[a] + c[a]
                                    : query.q[a] + g[a] - c[a] - 1,
                           a);
    const Index cube2 = shape.flat(c2[0], c2[1], c2[2]);
    const int gj = j < 3 ? query.cone_j[cube] : -1;
    const int gk = k < 3 ? query.corner_at(cube2, query.g_flat) : -1;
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
    // the cube's cones (corners), and its boxes: the whole cube for one
    // cone, octants for two
    std::vector<int> cones;
    if (j < 3 && query.cone_j[cube] >= 0)
        cones.push_back(query.cone_j[cube]);
    if (k < 3 && query.cone_k[cube] >= 0 &&
        std::find(cones.begin(), cones.end(), query.cone_k[cube]) ==
            cones.end())
        cones.push_back(query.cone_k[cube]);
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
                std::find(cones.begin(), cones.end(), o) != cones.end();
            boxes.push_back(
                {{0.5 * (o >> 2), 0.5 * ((o >> 1) & 1), 0.5 * (o & 1)},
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
            tricubic_from_samples(f, rule.M);
        const PatchRange r = patch_range(cell.data());
        if (!three_phonon::any_in(rule.sorted_e, r.lo - r.margin,
                                  r.hi + r.margin))
            return;
        ++n_integrated;
        const std::vector<Leaf> leaves =
            build_leaf_decomposition(cell.data(), options.max_depth);
        cube_scan_points(
            cell.data(), leaves, rule.e,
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
            const int other[2] = {(axis + 1) % 3, (axis + 2) % 3};
            for (int panel = 0; panel + 1 < int(rule.edges.size());
                 ++panel) {
                const double r0 = rule.edges[panel],
                             r1 = rule.edges[panel + 1];
                integrate_cell([&](const std::array<double, 3>& x) {
                    const double rho = r0 + (r1 - r0) * x[0];
                    double d[3];
                    d[axis] = 1.0;
                    d[other[0]] = x[1];
                    d[other[1]] = x[2];
                    std::array<double, 3> y;
                    for (int a = 0; a < 3; ++a)
                        y[a] = box.origin[a] +
                               L * (b[a] + (1 - 2 * b[a]) * rho * d[a]);
                    return std::make_pair(y, L * L * L * rho * rho *
                                                 (r1 - r0));
                });
            }
        }
    }
    for (int cc = 0; cc < 8; ++cc) {
        const Index node = shape.flat(
            c[0] + (cc >> 2), c[1] + ((cc >> 1) & 1), c[2] + (cc & 1));
        for (Index w = 0; w < n_e; ++w)
            if (acc[cc * n_e + w] != 0.0)
                out.push_back({w, j, k, node, cube,
                               rule.scale * acc[cc * n_e + w]});
    }
}

ThreePhononWeights ThreePhononIntegrator::Impl::weights(
    const std::array<Index, 3>& q, int sign,
    const Eigen::Ref<const Eigen::VectorXd>& energies) const
{
    if (sign != 1 && sign != -1)
        throw InvalidInput("the sign must be +1 or -1");
    for (int a = 0; a < 3; ++a)
        if (q[a] < 0 || q[a] >= shape[a])
            throw InvalidInput("the incoming node is outside the grid");
    const Query query(shape, q, g, sign, options.acoustic_block);
    std::vector<Entry> entries;
    add_plain_cubes(query, energies, entries);

    ConeRule rule;
    rule.e.assign(energies.data(), energies.data() + energies.size());
    rule.sorted_e = rule.e;
    std::sort(rule.sorted_e.begin(), rule.sorted_e.end());
    rule.M = three_phonon::samples_to_power();
    rule.edges = three_phonon::panel_edges(options.cone_panels);
    rule.scale = shape.cube_volume() * options.volume_prefactor;
    std::vector<std::array<Index, 3>> tasks; // (j, k, cube)
    for (Index j = 0; j < nb; ++j)
        for (Index k = 0; k < nb; ++k)
            for (Index p = 0; p < shape.n_cubes(); ++p)
                if (query.has_cone(j, k, p))
                    tasks.push_back({j, k, p});
    const int nthreads = thread_count(options.num_threads);
    std::vector<std::vector<Entry>> per_thread(nthreads);
    long long n_cells = 0, n_integrated = 0;
#pragma omp parallel num_threads(nthreads)                             \
    reduction(+ : n_cells, n_integrated)
    {
        std::vector<Entry>& mine = per_thread[thread_id()];
        std::vector<double> acc(8 * energies.size());
#pragma omp for schedule(dynamic)
        for (std::size_t t = 0; t < tasks.size(); ++t)
            add_cone_cube(query, rule, tasks[t][0], tasks[t][1],
                          tasks[t][2], acc, mine, n_cells,
                          n_integrated);
    }
    three_phonon::gather(per_thread, entries);
    return three_phonon::merge(entries, energies, n_cells, n_integrated,
                               model_residual);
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

const std::vector<std::string>& ThreePhononIntegrator::warnings() const
{
    return impl_->warnings;
}

const std::vector<std::string>& ThreePhononIntegrator::notes() const
{
    return impl_->notes;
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
