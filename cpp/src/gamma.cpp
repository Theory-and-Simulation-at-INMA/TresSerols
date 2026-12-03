#include "gamma.hpp"

#include "anchored_fit.hpp"
#include "gamma_quadrature.hpp"
#include "poly_roots.hpp"
#include "tres_serols/errors.hpp"

#include <Eigen/SVD>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace tres_serols::gamma
{

namespace
{

std::string offset_str(const std::array<int, 3>& x)
{
    return fmt::format("({}, {}, {})", x[0], x[1], x[2]);
}

// offsets -r .. r per axis, in C order
std::vector<std::array<int, 3>> box_offsets(int r)
{
    std::vector<std::array<int, 3>> out;
    for (int a = -r; a <= r; ++a)
        for (int b = -r; b <= r; ++b)
            for (int c = -r; c <= r; ++c)
                out.push_back({a, b, c});
    return out;
}

// (i, j, k) with 2 <= i + j + k <= degree, by total degree, then C order
std::vector<std::array<int, 3>> monomials(int degree)
{
    std::vector<std::array<int, 3>> out;
    for (int d = 2; d <= degree; ++d)
        for (int i = 0; i <= degree; ++i)
            for (int j = 0; j <= degree; ++j)
                for (int k = 0; k <= degree; ++k)
                    if (i + j + k == d)
                        out.push_back({i, j, k});
    return out;
}

template<int M> double smallest_singular(const blocks::Small<M>& A)
{
    return Eigen::JacobiSVD<blocks::Small<M>>(A).singularValues()(M -
                                                                  1);
}

} // namespace

std::array<Index, 3> gamma_node(const GridShape& shape,
                                const std::array<double, 3>& offset)
{
    std::array<Index, 3> node{};
    for (int a = 0; a < 3; ++a) {
        const double g = -static_cast<double>(shape[a]) * offset[a];
        if (std::abs(g - std::round(g)) > 1e-9)
            throw InvalidInput(
                "Gamma is not on a grid node: the acoustic "
                "treatment at Gamma needs a grid through Gamma");
        node[a] = shape.wrap(static_cast<Index>(std::llround(g)), a);
    }
    return node;
}

GridMask gamma_region(const GridShape& shape,
                      const std::array<double, 3>& offset, int radius)
{
    if (radius < 0)
        throw InvalidInput("radius must be >= 0");
    std::array<std::vector<double>, 3> dist;
    for (int a = 0; a < 3; ++a) {
        const double N = static_cast<double>(shape[a]);
        for (Index i = 0; i < shape[a]; ++i) {
            // Gamma relative to the cube's start, in [0, N)
            double x =
                std::fmod(-N * offset[a] - static_cast<double>(i), N);
            if (x < 0)
                x += N;
            if (std::abs(x - N) <= 1e-8 + 1e-5 * N)
                x = 0.0;
            dist[a].push_back(x <= 1.0 ? 0.0
                                       : std::min(x - 1.0, N - x));
        }
    }
    GridMask out(shape.n_nodes());
    for (Index p = 0; p < shape.n_nodes(); ++p) {
        const auto [i, j, k] = shape.unflat(p);
        const double d = std::max({dist[0][i], dist[1][j], dist[2][k]});
        out[p] = d <= radius + 1e-9;
    }
    return out;
}

GridMask box_cubes(const GridShape& shape,
                   const std::array<Index, 3>& node)
{
    for (int a = 0; a < 3; ++a)
        if (shape[a] < 2 * BOX + 1)
            throw InvalidInput(
                fmt::format("the acoustic treatment at Gamma needs at "
                            "least {} nodes per "
                            "axis",
                            2 * BOX + 1));
    GridMask out(shape.n_nodes(), 0);
    for (int a = -BOX; a < BOX; ++a)
        for (int b = -BOX; b < BOX; ++b)
            for (int c = -BOX; c < BOX; ++c)
                out[shape.flat(node[0] + a, node[1] + b, node[2] + c)] =
                    1;
    return out;
}

IsolationReport check_isolation(const blocks::BlockInput& in,
                                const std::array<Index, 3>& node,
                                int radius, double min_overlap,
                                double min_frame_overlap)
{
    const blocks::BlockSource<3> block(in, FIRST_BAND);
    const GridShape& s = block.shape();
    const auto& W = in.W;
    const Index n_bands = W.shape(0);
    const auto xs = box_offsets(radius);
    IsolationReport rep{
        radius, std::numeric_limits<double>::quiet_NaN(), 1.0, 1.0};

    auto at = [&](const std::array<int, 3>& x) {
        return std::array<Index, 3>{node[0] + x[0], node[1] + x[1],
                                    node[2] + x[2]};
    };
    if (n_bands > 3) {
        double scale = std::numeric_limits<double>::min();
        for (Index b = 0; b < 4; ++b)
            for (Index p = 0; p < s.n_nodes(); ++p) {
                const auto [i, j, k] = s.unflat(p);
                scale = std::max(scale, std::abs(W(b, i, j, k)));
            }
        double gap = std::numeric_limits<double>::infinity();
        std::array<int, 3> worst{};
        for (const auto& x : xs) {
            const auto m = at(x);
            const Index i = s.wrap(m[0], 0), j = s.wrap(m[1], 1),
                        k = s.wrap(m[2], 2);
            const double g = W(3, i, j, k) - W(2, i, j, k);
            if (g < gap) {
                gap = g;
                worst = x;
            }
        }
        rep.min_gap = gap;
        if (gap <= 1e-8 * scale)
            throw GammaIsolationError(
                fmt::format("an acoustic band meets band 3 at the node "
                            "{} steps from "
                            "Gamma: the grid is too coarse for the "
                            "acoustic treatment "
                            "at Gamma (refine it until no crossing "
                            "lies within {} steps)",
                            offset_str(worst), radius));
    }

    std::map<std::array<int, 3>, blocks::Vectors<3>> U;
    for (const auto& x : xs) {
        const auto m = at(x);
        U.emplace(x, block.vectors(m[0], m[1], m[2]));
    }
    for (const auto& x : xs)
        for (int a = 0; a < 3; ++a) {
            std::array<int, 3> y = x;
            ++y[a];
            const auto it = U.find(y);
            if (it == U.end())
                continue;
            const blocks::Small<3> o = U.at(x).adjoint() * it->second;
            rep.min_overlap =
                std::min(rep.min_overlap, smallest_singular<3>(o));
        }
    const blocks::Vectors<3>& T0 = U.at({0, 0, 0});
    for (const auto& x : xs) {
        if (std::max({std::abs(x[0]), std::abs(x[1]), std::abs(x[2])}) >
            BOX)
            continue;
        const blocks::Small<3> o = U.at(x).adjoint() * T0;
        rep.min_frame_overlap =
            std::min(rep.min_frame_overlap, smallest_singular<3>(o));
    }
    if (rep.min_overlap < min_overlap ||
        rep.min_frame_overlap < min_frame_overlap) {
        throw GammaIsolationError(fmt::format(
            "the acoustic subspace is not continuous within {} steps "
            "of "
            "Gamma (adjacent-node overlap {:.2f}; overlap with Gamma "
            "within "
            "{} steps {:.2f}): an optical band mixes in; refine the "
            "grid",
            radius, rep.min_overlap, BOX, rep.min_frame_overlap));
    }
    return rep;
}

Model fit_model(const blocks::BlockInput& in,
                const std::array<Index, 3>& node, int degree)
{
    if (!in.velocities)
        throw InvalidInput(
            "the Gamma model needs the velocity matrices");
    if (3 * degree > POLY_ROOTS_MAX_DEGREE)
        throw InvalidInput(
            "model degree too large for the root finder");
    const blocks::BlockSource<3> block(in, FIRST_BAND);
    const GridShape& s = block.shape();
    const blocks::Vectors<3> T0 =
        block.vectors(node[0], node[1], node[2]);
    blocks::GradientOptions opts;
    opts.from_velocities = true;
    const blocks::WindowData<3> w = blocks::window_data<3>(
        block, {node[0] - BOX, node[1] - BOX, node[2] - BOX}, 0,
        2 * BOX, opts, &T0);

    // the nodes of the box other than Gamma
    std::vector<std::array<double, 3>> x;
    std::vector<Index> p;
    for (int a = 0; a <= 2 * BOX; ++a)
        for (int b = 0; b <= 2 * BOX; ++b)
            for (int c = 0; c <= 2 * BOX; ++c)
                if (a != BOX || b != BOX || c != BOX) {
                    x.push_back({double(a - BOX), double(b - BOX),
                                 double(c - BOX)});
                    p.push_back(w.at(a, b, c));
                }
    const auto mons = monomials(degree);
    const Index nx = x.size(), nm = mons.size();
    Eigen::MatrixXd A(4 * nx, nm), B(4 * nx, 9), vals(nx, 9);
    for (Index r = 0; r < nx; ++r) {
        const double rad = std::sqrt(
            x[r][0] * x[r][0] + x[r][1] * x[r][1] + x[r][2] * x[r][2]);
        for (Index m = 0; m < nm; ++m) {
            const auto& e = mons[m];
            A(r, m) = std::pow(x[r][0], e[0]) *
                      std::pow(x[r][1], e[1]) *
                      std::pow(x[r][2], e[2]) / (rad * rad);
            for (int a = 0; a < 3; ++a) {
                double d = 0.0;
                if (e[a] > 0) {
                    std::array<int, 3> f = e;
                    --f[a];
                    d = e[a] * std::pow(x[r][0], f[0]) *
                        std::pow(x[r][1], f[1]) *
                        std::pow(x[r][2], f[2]);
                }
                A((a + 1) * nx + r, m) = d / rad;
            }
        }
        vals.row(r) = w.value[p[r]].transpose();
        B.row(r) = vals.row(r) / (rad * rad);
        for (int a = 0; a < 3; ++a) // d/dx = h_a d/du_a
            B.row((a + 1) * nx + r) =
                w.gradient[a][p[r]].transpose() * s.spacing(a) / rad;
    }
    // minimum-norm least squares, singular values below eps max(m, n) s_max
    // treated as zero (as numpy.linalg.lstsq)
    Eigen::BDCSVD<Eigen::MatrixXd,
                  Eigen::ComputeThinU | Eigen::ComputeThinV>
        svd(A);
    svd.setThreshold(std::numeric_limits<double>::epsilon() *
                     static_cast<double>(std::max(A.rows(), A.cols())));
    const Eigen::MatrixXd sol = svd.solve(B); // (nm, 9)

    Model model{degree,
                std::vector<double>(9 * (degree + 1) * (degree + 1) *
                                        (degree + 1),
                                    0.0),
                node, 0.0};
    const Index D1 = degree + 1;
    for (Index m = 0; m < nm; ++m)
        for (int c = 0; c < 9; ++c)
            model
                .coeffs[((c * D1 + mons[m][0]) * D1 + mons[m][1]) * D1 +
                        mons[m][2]] = sol(m, c);
    // relative RMS misfit of the values
    double num = 0.0, den = 0.0;
    for (Index r = 0; r < nx; ++r) {
        const double rad2 =
            x[r][0] * x[r][0] + x[r][1] * x[r][1] + x[r][2] * x[r][2];
        const Eigen::RowVectorXd fitted = A.row(r) * sol * rad2;
        num += (fitted - vals.row(r)).squaredNorm();
        den += vals.row(r).squaredNorm();
    }
    model.residual = std::sqrt(num / den);
    return model;
}

ModelIntegral integrate_model(
    const Model& model, const GridShape& shape,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    double volume_prefactor, int extent, int n_panels, int num_threads,
    bool want_re_g)
{
    const int D1 = model.degree + 1;
    std::vector<double> coeffs = model.coeffs;
    for (int c = 0; c < 9; ++c)
        for (int i = 0; i < D1; ++i)
            for (int j = 0; j < D1; ++j)
                for (int k = 0; k < D1; ++k)
                    coeffs[((c * D1 + i) * D1 + j) * D1 + k] *=
                        std::pow(static_cast<double>(extent),
                                 i + j + k);
    std::vector<int> signs;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c)
                for (int v : {a, b, c})
                    signs.push_back(2 * v - 1);
    const Index n = energies.size();
    ModelIntegral out{Eigen::VectorXd(n), Eigen::VectorXd(n),
                      Eigen::VectorXd(n), 0};
    GammaScanStats stats;
    const Eigen::VectorXd e = energies;
    scan_gamma_cubes(GammaModel{coeffs.data(), model.degree},
                     signs.data(), 8, e.data(), static_cast<int>(n),
                     n_panels, num_threads, out.N.data(),
                     out.re_g.data(), out.dos.data(), &stats,
                     want_re_g);
    const double scale = volume_prefactor *
                         std::pow(static_cast<double>(extent), 3) /
                         static_cast<double>(shape.n_nodes());
    out.N *= scale;
    out.dos *= scale;
    out.re_g *= scale;
    out.n_rays = stats.n_rays;
    out.stats = stats;
    return out;
}

ModelVelocity integrate_model_velocity(
    const Model& model, const GridShape& shape,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    double volume_prefactor, int extent, int n_panels, int num_threads)
{
    // the model in units of the box (y = x / extent), as integrate_model
    const int D1 = model.degree + 1;
    std::vector<double> coeffs = model.coeffs;
    for (int c = 0; c < 9; ++c)
        for (int i = 0; i < D1; ++i)
            for (int j = 0; j < D1; ++j)
                for (int k = 0; k < D1; ++k)
                    coeffs[((c * D1 + i) * D1 + j) * D1 + k] *=
                        std::pow(static_cast<double>(extent),
                                 i + j + k);
    std::vector<int> signs;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c)
                for (int v : {a, b, c})
                    signs.push_back(2 * v - 1);
    const Index n = energies.size();
    std::vector<double> tensor(6 * n), dos(n);
    const Eigen::VectorXd e = energies;
    scan_gamma_velocity(GammaModel{coeffs.data(), model.degree},
                        signs.data(), 8, e.data(), static_cast<int>(n),
                        n_panels, num_threads, tensor.data(),
                        dos.data());
    // the volume as integrate_model; gradients d/dx = (1 / extent) d/dy
    const double scale = volume_prefactor *
                         std::pow(static_cast<double>(extent), 3) /
                         static_cast<double>(shape.n_nodes());
    ModelVelocity out;
    for (int q = 0; q < 6; ++q)
        out.tensor.push_back(scale / (extent * extent) *
                             Eigen::Map<const Eigen::VectorXd>(
                                 tensor.data() + q * n, n));
    out.dos = scale * Eigen::Map<const Eigen::VectorXd>(dos.data(), n);
    return out;
}

std::vector<std::array<int, 3>> box_nodes(int extent)
{
    return box_offsets(extent);
}

Eigen::MatrixXd box_fit_operator(int extent, int degree)
{
    const auto nodes = box_offsets(extent);
    const auto mons = gamma_moment_monomials(degree);
    if (mons.size() > nodes.size())
        throw InvalidInput(fmt::format(
            "a fit of degree {} needs {} nodes; the box has {}", degree,
            mons.size(), nodes.size()));
    Eigen::MatrixXd V(nodes.size(), mons.size());
    for (std::size_t m = 0; m < nodes.size(); ++m)
        for (std::size_t b = 0; b < mons.size(); ++b) {
            double v = 1.0;
            for (int a = 0; a < 3; ++a)
                v *= std::pow(static_cast<double>(nodes[m][a]),
                              mons[b][a]);
            V(m, b) = v;
        }
    // full column rank (the box's nodes resolve every monomial of degree
    // < 2 extent + 1 per axis); anchored at Gamma, the box's center
    return anchored_fit_operator(V, Eigen::Index(nodes.size() / 2));
}

ModelNodeWeights model_node_weights(
    const Model& model, const GridShape& shape,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const std::vector<std::array<double, 3>>& theta, int degree,
    double volume_prefactor, int extent, int n_panels, int num_threads,
    bool want_re_g)
{
    const int D1 = model.degree + 1;
    // the model in u = x / extent
    std::vector<double> coeffs = model.coeffs;
    for (int c = 0; c < 9; ++c)
        for (int i = 0; i < D1; ++i)
            for (int j = 0; j < D1; ++j)
                for (int k = 0; k < D1; ++k)
                    coeffs[((c * D1 + i) * D1 + j) * D1 + k] *=
                        std::pow(static_cast<double>(extent),
                                 i + j + k);
    std::vector<int> signs;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c)
                for (int v : {a, b, c})
                    signs.push_back(2 * v - 1);
    std::vector<std::array<double, 3>> theta_u;
    for (const auto& th : theta)
        theta_u.push_back(
            {extent * th[0], extent * th[1], extent * th[2]});

    ModelNodeWeights out;
    out.nodes = box_offsets(extent);
    const auto mons = gamma_moment_monomials(degree);
    const Index n_nodes = out.nodes.size(), n_mon = mons.size();
    // a_beta multiplies x^beta = extent^|beta| u^beta; the volume scale
    const double scale = volume_prefactor *
                         std::pow(static_cast<double>(extent), 3) /
                         static_cast<double>(shape.n_nodes());
    Eigen::MatrixXcd Lx(n_nodes, n_mon);
    {
        const Eigen::MatrixXd L = box_fit_operator(extent, degree);
        for (Index b = 0; b < n_mon; ++b)
            Lx.col(b) = (L.row(b).transpose() * scale *
                         std::pow(static_cast<double>(extent),
                                  mons[b][0] + mons[b][1] + mons[b][2]))
                            .cast<std::complex<double>>();
    }
    const Index n_R = theta.size(), n_W = energies.size();
    out.delta.assign(n_R * n_nodes * 9 * n_W, 0.0);
    if (want_re_g)
        out.pv.assign(n_R * n_nodes * 9 * n_W, 0.0);
    // energies in chunks (bounding the scan's outputs)
    constexpr Index CHUNK = 64;
    const Eigen::VectorXd e = energies;
    std::vector<std::complex<double>> pv, delta;
    for (Index w0 = 0; w0 < n_W; w0 += CHUNK) {
        const Index nw = std::min(CHUNK, n_W - w0);
        scan_gamma_moments(
            GammaModel{coeffs.data(), model.degree}, signs.data(), 8,
            e.data() + w0, static_cast<int>(nw), n_panels, degree,
            theta_u, num_threads, pv, delta, nullptr, want_re_g);
        for (int part = 0; part < (want_re_g ? 2 : 1); ++part) {
            const std::vector<std::complex<double>>& src =
                part ? pv : delta;
            std::vector<std::complex<double>>& dst =
                part ? out.pv : out.delta;
            for (Index r = 0; r < n_R; ++r) {
                // (n_mon, 9 nw) -> (n_nodes, 9 nw)
                const Eigen::Map<const Eigen::Matrix<
                    std::complex<double>, Eigen::Dynamic,
                    Eigen::Dynamic, Eigen::RowMajor>>
                    M(src.data() + r * n_mon * 9 * nw, n_mon, 9 * nw);
                const Eigen::Matrix<std::complex<double>,
                                    Eigen::Dynamic, Eigen::Dynamic,
                                    Eigen::RowMajor>
                    Wt = Lx * M;
                for (Index m = 0; m < n_nodes; ++m)
                    for (int k = 0; k < 9; ++k)
                        std::copy(
                            &Wt(m, k * nw), &Wt(m, k * nw) + nw,
                            dst.begin() +
                                ((r * n_nodes + m) * 9 + k) * n_W + w0);
            }
        }
    }
    return out;
}

} // namespace tres_serols::gamma
