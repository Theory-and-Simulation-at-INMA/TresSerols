// Mirror sectors in two dimensions: a layer of two modes, D = O diag(A, B)
// O^T with an even band A = 2.5 - (cos x + cos y) and an odd one B = 2.5 +
// 0.6 (cos x + cos y) under the mirror M = O diag(1, -1) O^T (O a fixed
// rotation). A and B cross exactly on the lines x + y = pi, through nodes
// (where the eigenvectors are an arbitrary mixture), so the bands sorted by
// energy have kinks there. With the mirror the paths sort them by sector
// instead, and get exactly what A and B integrated apart give.
#include "tres_serols/bands_2d.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <fmt/core.h>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <string>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

constexpr double THETA = 0.3;

Eigen::Matrix2d O()
{
    Eigen::Matrix2d o;
    o << std::cos(THETA), -std::sin(THETA), std::sin(THETA),
        std::cos(THETA);
    return o;
}

// A and B, and their derivatives along u_a, at node (i, j) of n x n
struct Bands
{
    double A, B, dA[2], dB[2];
};

Bands at(int i, int j, int n)
{
    const double t = 2.0 * pi, x = t * i / n, y = t * j / n;
    const double c = std::cos(x) + std::cos(y);
    Bands b;
    b.A = 2.5 - c;
    b.B = 2.5 + 0.6 * c;
    const double dc[2] = {-t * std::sin(x), -t * std::sin(y)};
    for (int a = 0; a < 2; ++a) {
        b.dA[a] = -dc[a];
        b.dB[a] = 0.6 * dc[a];
    }
    return b;
}

struct Layer
{
    int n;
    std::vector<double> W, dW, A, dA; // sorted by energy; A, B apart
    std::vector<std::complex<double>> U, V;
    std::vector<double> M{0, 0, 0, 0};
    explicit Layer(int n_)
        : n(n_),
          W(2 * n_ * n_),
          dW(4 * n_ * n_),
          A(2 * n_ * n_),
          dA(4 * n_ * n_),
          U(4 * n_ * n_),
          V(8 * n_ * n_)
    {
        const Eigen::Matrix2d o = O();
        const Eigen::Matrix2d m =
            o * Eigen::Vector2d(1.0, -1.0).asDiagonal() * o.transpose();
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c)
                M[r * 2 + c] = m(r, c);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const Bands b = at(i, j, n);
                const Eigen::Matrix2d D =
                    o * Eigen::Vector2d(b.A, b.B).asDiagonal() *
                    o.transpose();
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(D);
                const Eigen::Matrix2d E = es.eigenvectors();
                for (int a = 0; a < 2; ++a) {
                    const Eigen::Matrix2d dD =
                        o *
                        Eigen::Vector2d(b.dA[a], b.dB[a]).asDiagonal() *
                        o.transpose();
                    const Eigen::Matrix2d v = E.transpose() * dD * E;
                    for (int r = 0; r < 2; ++r) {
                        dW[2 * ((r * n + i) * n + j) + a] = v(r, r);
                        for (int c = 0; c < 2; ++c)
                            V[(((i * n + j) * 2 + a) * 2 + r) * 2 + c] =
                                v(r, c);
                    }
                    dA[2 * ((0 * n + i) * n + j) + a] = b.dA[a];
                    dA[2 * ((1 * n + i) * n + j) + a] = b.dB[a];
                }
                for (int r = 0; r < 2; ++r) {
                    W[(r * n + i) * n + j] = es.eigenvalues()[r];
                    for (int c = 0; c < 2; ++c)
                        U[((i * n + j) * 2 + c) * 2 + r] = E(c, r);
                }
                A[(0 * n + i) * n + j] = b.A;
                A[(1 * n + i) * n + j] = b.B;
            }
    }
    PhononGrid2D grid(bool mirror) const
    {
        PhononGrid2D g{
            BandGrid2D(StridedView<const double, 3>::row_major(
                           W.data(), {2, n, n}),
                       StridedView<const double, 4>::row_major(
                           dW.data(), {2, n, n, 2})),
            StridedView<const std::complex<double>, 4>::row_major(
                U.data(), {n, n, 2, 2}),
            StridedView<const std::complex<double>, 5>::row_major(
                V.data(), {n, n, 2, 2, 2}),
            {0.0, 0.0},
            std::nullopt,
            {}};
        if (mirror)
            g.mirror = StridedView<const double, 2>::row_major(M.data(),
                                                               {2, 2});
        return g;
    }
    BandGrid2D apart() const
    {
        return BandGrid2D(StridedView<const double, 3>::row_major(
                              A.data(), {2, n, n}),
                          StridedView<const double, 4>::row_major(
                              dA.data(), {2, n, n, 2}));
    }
};

} // namespace

TEST(Sectors2D, MirrorSortsTheBandsBySector)
{
    const Layer layer(24);
    // (not 2.5: there both bands have their van Hove saddle)
    Eigen::VectorXd W(5);
    W << 0.8, 1.9, 2.3, 3.1, 4.0;
    PhononOptions o;
    const PhononGreens2D g = phonon_greens(layer.grid(true), W, o);
    ASSERT_EQ(g.sectors, (std::vector<Index>{1}));
    ASSERT_EQ(g.channels.size(), 2u) << g.summary();
    EXPECT_TRUE(g.pair_squares.empty());
    EXPECT_NE(g.summary().find("bands sorted within sectors"),
              std::string::npos);
    // band 0: the even A, band 1: the odd B, as integrated apart (to the
    // Green's-function path's refinement tolerance: the gradients by sector
    // come from rotated eigenvectors, equal to the exact ones to rounding)
    const BandGreens apart = band_greens(layer.apart(), W);
    for (Index w = 0; w < W.size(); ++w)
        for (Index b = 0; b < 2; ++b) {
            EXPECT_NEAR(g.re_g(b, w), apart.re_g(b, w),
                        2e-6 * (1.0 + std::abs(apart.re_g(b, w))))
                << W[w];
            EXPECT_NEAR(g.im_g(b, w), apart.im_g(b, w),
                        2e-6 * (1.0 + std::abs(apart.im_g(b, w))))
                << W[w];
        }
    // sorted by energy instead, the kinks along x + y = pi cost accuracy
    // unless the pair's block takes the squares along them (here it can:
    // two bands only, and the eigenvectors)
    const PhononGreens2D pairs = phonon_greens(layer.grid(false), W, o);
    PhononOptions plain = o;
    plain.alpha = 0.0;
    const PhononGreens2D sorted =
        phonon_greens(layer.grid(false), W, plain);
    const BandGreens fine = band_greens(Layer(96).apart(), W);
    double err[3] = {0.0, 0.0, 0.0};
    for (Index w = 0; w < W.size(); ++w) {
        const double exact = fine.im_g.col(w).sum();
        const PhononGreens2D* r[3] = {&g, &pairs, &sorted};
        for (int k = 0; k < 3; ++k)
            err[k] = std::max(
                err[k], std::abs(r[k]->im_g.col(w).sum() - exact));
    }
    fmt::print(
        "24^2: largest error in Im G {:.2e} by sector, {:.2e} sorted "
        "by energy with pairs, {:.2e} without (against 96^2 "
        "apart)\n",
        err[0], err[1], err[2]);
    EXPECT_LT(err[0], 0.5 * err[2]);
}

TEST(Sectors2D, ProjectedPathsAndErrors)
{
    const Layer layer(16);
    Eigen::VectorXd omega(3);
    omega << 1.0, 1.6, 1.9;
    PhononOptions o;
    const PhononPdos2D p = phonon_pdos(layer.grid(true), omega, o);
    const PhononDos2D d = phonon_dos(layer.grid(true), omega, o);
    for (Index w = 0; w < omega.size(); ++w)
        EXPECT_NEAR(p.pdos.col(w).sum(), d.dos.col(w).sum(),
                    1e-9 * (1.0 + d.dos.col(w).sum()));
    // a matrix that is not an involution, and one that does not commute
    Layer bad = layer;
    bad.M = {1.0, 0.0, 0.0, 1.0}; // the identity: no odd sector
    EXPECT_THROW(phonon_dos(bad.grid(true), omega, o), InvalidInput);
    bad.M = {0.0, 1.0, 1.0, 0.0}; // an involution, not the mirror
    EXPECT_THROW(phonon_dos(bad.grid(true), omega, o), InvalidInput);
    // sectors given directly must sort the bands within each sector
    PhononGrid2D g = layer.grid(false);
    g.sectors = {1};
    EXPECT_NO_THROW(phonon_dos(g, omega, o)); // one band per sector
    g.sectors = {2};
    EXPECT_THROW(phonon_dos(g, omega, o), InvalidInput);
}
