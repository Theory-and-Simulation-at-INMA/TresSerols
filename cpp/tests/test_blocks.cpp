#include "blocks.hpp"
#include "tres_serols/gauge.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/QR>
#include <gtest/gtest.h>

#include <cmath>
#include <random>

using namespace tres_serols;
using namespace tres_serols::blocks;
using boost::math::double_constants::pi;

namespace
{

template<int M>
Vectors<M> random_orthonormal(Index n, std::mt19937& rng)
{
    std::normal_distribution<double> g;
    Eigen::MatrixXcd A(n, n);
    for (Index r = 0; r < n; ++r)
        for (Index c = 0; c < n; ++c)
            A(r, c) = std::complex<double>(g(rng), g(rng));
    const Eigen::MatrixXcd Q =
        Eigen::HouseholderQR<Eigen::MatrixXcd>(A).householderQ();
    return Q.leftCols(M);
}

template<int M> Small<M> random_unitary(std::mt19937& rng)
{
    return random_orthonormal<M>(M, rng);
}

} // namespace

TEST(Blocks, FrameIsIndependentOfHowTheSubspaceIsSplit)
{
    std::mt19937 rng(3);
    const Vectors<3> U = random_orthonormal<3>(6, rng);
    const Vectors<3> T = random_orthonormal<3>(6, rng);
    const Values<3> lam(1.0, 1.0,
                        1.0); // degenerate: any split is valid
    const Frame<3> a = closest_frame<3>(U, lam, T);
    const Frame<3> b =
        closest_frame<3>(U * random_unitary<3>(rng), lam, T);
    EXPECT_LT((a.F - b.F).norm(), 1e-12);
    // the frame is orthonormal and spans the same subspace as U
    EXPECT_LT((a.F.adjoint() * a.F - Small<3>::Identity()).norm(),
              1e-12);
    EXPECT_LT((U * U.adjoint() * a.F - a.F).norm(), 1e-12);
    // with T in the subspace, the closest frame is T itself
    const Vectors<3> T_in = U * random_unitary<3>(rng);
    EXPECT_LT((closest_frame<3>(U, lam, T_in).F - T_in).norm(), 1e-12);
}

TEST(Blocks, PauliComponentsOfAPair)
{
    Small<2> H;
    H << std::complex<double>(3.0, 0.0),
        std::complex<double>(0.5, -0.25),
        std::complex<double>(0.5, 0.25), std::complex<double>(1.0, 0.0);
    const auto v = components<2>(H);
    EXPECT_DOUBLE_EQ(v(0), 1.0); // 2 Re H12
    EXPECT_DOUBLE_EQ(v(1), 0.5); // -2 Im H12
    EXPECT_DOUBLE_EQ(v(2), 2.0); // H11 - H22
}

TEST(Gauge, PhasesAndVelocityShift)
{
    // one atom at r = (0.25, 0, 0.5), 3 modes, 2 q-points
    std::vector<std::complex<double>> U(2 * 3 * 3, 0.0);
    for (int q = 0; q < 2; ++q)
        for (int d = 0; d < 3; ++d)
            U[q * 9 + d * 3 + d] = 1.0;
    const double q[6] = {0.1, 0.2, 0.3, 0.5, 0.0, 0.25};
    const double r[3] = {0.25, 0.0, 0.5};
    remove_position_phases(
        StridedView<std::complex<double>, 3>::row_major(U.data(),
                                                        {2, 3, 3}),
        StridedView<const double, 2>::row_major(q, {2, 3}),
        StridedView<const double, 2>::row_major(r, {1, 3}));
    for (int k = 0; k < 2; ++k) {
        const double phase =
            2 * pi * (q[3 * k] * r[0] + q[3 * k + 2] * r[2]);
        EXPECT_NEAR(std::abs(U[k * 9] - std::polar(1.0, phase)), 0.0,
                    1e-14);
    }
    // two atoms: V' - V = 2 pi i (W_n - W_m) (U^H R U)_mn is anti-Hermitian
    // for real W; with U = 1 it is diagonal in the atoms, so zero between
    // modes of the same atom
    const Index n = 6;
    std::vector<std::complex<double>> Uv(n * n, 0.0), V(3 * n * n, 0.0);
    for (Index d = 0; d < n; ++d)
        Uv[d * n + d] = 1.0;
    const double W[6] = {1, 2, 3, 4, 5, 6};
    const double pos[6] = {0.0, 0.0, 0.0, 0.5, 0.5, 0.5};
    velocity_matrices_to_periodic_gauge(
        StridedView<std::complex<double>, 4>::row_major(V.data(),
                                                        {1, 3, n, n}),
        StridedView<const double, 2>::row_major(W, {1, n}),
        StridedView<const std::complex<double>, 3>::row_major(
            Uv.data(), {1, n, n}),
        StridedView<const double, 2>::row_major(pos, {2, 3}));
    for (Index m = 0; m < n; ++m)
        for (Index k = 0; k < n; ++k)
            EXPECT_NEAR(
                std::abs(V[m * n + k] + std::conj(V[k * n + m])), 0.0,
                1e-14);
    // diagonal of U^H R U: 0 for atom 0, 0.5 for atom 1; off-diagonal zero
    EXPECT_NEAR(std::abs(V[4 * n + 3]), 0.0, 1e-14);
}
