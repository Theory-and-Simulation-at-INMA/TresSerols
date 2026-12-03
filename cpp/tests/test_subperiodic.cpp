// The subperiodic helpers: on a model dispersion W(q) = sum_i (1 - cos(2 pi
// q . a_i)) in three dimensions (a_i a non-orthogonal cell, q Cartesian in
// units without 2 pi, as phonopy's), the reduced gradients of a section of
// the zone agree with finite differences along its reduced coordinates,
// and the nodes are laid out as the grids'.
#include "tres_serols/errors.hpp"
#include "tres_serols/subperiodic.hpp"
#include "tres_serols/tres_serols.h"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

using namespace tres_serols;
using boost::math::double_constants::pi;

namespace
{

Eigen::Matrix3d cell()
{
    Eigen::Matrix3d A; // lattice vectors as rows
    A << 1.0, 0.0, 0.0, 0.3, 1.1, 0.0, 0.2, -0.1, 0.9;
    return A;
}

Eigen::Matrix3d reciprocal()
{
    return cell()
        .inverse()
        .transpose(); // rows b_i, a_i . b_j = delta_ij
}

double W(const Eigen::Vector3d& q)
{
    const Eigen::Matrix3d A = cell();
    double s = 0.0;
    for (int i = 0; i < 3; ++i)
        s += 2.0 + i - std::cos(2.0 * pi * A.row(i).dot(q)) * (1.0 + i);
    return s;
}

Eigen::Vector3d grad_W(const Eigen::Vector3d& q)
{
    const Eigen::Matrix3d A = cell();
    Eigen::Vector3d g = Eigen::Vector3d::Zero();
    for (int i = 0; i < 3; ++i)
        g += (1.0 + i) * 2.0 * pi *
             std::sin(2.0 * pi * A.row(i).dot(q)) *
             A.row(i).transpose();
    return g;
}

} // namespace

TEST(Subperiodic, ReducedGradientsOfASection)
{
    const std::vector<std::array<int, 3>> G{{1, 1, 0}, {0, -1, 2}};
    const CartesianRows b = section_vectors(G, reciprocal());
    const std::vector<Index> shape{4, 3};
    const CartesianRows nodes =
        zone_section({0.1, 0.0, 0.25}, G, shape);
    ASSERT_EQ(nodes.rows(), 12);
    // node (i, j) = q0 + (i / 4) G_1 + (j / 3) G_2, row-major
    EXPECT_NEAR(nodes(1 * 3 + 2, 0), 0.1 + 0.25, 1e-15);
    EXPECT_NEAR(nodes(1 * 3 + 2, 1), 0.25 - 2.0 / 3.0, 1e-15);
    EXPECT_NEAR(nodes(1 * 3 + 2, 2), 0.25 + 4.0 / 3.0, 1e-15);
    const Eigen::Matrix3d B = reciprocal();
    Eigen::VectorXd omega(12);
    CartesianRows v(12, 3);
    for (Index k = 0; k < 12; ++k) {
        const Eigen::Vector3d q =
            B.transpose() * nodes.row(k).transpose();
        omega[k] = std::sqrt(W(q));
        v.row(k) = grad_W(q) / (2.0 * omega[k]); // d omega / dq
    }
    const Eigen::MatrixXd dW = reduced_gradients(omega, v, b);
    ASSERT_EQ(dW.rows(), 12);
    ASSERT_EQ(dW.cols(), 2);
    for (Index k = 0; k < 12; ++k) {
        const Eigen::Vector3d q =
            B.transpose() * nodes.row(k).transpose();
        for (int a = 0; a < 2; ++a) {
            const double h = 1e-6;
            const Eigen::Vector3d step = h * b.row(a).transpose();
            EXPECT_NEAR(dW(k, a),
                        (W(q + step) - W(q - step)) / (2.0 * h), 1e-6);
        }
    }
    // imaginary modes, W = -omega^2: the same gradient magnitude
    Eigen::VectorXd neg = -omega;
    EXPECT_TRUE(reduced_gradients(neg, v, b).isApprox(dW));
}

TEST(Subperiodic, VelocityMatricesAndCInterface)
{
    std::array<Eigen::MatrixXcd, 3> V;
    for (int c = 0; c < 3; ++c)
        V[c] = Eigen::MatrixXcd::Random(2, 2);
    CartesianRows b(1, 3);
    b << 0.5, -1.0, 2.0;
    const auto r = reduced_velocity_matrices(V, b);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_TRUE(r[0].isApprox(0.5 * V[0] - V[1] + 2.0 * V[2]));
    // the C interface: the same, row-major and interleaved
    std::vector<std::complex<double>> in(12), out(4);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                in[(c * 2 + i) * 2 + j] = V[c](i, j);
    ASSERT_EQ(tsrls_reduced_velocity_matrices(
                  1, 2, reinterpret_cast<const double*>(in.data()), 1,
                  b.data(), reinterpret_cast<double*>(out.data())),
              TSRLS_OK);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            EXPECT_NEAR(std::abs(out[i * 2 + j] - r[0](i, j)), 0.0,
                        1e-14);
    const double q0[3] = {0.0, 0.0, 0.0};
    const int G[3] = {0, 0, 1};
    const int64_t shape[1] = {4};
    double points[12];
    ASSERT_EQ(tsrls_zone_section(q0, 1, G, shape, points), TSRLS_OK);
    EXPECT_EQ(points[3 * 3 + 2], 0.75);
    const double omega[1] = {-2.0}, v[3] = {1.0, 0.0, 0.0};
    double dW[1];
    ASSERT_EQ(tsrls_reduced_gradients(1, omega, v, 1, b.data(), dW),
              TSRLS_OK);
    EXPECT_EQ(dW[0], 2.0);
}

TEST(Subperiodic, Errors)
{
    EXPECT_THROW(
        zone_section({0, 0, 0}, {{1, 0, 0}, {2, 0, 0}}, {4, 4}),
        InvalidInput);
    EXPECT_THROW(zone_section({0, 0, 0}, {{1, 0, 0}}, {0}),
                 InvalidInput);
    EXPECT_THROW(zone_section({0, 0, 0}, {{1, 0, 0}}, {4, 4}),
                 InvalidInput);
    CartesianRows b(1, 3);
    b << 1.0, 0.0, 0.0;
    Eigen::VectorXd omega(2);
    omega << 1.0, 2.0;
    EXPECT_THROW(reduced_gradients(omega, CartesianRows::Zero(3, 3), b),
                 InvalidInput);
    const int G[6] = {1, 0, 0, 1, 0, 0};
    const double q0[3] = {0, 0, 0};
    const int64_t shape[2] = {2, 2};
    double p[12];
    EXPECT_EQ(tsrls_zone_section(q0, 2, G, shape, p),
              TSRLS_INVALID_INPUT);
    EXPECT_EQ(tsrls_zone_section(q0, 4, G, shape, p),
              TSRLS_INVALID_INPUT);
}
