#include "tres_serols/subperiodic.hpp"

#include "tres_serols/errors.hpp"

#include <Eigen/Dense>
#include <fmt/format.h>

#include <cmath>

namespace tres_serols
{

namespace
{

void check_vectors(const Eigen::Ref<const CartesianRows>& b)
{
    if (b.rows() < 1 || b.rows() > 3)
        throw InvalidInput(fmt::format(
            "b must have 1 to 3 reciprocal vectors (rows), not {}",
            b.rows()));
    if (!b.allFinite())
        throw InvalidInput("b must be finite");
}

} // namespace

Eigen::MatrixXd reduced_gradients(
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const Eigen::Ref<const CartesianRows>& v,
    const Eigen::Ref<const CartesianRows>& b)
{
    check_vectors(b);
    if (v.rows() != omega.size())
        throw InvalidInput(fmt::format(
            "the velocities must have shape ({}, 3), not ({}, 3)",
            omega.size(), v.rows()));
    if (!omega.allFinite() || !v.allFinite())
        throw InvalidInput("omega and the velocities must be finite");
    Eigen::MatrixXd out(omega.size(), b.rows());
    for (Index k = 0; k < omega.size(); ++k)
        for (Index a = 0; a < b.rows(); ++a)
            out(k, a) =
                2.0 * std::abs(omega[k]) * v.row(k).dot(b.row(a));
    return out;
}

std::vector<Eigen::MatrixXcd> reduced_velocity_matrices(
    const std::array<Eigen::MatrixXcd, 3>& cartesian,
    const Eigen::Ref<const CartesianRows>& b)
{
    check_vectors(b);
    const Index n = cartesian[0].rows();
    for (const Eigen::MatrixXcd& m : cartesian)
        if (m.rows() != n || m.cols() != n)
            throw InvalidInput("the three velocity matrices must be "
                               "square, of one size");
    std::vector<Eigen::MatrixXcd> out;
    for (Index a = 0; a < b.rows(); ++a)
        out.push_back(b(a, 0) * cartesian[0] + b(a, 1) * cartesian[1] +
                      b(a, 2) * cartesian[2]);
    return out;
}

CartesianRows zone_section(const std::array<double, 3>& q0,
                           const std::vector<std::array<int, 3>>& G,
                           const std::vector<Index>& shape)
{
    const Index d = Index(G.size());
    if (d < 1 || d > 3 || Index(shape.size()) != d)
        throw InvalidInput(
            "a section needs 1 to 3 vectors G and as many "
            "grid sizes");
    for (Index s : shape)
        if (s < 1)
            throw InvalidInput(
                "the section's grid sizes must be positive");
    for (double x : q0)
        if (!std::isfinite(x))
            throw InvalidInput("q0 must be finite");
    Eigen::MatrixXd M(3, d);
    for (Index a = 0; a < d; ++a)
        for (int i = 0; i < 3; ++i)
            M(i, a) = G[a][i];
    if (Eigen::FullPivLU<Eigen::MatrixXd>(M).rank() < d)
        throw InvalidInput(
            "the section's vectors G must be linearly independent");
    Index total = 1;
    for (Index s : shape)
        total *= s;
    CartesianRows out(total, 3);
    for (Index k = 0; k < total; ++k) {
        // row-major: the last index fastest
        Index rest = k;
        Eigen::Vector3d q(q0[0], q0[1], q0[2]);
        for (Index a = d - 1; a >= 0; --a) {
            const Index i = rest % shape[a];
            rest /= shape[a];
            q += (double(i) / double(shape[a])) * M.col(a);
        }
        out.row(k) = q.transpose();
    }
    return out;
}

CartesianRows section_vectors(
    const std::vector<std::array<int, 3>>& G,
    const Eigen::Ref<const Eigen::Matrix3d>& B)
{
    if (G.empty() || G.size() > 3)
        throw InvalidInput("a section needs 1 to 3 vectors G");
    if (!B.allFinite())
        throw InvalidInput("B must be finite");
    CartesianRows out(Index(G.size()), 3);
    for (std::size_t a = 0; a < G.size(); ++a)
        out.row(Index(a)) = G[a][0] * B.row(0) + G[a][1] * B.row(1) +
                            G[a][2] * B.row(2);
    return out;
}

} // namespace tres_serols
