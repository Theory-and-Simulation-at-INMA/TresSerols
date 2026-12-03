// A simple cubic test crystal shared by the phonon tests.
#pragma once

#include "tres_serols/phonons.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace tres_serols::test_fixtures
{

// A simple cubic crystal (one atom, unit mass) with central springs to its
// first and second neighbors, k = 1/d^2: three bands, the two transverse
// ones degenerate along Gamma-X (an extended contact), all three meeting at
// Gamma. Data on the Gamma-centered N^3 grid, row-major.
struct SimpleCubic
{
    Index N;
    std::vector<double> W, grad; // (3, N, N, N), (3, N, N, N, 3)
    std::vector<std::complex<double>> U,
        V; // (N, N, N, 3, 3), (N, N, N, 3, 3, 3)

    explicit SimpleCubic(Index n) : N(n)
    {
        using boost::math::double_constants::pi;
        std::vector<Eigen::Vector3d> bonds;
        for (int a = -1; a <= 1; ++a)
            for (int b = -1; b <= 1; ++b)
                for (int c = -1; c <= 1; ++c) {
                    const Eigen::Vector3d L(a, b, c);
                    if (L.norm() > 0.5 && L.norm() < 1.5)
                        bonds.push_back(L);
                }
        const Index nodes = N * N * N;
        W.resize(3 * nodes);
        grad.resize(9 * nodes);
        U.resize(9 * nodes);
        V.resize(27 * nodes);
        for (Index p = 0; p < nodes; ++p) {
            const Eigen::Vector3d q(double(p / (N * N)) / N,
                                    double((p / N) % N) / N,
                                    double(p % N) / N);
            Eigen::Matrix3d D = Eigen::Matrix3d::Zero();
            Eigen::Matrix3d dD[3] = {D, D, D};
            for (const auto& L : bonds) {
                const double d2 = L.squaredNorm();
                const Eigen::Matrix3d K = L * L.transpose() / (d2 * d2);
                const double phase = 2 * pi * q.dot(L);
                D += K * (1 - std::cos(phase));
                for (int a = 0; a < 3; ++a)
                    dD[a] += K * 2 * pi * L(a) * std::sin(phase);
            }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(D);
            const Eigen::Matrix3d& E = es.eigenvectors();
            for (int n = 0; n < 3; ++n) {
                W[n * nodes + p] = es.eigenvalues()(n);
                for (int r = 0; r < 3; ++r)
                    U[9 * p + 3 * r + n] = E(r, n);
            }
            for (int a = 0; a < 3; ++a) {
                const Eigen::Matrix3d Va = E.transpose() * dD[a] * E;
                for (int m = 0; m < 3; ++m) {
                    for (int n = 0; n < 3; ++n)
                        V[27 * p + 9 * a + 3 * m + n] = Va(m, n);
                    grad[3 * (m * nodes + p) + a] = Va(m, m);
                }
            }
        }
    }

    BandGrid bands() const
    {
        return BandGrid(StridedView<const double, 4>::row_major(
                            W.data(), {3, N, N, N}),
                        StridedView<const double, 5>::row_major(
                            grad.data(), {3, N, N, N, 3}));
    }

    PhononGrid grid(bool with_vectors = true) const
    {
        PhononGrid g{bands(), std::nullopt, std::nullopt, {}};
        if (with_vectors) {
            g.eigenvectors =
                StridedView<const std::complex<double>, 5>::row_major(
                    U.data(), {N, N, N, 3, 3});
            g.velocities =
                StridedView<const std::complex<double>, 6>::row_major(
                    V.data(), {N, N, N, 3, 3, 3});
        }
        return g;
    }

    Eigen::VectorXd energies(Index n) const
    {
        const double top = *std::max_element(W.begin(), W.end());
        return Eigen::VectorXd::LinSpaced(n, -0.05, 1.05 * top);
    }

    // frequencies (W = omega^2) up to the same top
    Eigen::VectorXd omegas(Index n) const
    {
        const double top = *std::max_element(W.begin(), W.end());
        return Eigen::VectorXd::LinSpaced(n, 0.0,
                                          std::sqrt(1.05 * top));
    }
};

} // namespace tres_serols::test_fixtures
