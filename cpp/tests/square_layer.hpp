// A square test layer shared by the two-dimensional three-phonon tests.
#pragma once

#include "tres_serols/phonons_2d.hpp"

#include <boost/math/constants/constants.hpp>
#include <Eigen/Eigenvalues>

#include <cmath>
#include <complex>
#include <vector>

namespace tres_serols::test_fixtures
{

// A square layer (one atom, unit mass, normal to z): in-plane central
// springs to the first (k = 1) and second (k = 1/2) neighbors, which make
// anisotropic TA and LA branches, linear at Gamma; and a flexural branch
// W = kappa s^2, s = 4 - 2 cos 2 pi u1 - 2 cos 2 pi u2 (~ q^4 at Gamma),
// odd under the horizontal mirror diag(1, 1, -1), which crosses the
// in-plane branches away from Gamma (kappa = 0.3). Data on the
// Gamma-centered N x N grid, row-major.
struct SquareLayer
{
    Index N;
    std::vector<double> W, grad; // (3, N, N), (3, N, N, 2)
    // (N, N, 3, 3), (N, N, 2, 3, 3)
    std::vector<std::complex<double>> U, V;
    double mirror[9] = {1, 0, 0, 0, 1, 0, 0, 0, -1};

    explicit SquareLayer(Index n, double kappa = 0.3) : N(n)
    {
        using boost::math::double_constants::pi;
        const Index nodes = N * N;
        W.resize(3 * nodes);
        grad.resize(6 * nodes);
        U.resize(9 * nodes);
        V.resize(18 * nodes);
        struct Bond
        {
            double l0, l1, k;
        };
        const Bond bonds[4] = {
            {1, 0, 1.0}, {0, 1, 1.0}, {1, 1, 0.5}, {1, -1, 0.5}};
        for (Index p = 0; p < nodes; ++p) {
            const double u[2] = {double(p / N) / N, double(p % N) / N};
            Eigen::Matrix3d D = Eigen::Matrix3d::Zero();
            Eigen::Matrix3d dD[2] = {D, D};
            for (const Bond& b : bonds) {
                const double d2 = b.l0 * b.l0 + b.l1 * b.l1;
                Eigen::Matrix3d K = Eigen::Matrix3d::Zero();
                K(0, 0) = b.l0 * b.l0 / d2;
                K(0, 1) = K(1, 0) = b.l0 * b.l1 / d2;
                K(1, 1) = b.l1 * b.l1 / d2;
                K *= 2.0 * b.k; // the bond and its opposite
                const double phase =
                    2 * pi * (u[0] * b.l0 + u[1] * b.l1);
                D += K * (1 - std::cos(phase));
                dD[0] += K * 2 * pi * b.l0 * std::sin(phase);
                dD[1] += K * 2 * pi * b.l1 * std::sin(phase);
            }
            const double s = 4 - 2 * std::cos(2 * pi * u[0]) -
                             2 * std::cos(2 * pi * u[1]);
            D(2, 2) = kappa * s * s;
            for (int a = 0; a < 2; ++a)
                dD[a](2, 2) =
                    kappa * 2 * s * 4 * pi * std::sin(2 * pi * u[a]);
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(D);
            const Eigen::Matrix3d& E = es.eigenvectors();
            for (int m = 0; m < 3; ++m) {
                W[m * nodes + p] = es.eigenvalues()(m);
                for (int r = 0; r < 3; ++r)
                    U[9 * p + 3 * r + m] = E(r, m);
            }
            for (int a = 0; a < 2; ++a) {
                const Eigen::Matrix3d Va = E.transpose() * dD[a] * E;
                for (int m = 0; m < 3; ++m) {
                    for (int c = 0; c < 3; ++c)
                        V[18 * p + 9 * a + 3 * m + c] = Va(m, c);
                    grad[2 * (m * nodes + p) + a] = Va(m, m);
                }
            }
        }
    }

    PhononGrid2D grid(bool with_mirror = false) const
    {
        PhononGrid2D g{
            BandGrid2D(StridedView<const double, 3>::row_major(
                           W.data(), {3, N, N}),
                       StridedView<const double, 4>::row_major(
                           grad.data(), {3, N, N, 2})),
            StridedView<const std::complex<double>, 4>::row_major(
                U.data(), {N, N, 3, 3}),
            StridedView<const std::complex<double>, 5>::row_major(
                V.data(), {N, N, 2, 3, 3}),
            {0.0, 0.0}};
        if (with_mirror)
            g.mirror =
                StridedView<const double, 2>::row_major(mirror, {3, 3});
        return g;
    }
};

} // namespace tres_serols::test_fixtures
