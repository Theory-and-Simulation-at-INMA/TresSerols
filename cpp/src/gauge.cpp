#include "tres_serols/gauge.hpp"

#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>

#include <cmath>
#include <vector>

using boost::math::double_constants::two_pi;

namespace tres_serols
{

namespace
{

void check_atoms(Index n, Index n_atoms, int dof_per_atom)
{
    if (dof_per_atom < 1 || n != n_atoms * dof_per_atom)
        throw InvalidInput(
            "the number of modes must be n_atoms * dof_per_atom");
}

} // namespace

void remove_position_phases(
    StridedView<std::complex<double>, 3> eigenvectors,
    StridedView<const double, 2> qpoints,
    StridedView<const double, 2> positions, int dof_per_atom)
{
    const Index nq = eigenvectors.shape(0), n = eigenvectors.shape(1);
    const Index n_atoms = positions.shape(0);
    check_atoms(n, n_atoms, dof_per_atom);
    if (qpoints.shape(0) != nq || qpoints.shape(1) != 3 ||
        positions.shape(1) != 3)
        throw InvalidInput(
            "qpoints must be (nq, 3) and positions (n_atoms, 3)");
    for (Index q = 0; q < nq; ++q)
        for (Index atom = 0; atom < n_atoms; ++atom) {
            double phase = 0.0;
            for (int a = 0; a < 3; ++a)
                phase += qpoints(q, a) * positions(atom, a);
            const std::complex<double> f =
                std::polar(1.0, two_pi * phase);
            for (int d = 0; d < dof_per_atom; ++d)
                for (Index c = 0; c < eigenvectors.shape(2); ++c)
                    eigenvectors(q, atom * dof_per_atom + d, c) *= f;
        }
}

void velocity_matrices_to_periodic_gauge(
    StridedView<std::complex<double>, 4> velocities,
    StridedView<const double, 2> W,
    StridedView<const std::complex<double>, 3> eigenvectors,
    StridedView<const double, 2> positions, int dof_per_atom)
{
    const Index nq = velocities.shape(0), n = velocities.shape(2);
    check_atoms(n, positions.shape(0), dof_per_atom);
    if (velocities.shape(1) != 3 || velocities.shape(3) != n ||
        W.shape(0) != nq || W.shape(1) != n ||
        eigenvectors.shape(0) != nq || eigenvectors.shape(1) != n ||
        eigenvectors.shape(2) != n)
        throw InvalidInput(
            "inconsistent shapes: velocities (nq, 3, n, n), W "
            "(nq, n), eigenvectors (nq, n, n)");
    const std::complex<double> i2pi(0.0, two_pi);
    std::vector<double> r(n);
    for (Index q = 0; q < nq; ++q)
        for (int a = 0; a < 3; ++a) {
            for (Index k = 0; k < n; ++k)
                r[k] = positions(k / dof_per_atom, a);
            for (Index m = 0; m < n; ++m)
                for (Index nn = 0; nn < n; ++nn) {
                    std::complex<double> uru = 0.0;
                    for (Index k = 0; k < n; ++k)
                        uru += std::conj(eigenvectors(q, k, m)) * r[k] *
                               eigenvectors(q, k, nn);
                    velocities(q, a, m, nn) +=
                        i2pi * (W(q, nn) - W(q, m)) * uru;
                }
        }
}

} // namespace tres_serols
