#include "cardano.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tres_serols
{

std::array<std::complex<double>, 3> cardano_roots(double a3, double a2,
                                                  double a1, double a0)
{
    const std::complex<double> b =
        std::complex<double>(a2) / std::complex<double>(a3);
    const std::complex<double> c =
        std::complex<double>(a1) / std::complex<double>(a3);
    const std::complex<double> d =
        std::complex<double>(a0) / std::complex<double>(a3);

    const std::complex<double> p = c - b * b / 3.0;
    const std::complex<double> q =
        2.0 * b * b * b / 27.0 - b * c / 3.0 + d;

    std::complex<double> disc = std::sqrt(
        q / 2.0 * (q / 2.0) + p / 3.0 * (p / 3.0) * (p / 3.0));
    // the sign that adds magnitudes (|u3| >= |q| / 2): with the other one,
    // -q/2 + disc cancels to rounding noise when |p| is small, and so do
    // all three roots (u3 and v = -p / (3 u) give the same roots with
    // either sign)
    if (std::real(std::conj(q) * disc) > 0.0)
        disc = -disc;
    std::complex<double> u3 = -q / 2.0 + disc;
    if (std::abs(u3) < std::numeric_limits<double>::min())
        u3 = std::complex<double>(std::numeric_limits<double>::min());
    std::complex<double> u = std::pow(u3, 1.0 / 3.0);
    if (std::abs(u) < 1e-12)
        u = std::complex<double>(1e-12);
    const std::complex<double> v = -p / (3.0 * u);

    static const std::complex<double> omega(-0.5, std::sqrt(3.0) / 2.0);
    static const std::complex<double> omega2 = std::conj(omega);

    const std::complex<double> t1 = u + v;
    const std::complex<double> t2 = omega * u + omega2 * v;
    const std::complex<double> t3 = omega2 * u + omega * v;

    const std::complex<double> shift = b / 3.0;
    std::array<std::complex<double>, 3> z{t1 - shift, t2 - shift,
                                          t3 - shift};
    // A root much smaller than the others comes out of t - b/3 with its
    // digits lost to the cancellation (a badly scaled cubic, whose roots
    // differ in size by orders of magnitude; their sum is -b, so the
    // largest is of the size of b). Vieta's product z_1 z_2 z_3 = -a0/a3
    // gives it from the two larger ones, which lose nothing.
    int k = 0;
    for (int i = 1; i < 3; ++i)
        if (std::abs(z[i]) < std::abs(z[k]))
            k = i;
    const std::complex<double>&zi = z[(k + 1) % 3],
          &zj = z[(k + 2) % 3];
    if (std::abs(z[k]) < 1e-2 * std::min(std::abs(zi), std::abs(zj)))
        z[k] = -d / (zi * zj);
    return z;
}

} // namespace tres_serols
