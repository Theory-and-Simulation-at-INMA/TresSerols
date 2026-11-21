#include "cardano.hpp"

#include <cmath>
#include <limits>

namespace tres_serols
{

std::array<std::complex<double>, 3> cardano_roots(double a3, double a2,
                                                  double a1, double a0)
{
    using C = std::complex<double>;

    const C b = C(a2) / C(a3);
    const C c = C(a1) / C(a3);
    const C d = C(a0) / C(a3);

    const C p = c - b * b / 3.0;
    const C q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d;

    C disc = std::sqrt(q / 2.0 * (q / 2.0) +
                       p / 3.0 * (p / 3.0) * (p / 3.0));
    // the sign that adds magnitudes (|u3| >= |q| / 2): with the other one,
    // -q/2 + disc cancels to rounding noise when |p| is small, and so do
    // all three roots (u3 and v = -p / (3 u) give the same roots with
    // either sign)
    if (std::real(std::conj(q) * disc) > 0.0)
        disc = -disc;
    C u3 = -q / 2.0 + disc;
    if (std::abs(u3) < std::numeric_limits<double>::min())
        u3 = C(std::numeric_limits<double>::min());
    C u = std::pow(u3, 1.0 / 3.0);
    if (std::abs(u) < 1e-12)
        u = C(1e-12);
    const C v = -p / (3.0 * u);

    static const C omega(-0.5, std::sqrt(3.0) / 2.0);
    static const C omega2 = std::conj(omega);

    const C t1 = u + v;
    const C t2 = omega * u + omega2 * v;
    const C t3 = omega2 * u + omega * v;

    const C shift = b / 3.0;
    return {t1 - shift, t2 - shift, t3 - shift};
}

} // namespace tres_serols
