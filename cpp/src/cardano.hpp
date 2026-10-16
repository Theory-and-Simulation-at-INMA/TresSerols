// Analytic (Cardano) cubic root solver, complex-valued throughout;
// validated against numpy.roots to ~1e-8 on random cubics.
#pragma once

#include <array>
#include <complex>

namespace tres_serols
{

// Roots of a3*z^3 + a2*z^2 + a1*z + a0 = 0.
std::array<std::complex<double>, 3> cardano_roots(double a3, double a2,
                                                  double a1, double a0);

} // namespace tres_serols
