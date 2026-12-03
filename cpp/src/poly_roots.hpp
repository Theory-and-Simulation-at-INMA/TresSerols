// All complex roots of a real-coefficient univariate polynomial of modest
// degree (the characteristic polynomials of the pairs and blocks along a
// line, and the models at Gamma along a ray), via the Aberth-Ehrlich
// simultaneous iteration.
#pragma once

#include <complex>

namespace tres_serols
{

// Maximum degree poly_roots accepts.
constexpr int POLY_ROOTS_MAX_DEGREE = 32;

// Roots of a[0] + a[1] z + ... + a[degree] z^degree.
//
// Leading coefficients that are negligible relative to the largest one
// (|a_n| <= trim_tol * max|a_i|) are dropped first, so the returned count
// is the effective degree; roots that would have gone to infinity are
// simply absent. Writes that many roots to `roots` and returns the count
// (0 for a constant or identically-zero polynomial).
//
// If `n_initial` equals the effective degree, `roots` already holds that many
// initial guesses (e.g. the roots of a nearby polynomial) and the iteration
// starts from them instead of from a circle -- typically a few iterations
// instead of tens. Otherwise the guesses are ignored.
int poly_roots(const double* a, int degree, std::complex<double>* roots,
               double trim_tol = 1e-13, int n_initial = 0);

} // namespace tres_serols
