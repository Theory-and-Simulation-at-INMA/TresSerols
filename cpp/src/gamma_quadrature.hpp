// The three acoustic bands in the cubes that touch Gamma, integrated jointly
// through a polynomial model of their 3x3 block, in radial (pyramid)
// coordinates with the apex at Gamma. See docs/acoustic_gamma_block.md.
//
// Model: the Hermitian block H(x) as nine real components (order as in
// block3_quadrature.hpp), each a polynomial in the grid-index offsets
// x = (x, y, z) from Gamma of total degree <= degree (no constant or
// linear terms: all three acoustic bands vanish quadratically or faster).
// Along a ray x = rho v from Gamma, every component is a polynomial in rho,
// and P(rho, W) = det(W - H) has degree 3 * degree.
//
// Each cube touching Gamma (sign vector sigma: the cube lies in the octant
// sigma_i x_i >= 0) is split into three pyramids with apex at Gamma, one per
// far face x_a = sigma_a: rays v = sigma (x) (1, s, t) (a first, then the
// other two axes in order), (s, t) in [0, 1]^2, rho in [0, 1], Jacobian
// rho^2. Along a ray the integrals are exact (roots of P on log-spaced
// panels in rho, so that isosurfaces of any size are resolved); across rays
// Gauss-Legendre in (s, t), split at base-face edge crossings and interior
// turning points, with endpoint smoothing on cut intervals.
#pragma once

#include <array>
#include <complex>
#include <vector>

namespace tres_serols
{

struct GammaModel
{
    const double*
        coeffs; // (9, degree+1, degree+1, degree+1): [c][i][j][k] multiplies x^i y^j z^k
    int degree;
};

struct GammaScanStats
{
    long long n_rays = 0;
    // work and CPU time (summed over threads, seconds): the pyramids'
    // breakpoints, the rays' W-independent data, and per panel the roots
    // and the rest (partial fractions, g, N)
    long long n_panels = 0;
    double seconds_breakpoints = 0.0;
    double seconds_ray_setup = 0.0;
    double seconds_panel_roots = 0.0;
    double seconds_panel_rest = 0.0;
    // panels done by the far-panel rule (no roots) and their time
    long long n_far_panels = 0;
    double seconds_far_panels = 0.0;
};

// cube_signs: flat (n_cubes * 3) of +-1. Outputs: caller-allocated n_W
// buffers, overwritten, in grid-index volume units (one cube = 1; the caller
// multiplies by the cube's reduced volume). n_panels: number of log-spaced
// radial panels (the innermost covers [0, 2^-n_panels]). far_rule = false
// (here and in scan_gamma_moments): no far-panel rule, every panel by its
// roots (for tests comparing the two).
void scan_gamma_cubes(const GammaModel& model, const int* cube_signs,
                      int n_cubes, const double* W_query, int n_W,
                      int n_panels, int num_threads, double* N_out,
                      double* ReG_out, double* dos_out,
                      GammaScanStats* stats, bool want_re_g = true,
                      bool far_rule = true);

// The monomials u^beta of total degree <= degree, by degree, then
// lexicographically descending: (0,0,0), (1,0,0), (0,1,0), (0,0,1), (2,0,0),
// ...
std::vector<std::array<int, 3>> gamma_moment_monomials(int degree);

// Projected moments of the model over the same cubes, in the scan's
// coordinates u (one cube = [0, 1]^3 up to signs): for each phase theta_r,
// monomial beta (gamma_moment_monomials(degree), degree <= 12), entry e =
// 3 i + j and energy w,
//   M[((r n_mon + b) 9 + e) n_W + w]
//     = int u^beta e^{i theta_r . u} adj(W - H(u))_ij K d^3u,
// K = delta(P) sgn(P_W) (`delta`) or PV 1/P (`pv`; zero without
// want_re_g), P = det(W - H). With a polynomial A~(u) = sum_beta a_beta
// u^beta (3 x 3), int Tr[A~ (W - H)^-1] is sum_beta sum_ij (a_beta)_ij
// M[beta][ji]; beta = 0, theta = 0 and the trace give g and Re G of
// scan_gamma_cubes. Outputs are resized and overwritten; each thread
// keeps a copy of them, so callers split long energy lists into chunks.
void scan_gamma_moments(const GammaModel& model, const int* cube_signs,
                        int n_cubes, const double* W_query, int n_W,
                        int n_panels, int degree,
                        const std::vector<std::array<double, 3>>& theta,
                        int num_threads,
                        std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta,
                        GammaScanStats* stats = nullptr,
                        bool want_re_g = true, bool far_rule = true);

// The model's velocity-weighted DOS over the same cubes, from the same rays
// and radial panels as scan_gamma_cubes' g: per energy w,
//   tensor[q * n_W + w] = int (dW/dx_a)(dW/dx_b) delta(W - W_s)
// summed over the three sheets (the model's coordinates and volume, as
// scan_gamma_cubes), q = 0..5 for (a, b) = (0,0), (1,1), (2,2), (1,2), (0,2),
// (0,1), and dos_out[w] = int delta(W - W_s) (scan_gamma_cubes' g). At a
// root of P on a ray, the sheet's gradient is v^H (grad H) v for its
// eigenvector v (Hellmann-Feynman). W = 0 contributes nothing.
void scan_gamma_velocity(const GammaModel& model, const int* cube_signs,
                         int n_cubes, const double* W_query, int n_W,
                         int n_panels, int num_threads,
                         double* tensor_out, double* dos_out);

} // namespace tres_serols
