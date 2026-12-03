// Joint integration of a pair of bands that touch each other (e.g. the two
// transverse-acoustic branches of a cubic crystal, degenerate along whole
// symmetry lines), through the pair's effective 2x2 block instead of the two
// (non-smooth) bands. The article derives it.
//
// Input per cube: tricubic patches of the block's smooth components in the
// Pauli decomposition
//     H_eff = (S/2) 1 + (1/2) v . sigma,     W_(-/+) = (S -/+ |v|) / 2,
// i.e. S (the trace) and the three components of v. Everything follows from
// the characteristic polynomial
//     P(k, W) = det(W - H_eff) = W^2 - S W + (S^2 - |v|^2) / 4,
// which is smooth in k (|v|^2 is a sum of squares of smooth functions):
//     Re G_pair(W) = PV int Tr (W - H_eff)^-1 d^3k = PV int (2W - S) / P d^3k
//     g_pair(W)    = int delta(P) |dP/dW| d^3k      (both sheets)
//     N_pair(W)    = int #{sheets below W} d^3k
//
// Structure mirrors the single-band path (bernstein_bridge + quadrature):
// each cube is split into leaves on which some axis a is certified -- via
// the Bernstein sign of R_a = (d_a S)^2 - |d_a v|^2 > 0, which makes both
// sheets strictly monotone along a (|d_a |v|| <= |d_a v|), so each line
// along a meets each sheet at most once -- and on each leaf the integral
// along a is done in closed form from the roots of the degree-6 polynomial
// P restricted to a line, with the two transverse directions split exactly
// where P = 0 crosses the leaf's faces/edges. Leaves still uncertified at
// max_depth use the same closed-form line integrals on the same
// breakpoint-split transverse grid; they only lose the no-fold guarantee.
#pragma once

#include "rational_line.hpp"

#include <array>
#include <complex>
#include <vector>

namespace tres_serols
{

// Tricubic patches of one cube: S and v = (vx, vy, vz), 64 power-basis
// coefficients each (numpy (4,4,4) C layout, cube-local [0,1]^3).
struct PairPatch
{
    const double* S;
    const double* V[3];
};

struct PairLeaf
{
    std::array<double, 3> lo;
    std::array<double, 3> hi;
    int axis; // reduction axis (always set, see `certified`)
    bool
        certified; // false: best-effort axis on a leaf left at max_depth
};

std::vector<PairLeaf> build_pair_leaf_decomposition(
    const PairPatch& patch, int max_depth);

struct PairScanStats;

// Adds this cube's contributions (in cube-local volume units) to vol, regf,
// dos; with `stats`, also the work counters.
void pair_cube_scan(const PairPatch& patch,
                    const std::vector<PairLeaf>& leaves,
                    const std::vector<double>& W_query,
                    std::vector<double>& vol, std::vector<double>& regf,
                    std::vector<double>& dos,
                    PairScanStats* stats = nullptr,
                    bool want_re_g = true, bool far_rule = true);

// The cube's trilinear corner weights for projected quantities, with the
// phase of a supercell Green's function (theta[r] = 2 pi R / N per axis, as
// cube_scan_phase_corners in quadrature.hpp): for corner c, R and energy w,
// four moments m[k] = e^{-i theta.b_c} int phi_c e^{i theta.x} n_k K
// (cube-local volume), n_0 = W - S/2, n_j = v_j, K = delta(P) sgn(2W - S)
// (delta) or PV 1/P (pv), layout [((r * 8 + c) * 4 + k) n_e + w]. The
// corner's share of int Tr[A~ adj(W - H)] K is Tr[A~_c C_c] with
// C_c = m[0] 1 + (1/2) sum_j m[j] sigma_j; A~ = 1 gives the pair's g and
// Re G (2 m[0] summed over the corners).
void pair_cube_scan_phase_corners(
    const PairPatch& patch, const std::vector<PairLeaf>& leaves,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g = true,
    bool far_rule = true);

// A pair along a line t in [0, 1] whose trace S and Pauli vector v are
// cubics in t (coefficients of t^0 .. t^3), against the weight t^J (a ray
// from a point, in polar coordinates: J = D - 1), per energy W: int t^J
// #{sheets below W}, int t^J delta(P) |P_W| (the two sheets' g) and, with
// want_re_g, PV int t^J (2W - S) / P (Re Tr (W - H)^-1). The same line
// integral as the cubes' (J = 0). J = 1 and 2.
template<int J>
void pair_ray_sums(const double S[4], const double V[3][4],
                   const std::vector<double>& energies, bool want_re_g,
                   double* N, double* dos, double* re_g);

// The same pair's P = det(W - H) along the line (degree 6, P[0] the
// constant) and its poles on [0, 1], as the line integral finds them (the
// PV part prepared with want_pv).
struct PairRayPoles
{
    double P[7];
    rational::Poles<6> poles;
};
PairRayPoles pair_ray_poles(const double S[4], const double V[3][4],
                            double W, bool want_pv);

// Where a sheet of the same pair crosses W on [0, 1]: t, the weight
// |P_W| / |P'(t)| of delta(P) |P_W| there, and the sheet (+1 the upper,
// -1 the lower: the sign of 2W - S).
struct PairCrossing
{
    double t, weight;
    int sheet;
};
std::vector<PairCrossing> pair_ray_crossings(const double S[4],
                                             const double V[3][4],
                                             double W);

struct PairScanStats
{
    long long n_leaves = 0;
    long long n_uncertified = 0;
    double uncertified_volume =
        0.0; // summed over cubes, in cube-volume units
    // line integrals along the reduction axis, and those done by the
    // far-line rule (Gauss-Legendre with a rigorous error bound, no
    // roots)
    long long n_lines = 0;
    long long n_far_lines = 0;
    // (leaf, energy) pairs, and those with no transverse breakpoint (the
    // same Gauss nodes as for any energy outside the leaf's range)
    long long n_leaf_energies = 0;
    long long n_leaf_energies_without_breakpoints = 0;
};

// S_coeffs: flat (n_cubes*64); V_coeffs: flat (n_cubes*3*64), both C-contiguous
// (numpy shapes (Na,Nb,Nc,4,4,4) and (Na,Nb,Nc,3,4,4,4)). N_out, ReG_out, dos_out:
// caller-allocated n_W buffers, overwritten, in cube-local volume units
// (the caller applies the cube volume). cube_mask: optional flat (n_cubes); when given,
// only cubes with a nonzero entry are integrated.
// far_rule = false (here and in the other scans): no far-line rule, every
// line by its roots (for tests comparing the two).
void scan_pair_cubes(const double* S_coeffs, const double* V_coeffs,
                     long long n_cubes, const double* W_query, int n_W,
                     int max_depth, int num_threads, double* N_out,
                     double* ReG_out, double* dos_out,
                     PairScanStats* stats,
                     const unsigned char* cube_mask = nullptr,
                     bool want_re_g = true, bool far_rule = true);

// The same over a list of patches (any order; the outputs as above).
// want_re_g = false: the DOS path (N and g only; ReG_out left at 0), which
// skips the partial fractions, the far-line Gauss sums and every energy
// outside a leaf's sheets.
void scan_pair_patches(const std::vector<PairPatch>& patches,
                       const double* W_query, int n_W, int max_depth,
                       int num_threads, double* N_out, double* ReG_out,
                       double* dos_out, PairScanStats* stats,
                       bool want_re_g = true, bool far_rule = true);

// The pair's velocity-weighted DOS over a list of patches: per energy w,
//   tensor[q * n_W + w] = int (dW/dx_a)(dW/dx_b) delta(W - W_s)
// summed over both sheets s (cube-local coordinates and volume, summed over
// the patches), q = 0..5 for (a, b) = (0,0), (1,1), (2,2), (1,2), (0,2),
// (0,1), and dos_out[w] = int delta(W - W_s) from the same points. At a
// root of P on a line, the sheet's gradient is (grad S + sum_j v_j grad v_j
// / (2W - S)) / 2, from W_s = (S +- |v|) / 2 and 2W - S = +-|v|.
void scan_pair_velocity(const std::vector<PairPatch>& patches,
                        const double* W_query, int n_W, int max_depth,
                        int num_threads, double* tensor_out,
                        double* dos_out);

} // namespace tres_serols
