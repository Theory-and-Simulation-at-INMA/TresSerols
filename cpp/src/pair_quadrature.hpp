// Joint integration of a *pair* of bands that touch each other (e.g. the two
// transverse-acoustic branches of a cubic crystal, degenerate along whole
// symmetry lines), through the pair's effective 2x2 block instead of the two
// (non-smooth) bands. The article derives it (touching pairs).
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
// the Bernstein sign of R_a = (d_a S)^2 - |d_a v|^2 > 0, which makes BOTH
// sheets strictly monotone along a (|d_a |v|| <= |d_a v|), so each line
// along a meets each sheet at most once -- and on each leaf the integral
// along a is done in closed form from the roots of the degree-6 polynomial
// P restricted to a line, with the two transverse directions split exactly
// where P = 0 crosses the leaf's faces/edges. Leaves still uncertified at
// max_depth use the same closed-form line integrals on the same
// breakpoint-split transverse grid; they only lose the no-fold guarantee.
#pragma once

#include "box_rule.hpp"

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
// dos; with `stats`, also the work and time counters.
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

// The Green's path's energies at which the whole cube is within a tensor
// Gauss rule's rigorous bound (box_rule.hpp; Bauer-Fike from the centre
// matrix S/2 + v.sigma/2 of the components' Bernstein ranges): N (0, or 2
// above both sheets) into vol and Re G = int Tr (W - H)^-1 into regf, g =
// 0, in cube-local volume, with rules up to max_rule (an index of
// line::GAUSS_RULE_SIZES; larger ones cost more than the leaves'' far
// lines, box::max_rule_for_lines). The other energies' indices go to
// `near`, for the leaves (pair_cube_scan).
void pair_far_energies(const PairPatch& patch,
                       const std::vector<double>& W_query,
                       std::vector<double>& vol,
                       std::vector<double>& regf,
                       std::vector<std::size_t>& near,
                       int max_rule = box::MAX_RULE);

// The far part of pair_cube_phase_corners: the energies at which the whole
// cube is within the rule's bound and the rule's estimated cost
// (box::contraction_cost) is below max_cost get their pv moments (delta
// is 0); the others' indices go to `near`.
void pair_far_phase_corners(
    const PairPatch& patch, const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta, double max_cost,
    std::vector<std::complex<double>>& pv,
    std::vector<std::size_t>& near);

// pair_cube_scan_phase_corners of the cube's leaves to max_depth (built
// only if needed), except, with want_re_g, at the energies far from the
// cube's sheets by a tensor Gauss rule's rigorous bound (as
// pair_far_energies, with the corner and phase factors): there delta is 0
// and the pv moments of n_k / P come from one contraction over the rule's
// nodes. Layout as pair_cube_scan_phase_corners'.
void pair_cube_phase_corners(
    const PairPatch& patch, int max_depth,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g);

// S_coeffs: flat (n_cubes*64); V_coeffs: flat (n_cubes*3*64), both C-contiguous
// (numpy shapes (Na,Nb,Nc,4,4,4) and (Na,Nb,Nc,3,4,4,4)). N_out, ReG_out, dos_out:
// caller-allocated n_W buffers, overwritten, in cube-local volume units
// (the caller applies the cube volume). cube_mask: optional flat (n_cubes); when given,
// only cubes with a nonzero entry are integrated (see selective_scan.hpp).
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
