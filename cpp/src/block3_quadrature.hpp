// Joint integration of three bands through their effective 3x3 block (used
// for the three acoustic bands in the cubes around Gamma, where they all
// meet at W = 0 and neither the individual bands nor the TA pair's 2x2 block
// are smooth). The article derives it (the acoustic bands at Gamma).
//
// Input per cube: tricubic patches of the nine real components of the
// Hermitian block H (see Block3Patch). Everything follows from the
// characteristic polynomial and its W-derivatives,
//     P(k, W)  = det(W - H) = W^3 - c1 W^2 + c2 W - c3,
//     P_W      = 3 W^2 - 2 c1 W + c2,
// with c1 = Tr H, c2 = the sum of the principal 2x2 minors, c3 = det H --
// all polynomials in the block's (smooth) components:
//     Re G_block(W) = PV int Tr (W - H)^-1 d^3k = PV int P_W / P d^3k
//     g_block(W)    = int delta(P) |P_W| d^3k        (all three sheets)
//     N_block(W)    = int #{sheets below W} d^3k
// Along a line each component is a cubic, so P has degree 9 and P_W degree 6.
//
// Structure mirrors pair_quadrature: each cube is split into leaves on which
// some axis a is certified -- via Bernstein signs showing that d_a H is
// positive or negative definite throughout the leaf, which makes all three
// sheets strictly monotone along a (Hellmann-Feynman: d_a W_n = e_n^H (d_a H)
// e_n lies in the spectrum's range of d_a H) -- and on each leaf the integral
// along a is done in closed form from the roots of P restricted to a line,
// with the two transverse directions split exactly where P = 0 crosses the
// leaf's faces/edges. Leaves still uncertified at max_depth use the same
// closed-form line integrals; they only lose the no-fold guarantee.
#pragma once

#include "box_rule.hpp"

#include <array>
#include <complex>
#include <vector>

namespace tres_serols
{

// Number and order of the real components of a Hermitian 3x3 block:
//   0: H11   1: H22   2: H33
//   3: Re H12   4: Im H12   5: Re H13   6: Im H13   7: Re H23   8: Im H23
constexpr int BLOCK3_COMPONENTS = 9;

// Tricubic patches of one cube's nine components, 64 power-basis
// coefficients each (numpy (4,4,4) C layout, cube-local [0,1]^3).
struct Block3Patch
{
    const double* H[BLOCK3_COMPONENTS];
};

struct Block3Leaf
{
    std::array<double, 3> lo;
    std::array<double, 3> hi;
    int axis; // reduction axis (always set, see `certified`)
    bool
        certified; // false: best-margin axis on a leaf left at max_depth
};

std::vector<Block3Leaf> build_block3_leaf_decomposition(
    const Block3Patch& patch, int max_depth);

struct Block3ScanStats;

// Adds this cube's contributions (in cube-local volume units) to vol, regf,
// dos; with `stats`, also the far-line count.
void block3_cube_scan(const Block3Patch& patch,
                      const std::vector<Block3Leaf>& leaves,
                      const std::vector<double>& W_query,
                      std::vector<double>& vol,
                      std::vector<double>& regf,
                      std::vector<double>& dos,
                      Block3ScanStats* stats = nullptr,
                      bool want_re_g = true, bool far_rule = true);

// The cube's trilinear corner weights for projected quantities, with the
// phase of a supercell Green's function (as pair_cube_scan_phase_corners):
// for corner c, R and energy w, the nine moments C_c[ij] = e^{-i
// theta.b_c} int phi_c e^{i theta.x} adj(W - H)_ij K (cube-local volume;
// K = delta(P) sgn(P_W) or PV 1/P), layout [((r * 8 + c) * 9 + 3 i + j)
// n_e + w]; the corner's share of int Tr[A~ adj(W - H)] K is
// sum_ij A~_ij C_c[ji], and A~ = 1 (the trace) gives g and Re G.
void block3_cube_scan_phase_corners(
    const Block3Patch& patch, const std::vector<Block3Leaf>& leaves,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g = true,
    bool far_rule = true);

struct Block3ScanStats
{
    long long n_leaves = 0;
    long long n_uncertified = 0;
    double uncertified_volume =
        0.0; // summed over cubes, in cube-volume units
    long long n_far_lines = 0; // lines done by the far-line rule
};

// H_coeffs: flat (n_cubes*9*64), C-contiguous (numpy shape (n_cubes,9,4,4,4)):
// only the cubes to integrate, in any order. N_out, ReG_out, dos_out:
// caller-allocated n_W buffers, overwritten, in cube-local volume units (the
// caller applies h^3).
void scan_block3_cubes(const double* H_coeffs, int n_cubes,
                       const double* W_query, int n_W, int max_depth,
                       int num_threads, double* N_out, double* ReG_out,
                       double* dos_out, Block3ScanStats* stats,
                       bool want_re_g = true, bool far_rule = true);

// The same over a list of patches. want_re_g = false: the DOS path (N and g
// only; ReG_out left at 0). far_rule = false: no far-line rule, every
// line by its roots (tests).
// The Green's path's energies at which the whole cube is within a tensor
// Gauss rule's rigorous bound (box_rule.hpp; Bauer-Fike from the centre
// matrix of the components' Bernstein ranges): N (0, or 3 above the three
// sheets) into vol and Re G = int Tr (W - H)^-1 into regf, g = 0, in
// cube-local volume. The other energies' indices go to `near`, for the
// leaves (block3_cube_scan).
void block3_far_energies(const Block3Patch& patch,
                         const std::vector<double>& W_query,
                         std::vector<double>& vol,
                         std::vector<double>& regf,
                         std::vector<std::size_t>& near,
                         int max_rule = box::MAX_RULE);

// The far part of block3_cube_phase_corners: the energies at which the
// whole cube is within the rule's bound and the rule's estimated cost
// (box::contraction_cost) is below max_cost get their pv moments (delta
// is 0); the others' indices go to `near`.
void block3_far_phase_corners(
    const Block3Patch& patch, const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta, double max_cost,
    std::vector<std::complex<double>>& pv,
    std::vector<std::size_t>& near);

// block3_cube_scan_phase_corners of the cube's leaves to max_depth (built
// only if needed), except, with want_re_g, at the energies far from the
// cube's sheets by a tensor Gauss rule's rigorous bound (as
// block3_far_energies, with the corner and phase factors): there delta is
// 0 and the pv moments of adj(W - H)_ij / P come from one contraction
// over the rule's nodes. Layout as block3_cube_scan_phase_corners'.
void block3_cube_phase_corners(
    const Block3Patch& patch, int max_depth,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g);

void scan_block3_patches(const std::vector<Block3Patch>& patches,
                         const double* W_query, int n_W, int max_depth,
                         int num_threads, double* N_out,
                         double* ReG_out, double* dos_out,
                         Block3ScanStats* stats, bool want_re_g = true,
                         bool far_rule = true);

// The block's velocity-weighted DOS over a list of patches, as
// scan_pair_velocity: tensor[q * n_W + w] (six components) and dos_out[w],
// summed over the three sheets. At a root of P on a line, the sheet's
// gradient is v^H (grad H) v for its eigenvector v (Hellmann-Feynman).
void scan_block3_velocity(const std::vector<Block3Patch>& patches,
                          const double* W_query, int n_W, int max_depth,
                          int num_threads, double* tensor_out,
                          double* dos_out);

} // namespace tres_serols
