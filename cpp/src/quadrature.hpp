// Per-leaf semi-analytic integration. For each certified leaf: a 2D
// Gauss-Legendre quadrature over the two transverse coordinates, both
// split at their own W-dependent boundary crossings (see
// leaf_contribution_exact in quadrature.cpp), with the cubic's roots in
// closed form along the certified axis at each node. The same roots give,
// in one pass, the volume below W (N), Re G's partial fractions, and
// g(W) as 1/|dW/d(axis)| at each root (the surface-integral form of
// delta(W - W(k))).
//
// Leaves with no certified axis (axis == -1, only the residual box right at
// a true critical point) fall back to a dense-sample estimate.
#pragma once

#include <array>
#include <complex>
#include <functional>
#include <vector>

#include "bernstein_bridge.hpp"
#include "box_rule.hpp"

namespace tres_serols
{

// coeffs: the same 64 power-basis coefficients (numpy (4,4,4) C layout)
// used to build the leaf decomposition.

// Sample points per axis of the dense-sample fallback of uncertified leaves
// (axis == -1).
constexpr int FALLBACK_SAMPLES = 24;

// A rigorous enclosure of a patch's values on its cube (the range of its
// Bernstein coefficients), widened by a margin, (hi - lo) /
// FALLBACK_SAMPLES^3 or 1e-9, beyond any reach of the fallback's g (zero
// outside the values it samples; for a constant band, a box 1e-9 wide
// around its value). On the DOS path an energy outside [lo - margin, hi +
// margin] gets nothing from the cube but N, which is 0 below the range
// and 1 (the whole cube) above it, so cubes that no energy reaches can
// skip the leaf decomposition without changing any result.
struct PatchRange
{
    double lo, hi, margin;
};
PatchRange patch_range(const double coeffs[64]);

// Sorts the Green's-function path's energies W_query for one cube into
// far and near ones, and integrates the far ones over the whole cube.
//
// An energy W is far when it lies outside the patch's Bernstein range
// [lo, hi] (bounds of its values on the cube) and box_far_rule finds a
// tensor Gauss rule for the cube whose error is below 1e-15 of the
// integral. For each far W = W_query[w], in cube-local volume (the
// cube's is 1):
// - vol[w] += N, the volume where the band lies below W: 0 if W < lo,
//   1 if W > hi;
// - regf[w] += Re G, by that rule;
// - g is 0 there, so nothing is added to it.
// `near` is cleared and receives the indices of the other energies, which
// the caller integrates over the cube's leaves (cube_scan).
void cube_far_energies(const double coeffs[64],
                       const std::vector<double>& W_query,
                       std::vector<double>& vol,
                       std::vector<double>& regf,
                       std::vector<std::size_t>& near);

// The cube's N, Re G and g at the energies W_query, integrated over its
// leaves and added to vol, regf and dos, in cube-local volume.
// want_re_g = false: the DOS path (N and g only), which skips Re G (the
// partial fractions, the far-line Gauss sums) and every energy outside a
// leaf's band range. far_rule = false: no far-line rule (every line by its
// roots; for tests comparing the two).
void cube_scan(const double coeffs[64], const std::vector<Leaf>& leaves,
               const std::vector<double>& W_query,
               std::vector<double>& vol, std::vector<double>& regf,
               std::vector<double>& dos, bool want_re_g = true,
               bool far_rule = true);

// The cube's trilinear corner weights, for integrals weighted by a
// quantity interpolated trilinearly from the cube's 8 corners: for corner
// c = 4 b0 + 2 b1 + b2 (b_a: 0 at the low face along axis a, 1 at the
// high face), with phi_c(x) = prod_a (b_a ? x_a : 1 - x_a),
//   delta[c n_e + w] += int_cube phi_c delta(W_w - E) dx,
//   pv[c n_e + w]    += PV int_cube phi_c / (W_w - E) dx
// (cube-local volume; pv only with want_re_g). Summed over the corners
// they are the cube's g and Re G from cube_scan.
void cube_scan_corners(const double coeffs[64],
                       const std::vector<Leaf>& leaves,
                       const std::vector<double>& W_query,
                       std::vector<double>& pv,
                       std::vector<double>& delta,
                       bool want_re_g = true, bool far_rule = true);

// The quadrature points of delta(W_w - E) on the leaves, for integrands
// other than the trilinear corner functions: emit(w, x, weight) for each
// point x (cube-local coordinates) on the isosurface E = W_w, such that
//   int_cube f(x) delta(W_w - E(x)) dx = sum weight f(x)
// for smooth f (on the certified leaves, the roots along the lines of the
// transverse Gauss rules; on the fallback leaves, the samples whose share
// of its density reaches W). With the corner functions as f they reproduce the delta part
// of cube_scan_corners.
using PointCallback = std::function<void(
    std::size_t w, const std::array<double, 3>& x, double weight)>;
void cube_scan_points(const double coeffs[64],
                      const std::vector<Leaf>& leaves,
                      const std::vector<double>& W_query,
                      const PointCallback& emit);

// The corner weights with the phase of a supercell Green's function: for
// each R (theta[r] = 2 pi R / N per axis, R in lattice vectors),
//   w_c(R) = e^{-i theta.b_c} int_cube phi_c(x) e^{i theta.x} (...) dx,
// so that multiplying by the node's phase e^{2 pi i q_m.R} gives the cube's
// share of int phi_c e^{2 pi i q.R} (...). Layout [(r * 8 + c) n_e + w];
// theta = 0 reproduces cube_scan_corners.
void cube_scan_phase_corners(
    const double coeffs[64], const std::vector<Leaf>& leaves,
    const std::vector<double>& W_query,
    const std::vector<std::array<double, 3>>& theta,
    std::vector<std::complex<double>>& pv,
    std::vector<std::complex<double>>& delta, bool want_re_g = true,
    bool far_rule = true);

// cube_scan_phase_corners of the cube's leaves to max_depth. With
// want_re_g, energy by energy: an energy at which the far rule of boxes
// (a tensor Gauss rule with the far lines' error bound) applies to the
// whole cube, and costs less than the leaves, takes that rule instead.
// In both, the energies outside a fallback leaf's range use the far rule
// on the leaf where it is within tolerance, instead of the leaf's samples.
void cube_phase_corners(const double coeffs[64], int max_depth,
                        const std::vector<double>& W_query,
                        const std::vector<std::array<double, 3>>& theta,
                        std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta,
                        bool want_re_g = true);
// The same with the scan's phase tables built once (box::PhaseTables of
// theta), for callers scanning many cubes.
void cube_phase_corners(const double coeffs[64], int max_depth,
                        const std::vector<double>& W_query,
                        const box::PhaseTables& tables,
                        std::vector<std::complex<double>>& pv,
                        std::vector<std::complex<double>>& delta,
                        bool want_re_g = true);

} // namespace tres_serols
