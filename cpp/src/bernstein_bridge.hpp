// Certified (not sampling-based) safe-axis selection for the height-function
// dimension reduction, via the Bernstein basis range-enclosure property --
// see the TresSerols README's "How it works" section and the cited Saye (2022)
// paper for the derivation.
//
// Built on the Bernstein-basis primitives of bernstein.hpp (de Casteljau
// sub-box restriction and the exact Bernstein-basis derivative, as in
// algoim). The "prefer the axis with the largest margin" tie-break policy
// and the octant-bisection recursion with a max_depth are TresSerols'
// own.
#pragma once

#include <array>
#include <optional>
#include <vector>

namespace tres_serols
{

struct Leaf
{
    std::array<double, 3> lo;
    std::array<double, 3> hi;
    int axis; // 0, 1, or 2; -1 means "no certified axis" (dense-sample fallback)

    // Precomputed transverse-plane data (only meaningful when axis >= 0; see
    // quadrature.cpp's leaf_contribution_certified and the README's "How it
    // works" for why this exists): Wtilde_lo/Wtilde_hi -- the safe-axis
    // boundary values A0+A1*lo_k+.. and A0+A1*hi_k+.., as explicit (4,4)
    // power-basis coefficient tensors in the leaf's two transverse
    // coordinates (oa,ob), in that (oa,ob) power order -- plus which of
    // (oa,ob) is preferred as the "inner" axis for exact breakpoint
    // splitting there (0 means oa, 1 means ob; see
    // bernstein_bridge.cpp's pick_transverse_axis for how this is chosen --
    // it's a numerical-conditioning preference, not a correctness gate).
    int transverse_inner_local_axis = 0;
    std::array<double, 16> wtilde_lo_coeffs{};
    std::array<double, 16> wtilde_hi_coeffs{};
    // The certification's margin: the smallest |dE/d(axis)| on the leaf over
    // the largest (Bernstein bounds). A small one means a critical point
    // just outside the leaf, whose square root its transverse integrands
    // feel near the leaf's own edges.
    double margin = 1.0;
};

// coeffs: 64 power-basis coefficients c_ijk for the tricubic patch on
// [0,1]^3, flattened C-contiguous as coeffs[i*16 + j*4 + k] (i.e. exactly
// numpy's default (4,4,4) layout, as produced by patches.py).
//
// Converts once to the Bernstein basis (a fixed, exact 4x4x4 tensor-product
// change of basis).
class BernsteinPatch
{
public:
    explicit BernsteinPatch(const double coeffs[64]);

    // Certify a reduction axis for the sub-box [lo,hi]^3 (absolute
    // coordinates in the patch's [0,1]^3), preferring the largest margin;
    // -1 if no axis qualifies.
    int find_safe_axis(const double lo[3], const double hi[3],
                       double margin_tol = 0.0,
                       double* relative_margin = nullptr) const;

private:
    std::array<double, 64>
        bernstein_; // Bernstein-basis coefficients, same (4,4,4) layout

    friend std::vector<Leaf> build_leaf_decomposition(
        const double coeffs[64], int max_depth);
};

// Recursively certify a safe axis for the full [0,1]^3 patch, bisecting into
// octants (and recursing) wherever no axis can be certified, down to
// max_depth levels; any leaf still uncertified at that depth gets axis=-1
// (handled by a dense-sample fallback in quadrature.cpp -- this only ever
// happens in the immediate neighborhood of a true critical point of W).
std::vector<Leaf> build_leaf_decomposition(const double coeffs[64],
                                           int max_depth = 2);

} // namespace tres_serols
