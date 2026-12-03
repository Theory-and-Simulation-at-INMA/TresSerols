// Certified (not sampling-based) safe-axis selection for the height-function
// dimension reduction, via the Bernstein basis range-enclosure property --
// see the guide's "How it works" page (docs/guide/how_it_works.md) and
// Saye's (2022) paper for the derivation.
//
// Built on the Bernstein-basis primitives of bernstein.hpp (de Casteljau
// sub-box restriction and the exact Bernstein-basis derivative, as in
// algoim). The "prefer the axis with the largest margin" tie-break policy
// and the octant-bisection recursion with a max_depth are TresSerols'
// own.
#pragma once

#include <array>
#include <vector>

namespace tres_serols
{

struct Leaf
{
    std::array<double, 3> lo;
    std::array<double, 3> hi;
    int axis; // 0, 1, or 2; -1 means "no certified axis" (dense-sample fallback)

    // The transverse plane (axis >= 0 only; used by quadrature.cpp's
    // leaf_contribution_exact): Wtilde_lo/Wtilde_hi, the patch's values
    // on the leaf's two faces across `axis` (A0 + A1 lo_k + ... and A0 +
    // A1 hi_k + ...), as (4,4) power-basis coefficients in the two
    // transverse coordinates (oa, ob), in that order; and which of them
    // is the inner axis when the plane is split at its breakpoints (0:
    // oa, 1: ob; chosen for conditioning by pick_transverse_axis).
    int transverse_inner_local_axis = 0;
    std::array<double, 16> wtilde_lo_coeffs{};
    std::array<double, 16> wtilde_hi_coeffs{};
};

// coeffs: 64 power-basis coefficients c_ijk for the tricubic patch on
// [0,1]^3, flattened C-contiguous as coeffs[i*16 + j*4 + k] (i.e. exactly
// numpy's default (4,4,4) layout, as band_patches returns it).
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
                       double margin_tol = 0.0) const;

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
