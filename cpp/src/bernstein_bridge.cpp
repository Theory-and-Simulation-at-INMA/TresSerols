#include "bernstein_bridge.hpp"

#include "bernstein.hpp"

namespace tres_serols
{

namespace
{

constexpr int STRIDE[3] = {
    16, 4, 1}; // matches numpy's default C layout for (4,4,4)

// Power-basis -> Bernstein-basis conversion matrix, degree 3 on [0,1]:
// b = M @ a, b_j = sum_i C(j,i)/C(3,i) a_i (exact rational values).
constexpr double BERNSTEIN_M[4][4] = {
    {1.0, 0.0, 0.0, 0.0},
    {1.0, 1.0 / 3.0, 0.0, 0.0},
    {1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0},
    {1.0, 1.0, 1.0, 1.0},
};

// Apply a 4x4 linear map along one axis of a (4,4,4) coefficient tensor
// stored flat with strides STRIDE (i.e. c[i,j,k] == data[i*16+j*4+k]).
void apply_axis_matrix(std::array<double, 64>& c, int axis,
                       const double M[4][4])
{
    const int s = STRIDE[axis];
    int other[2];
    int oi = 0;
    for (int a = 0; a < 3; ++a)
        if (a != axis)
            other[oi++] = a;

    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 4; ++q) {
            int idx[3] = {0, 0, 0};
            idx[other[0]] = p;
            idx[other[1]] = q;
            const int base = idx[0] * STRIDE[0] + idx[1] * STRIDE[1] +
                             idx[2] * STRIDE[2];

            double old[4];
            for (int t = 0; t < 4; ++t)
                old[t] = c[base + t * s];
            for (int j = 0; j < 4; ++j) {
                double sum = 0.0;
                for (int i = 0; i < 4; ++i)
                    sum += M[j][i] * old[i];
                c[base + j * s] = sum;
            }
        }
    }
}

std::array<double, 64> to_bernstein(const double coeffs[64])
{
    std::array<double, 64> t;
    std::copy(coeffs, coeffs + 64, t.begin());
    for (int axis = 0; axis < 3; ++axis)
        apply_axis_matrix(t, axis, BERNSTEIN_M);
    return t;
}

// --- 2D counterpart, used to certify the transverse ("clip boundary")
// behavior of a leaf's Wtilde_lo/Wtilde_hi -- see the README's "How it
// works" section for why this exists. No sub-box restriction here (unlike
// the 3D case): the transverse certification always covers the leaf's
// *whole* transverse extent in one shot; leaves where it fails just keep
// the plain fixed-grid transverse quadrature (quadrature.cpp's fallback).

constexpr int STRIDE2[2] = {4, 1}; // matches (4,4) row-major layout

void apply_axis_matrix_2d(std::array<double, 16>& c, int axis,
                          const double M[4][4])
{
    const int s = STRIDE2[axis];
    const int other = 1 - axis;
    for (int p = 0; p < 4; ++p) {
        int idx[2] = {0, 0};
        idx[other] = p;
        const int base = idx[0] * STRIDE2[0] + idx[1] * STRIDE2[1];

        double old[4];
        for (int t = 0; t < 4; ++t)
            old[t] = c[base + t * s];
        for (int j = 0; j < 4; ++j) {
            double sum = 0.0;
            for (int i = 0; i < 4; ++i)
                sum += M[j][i] * old[i];
            c[base + j * s] = sum;
        }
    }
}

std::array<double, 16> to_bernstein_2d(const double coeffs[16])
{
    std::array<double, 16> t;
    std::copy(coeffs, coeffs + 16, t.begin());
    apply_axis_matrix_2d(t, 0, BERNSTEIN_M);
    apply_axis_matrix_2d(t, 1, BERNSTEIN_M);
    return t;
}

// Certifies whether a (4,4) Bernstein-basis tensor is monotonic along
// `axis` (0 or 1) over the whole [0,1]^2 box; `margin` is the certified
// derivative-sign margin (only meaningful when this returns true).
bool axis_certifies_2d(const std::array<double, 16>& bern, int axis,
                       double& margin)
{
    const auto [dlo, dhi] = bernstein::derivative_range<2>(bern, axis);
    if (dlo > 0.0 || dhi < 0.0) {
        margin = std::min(std::abs(dlo), std::abs(dhi));
        return true;
    }
    margin = 0.0;
    return false;
}

// Picks which transverse axis (0 or 1) to treat as "inner" for the exact
// breakpoint-splitting scheme in quadrature.cpp. This is a *preference*,
// not a gate: quadrature.cpp's Cardano-based root-finding along whichever
// axis is picked here already finds every real crossing of wtilde_lo/hi
// (up to 3, not assuming monotonicity), so correctness does not depend on
// this choice being certified -- only its numerical conditioning does.
// Prefer an axis certified monotonic for *both* wtilde_lo and wtilde_hi
// (largest combined margin) when one exists; an uncertified axis is a
// common, expected case (nothing about the 3D safe-axis certification
// implies wtilde_lo/hi are themselves transverse-monotonic -- these are
// independent properties), so default to axis 0 rather than falling back
// to a cruder scheme.
int pick_transverse_axis(const double wtilde_lo[16],
                         const double wtilde_hi[16])
{
    const auto bern_lo = to_bernstein_2d(wtilde_lo);
    const auto bern_hi = to_bernstein_2d(wtilde_hi);
    int best_axis = 0;
    double best_margin =
        -1.0; // any certified (positive) margin beats the uncertified default
    for (int axis = 0; axis < 2; ++axis) {
        double m_lo, m_hi;
        const bool ok = axis_certifies_2d(bern_lo, axis, m_lo) &&
                        axis_certifies_2d(bern_hi, axis, m_hi);
        const double margin = ok ? std::min(m_lo, m_hi) : -1.0;
        if (margin > best_margin) {
            best_margin = margin;
            best_axis = axis;
        }
    }
    return best_axis;
}

void other_axes(int axis, int& oa, int& ob)
{
    if (axis == 0) {
        oa = 1;
        ob = 2;
    }
    else if (axis == 1) {
        oa = 0;
        ob = 2;
    }
    else {
        oa = 0;
        ob = 1;
    }
}

// Fills leaf.transverse_* from the original (4,4,4) power-basis tensor `c`
// and the leaf's already-determined safe axis/box. Wtilde_lo/Wtilde_hi's
// (4,4) coefficient tensors, in the (oa,ob) transverse power order, are a
// fixed linear combination of the corresponding (4,4) slices of `c` --
// exact, no approximation, and W_query-independent (computed once here,
// consumed for every W_query in quadrature.cpp).
void compute_transverse_data(const double c[64], Leaf& leaf)
{
    int oa, ob;
    other_axes(leaf.axis, oa, ob);
    const double lo_k = leaf.lo[leaf.axis], hi_k = leaf.hi[leaf.axis];
    const double lo_k2 = lo_k * lo_k, lo_k3 = lo_k2 * lo_k;
    const double hi_k2 = hi_k * hi_k, hi_k3 = hi_k2 * hi_k;

    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 4; ++q) {
            int idx[3];
            idx[oa] = p;
            idx[ob] = q;
            idx[leaf.axis] = 0;
            const double a0 = c[idx[0] * 16 + idx[1] * 4 + idx[2]];
            idx[leaf.axis] = 1;
            const double a1 = c[idx[0] * 16 + idx[1] * 4 + idx[2]];
            idx[leaf.axis] = 2;
            const double a2 = c[idx[0] * 16 + idx[1] * 4 + idx[2]];
            idx[leaf.axis] = 3;
            const double a3 = c[idx[0] * 16 + idx[1] * 4 + idx[2]];

            leaf.wtilde_lo_coeffs[p * 4 + q] =
                a0 + a1 * lo_k + a2 * lo_k2 + a3 * lo_k3;
            leaf.wtilde_hi_coeffs[p * 4 + q] =
                a0 + a1 * hi_k + a2 * hi_k2 + a3 * hi_k3;
        }
    }

    leaf.transverse_inner_local_axis = pick_transverse_axis(
        leaf.wtilde_lo_coeffs.data(), leaf.wtilde_hi_coeffs.data());
}

} // namespace

BernsteinPatch::BernsteinPatch(const double coeffs[64])
    : bernstein_(to_bernstein(coeffs))
{
}

int BernsteinPatch::find_safe_axis(const double lo[3],
                                   const double hi[3],
                                   double margin_tol,
                                   double* relative_margin) const
{
    const auto sub = bernstein::restrict_to_box<3>(
        bernstein_, {lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]});

    int best_axis = -1;
    double best_margin = margin_tol;
    for (int axis = 0; axis < 3; ++axis) {
        const auto [dlo, dhi] =
            bernstein::derivative_range<3>(sub, axis);
        if (dlo > 0.0 || dhi < 0.0) {
            const double margin =
                std::min(std::abs(dlo), std::abs(dhi));
            if (margin > best_margin) {
                best_margin = margin;
                best_axis = axis;
                if (relative_margin)
                    *relative_margin =
                        margin / std::max(std::abs(dlo), std::abs(dhi));
            }
        }
    }
    return best_axis;
}

namespace
{

void recurse(const double coeffs[64], const BernsteinPatch& patch,
             std::array<double, 3> lo, std::array<double, 3> hi,
             int depth, int max_depth, std::vector<Leaf>& out)
{
    double margin = 1.0;
    int axis = patch.find_safe_axis(lo.data(), hi.data(), 0.0, &margin);
    if (axis >= 0) {
        Leaf leaf{lo, hi, axis};
        leaf.margin = margin;
        compute_transverse_data(coeffs, leaf);
        out.push_back(leaf);
        return;
    }
    if (depth >= max_depth) {
        out.push_back(Leaf{lo, hi, -1});
        return;
    }
    std::array<double, 3> mid;
    for (int d = 0; d < 3; ++d)
        mid[d] = 0.5 * (lo[d] + hi[d]);

    for (int ox = 0; ox < 2; ++ox)
        for (int oy = 0; oy < 2; ++oy)
            for (int oz = 0; oz < 2; ++oz) {
                const int o[3] = {ox, oy, oz};
                std::array<double, 3> sub_lo, sub_hi;
                for (int d = 0; d < 3; ++d) {
                    sub_lo[d] = o[d] == 0 ? lo[d] : mid[d];
                    sub_hi[d] = o[d] == 0 ? mid[d] : hi[d];
                }
                recurse(coeffs, patch, sub_lo, sub_hi, depth + 1,
                        max_depth, out);
            }
}

} // namespace

std::vector<Leaf> build_leaf_decomposition(const double coeffs[64],
                                           int max_depth)
{
    BernsteinPatch patch(coeffs);
    std::vector<Leaf> leaves;
    recurse(coeffs, patch, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, 0,
            max_depth, leaves);
    return leaves;
}

} // namespace tres_serols
