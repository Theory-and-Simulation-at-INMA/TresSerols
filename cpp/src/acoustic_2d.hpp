// The joint model of the acoustic bands near Gamma in two dimensions, for
// the window of the phonon paths (phonons_2d.cpp). Two forms:
//
// - the block: with the eigenvectors, the K x K effective dynamical matrix
//   H(x) of the acoustic bands in a frame aligned with the acoustic
//   subspace at Gamma (the node's acoustic eigenvectors U_ac rotated by the
//   polar factor S of U_ac^H F_Gamma), H = S^H diag(W) S, fitted as a
//   matrix polynomial in the reduced offsets x = u / u_max (degrees 2 ...
//   D) to its values and gradients (from the velocity matrices, or the
//   diagonal Hellmann-Feynman conditions <b|dH|b> = dW_b without them);
// - the invariants: without them, the symmetric functions e_k of the
//   acoustic eigenvalues (the coefficients of det(W - H)), each an even
//   polynomial in x fitted to the values and gradients of the bands.
//
// Along a ray x = sigma d, P = det(W - H(sigma d)) is a polynomial in
// sigma, and P_W = dP/dW = Tr adj(W - H), so that the acoustic bands' N, g
// and Re G (as one channel: the bands are not polynomial one by one) come
// from P's roots exactly; with the block, the projected quantities from
// Tr[A adj(W - H)] / P, A the projected operator in the aligned frame
// (smooth through Gamma, so interpolated by a polynomial).
#pragma once

#include "patch_2d.hpp"
#include "phase_moments.hpp"
#include "tres_serols/phonons_2d.hpp"

#include <Eigen/Core>

#include <array>
#include <set>
#include <string>
#include <vector>

namespace tres_serols::acoustic2d
{

// x1^p x2^q
struct Term
{
    int p, q;
};

struct Model
{
    enum class Kind
    {
        invariants,
        block
    } kind = Kind::invariants;
    std::vector<Index> bands; // the acoustic bands, 0 ... K - 1
    Index g0 = 0, g1 = 0, radius = 0;
    std::array<double, 2> u_max{0.0, 0.0};
    // invariants: per k = 1 ... K, the terms and coefficients of e_k
    std::vector<std::vector<Term>> e_terms;
    std::vector<std::vector<double>> e_coef;
    // block: the terms and, per term, a K x K Hermitian coefficient
    std::vector<Term> h_terms;
    std::vector<Eigen::MatrixXcd> h_coef;
    // the relative RMS misfit of the fitted values
    double misfit = 0.0;
    // the highest degree of P in sigma along a ray
    int degree = 0;

    Index K() const
    {
        return Index(bands.size());
    }
};

// Fits. `flexural`: the bands whose q^2 term vanishes (the invariants'
// lowest degrees rise; the block's degree-2 coefficients annihilate the
// flexural polarizations at Gamma). The block's frames are the nodes'
// eigenvectors closest to Gamma's, and its misfit is the Frobenius norm
// of the entries' (each off-diagonal entry counted twice), so that the
// model turns with Gamma's eigenvectors, any basis of the degenerate
// acoustic subspace there.
Model fit_invariants(const BandGrid2D& bands,
                     const std::vector<Index>& acoustic, Index g0,
                     Index g1, Index radius,
                     const std::set<Index>& flexural,
                     bool discriminant = true);
Model fit_block(const PhononGrid2D& grid,
                const std::vector<Index>& acoustic, Index g0, Index g1,
                Index radius, const std::set<Index>& flexural);

// The acoustic eigenvalues at x (ascending; for the invariants, the real
// parts of the characteristic polynomial's roots, and `complex` set if
// some are not real).
std::vector<double> eigenvalues(const Model& mo, double x1, double x2,
                                bool* complex = nullptr);

// Along the ray x = sigma d: P(sigma) = det(W - H) and P_W (ascending, in
// sigma), and with want_adj the entries adj(W - H)_ij (row-major, K x K,
// complex).
struct RayPolys
{
    std::vector<double> P, PW;
    std::vector<phase_moments::CPoly> adj;
};
RayPolys ray_polys(const Model& mo, double d1, double d2, double W,
                   bool want_adj);

// P on the side of the window (side 0: x = (1, t), side 1: x = (t, 1)), as
// a polynomial in t.
std::vector<double> side_poly(const Model& mo, int side, double W);

// The window's N, g and PV int d^2u Tr (W - H)^-1 (over the whole window,
// d^2u = u_max1 u_max2 d^2x); W = 0 gives re = -infinity.
struct Sums
{
    double n = 0.0, g = 0.0, re = 0.0;
    // with want_velocity: int (dW/du_a)(dW/du_b) delta(W - W_s) over the
    // window and the bands, (00, 11, 01), u the reduced coordinates
    double t[3] = {0.0, 0.0, 0.0};
};
// (with want_velocity, at the points of g the bands' gradients, -grad_x P /
// P_W from the invariants of det(W - H))
Sums integrals(const Model& mo, double W, bool want_re_g,
               bool want_velocity = false);

// The intervals in t on which `integrals` evaluates its rule on a side
// (cut where the isocontour meets the side, refined as for N, g and Re
// G, with the isocontour's turning points beyond the cuts for
// patch_2d::transverse_rule): the projected paths' weights use the same.
std::vector<patch_2d::Interval> intervals(const Model& mo, int side,
                                          double W, bool want_re_g);

// Checks before a joint model of K <= 3 acoustic bands: consecutive and
// in one sector (for the block, the lowest of their sector); isolated in
// the window (the bands next to them in their sector, below and above,
// apart from them at every node but Gamma); and, for the block, every
// node's acoustic subspace close enough to Gamma's for an aligned frame.
// Returns "" if usable, otherwise why not.
std::string usable(const PhononGrid2D& grid,
                   const std::vector<Index>& acoustic, Index g0,
                   Index g1, Index radius, bool block);

// The block's aligned frame at node (g0 + di, g1 + dj): S (K x K unitary)
// with F = U_ac S.
Eigen::MatrixXcd frame(const PhononGrid2D& grid, const Model& mo,
                       Index di, Index dj);

} // namespace tres_serols::acoustic2d
