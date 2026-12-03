// The acoustic bands at Gamma (derived in the article): locating the
// Gamma node, the checks that the acoustic bands vanish there and are
// isolated from the others around it, the region of cubes, and the
// polynomial model of the acoustic 3x3 block fitted to the nodes within
// BOX steps of Gamma (the C1 stencil of the cubes that touch it), integrated
// in radial coordinates over the model's box.
#pragma once

#include "blocks.hpp"
#include "gamma_quadrature.hpp"
#include "tres_serols/degeneracy.hpp"

#include <Eigen/Core>

#include <array>
#include <complex>
#include <vector>

namespace tres_serols::gamma
{

// nodes read around Gamma: the C1 stencil of the cubes that touch it
constexpr int BOX = 2;
// the acoustic bands are the three lowest
constexpr Index FIRST_BAND = 0;

// The node at Gamma of a grid whose node (i, j, k) sits at
// (i/Na, j/Nb, k/Nc) + offset; throws InvalidInput if Gamma is not a node.
std::array<Index, 3> gamma_node(const GridShape& shape,
                                const std::array<double, 3>& offset);

// Cubes within `radius` cubes of Gamma (radius 0: the cubes containing it).
GridMask gamma_region(const GridShape& shape,
                      const std::array<double, 3>& offset, int radius);

// The (2 BOX)^3 cubes inside |x|_inf <= BOX around the Gamma node.
GridMask box_cubes(const GridShape& shape,
                   const std::array<Index, 3>& node);

struct IsolationReport
{
    int radius;
    double min_gap; // band 3 - band 2 over the nodes (NaN with 3 bands)
    double min_overlap;
    double min_frame_overlap;
};

// Checks that the acoustic bands are isolated from the others near Gamma:
// at the nodes within `radius` of Gamma, a finite gap to band 3, a
// continuous acoustic subspace between adjacent nodes (overlap >=
// min_overlap), and, within BOX, an acoustic subspace close enough to the
// one at Gamma for a common frame (>= min_frame_overlap). Throws
// GammaIsolationError otherwise.
IsolationReport check_isolation(const blocks::BlockInput& in,
                                const std::array<Index, 3>& node,
                                int radius, double min_overlap = 0.5,
                                double min_frame_overlap = 0.1);

// H(x) = sum_{2 <= i+j+k <= degree} a_ijk x^i y^j z^k in grid-index offsets
// x from Gamma, in the frame of the acoustic eigenvectors at Gamma.
struct Model
{
    int degree;
    std::vector<double> coeffs; // (9, D+1, D+1, D+1), row-major
    std::array<Index, 3> node;
    double
        residual; // relative RMS misfit of the values at the fitted nodes
};

// Fit to the block's values (weight 1/|x|^2) and gradients (weight 1/|x|)
// at the nodes within BOX of Gamma, by minimum-norm least squares. `in`
// needs the velocity matrices, and the acoustic bands already 0 at Gamma.
Model fit_model(const blocks::BlockInput& in,
                const std::array<Index, 3>& node, int degree = 8);

// N, g and Re G of the three acoustic bands from the model over the box
// |x|_inf <= extent (the 8 cubes touching Gamma for extent 1, the model's
// 64 for extent BOX), scaled by the cube volume and the prefactor.
struct ModelIntegral
{
    Eigen::VectorXd N, dos, re_g;
    long long n_rays;
    GammaScanStats stats; // work and time of the radial scan
};
ModelIntegral integrate_model(
    const Model& model, const GridShape& shape,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    double volume_prefactor = 1.0, int extent = BOX, int n_panels = 24,
    int num_threads = 0, bool want_re_g = true);

// The model's velocity-weighted DOS over its box (scan_gamma_velocity), in
// the grid's index units and normalized as integrate_model: tensor[q] (six
// components, as BandVelocityDos) and dos, each per energy.
struct ModelVelocity
{
    std::vector<Eigen::VectorXd> tensor;
    Eigen::VectorXd dos;
};
ModelVelocity integrate_model_velocity(
    const Model& model, const GridShape& shape,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    double volume_prefactor = 1.0, int extent = BOX, int n_panels = 24,
    int num_threads = 0);

// Per-node weights of projected quantities over the model's box |x|_inf <=
// extent. A projected quantity's numerator is Tr[A~ adj(W - H)] with A~ =
// F^H A F, F the acoustic frame closest to the one at Gamma (the model's);
// A~ is fitted over the box's nodes by a polynomial of total degree <=
// degree (the fit operator L: least squares anchored at Gamma, so that the
// constant is Gamma's own value; anchored_fit.hpp), so that
//   int e^{i theta.x} Tr[A~(x) (W - H(x))^-1] (K) = sum_m sum_ij
//   (A~_m)_ij Wt_m[ji],   Wt_m = sum_beta L(beta, m) M_beta,
// M_beta the model's moments of x^beta (scan_gamma_moments). theta per R:
// the phase per grid step, 2 pi R_a / N_a (the node phase at Gamma is 1).
// Scaled as integrate_model (cube volume and prefactor).
struct ModelNodeWeights
{
    std::vector<std::array<int, 3>>
        nodes; // offsets from Gamma, C order
    // [((r * n_nodes + m) * 9 + 3 i + j) * n_W + w]; pv empty without
    // want_re_g
    std::vector<std::complex<double>> delta, pv;
};

// The box's nodes (offsets -extent .. extent, C order) and the fit
// operator L (n_monomials x n_nodes, monomials gamma_moment_monomials;
// anchored at Gamma, the box's center).
std::vector<std::array<int, 3>> box_nodes(int extent);
Eigen::MatrixXd box_fit_operator(int extent, int degree);

ModelNodeWeights model_node_weights(
    const Model& model, const GridShape& shape,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const std::vector<std::array<double, 3>>& theta, int degree = 4,
    double volume_prefactor = 1.0, int extent = BOX, int n_panels = 24,
    int num_threads = 0, bool want_re_g = true);

} // namespace tres_serols::gamma
