// Bands non-analytic at Gamma: their limit there depends on the direction
// (in polar crystals, through the non-analytic correction of whatever
// scheme the data come from), and in two dimensions so can their slope.
// From the grid data alone, band by band, in three, two and one
// dimensions.
//
// Near Gamma such a band is smooth in polar coordinates: along each ray
// from Gamma it is smooth in the distance, with a limit (and a slope) at
// Gamma that depends on the ray's direction. Every node but Gamma is an
// ordinary sample, but within a few steps of Gamma the band varies with
// the direction on the scale of the distance, which no patch over grid
// cubes follows, on any grid (in grid steps, the neighborhood of Gamma
// looks the same at every grid size).
//
// The treatment: the band in polar coordinates, fitted to the nodes within
// three steps of Gamma in a basis that separates the polynomials (what
// the patches follow anyway) from the terms no polynomial is, keeps the
// latter, M; the band's residual W - M, smooth up to higher order, goes
// through the usual patches, with its value at Gamma from the fit. Their
// sum is integrated over the box of cubes (squares) within two steps, in
// coordinates with the apex at Gamma: pyramids on the box's faces
// (triangles on its edges in two dimensions). Along each ray it is a
// polynomial in the distance on each cube (square) the ray crosses,
// integrated exactly from its roots (with the Jacobian rho^2, or rho);
// across the rays by Gauss-Legendre on adaptively refined squares
// (intervals) of the box's faces (edges). A smooth band leaves M at the
// level of the fit's error, and the patches as they were.
#pragma once

#include "blocks.hpp"
#include "tres_serols/bands.hpp"
#include "tres_serols/bands_1d.hpp"
#include "tres_serols/bands_2d.hpp"
#include "tres_serols/grid.hpp"

#include <array>
#include <complex>
#include <functional>
#include <string>
#include <vector>

namespace tres_serols
{
struct PhononGrid2D;
}

namespace tres_serols::polar
{

// The model's integrals over the box, in grid steps (one cube or square
// = 1; the caller scales by its volume): per energy W, N = int theta(W -
// W(x)), g = int delta(W - W(x)), Re G = PV int 1 / (W - W(x)).
struct ModelIntegral
{
    std::vector<double> N, dos, re_g;
    long long n_rays = 0;
};

// The model's velocity-weighted DOS over the box: per energy w and
// component q, tensor[q * n_W + w] = int (dW/dx_a)(dW/dx_b) delta(W -
// W(x)) (derivatives per grid step), q over (0,0), (1,1), (2,2), (1,2),
// (0,2), (0,1) in three dimensions and (0,0), (1,1), (0,1) in two; and
// dos[w] = int delta(W - W(x)).
struct ModelVelocity
{
    std::vector<double> tensor, dos;
};

// Projected quantities: weights at the fit's nodes (offsets from Gamma:
// every node within FIT_BOX steps but Gamma, lexicographic) such that, for
// a band's numerator f (an entry of e e^H, or of e^H A e), fitted in polar
// coordinates from its values at those nodes (radial order NUM_RADIAL,
// directions of degrees NUM_DEGREE and NUM_DEGREE - 1: a numerator is
// even under x -> -x only up to complex conjugation),
//   int_box e^{i theta.x} f(x) K(x) d^D x = sum_m f_m Wt_m,
// K = delta(W - W(x)) (delta) or PV 1 / (W - W(x)) (pv), theta per R the
// phase per grid step. Layout [(r * n_nodes + m) * n_W + w], in grid steps
// (a cube or square = 1); pv empty without want_pv.
constexpr int NUM_RADIAL = 1, NUM_DEGREE = 8;
template<int D> struct ProjectedWeights
{
    std::vector<std::array<int, D>> nodes;
    std::vector<std::complex<double>> delta, pv;
};

// A band near Gamma (x in grid steps from Gamma, r = |x|, u = x / r): W =
// M + T, fitted to the values and the gradients (times r) at the nodes
// within FIT_BOX steps of Gamma, Gamma itself excluded, by least squares
// in the solid harmonics r^k Y_l(u) = r^(k - l) h(x), h a homogeneous
// harmonic polynomial of degree l, l even up to DEGREE (W(-x) = W(x)
// leaves out the odd ones): the polynomials (k even, l <= k, k <=
// ANALYTIC) and the rest (k <= RADIAL; k odd, or l > k). In three
// dimensions k is even throughout: there D(-q) = D(q)* and the
// non-analytic correction depends on q / |q| alone, so along each line
// through Gamma the band is even in the signed distance (odd terms would
// only absorb the fit's error, and turn it into a cone below one step);
// in two dimensions the correction is linear in |q|. M: the non-analytic
// part of the fit. T: the patches (tricubic, bicubic) of the residual W -
// M on the cells within BOX steps of Gamma, from its values and gradients
// at the nodes (mixed derivatives as the library's patches take them),
// at Gamma the fit's value there and no gradient. residual: the fit's RMS
// misfit relative to the largest |W| at its nodes.
template<int D> struct HybridModel
{
    static constexpr int DIM = D, FIT_BOX = 3, BOX = 2,
                         RADIAL = D == 3 ? 2 : 3, DEGREE = 10,
                         ANALYTIC = D == 3 ? 10 : 6;
    static constexpr bool ODD = D != 3;
    Index band = 0;
    std::vector<double> na;   // M's coefficients
    double gamma_value = 0.0; // the residual at Gamma
    // per cell (lexicographic over the cells' lowest corners in [-BOX,
    // BOX - 1]^D) its 4^D coefficients (as hermite::Coefficients, or
    // c[i][j] x^i y^j row by row)
    std::vector<double> patches;
    double residual = 0.0;
    // the data and the whole fit (both parts) at the fit's nodes
    std::vector<double> sampled, fitted;

    // within the box, x != 0: W, M, and their gradients per grid step
    double value(const double* x) const;
    void gradient(const double* x, double* g) const;
    double na_value(const double* x) const;
    void na_gradient(const double* x, double* g) const;
};
using BandModel = HybridModel<3>;
using BandModel2D = HybridModel<2>;

// A node's value and gradient (per grid step) at an offset from a center.
template<int D>
using NodeData =
    std::function<void(const std::array<int, D>&, double&, double*)>;

// --- three dimensions ------------------------------------------------

BandModel band_model(const BandGrid& bands, Index band,
                     const std::array<Index, 3>& gamma);

// A three-phonon composite band near the node where one of its two bands,
// b, has Gamma as its argument: there E = s omega_b(+-x) + a part smooth
// there (x in grid steps from that node). M = s M_b, M_b from b's model
// (fitted to omega_b around Gamma); T the patches of E - M. node: the
// composite's data at every offset within FIT_BOX steps, the node itself
// included, where b's own grid value and gradient are taken out and s
// times b's model's value there put in.
BandModel composite_model(const BandModel& b, double s,
                          const NodeData<3>& node);

// Over the 64 cubes within BOX steps of Gamma.
ModelIntegral integrate(const BandModel& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads = 0);
ModelVelocity integrate_velocity(const BandModel& model,
                                 const std::vector<double>& energies,
                                 int num_threads = 0);

ProjectedWeights<3> projected_weights(
    const BandModel& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 3>>& theta, bool want_pv,
    int num_threads = 0);

// A pair of adjacent bands, band and band + 1, near Gamma through its
// effective 2x2 block H = S/2 + v.sigma/2 in the frame of the pair's
// subspace closest to a reference (blocks::closest_frame): S and the
// components of v are smooth where the two bands touch or their limits
// cross with the direction, which the bands themselves are not. Each is
// fitted as a band model is (S from the bands' values and gradients,
// v from the block's, its gradients next to Gamma by one-sided differences
// that do not read the Gamma node). The reference is the pair's
// eigenvectors at the neighbor of Gamma that makes overlap largest: the
// smallest singular value of U^H T over the fit's nodes (the frame is
// ill-defined where it vanishes). Its integrals: N counts both sheets, g =
// int delta(P) |P_W| (both sheets), Re G = PV int Tr (W - H)^-1; the
// velocity tensor of both sheets.
template<class Band> struct PairModelOf
{
    static constexpr int DIM = Band::DIM, BOX = Band::BOX;
    Index band;
    std::array<Band, 4> comp; // S, v_x, v_y, v_z
    double overlap;
    blocks::Vectors<2> reference; // T
};

// A pair's projected weights: its numerator Tr[A~ adj(W - H)], A~ = F^H A
// F in the frame closest to the model's reference, with adj(W - H) = n_0 1
// + (1/2) sum_j n_j sigma_j, n_0 = W - S/2, n_j = v_j: per node m the four
// moments m_k of the fitted A~ (as ProjectedWeights) against n_k K, K =
// delta(P) sgn(2W - S) (delta) or PV 1 / P (pv), so that the node's share
// is Tr[A~_m C_m], C_m = m_0 1 + (1/2) sum_j m_j sigma_j. Layout [((r *
// n_nodes + m) * 4 + k) * n_W + w].
template<int D> using PairProjectedWeights = ProjectedWeights<D>;
using PairModel = PairModelOf<BandModel>;

PairModel pair_model(const BandGrid& bands,
                     const blocks::BlockInput& in, Index band,
                     const std::array<Index, 3>& gamma,
                     const blocks::GradientOptions& options);
// How much better a pair's block follows its two bands at the fit's nodes
// than their own models: the sum of the squared misfits of the bands'
// fitted values over the pair's, its sheets S/2 -+ |v|/2 against the lower
// and the upper band (infinite where the pair fits exactly and the bands
// do not, 1 where both do).
double pair_gain(const PairModel& pair, const BandModel& lower,
                 const BandModel& upper);
ModelIntegral integrate(const PairModel& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads = 0);
ModelVelocity integrate_velocity(const PairModel& model,
                                 const std::vector<double>& energies,
                                 int num_threads = 0);
PairProjectedWeights<3> projected_weights(
    const PairModel& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 3>>& theta, bool want_pv,
    int num_threads = 0);

// --- two dimensions --------------------------------------------------

BandModel2D band_model(const BandGrid2D& bands, Index band,
                       const std::array<Index, 2>& gamma);
BandModel2D composite_model(const BandModel2D& b, double s,
                            const NodeData<2>& node);

// Over the 16 squares within BOX steps of Gamma.
ModelIntegral integrate(const BandModel2D& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads = 0);
ModelVelocity integrate_velocity(const BandModel2D& model,
                                 const std::vector<double>& energies,
                                 int num_threads = 0);

ProjectedWeights<2> projected_weights(
    const BandModel2D& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 2>>& theta, bool want_pv,
    int num_threads = 0);

// As PairModel (the grid's eigenvectors, and velocity matrices for
// options.from_velocities).
using PairModel2D = PairModelOf<BandModel2D>;
PairModel2D pair_model(const PhononGrid2D& grid, Index band,
                       const std::array<Index, 2>& gamma,
                       const blocks::GradientOptions& options);
double pair_gain(const PairModel2D& pair, const BandModel2D& lower,
                 const BandModel2D& upper);
ModelIntegral integrate(const PairModel2D& model,
                        const std::vector<double>& energies,
                        bool want_re_g, int num_threads = 0);
ModelVelocity integrate_velocity(const PairModel2D& model,
                                 const std::vector<double>& energies,
                                 int num_threads = 0);
PairProjectedWeights<2> projected_weights(
    const PairModel2D& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 2>>& theta, bool want_pv,
    int num_threads = 0);

// --- one dimension ---------------------------------------------------

// The band near Gamma (x in grid steps): W = M + T as in two and three
// dimensions. W(-x) = W(x) leaves the odd powers of |x| as what no
// polynomial is: M = a_1 |x| + a_3 |x|^3, fitted with the even
// polynomials up to degree ANALYTIC to the values and the derivatives
// (times x) at the nodes 1 .. FIT_BOX steps away on both sides; T the
// residual's cubic Hermite segments, at Gamma the fit's value and no
// derivative.
struct BandModel1D
{
    static constexpr int DIM = 1, FIT_BOX = 3, BOX = 2, ANALYTIC = 6;
    Index band;
    std::array<double, 2> na; // a_1, a_3
    // per segment [x0, x0 + 1], x0 = -BOX .. BOX - 1: the model there, a
    // cubic in t = x - x0
    std::array<std::array<double, 4>, 2 * BOX> segments;
    double residual;
    // the range of the values at the fit's nodes
    double data_lo = 0.0, data_hi = 0.0;

    double value(double x) const;
    double derivative(double x) const;
};
BandModel1D band_model(const BandGrid1D& bands, Index band,
                       Index gamma);

// Over the 4 segments within BOX steps of Gamma (velocity: the one
// component (dW/dx)^2).
ModelIntegral integrate(const BandModel1D& model,
                        const std::vector<double>& energies,
                        bool want_re_g);
ModelVelocity integrate_velocity(const BandModel1D& model,
                                 const std::vector<double>& energies);

// As the projected weights in two and three dimensions: per side, the
// numerator linear in |x|, fitted to the nodes 1 .. FIT_BOX steps away;
// the nodes -FIT_BOX .. -1, 1 .. FIT_BOX; theta per R the phase per grid
// step.
ProjectedWeights<1> projected_weights(
    const BandModel1D& model, const std::vector<double>& energies,
    const std::vector<std::array<double, 1>>& theta, bool want_pv);

// --- a guard ---------------------------------------------------------

// Whether a model stays, over its box, within the range of its data at the
// fit's nodes widened by half that range on each side (the Bernstein bounds
// of its polynomials along the rays to a 9 x 9 grid of points of each face;
// in one dimension, its segments). A model that does not has failed to
// follow its band (two bands crossing within three steps of Gamma, which a
// per-band fit cannot follow, on too coarse a grid): the callers then leave
// the band (pair) to the patches near Gamma and warn. extreme: the bound
// farthest outside.
struct RangeCheck
{
    bool ok = true;
    double data_lo = 0.0, data_hi = 0.0, extreme = 0.0;
};
RangeCheck check_range(const BandModel& model);
RangeCheck check_range(const BandModel2D& model);
RangeCheck check_range(const BandModel1D& model);
RangeCheck check_range(const PairModel& model);
RangeCheck check_range(const PairModel2D& model);
// The warning for a model that failed (what: "band 7", "the pair (7, 8)").
std::string range_warning(const std::string& what, const RangeCheck& r);

// The range of a band model's limits at Gamma over the directions (the
// model at 1e-6 steps from Gamma along 256 directions).
struct GammaLimits
{
    double lo = 0.0, hi = 0.0;
};
GammaLimits gamma_limits(const BandModel& model);
GammaLimits gamma_limits(const BandModel2D& model);
// The groups of three or more bands degenerate at Gamma: continuous there
// (the Gamma node's value, at_gamma, within the range of their limits; a
// band a non-analytic correction splits off jumps there) and with the
// same value at the node. Their sorted bands have kinks that neither the
// per-band fits nor a pair's block follow (a cubic crystal's optical
// triplet without a correction), and the fits turn the kinks into a
// spurious dependence on the direction; the callers leave them to the
// patches near Gamma and warn. Indices into `limits`.
std::vector<std::vector<std::size_t>> crowded_at_gamma(
    const std::vector<GammaLimits>& limits,
    const std::vector<double>& at_gamma);
// The warning for such a group (its bands).
std::string crowded_warning(const std::vector<Index>& bands);

} // namespace tres_serols::polar
