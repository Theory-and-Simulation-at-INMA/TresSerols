// PhononOptions::average_degenerate: with it, the projected results do not
// depend on the basis an eigensolver chose within the degenerate
// subspaces at the nodes; without it they do.
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/phonons_2d.hpp"

#include "simple_cubic.hpp"
#include "square_layer.hpp"

#include <Eigen/QR>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <set>
#include <vector>

using namespace tres_serols;
using tres_serols::test_fixtures::SimpleCubic;
using tres_serols::test_fixtures::SquareLayer;
using Complex = std::complex<double>;

namespace
{

// Three bands' eigenvectors U (nodes, 3, 3) and velocity matrices V
// (nodes, dims, 3, 3) turned, within every degenerate group of a node
// (W (3, nodes)), by a random unitary; the gradients, a basis-independent
// input, are kept. Another valid output of an eigensolver.
void turn(const std::vector<double>& W, Index nodes, int dims,
          std::vector<Complex>& U, std::vector<Complex>& V)
{
    const double top = *std::max_element(W.begin(), W.end());
    std::srand(7);
    for (Index p = 0; p < nodes; ++p) {
        Eigen::Matrix3cd Q = Eigen::Matrix3cd::Identity();
        for (Index b0 = 0; b0 < 3;) {
            Index b1 = b0 + 1;
            while (b1 < 3 &&
                   std::abs(W[b1 * nodes + p] -
                            W[(b1 - 1) * nodes + p]) <= 1e-8 * top)
                ++b1;
            const Index d = b1 - b0;
            if (d > 1) {
                const Eigen::MatrixXcd A =
                    Eigen::MatrixXcd::Random(d, d);
                const Eigen::MatrixXcd R =
                    Eigen::HouseholderQR<Eigen::MatrixXcd>(A)
                        .householderQ();
                Q.block(b0, b0, d, d) = R;
            }
            b0 = b1;
        }
        Eigen::Matrix3cd E, Va;
        for (int r = 0; r < 3; ++r)
            for (int n = 0; n < 3; ++n)
                E(r, n) = U[9 * p + 3 * r + n];
        E = (E * Q).eval();
        for (int r = 0; r < 3; ++r)
            for (int n = 0; n < 3; ++n)
                U[9 * p + 3 * r + n] = E(r, n);
        for (int a = 0; a < dims; ++a) {
            Complex* v = V.data() + (p * dims + a) * 9;
            for (int m = 0; m < 3; ++m)
                for (int n = 0; n < 3; ++n)
                    Va(m, n) = v[3 * m + n];
            Va = (Q.adjoint() * Va * Q).eval();
            for (int m = 0; m < 3; ++m)
                for (int n = 0; n < 3; ++n)
                    v[3 * m + n] = Va(m, n);
        }
    }
}

// the largest change between two series of matrices, relative to the
// largest entry of the first
double largest_change(const std::vector<Eigen::MatrixXcd>& a,
                      const std::vector<Eigen::MatrixXcd>& b)
{
    double d = 0.0, top = 0.0;
    for (std::size_t w = 0; w < a.size(); ++w) {
        d = std::max(d, (a[w] - b[w]).cwiseAbs().maxCoeff());
        top = std::max(top, a[w].cwiseAbs().maxCoeff());
    }
    return d / top;
}

// The averaging keeps each group's sum, so the traces (the DOS) do not
// move.
void expect_same_traces(const std::vector<Eigen::MatrixXcd>& a,
                        const std::vector<Eigen::MatrixXcd>& b)
{
    for (std::size_t w = 0; w < a.size(); ++w) {
        const double tr = b[w].trace().real();
        EXPECT_NEAR(a[w].trace().real(), tr,
                    1e-12 * (1.0 + std::abs(tr)))
            << w;
    }
}

} // namespace

// No pairs, so that every degenerate node is in the single-band channel;
// with and without the acoustic model at Gamma.
TEST(AverageDegenerate, MakesTheResultsIndependentOfTheBasis)
{
    const SimpleCubic c(6);
    const Index N = c.N;
    SimpleCubic t = c;
    turn(c.W, N * N * N, 3, t.U, t.V);
    const Eigen::VectorXd W = c.energies(5);
    for (bool gamma : {false, true}) {
        PhononOptions o;
        o.max_depth = 2;
        o.allowed_pairs = std::set<BandPair>{};
        if (gamma)
            o.gamma_acoustic_radius = 1;
        const PhononGreensMatrix off_a =
            phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o);
        const PhononGreensMatrix off_b =
            phonon_greens_matrix(t.grid(), W, {1, 1, 1}, o);
        const double off = largest_change(off_a.delta, off_b.delta);
        EXPECT_GT(off, 1e-6) << "gamma " << gamma;
        o.average_degenerate = true;
        const PhononGreensMatrix on_a =
            phonon_greens_matrix(c.grid(), W, {1, 1, 1}, o);
        const PhononGreensMatrix on_b =
            phonon_greens_matrix(t.grid(), W, {1, 1, 1}, o);
        EXPECT_LT(largest_change(on_a.delta, on_b.delta), 1e-12)
            << "gamma " << gamma << ", off " << off;
        // the model at Gamma keeps a dependence of its PV part on a large
        // turn of the acoustic bands' basis, about 4e-10 here (none for
        // small turns, so not a smooth one): far below the method's error,
        // and outside what the option addresses
        EXPECT_LT(largest_change(on_a.pv, on_b.pv),
                  gamma ? 1e-8 : 1e-12)
            << "gamma " << gamma;
        expect_same_traces(on_a.delta, off_a.delta);
    }
}

// The same in two dimensions (the single bands' weights apart from the
// pairs' in the shared diagonal). Here only Gamma is degenerate (W = 0,
// three bands); without the model at Gamma, which takes those bands as a
// block (next test).
TEST(AverageDegenerate, MakesTheResultsIndependentOfTheBasis2D)
{
    const SquareLayer l(8);
    SquareLayer t = l;
    turn(l.W, l.N * l.N, 2, t.U, t.V);
    const double top = *std::max_element(l.W.begin(), l.W.end());
    const Eigen::VectorXd W = Eigen::VectorXd::LinSpaced(5, 0.1, top);
    for (bool gamma : {false}) {
        PhononOptions o;
        o.max_depth = 3;
        if (gamma) {
            o.gamma_acoustic_radius = 2;
            o.n_flexural = 1;
        }
        const PhononGreensMatrix2D off_a =
            phonon_greens_matrix(l.grid(), W, {1, 1}, o);
        const PhononGreensMatrix2D off_b =
            phonon_greens_matrix(t.grid(), W, {1, 1}, o);
        const double off = largest_change(off_a.delta, off_b.delta);
        EXPECT_GT(off, 1e-6) << "gamma " << gamma;
        o.average_degenerate = true;
        const PhononGreensMatrix2D on_a =
            phonon_greens_matrix(l.grid(), W, {1, 1}, o);
        const PhononGreensMatrix2D on_b =
            phonon_greens_matrix(t.grid(), W, {1, 1}, o);
        EXPECT_LT(largest_change(on_a.delta, on_b.delta), 1e-12)
            << "gamma " << gamma << ", off " << off;
        EXPECT_LT(largest_change(on_a.pv, on_b.pv), 1e-12)
            << "gamma " << gamma;
        expect_same_traces(on_a.delta, off_a.delta);
    }
}

// The two-dimensional model at Gamma fits the acoustic block in frames
// taken from Gamma's eigenvectors, a basis of the degenerate acoustic
// subspace; with a misfit independent of the frame (the Frobenius norm),
// the delta part does not depend on that basis, with or without
// average_degenerate (with each off-diagonal pair counted once instead, a
// turn moved it by 3e-5 here). The PV part also has the bands' own terms
// at the Gamma node (its value and share of the radial terms), single-band
// weights at a degenerate node: independent of the basis with the option
// only (without, a turn moves it by about 8e-4 here). The remainder is the
// least squares' rounding.
TEST(AverageDegenerate, GammaBlockFitIndependentOfTheBasis2D)
{
    const SquareLayer l(8);
    SquareLayer t = l;
    turn(l.W, l.N * l.N, 2, t.U, t.V);
    const double top = *std::max_element(l.W.begin(), l.W.end());
    const Eigen::VectorXd W = Eigen::VectorXd::LinSpaced(5, 0.1, top);
    for (bool average : {false, true}) {
        PhononOptions o;
        o.max_depth = 3;
        o.gamma_acoustic_radius = 2;
        o.n_flexural = 1;
        o.average_degenerate = average;
        const PhononGreensMatrix2D a =
            phonon_greens_matrix(l.grid(), W, {1, 1}, o);
        const PhononGreensMatrix2D b =
            phonon_greens_matrix(t.grid(), W, {1, 1}, o);
        EXPECT_LT(largest_change(a.delta, b.delta), 1e-10) << average;
        if (average)
            EXPECT_LT(largest_change(a.pv, b.pv), 1e-10);
        else
            EXPECT_GT(largest_change(a.pv, b.pv), 1e-6);
    }
}

// Off by default; the tolerance checked.
TEST(AverageDegenerate, OffByDefaultAndChecked)
{
    const SimpleCubic c(4);
    PhononOptions o;
    EXPECT_FALSE(o.average_degenerate);
    EXPECT_EQ(o.degenerate_tolerance, 1e-8);
    o.degenerate_tolerance = -1.0;
    EXPECT_THROW(
        phonon_greens_matrix(c.grid(), c.energies(2), {1, 1, 1}, o),
        InvalidInput);
    const SquareLayer l(6);
    EXPECT_THROW(
        phonon_greens_matrix(l.grid(), c.energies(2), {1, 1}, o),
        InvalidInput);
}

namespace
{

// whether two series of matrices are identical, bit for bit
bool identical(const std::vector<Eigen::MatrixXcd>& a,
               const std::vector<Eigen::MatrixXcd>& b)
{
    if (a.size() != b.size())
        return false;
    for (std::size_t w = 0; w < a.size(); ++w)
        if (!(a[w].array() == b[w].array()).all())
            return false;
    return true;
}

} // namespace

// The averaging runs after the threads are done with each node plane (3D)
// or chunk (2D), in a fixed order: the results do not depend on the number
// of threads, bit for bit, with the option as without it (3D with pairs,
// 2D with the model at Gamma; a small memory bound for several chunks of
// energies). The 3D model at Gamma sums its rays' moments per thread, in
// an order that depends on the scheduling (making it fixed was tried and
// set aside): there, agreement to rounding only.
TEST(AverageDegenerate, ResultsDoNotDependOnTheThreads)
{
    const SimpleCubic c(6);
    const Eigen::VectorXd W = c.energies(4);
    for (bool average : {false, true})
        for (bool gamma : {false, true}) {
            if (gamma && !average)
                continue; // (the scan at Gamma: the option's case only)
            PhononOptions o;
            o.max_depth = 2;
            o.average_degenerate = average;
            o.projected_memory_mb = 0.05;
            if (gamma)
                o.gamma_acoustic_radius = 1;
            o.num_threads = 1;
            const PhononGreensMatrix one =
                phonon_greens_matrix(c.grid(), W, {2, 1, 1}, o);
            o.num_threads = 5;
            const PhononGreensMatrix many =
                phonon_greens_matrix(c.grid(), W, {2, 1, 1}, o);
            if (gamma) {
                EXPECT_LT(largest_change(one.delta, many.delta), 1e-13)
                    << "average " << average;
                EXPECT_LT(largest_change(one.pv, many.pv), 1e-13)
                    << "average " << average;
            }
            else {
                EXPECT_TRUE(identical(one.delta, many.delta))
                    << "average " << average;
                EXPECT_TRUE(identical(one.pv, many.pv))
                    << "average " << average;
            }
        }
    const SquareLayer l(8);
    const double top = *std::max_element(l.W.begin(), l.W.end());
    const Eigen::VectorXd W2 = Eigen::VectorXd::LinSpaced(5, 0.1, top);
    for (bool average : {false, true}) {
        PhononOptions o;
        o.max_depth = 3;
        o.gamma_acoustic_radius = 2;
        o.n_flexural = 1;
        o.average_degenerate = average;
        o.projected_memory_mb = 0.05;
        o.num_threads = 1;
        const PhononGreensMatrix2D one =
            phonon_greens_matrix(l.grid(), W2, {2, 2}, o);
        for (int threads : {5}) {
            o.num_threads = threads;
            const PhononGreensMatrix2D many =
                phonon_greens_matrix(l.grid(), W2, {2, 2}, o);
            EXPECT_TRUE(identical(one.delta, many.delta))
                << "2D, average " << average << ", threads " << threads;
            EXPECT_TRUE(identical(one.pv, many.pv))
                << "2D, average " << average << ", threads " << threads;
        }
    }
}
