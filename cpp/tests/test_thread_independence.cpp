// Where the threads add into common results they do so by chunks fixed
// by the problem (chunks.hpp), each summed in order and added in order:
// the band, pair and acoustic-block integrals, their velocity-weighted
// forms, and the phonon paths built on them do not depend on the number
// of threads, bit for bit.
#include "simple_cubic.hpp"
#include "square_layer.hpp"
#include "tres_serols/bands.hpp"
#include "tres_serols/bands_2d.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/phonons_2d.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

using namespace tres_serols;
using tres_serols::test_fixtures::SimpleCubic;
using tres_serols::test_fixtures::SquareLayer;

namespace
{

bool identical(const BandArray& a, const BandArray& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a == b).all();
}

bool identical(const std::vector<BandArray>& a,
               const std::vector<BandArray>& b)
{
    if (a.size() != b.size())
        return false;
    for (std::size_t c = 0; c < a.size(); ++c)
        if (!identical(a[c], b[c]))
            return false;
    return true;
}

// the thread counts compared with one thread
constexpr int THREADS[] = {2, 3, 5};

} // namespace

TEST(ThreadIndependence, BandPaths)
{
    const SimpleCubic c(6);
    const BandGrid bands = c.bands();
    const Eigen::VectorXd e = c.energies(9);
    SpectraOptions o;
    o.max_depth = 2;
    o.num_threads = 1;
    const BandDos dos = band_dos(bands, e, o);
    const BandGreens greens = band_greens(bands, e, o);
    const BandVelocityDos velocity = band_velocity_dos(bands, e, o);
    for (const int threads : THREADS) {
        o.num_threads = threads;
        const BandDos d = band_dos(bands, e, o);
        EXPECT_TRUE(identical(d.N, dos.N)) << threads;
        EXPECT_TRUE(identical(d.dos, dos.dos)) << threads;
        const BandGreens g = band_greens(bands, e, o);
        EXPECT_TRUE(identical(g.re_g, greens.re_g)) << threads;
        EXPECT_TRUE(identical(g.im_g, greens.im_g)) << threads;
        const BandVelocityDos v = band_velocity_dos(bands, e, o);
        EXPECT_TRUE(identical(v.tensor, velocity.tensor)) << threads;
        EXPECT_TRUE(identical(v.dos, velocity.dos)) << threads;
    }
}

TEST(ThreadIndependence, BandPaths2D)
{
    const SquareLayer l(8);
    const PhononGrid2D grid = l.grid();
    const BandGrid2D& bands = grid.bands;
    const double top = *std::max_element(l.W.begin(), l.W.end());
    const Eigen::VectorXd e = Eigen::VectorXd::LinSpaced(9, 0.01, top);
    SpectraOptions o;
    o.max_depth = 3;
    o.num_threads = 1;
    const BandDos dos = band_dos(bands, e, o);
    const BandGreens greens = band_greens(bands, e, o);
    const BandVelocityDos velocity = band_velocity_dos(bands, e, o);
    for (const int threads : THREADS) {
        o.num_threads = threads;
        const BandDos d = band_dos(bands, e, o);
        EXPECT_TRUE(identical(d.N, dos.N)) << threads;
        EXPECT_TRUE(identical(d.dos, dos.dos)) << threads;
        const BandGreens g = band_greens(bands, e, o);
        EXPECT_TRUE(identical(g.re_g, greens.re_g)) << threads;
        EXPECT_TRUE(identical(g.im_g, greens.im_g)) << threads;
        const BandVelocityDos v = band_velocity_dos(bands, e, o);
        EXPECT_TRUE(identical(v.tensor, velocity.tensor)) << threads;
        EXPECT_TRUE(identical(v.dos, velocity.dos)) << threads;
    }
}

// with the touching bands' pairs and the acoustic block at Gamma
TEST(ThreadIndependence, PhononPaths)
{
    const SimpleCubic c(6);
    const PhononGrid grid = c.grid();
    const Eigen::VectorXd omega = c.omegas(9);
    const Eigen::VectorXd W = omega.cwiseAbs2();
    PhononOptions o;
    o.max_depth = 2;
    o.gamma_acoustic_radius = 1;
    o.num_threads = 1;
    const PhononDos dos = phonon_dos(grid, omega, o);
    const PhononGreens greens = phonon_greens(grid, W, o);
    const PhononVelocityDos velocity =
        phonon_velocity_dos(grid, omega, o);
    for (const int threads : THREADS) {
        o.num_threads = threads;
        const PhononDos d = phonon_dos(grid, omega, o);
        EXPECT_TRUE(identical(d.N, dos.N)) << threads;
        EXPECT_TRUE(identical(d.dos, dos.dos)) << threads;
        const PhononGreens g = phonon_greens(grid, W, o);
        EXPECT_TRUE(identical(g.re_g, greens.re_g)) << threads;
        EXPECT_TRUE(identical(g.im_g, greens.im_g)) << threads;
        const PhononVelocityDos v = phonon_velocity_dos(grid, omega, o);
        EXPECT_TRUE(identical(v.tensor, velocity.tensor)) << threads;
        EXPECT_TRUE(identical(v.dos, velocity.dos)) << threads;
    }
}

TEST(ThreadIndependence, PhononPaths2D)
{
    const SquareLayer l(8);
    const PhononGrid2D grid = l.grid();
    const double top = *std::max_element(l.W.begin(), l.W.end());
    const Eigen::VectorXd W = Eigen::VectorXd::LinSpaced(9, 0.01, top);
    const Eigen::VectorXd omega = W.cwiseSqrt();
    PhononOptions o;
    o.max_depth = 3;
    o.gamma_acoustic_radius = 2;
    o.n_flexural = 1;
    o.num_threads = 1;
    const PhononDos2D dos = phonon_dos(grid, omega, o);
    const PhononGreens2D greens = phonon_greens(grid, W, o);
    const PhononVelocityDos2D velocity =
        phonon_velocity_dos(grid, omega, o);
    for (const int threads : THREADS) {
        o.num_threads = threads;
        const PhononDos2D d = phonon_dos(grid, omega, o);
        EXPECT_TRUE(identical(d.N, dos.N)) << threads;
        EXPECT_TRUE(identical(d.dos, dos.dos)) << threads;
        const PhononGreens2D g = phonon_greens(grid, W, o);
        EXPECT_TRUE(identical(g.re_g, greens.re_g)) << threads;
        EXPECT_TRUE(identical(g.im_g, greens.im_g)) << threads;
        const PhononVelocityDos2D v =
            phonon_velocity_dos(grid, omega, o);
        EXPECT_TRUE(identical(v.tensor, velocity.tensor)) << threads;
        EXPECT_TRUE(identical(v.dos, velocity.dos)) << threads;
    }
}
