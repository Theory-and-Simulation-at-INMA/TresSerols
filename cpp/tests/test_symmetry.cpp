#include "tres_serols/errors.hpp"
#include "tres_serols/symmetry.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace tres_serols;

namespace
{

CrystalSymmetry simple_cubic()
{
    Eigen::MatrixX3d positions(1, 3);
    positions << 0.0, 0.0, 0.0;
    return CrystalSymmetry::from_cell(3.0 * Eigen::Matrix3d::Identity(),
                                      positions, {1});
}

} // namespace

TEST(Symmetry, SimpleCubicHasTheFullCubicGroup)
{
    const CrystalSymmetry sym = simple_cubic();
    EXPECT_EQ(sym.n_ops(), 48);
    EXPECT_EQ(sym.number(), 221);
    EXPECT_EQ(sym.international(), "Pm-3m");
    ASSERT_GE(sym.identity(), 0);
    // representations are unitary
    const Eigen::RowVector3d q(0.1, 0.2, 0.3);
    for (int op = 0; op < sym.n_ops(); ++op) {
        const Eigen::MatrixXcd G = sym.representation(q, op);
        EXPECT_LT(
            (G.adjoint() * G - Eigen::MatrixXcd::Identity(3, 3)).norm(),
            1e-12);
    }
}

TEST(Symmetry, CommutantDetectsReducibility)
{
    // a 3-fold rotation and a mirror act irreducibly on the plane, a mirror
    // alone does not
    const double c = std::cos(2 * M_PI / 3), s = std::sin(2 * M_PI / 3);
    Eigen::MatrixXcd rot(2, 2), mirror(2, 2);
    rot << c, -s, s, c;
    mirror << 1, 0, 0, -1;
    EXPECT_EQ(hermitian_commutant({rot, mirror}, {}).size(), 1u);
    EXPECT_EQ(hermitian_commutant({mirror}, {}).size(), 2u);
    EXPECT_EQ(invariant_decomposition({mirror}, {}).size(), 2u);
}

TEST(Symmetry, DegenerateSets)
{
    const auto sets =
        degenerate_sets({0.0, 0.0, 1.0, 2.0, 2.0 + 1e-12, 2.0 + 2e-12});
    ASSERT_EQ(sets.size(), 3u);
    EXPECT_EQ(sets[0].size(), 2u);
    EXPECT_EQ(sets[1].size(), 1u);
    EXPECT_EQ(sets[2].size(), 3u);
}

TEST(Symmetry, SummaryIsFormatted)
{
    const CrystalSymmetry sym = simple_cubic();
    SymmetryContacts sc;
    sc.triple_cubes.assign(8, 0);
    sc.node_sets[2] = 3;
    const std::string text = sc.summary(sym);
    EXPECT_NE(text.find("Pm-3m (No. 221), 48 operations"),
              std::string::npos);
    EXPECT_NE(text.find("3 of dimension 2"), std::string::npos);
    EXPECT_NE(text.find("0 (0.0% of 8)"), std::string::npos);
}
