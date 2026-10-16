#include "gamma.hpp"

#include "tres_serols/errors.hpp"

#include <gtest/gtest.h>

#include <algorithm>

using namespace tres_serols;

namespace
{

Index count(const GridMask& m)
{
    return static_cast<Index>(std::count(m.begin(), m.end(), 1));
}

} // namespace

TEST(Gamma, NodeIsFoundOrRejected)
{
    const GridShape s(10, 8, 6);
    EXPECT_EQ(gamma::gamma_node(s, {0.0, 0.0, 0.0}),
              (std::array<Index, 3>{0, 0, 0}));
    // node (i, j, k) at i/N + offset: Gamma at -N offset (mod N)
    EXPECT_EQ(gamma::gamma_node(s, {0.1, -0.25, 0.5}),
              (std::array<Index, 3>{9, 2, 3}));
    EXPECT_THROW(gamma::gamma_node(s, {0.037, 0.0, 0.0}), InvalidInput);
}

TEST(Gamma, RegionSizes)
{
    const GridShape s(10, 10, 10);
    // Gamma on a node: (2r + 2)^3 cubes; inside a cube: (2r + 1)^3
    EXPECT_EQ(count(gamma::gamma_region(s, {0, 0, 0}, 0)), 8);
    EXPECT_EQ(count(gamma::gamma_region(s, {0, 0, 0}, 1)), 64);
    EXPECT_EQ(count(gamma::gamma_region(s, {0, 0, 0}, 2)), 216);
    EXPECT_EQ(count(gamma::gamma_region(s, {0.037, 0.037, 0.037}, 0)),
              1);
    EXPECT_EQ(count(gamma::gamma_region(s, {0.037, 0.037, 0.037}, 1)),
              27);
    EXPECT_THROW(gamma::gamma_region(s, {0, 0, 0}, -1), InvalidInput);
}

TEST(Gamma, BoxHasTheModelsCubes)
{
    const GridShape s(8, 8, 6);
    const GridMask box = gamma::box_cubes(s, {0, 0, 0});
    EXPECT_EQ(count(box), 64);
    EXPECT_TRUE(box[s.flat(0, 0, 0)] && box[s.flat(-2, -2, -2)] &&
                box[s.flat(1, 1, 1)]);
    EXPECT_FALSE(box[s.flat(2, 0, 0)]);
    EXPECT_THROW(gamma::box_cubes(GridShape(8, 8, 4), {0, 0, 0}),
                 InvalidInput);
}
