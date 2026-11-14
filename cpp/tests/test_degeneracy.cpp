#include "tres_serols/degeneracy.hpp"
#include "tres_serols/errors.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <tuple>

using namespace tres_serols;

TEST(Degeneracy, ComponentsMergeAcrossThePeriodicBoundary)
{
    const GridShape s(6, 6, 6);
    GridMask m(s.n_nodes(), 0);
    m[s.flat(0, 2, 2)] = m[s.flat(5, 2, 2)] =
        1;                  // neighbours through the edge
    m[s.flat(3, 3, 3)] = 1; // separate
    const auto [labels, n] = periodic_components(m, s);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(labels[s.flat(0, 2, 2)], labels[s.flat(5, 2, 2)]);
    EXPECT_NE(labels[s.flat(0, 2, 2)], labels[s.flat(3, 3, 3)]);
}

TEST(Degeneracy, ALineWrappingTheCellIsOneComponent)
{
    const GridShape s(8, 8, 8);
    GridMask m(s.n_nodes(), 0);
    for (Index i = 0; i < 8; ++i)
        m[s.flat(i, 1, 1)] = 1;
    const auto [labels, n] = periodic_components(m, s);
    EXPECT_EQ(n, 1);
}

namespace
{

// plan for 3 bands on 6^3: one node flagged for the given pairs, with the
// given three-band distance there
ChannelPlan plan_with(bool pair01, bool pair12, double triple_at_node)
{
    const GridShape s(6, 6, 6);
    GridMask m(s.n_nodes(), 0);
    m[s.flat(3, 3, 3)] = 1;
    const GridMask none(s.n_nodes(), 0);
    std::vector<double> triple(s.n_nodes(), 10.0);
    triple[s.flat(3, 3, 3)] = triple_at_node;
    return plan_channels(s, 3, {pair01 ? m : none, pair12 ? m : none},
                         {triple}, 1.0);
}

Index count(const GridMask& m)
{
    return static_cast<Index>(std::count(m.begin(), m.end(), 1));
}

} // namespace

TEST(Degeneracy, PlanPairsAnIsolatedContact)
{
    const ChannelPlan p = plan_with(true, false, 10.0);
    ASSERT_EQ(p.pair_cubes.size(), 1u);
    EXPECT_EQ(count(p.pair_cubes.at({0, 1})),
              8); // the 8 cubes around the node
    EXPECT_EQ(count(p.triple_cubes) + count(p.conflict_cubes), 0);
    // every (band, cube) exactly once
    const Index n = 216;
    for (Index c = 0; c < n; ++c) {
        const int in_pair = p.pair_cubes.at({0, 1})[c];
        EXPECT_EQ(p.single_cubes[c] + in_pair, 1);
        EXPECT_EQ(p.single_cubes[n + c] + in_pair, 1);
        EXPECT_EQ(p.single_cubes[2 * n + c], 1);
    }
}

TEST(Degeneracy, TwoContactsSharingABandAtDifferentPlacesAreAConflict)
{
    const ChannelPlan p = plan_with(true, true, 10.0);
    EXPECT_TRUE(p.pair_cubes.empty());
    EXPECT_EQ(count(p.conflict_cubes), 8);
    EXPECT_EQ(count(p.triple_cubes), 0);
    EXPECT_NE(p.summary().find("different places"), std::string::npos);
}

TEST(Degeneracy, AGenuineTripleContactStaysPerBand)
{
    const ChannelPlan p = plan_with(true, true, 0.4);
    EXPECT_TRUE(p.pair_cubes.empty());
    EXPECT_EQ(count(p.triple_cubes), 8);
    EXPECT_EQ(count(p.conflict_cubes), 0);
    EXPECT_NE(p.summary().find("three bands meet"), std::string::npos);
}

namespace
{

// as plan_with(true, true, 10), with uniform corner gaps per pair
ChannelPlan plan_with_gaps(double gap01, double gap12,
                           const std::set<BandPair>* allowed = nullptr)
{
    const GridShape s(6, 6, 6);
    GridMask m(s.n_nodes(), 0);
    m[s.flat(3, 3, 3)] = 1;
    const std::vector<double> triple(s.n_nodes(), 10.0);
    const std::vector<std::vector<double>> gaps{
        std::vector<double>(s.n_nodes(), gap01),
        std::vector<double>(s.n_nodes(), gap12)};
    return plan_channels(s, 3, {m, m}, {triple}, 1.0, allowed, &gaps);
}

} // namespace

TEST(Degeneracy, AConflictKeepsThePairWithTheSmallerCornerGap)
{
    for (const auto& [gap01, gap12, kept] :
         {std::tuple{0.1, 0.2, BandPair{0, 1}},
          std::tuple{0.2, 0.1, BandPair{1, 2}},
          std::tuple{0.1, 0.1, BandPair{0, 1}}}) {
        const ChannelPlan p = plan_with_gaps(gap01, gap12);
        ASSERT_EQ(p.pair_cubes.size(), 1u);
        EXPECT_EQ(count(p.pair_cubes.at(kept)), 8);
        EXPECT_EQ(count(p.conflict_cubes) + count(p.triple_cubes), 0);
        // every (band, cube) exactly once
        const Index n = 216;
        const GridMask& pair = p.pair_cubes.at(kept);
        for (Index c = 0; c < n; ++c)
            for (Index b = 0; b < 3; ++b)
                EXPECT_EQ(
                    p.single_cubes[b * n + c] +
                        ((b == kept[0] || b == kept[1]) ? pair[c] : 0),
                    1);
    }
}

TEST(Degeneracy, APairNotAllowedGivesWayInAConflict)
{
    const std::set<BandPair> only12{{1, 2}};
    const ChannelPlan p = plan_with_gaps(0.1, 0.2, &only12);
    ASSERT_EQ(p.pair_cubes.size(), 1u);
    EXPECT_EQ(count(p.pair_cubes.at({1, 2})), 8);
    EXPECT_EQ(count(p.conflict_cubes), 0);
}

// 4 bands, all three pairs needed at one node: the cube goes to the pairs
// in increasing order of gap, each excluding its neighbours
TEST(Degeneracy, AChainOfConflictsKeepsEveryPairItCan)
{
    const GridShape s(6, 6, 6);
    GridMask m(s.n_nodes(), 0);
    m[s.flat(3, 3, 3)] = 1;
    const std::vector<double> triple(s.n_nodes(), 10.0);
    auto plan = [&](double g01, double g12, double g23) {
        const std::vector<std::vector<double>> gaps{
            std::vector<double>(s.n_nodes(), g01),
            std::vector<double>(s.n_nodes(), g12),
            std::vector<double>(s.n_nodes(), g23)};
        return plan_channels(s, 4, {m, m, m}, {triple, triple}, 1.0,
                             nullptr, &gaps);
    };
    {
        // decreasing gaps: (2, 3) first, then (0, 1) is free again
        const ChannelPlan p = plan(0.3, 0.2, 0.1);
        ASSERT_EQ(p.pair_cubes.size(), 2u);
        EXPECT_EQ(count(p.pair_cubes.at({0, 1})), 8);
        EXPECT_EQ(count(p.pair_cubes.at({2, 3})), 8);
        const Index n = 216;
        for (Index c = 0; c < n; ++c)
            for (Index b = 0; b < 4; ++b)
                EXPECT_EQ(p.single_cubes[b * n + c] +
                              (b < 2 ? p.pair_cubes.at({0, 1})[c]
                                     : p.pair_cubes.at({2, 3})[c]),
                          1);
    }
    {
        // the middle pair closest: it alone keeps the cube
        const ChannelPlan p = plan(0.2, 0.1, 0.3);
        ASSERT_EQ(p.pair_cubes.size(), 1u);
        EXPECT_EQ(count(p.pair_cubes.at({1, 2})), 8);
    }
}

TEST(Degeneracy, CornerGapsMustCoverEveryPairAndCube)
{
    const GridShape s(6, 6, 6);
    const GridMask none(s.n_nodes(), 0);
    const std::vector<double> triple(s.n_nodes(), 10.0);
    const std::vector<std::vector<double>> short_gaps{
        std::vector<double>(s.n_nodes(), 1.0)};
    EXPECT_THROW((void)plan_channels(s, 3, {none, none}, {triple}, 1.0,
                                     nullptr, &short_gaps),
                 InvalidInput);
}
