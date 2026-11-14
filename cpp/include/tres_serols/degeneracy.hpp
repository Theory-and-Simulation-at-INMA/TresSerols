/// @file
/// Where adjacent bands touch, and which treatment each cube gets.
///
/// Bands sorted by value touch wherever two of them are degenerate. At an
/// extended contact (a line or surface of degeneracy) each band has a conical
/// kink that a per-band tricubic patch cannot represent, so there the pair
/// goes through its effective 2×2 block; at isolated point contacts the
/// damage is confined to a few cubes and the per-band path is kept. See
/// the article, on touching pairs.
///
/// Detection: for each adjacent pair \f$(n, n+1)\f$ with gap
/// \f$g = W_{n+1} - W_n\f$, \f$g/\lvert\nabla g\rvert\f$ (in grid cells)
/// estimates the distance from a node to the nearest contact. Nodes closer
/// than `alpha` cells are flagged; flagged
/// nodes form periodic 26-connected components, and a component spanning
/// more than `max_point_span` node indices along some axis is an extended
/// contact.
#pragma once

#include "tres_serols/bands.hpp"
#include "tres_serols/grid.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tres_serols
{

/// A flag per node or per cube, row-major (Na, Nb, Nc).
using GridMask = std::vector<std::uint8_t>;
using BandPair = std::array<Index, 2>;

struct ContactComponent
{
    Index n_nodes;
    Index
        span; ///< largest number of distinct node indices along one axis
    bool extended;
};

struct PairContact
{
    enum class Kind
    {
        None,
        Point,
        Extended
    };

    BandPair pair;
    double min_gap;
    double
        min_distance; ///< smallest estimated distance to a contact, cells
    Index n_flagged;
    std::vector<ContactComponent>
        components;               ///< largest (span, nodes) first
    GridMask extended_mask;       ///< nodes in extended contacts
    std::vector<double> distance; ///< per node, in cells

    Kind kind() const;
};

struct DegeneracyReport
{
    GridShape shape;
    double alpha;
    Index max_point_span;
    std::vector<PairContact> contacts; ///< (0, 1), (1, 2), ...
    /// `triple_distance[n]`: per node, the estimated distance (cells) to a
    /// point where bands \f$n, n+1, n+2\f$ all meet, from their spread
    /// \f$W_{n+2} - W_n\f$
    std::vector<std::vector<double>> triple_distance;

    std::vector<BandPair> extended_pairs() const;
    std::string summary() const;
};

/// Newton-type estimate \f$g/\lvert\nabla g\rvert\f$ of the distance, in grid
/// cells, from each node to where bands `lo` and `hi` meet
/// (\f$g = W_\text{hi} - W_\text{lo} \ge 0\f$).
std::vector<double> contact_distance(const BandGrid& bands, Index lo,
                                     Index hi);

/// Labels \f$1, \dots, n\f$ of the periodic 26-connected components of a node
/// mask (0 = background), and \f$n\f$.
std::pair<std::vector<Index>, Index> periodic_components(
    const GridMask& mask, const GridShape& shape);

DegeneracyReport diagnose_degeneracies(const BandGrid& bands,
                                       double alpha = 1.0,
                                       Index max_point_span = 5);

/// Which treatment each cube gets.
struct ChannelPlan
{
    std::map<BandPair, GridMask>
        pair_cubes; ///< cubes through the pair's block
    std::vector<std::uint8_t>
        single_cubes;      ///< (n_bands, Na, Nb, Nc) per band
    GridMask triple_cubes; ///< next to a point where three bands meet
    GridMask
        conflict_cubes; ///< two contacts sharing a band, different places
    std::map<BandPair, GridMask>
        rejected_cubes; ///< planned, subspace jumps
    std::optional<GridMask>
        acoustic_cubes; ///< the \f$\Gamma\f$ treatment
    std::optional<GridMask>
        acoustic_rejected_cubes; ///< left to the others

    std::string summary() const;
};

/// The per-cube plan: a cube needs pair \f$(n, n+1)\f$ if one of its corners
/// is in an extended contact of that pair; the pair goes through its block
/// there only if the cube does not also need \f$(n-1, n)\f$ or
/// \f$(n+1, n+2)\f$. Cubes needing
/// two pairs sharing a band are triple cubes if the three bands meet within
/// `alpha` cells of a corner, conflict cubes otherwise; the bands involved
/// stay per-band. `allowed` (optional) restricts the pair treatment.
///
/// With `corner_gaps` (one per pair, per cube: corner_gaps()), a cube
/// needing pairs that share a band keeps them instead in increasing order
/// of gap, each dropping its two neighbours (a pair not in `allowed`
/// always gives way): of two pairs, the one with the smaller gap; of a
/// chain (0, 1), (1, 2), (2, 3) with decreasing gaps, (2, 3) and (0, 1).
/// There are then no triple or conflict cubes: three bands meeting at a
/// point also give the cube to the closer pair.
ChannelPlan plan_channels(
    const GridShape& shape, Index n_bands,
    const std::vector<GridMask>& extended_masks,
    const std::vector<std::vector<double>>& triple_distance,
    double alpha, const std::set<BandPair>* allowed = nullptr,
    const std::vector<std::vector<double>>* corner_gaps = nullptr);
ChannelPlan plan_channels(
    const DegeneracyReport& report, Index n_bands,
    const std::set<BandPair>* allowed = nullptr,
    const std::vector<std::vector<double>>* corner_gaps = nullptr);

/// Per adjacent pair \f$(n, n+1)\f$ and cube, the smallest gap
/// \f$W_{n+1} - W_n\f$ at the cube's 8 corners.
std::vector<std::vector<double>> corner_gaps(const BandGrid& bands);

/// Cube \f$(i, j, k) \mapsto\f$ the minimum over its 8 corner nodes
/// (periodic).
std::vector<double> corner_min(const std::vector<double>& node_values,
                               const GridShape& shape);
/// Cube \f$(i, j, k) \mapsto\f$ whether any of its 8 corner nodes is set.
GridMask any_corner(const GridMask& node_mask, const GridShape& shape);

} // namespace tres_serols
