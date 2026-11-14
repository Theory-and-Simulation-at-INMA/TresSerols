#include "tres_serols/degeneracy.hpp"

#include "tres_serols/errors.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <tuple>

namespace tres_serols
{

namespace
{

double mean(const GridMask& m)
{
    if (m.empty())
        return 0.0;
    return static_cast<double>(std::count(m.begin(), m.end(), 1)) /
           static_cast<double>(m.size());
}

Index count(const GridMask& m)
{
    return static_cast<Index>(std::count(m.begin(), m.end(), 1));
}

std::string percent(double x)
{
    return fmt::format("{:.1f}%", 100.0 * x);
}

std::string pair_str(const BandPair& p)
{
    return fmt::format("({}, {})", p[0], p[1]);
}

} // namespace

// --- detection --------------------------------------------------------------

PairContact::Kind PairContact::kind() const
{
    for (const auto& c : components)
        if (c.extended)
            return Kind::Extended;
    return components.empty() ? Kind::None : Kind::Point;
}

std::vector<BandPair> DegeneracyReport::extended_pairs() const
{
    std::vector<BandPair> out;
    for (const auto& c : contacts)
        if (c.kind() == PairContact::Kind::Extended)
            out.push_back(c.pair);
    return out;
}

std::string DegeneracyReport::summary() const
{
    fmt::memory_buffer out;
    auto it = std::back_inserter(out);
    fmt::format_to(
        it,
        "Degeneracy diagnosis (grid ({}, {}, {}); a node is flagged "
        "when its estimated distance to a contact is < {} grid "
        "spacings; clusters spanning <= {} nodes are point contacts)",
        shape[0], shape[1], shape[2], alpha, max_point_span);
    fmt::format_to(it, "\n  {:<8} {:>10} {:>10} {:>8}  {:<30} verdict",
                   "pair", "min gap", "min dist/h", "flagged",
                   "largest cluster (nodes, span)");
    for (const auto& c : contacts) {
        const std::string big =
            c.components.empty()
                ? "-"
                : fmt::format("({}, {})", c.components.front().n_nodes,
                              c.components.front().span);
        const char* verdict =
            c.kind() == PairContact::Kind::Extended
                ? "extended contact -> 2x2 block where needed"
                : (c.kind() == PairContact::Kind::Point
                       ? "point contacts only -> per-band"
                       : "no contact -> per-band");
        fmt::format_to(it,
                       "\n  {:<8} {:10.4g} {:10.3g} {:8}  {:<30} {}",
                       pair_str(c.pair), c.min_gap, c.min_distance,
                       c.n_flagged, big, verdict);
    }
    return fmt::to_string(out);
}

std::vector<double> contact_distance(const BandGrid& bands, Index lo,
                                     Index hi)
{
    const GridShape& s = bands.shape();
    std::vector<double> d(s.n_nodes());
    const double h[3] = {s.spacing(0), s.spacing(1), s.spacing(2)};
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto [i, j, k] = s.unflat(p);
        const double g =
            bands.value(hi, i, j, k) - bands.value(lo, i, j, k);
        double dg2 = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double x = (bands.gradient(hi, i, j, k, a) -
                              bands.gradient(lo, i, j, k, a)) *
                             h[a];
            dg2 += x * x;
        }
        const double dg = std::sqrt(dg2); // change per cell
        d[p] = dg > 0
                   ? std::max(g, 0.0) / dg
                   : (g <= 0 ? 0.0
                             : std::numeric_limits<double>::infinity());
    }
    return d;
}

std::pair<std::vector<Index>, Index> periodic_components(
    const GridMask& mask, const GridShape& s)
{
    const Index n = s.n_nodes();
    if (static_cast<Index>(mask.size()) != n)
        throw InvalidInput("the mask must have one entry per node");
    std::vector<Index> label(n, 0);
    Index n_comp = 0;
    std::vector<Index> stack;
    for (Index start = 0; start < n; ++start) {
        if (!mask[start] || label[start])
            continue;
        label[start] = ++n_comp;
        stack.assign(1, start);
        while (!stack.empty()) {
            const Index p = stack.back();
            stack.pop_back();
            const auto [i, j, k] = s.unflat(p);
            for (int a = -1; a <= 1; ++a)
                for (int b = -1; b <= 1; ++b)
                    for (int c = -1; c <= 1; ++c) {
                        const Index q = s.flat(i + a, j + b, k + c);
                        if (mask[q] && !label[q]) {
                            label[q] = n_comp;
                            stack.push_back(q);
                        }
                    }
        }
    }
    return {label, n_comp};
}

DegeneracyReport diagnose_degeneracies(const BandGrid& bands,
                                       double alpha,
                                       Index max_point_span)
{
    const GridShape& s = bands.shape();
    const Index n = s.n_nodes(), n_bands = bands.n_bands();
    DegeneracyReport rep{s, alpha, max_point_span, {}, {}};
    for (Index b = 0; b + 1 < n_bands; ++b) {
        PairContact c;
        c.pair = {b, b + 1};
        c.distance = contact_distance(bands, b, b + 1);
        c.min_gap = std::numeric_limits<double>::infinity();
        GridMask flagged(n, 0);
        for (Index p = 0; p < n; ++p) {
            const auto [i, j, k] = s.unflat(p);
            c.min_gap =
                std::min(c.min_gap, bands.value(b + 1, i, j, k) -
                                        bands.value(b, i, j, k));
            flagged[p] = c.distance[p] < alpha;
        }
        c.min_distance =
            *std::min_element(c.distance.begin(), c.distance.end());
        c.n_flagged = count(flagged);
        const auto [labels, n_comp] = periodic_components(flagged, s);
        c.extended_mask.assign(n, 0);
        std::vector<std::array<std::vector<std::uint8_t>, 3>> seen(
            n_comp, {std::vector<std::uint8_t>(s[0]),
                     std::vector<std::uint8_t>(s[1]),
                     std::vector<std::uint8_t>(s[2])});
        std::vector<Index> size(n_comp, 0);
        for (Index p = 0; p < n; ++p)
            if (labels[p]) {
                const auto idx = s.unflat(p);
                ++size[labels[p] - 1];
                for (int a = 0; a < 3; ++a)
                    seen[labels[p] - 1][a][idx[a]] = 1;
            }
        std::vector<char> ext(n_comp, 0);
        for (Index m = 0; m < n_comp; ++m) {
            Index span = 0;
            for (int a = 0; a < 3; ++a)
                span = std::max(span, count(seen[m][a]));
            ext[m] = span > max_point_span;
            c.components.push_back(
                {size[m], span, static_cast<bool>(ext[m])});
        }
        for (Index p = 0; p < n; ++p)
            if (labels[p] && ext[labels[p] - 1])
                c.extended_mask[p] = 1;
        std::stable_sort(
            c.components.begin(), c.components.end(),
            [](const ContactComponent& x, const ContactComponent& y) {
                return std::tie(x.span, x.n_nodes) >
                       std::tie(y.span, y.n_nodes);
            });
        rep.contacts.push_back(std::move(c));
    }
    for (Index b = 0; b + 2 < n_bands; ++b)
        rep.triple_distance.push_back(
            contact_distance(bands, b, b + 2));
    return rep;
}

// --- plan -------------------------------------------------------------------

std::vector<double> corner_min(const std::vector<double>& v,
                               const GridShape& s)
{
    std::vector<double> out(s.n_nodes());
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto [i, j, k] = s.unflat(p);
        double m = std::numeric_limits<double>::infinity();
        for (int a = 0; a <= 1; ++a)
            for (int b = 0; b <= 1; ++b)
                for (int c = 0; c <= 1; ++c)
                    m = std::min(m, v[s.flat(i + a, j + b, k + c)]);
        out[p] = m;
    }
    return out;
}

GridMask any_corner(const GridMask& mask, const GridShape& s)
{
    GridMask out(s.n_nodes(), 0);
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto [i, j, k] = s.unflat(p);
        for (int a = 0; a <= 1 && !out[p]; ++a)
            for (int b = 0; b <= 1 && !out[p]; ++b)
                for (int c = 0; c <= 1 && !out[p]; ++c)
                    out[p] = mask[s.flat(i + a, j + b, k + c)] ? 1 : 0;
    }
    return out;
}

ChannelPlan plan_channels(
    const GridShape& s, Index n_bands,
    const std::vector<GridMask>& extended_masks,
    const std::vector<std::vector<double>>& triple_distance,
    double alpha, const std::set<BandPair>* allowed,
    const std::vector<std::vector<double>>* corner_gaps)
{
    const Index n = s.n_nodes(), n_pairs = n_bands - 1;
    if (static_cast<Index>(extended_masks.size()) != n_pairs ||
        static_cast<Index>(triple_distance.size()) !=
            std::max<Index>(n_pairs - 1, 0))
        throw InvalidInput(
            "one extended mask per adjacent pair and one triple "
            "distance per band triple are needed");
    if (corner_gaps &&
        (static_cast<Index>(corner_gaps->size()) != n_pairs ||
         std::any_of(corner_gaps->begin(), corner_gaps->end(),
                     [n](const auto& g) {
                         return static_cast<Index>(g.size()) != n;
                     })))
        throw InvalidInput(
            "one corner gap per adjacent pair and cube is "
            "needed");
    std::vector<GridMask> need;
    for (const auto& m : extended_masks)
        need.push_back(any_corner(m, s));
    if (corner_gaps) {
        // pairs sharing a band: in each cube, the pairs it needs keep it in
        // increasing order of gap (allowed ones first, the lower pair on a
        // tie), each dropping its two neighbours -- so in a chain such as
        // (0, 1), (1, 2), (2, 3) with decreasing gaps, (2, 3) and (0, 1)
        // both keep it
        auto usable = [allowed](Index b) {
            return !allowed || allowed->count(BandPair{b, b + 1});
        };
        std::vector<Index> chain;
        for (Index p = 0; p < n; ++p) {
            chain.clear();
            bool shared = false;
            for (Index b = 0; b < n_pairs; ++b)
                if (need[b][p]) {
                    shared = shared || (b > 0 && need[b - 1][p]);
                    chain.push_back(b);
                }
            if (!shared)
                continue;
            std::sort(
                chain.begin(), chain.end(), [&](Index x, Index y) {
                    return std::make_tuple(!usable(x),
                                           (*corner_gaps)[x][p], x) <
                           std::make_tuple(!usable(y),
                                           (*corner_gaps)[y][p], y);
                });
            for (Index b : chain)
                if (need[b][p]) {
                    if (b > 0)
                        need[b - 1][p] = 0;
                    if (b + 1 < n_pairs)
                        need[b + 1][p] = 0;
                }
        }
    }
    ChannelPlan plan;
    plan.triple_cubes.assign(n, 0);
    plan.conflict_cubes.assign(n, 0);
    for (Index b = 0; b + 1 < n_pairs; ++b) {
        const std::vector<double> close =
            corner_min(triple_distance[b], s);
        for (Index p = 0; p < n; ++p)
            if (need[b][p] && need[b + 1][p]) {
                if (close[p] < alpha)
                    plan.triple_cubes[p] = 1;
                else
                    plan.conflict_cubes[p] = 1;
            }
    }
    for (Index p = 0; p < n; ++p)
        if (plan.triple_cubes[p])
            plan.conflict_cubes[p] = 0;

    plan.single_cubes.assign(n_bands * n, 1);
    for (Index b = 0; b < n_pairs; ++b) {
        const BandPair pair{b, b + 1};
        if (allowed && !allowed->count(pair))
            continue;
        GridMask isolated(n, 0);
        bool any = false;
        for (Index p = 0; p < n; ++p) {
            isolated[p] = need[b][p] && !(b > 0 && need[b - 1][p]) &&
                          !(b + 1 < n_pairs && need[b + 1][p]);
            any = any || isolated[p];
        }
        if (!any)
            continue;
        for (Index p = 0; p < n; ++p)
            if (isolated[p]) {
                plan.single_cubes[b * n + p] = 0;
                plan.single_cubes[(b + 1) * n + p] = 0;
            }
        plan.pair_cubes[pair] = std::move(isolated);
    }
    return plan;
}

ChannelPlan plan_channels(
    const DegeneracyReport& report, Index n_bands,
    const std::set<BandPair>* allowed,
    const std::vector<std::vector<double>>* corner_gaps)
{
    std::vector<GridMask> masks;
    for (const auto& c : report.contacts)
        masks.push_back(c.extended_mask);
    return plan_channels(report.shape, n_bands, masks,
                         report.triple_distance, report.alpha, allowed,
                         corner_gaps);
}

std::vector<std::vector<double>> corner_gaps(const BandGrid& bands)
{
    const GridShape& s = bands.shape();
    std::vector<std::vector<double>> out;
    std::vector<double> gap(s.n_nodes());
    for (Index b = 0; b + 1 < bands.n_bands(); ++b) {
        for (Index p = 0; p < s.n_nodes(); ++p) {
            const auto [i, j, k] = s.unflat(p);
            gap[p] =
                bands.value(b + 1, i, j, k) - bands.value(b, i, j, k);
        }
        out.push_back(corner_min(gap, s));
    }
    return out;
}

std::string ChannelPlan::summary() const
{
    fmt::memory_buffer out;
    auto it = std::back_inserter(out);
    fmt::format_to(it,
                   "Per-cube plan ({} cubes):", triple_cubes.size());
    if (acoustic_cubes) {
        fmt::format_to(
            it,
            "\n  acoustic bands (0, 1, 2): effective 3x3 block in "
            "{} cubes around Gamma",
            count(*acoustic_cubes));
        if (acoustic_rejected_cubes && count(*acoustic_rejected_cubes))
            fmt::format_to(
                it,
                "\n  acoustic bands: {} cubes of the Gamma region "
                "left to the other treatments (acoustic subspace "
                "not continuous over the stencil)",
                count(*acoustic_rejected_cubes));
    }
    for (const auto& [p, m] : pair_cubes)
        fmt::format_to(
            it, "\n  pair {}: effective 2x2 block in {} cubes ({})",
            pair_str(p), count(m), percent(mean(m)));
    if (pair_cubes.empty())
        fmt::format_to(
            it, "\n  no pair treatment needed: all bands per-band");
    if (count(triple_cubes))
        fmt::format_to(
            it,
            "\n  {} cubes ({}) next to a point where three bands "
            "meet (unsupported): those bands per-band there",
            count(triple_cubes), percent(mean(triple_cubes)));
    if (count(conflict_cubes))
        fmt::format_to(
            it,
            "\n  {} cubes ({}) reached by two contacts sharing a "
            "band at different places (no pair isolated): "
            "per-band there",
            count(conflict_cubes), percent(mean(conflict_cubes)));
    for (const auto& [p, m] : rejected_cubes)
        if (count(m))
            fmt::format_to(
                it,
                "\n  pair {}: {} planned cubes kept per-band "
                "(pair's subspace not continuous over the stencil)",
                pair_str(p), count(m));
    return fmt::to_string(out);
}

} // namespace tres_serols
