#include "tres_serols/phonons.hpp"

#include "acoustic_at_gamma.hpp"
#include "band_integrals.hpp"
#include "block3_quadrature.hpp"
#include "block_patches.hpp"
#include "blocks.hpp"
#include "gamma.hpp"
#include "pair_quadrature.hpp"
#include "phonon_setup.hpp"
#include "polar_gamma.hpp"
#include "tres_serols/errors.hpp"

#include <boost/math/constants/constants.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <utility>

using boost::math::double_constants::pi;

namespace tres_serols
{

namespace
{

// Per-channel N, g and Re G, before stacking.
struct ChannelResult
{
    Eigen::VectorXd N, dos, re_g;
};

bool any(const GridMask& m)
{
    return std::any_of(m.begin(), m.end(),
                       [](std::uint8_t v) { return v != 0; });
}


bool is_acoustic(Index band)
{
    return band >= gamma::FIRST_BAND && band < gamma::FIRST_BAND + 3;
}

void check_inputs(const PhononGrid& grid, const PhononOptions& o)
{
    if (o.max_depth < 0 || o.pair_max_depth < 0 ||
        o.acoustic_max_depth < 0)
        throw InvalidInput("the subdivision depths must be >= 0");
    if (o.fd_order != 2 && o.fd_order != 4)
        throw InvalidInput("fd_order must be 2 or 4");
    if (!(o.degenerate_tolerance >= 0.0) ||
        !std::isfinite(o.degenerate_tolerance))
        throw InvalidInput(
            "degenerate_tolerance must be finite and >= 0");
    const GridShape& s = grid.bands.shape();
    const Index n = grid.bands.n_bands();
    if (grid.eigenvectors) {
        const auto& e = *grid.eigenvectors;
        if (e.shape(0) != s[0] || e.shape(1) != s[1] ||
            e.shape(2) != s[2] || e.shape(3) != n || e.shape(4) != n)
            throw InvalidInput(fmt::format(
                "the eigenvectors must have shape (Na, Nb, Nc, n, n) = "
                "({}, {}, {}, {}, {})",
                s[0], s[1], s[2], n, n));
    }
    if (grid.velocities) {
        const auto& v = *grid.velocities;
        if (v.shape(0) != s[0] || v.shape(1) != s[1] ||
            v.shape(2) != s[2] || v.shape(3) != 3 || v.shape(4) != n ||
            v.shape(5) != n)
            throw InvalidInput(fmt::format(
                "the velocity matrices must have shape (Na, Nb, Nc, 3, "
                "n, n) = ({}, {}, {}, 3, {}, {})",
                s[0], s[1], s[2], n, n));
        if (!grid.eigenvectors)
            throw InvalidInput(
                "the velocity matrices need the eigenvectors");
    }
    if (o.gamma_acoustic_radius) {
        if (*o.gamma_acoustic_radius < 0)
            throw InvalidInput("gamma_acoustic_radius must be >= 0");
        if (!grid.eigenvectors || !grid.velocities)
            throw InvalidInput(
                "the acoustic treatment at Gamma needs the "
                "eigenvectors "
                "and the velocity matrices (their acoustic 3x3 block)");
        if (n < 3)
            throw InvalidInput("the acoustic treatment at Gamma needs "
                               "at least 3 bands");
    }
    if (!o.flexural_bands.empty() || o.n_flexural != 0)
        throw InvalidInput(
            "flexural_bands and n_flexural apply in one and "
            "two dimensions only (no flexural branches in a "
            "bulk crystal)");
}

} // namespace

namespace detail
{

// The bands with the acoustic ones (and their gradients) set to exactly 0
// at the Gamma node, whatever the input holds there, in owned row-major
// storage.
class ZeroedAtGamma
{
public:
    ZeroedAtGamma(const BandGrid& bands,
                  const std::array<Index, 3>& node)
    {
        const GridShape& s = bands.shape();
        const Index n = bands.n_bands();
        values_.resize(n * s.n_nodes());
        gradients_.resize(3 * values_.size());
        for (Index b = 0; b < n; ++b)
            for (Index p = 0; p < s.n_nodes(); ++p) {
                const auto [i, j, k] = s.unflat(p);
                const Index q = b * s.n_nodes() + p;
                const bool zero = is_acoustic(b) && i == node[0] &&
                                  j == node[1] && k == node[2];
                values_[q] = zero ? 0.0 : bands.value(b, i, j, k);
                for (int a = 0; a < 3; ++a)
                    gradients_[3 * q + a] =
                        zero ? 0.0 : bands.gradient(b, i, j, k, a);
            }
        grid_.emplace(StridedView<const double, 4>::row_major(
                          values_.data(), {n, s[0], s[1], s[2]}),
                      StridedView<const double, 5>::row_major(
                          gradients_.data(), {n, s[0], s[1], s[2], 3}));
    }
    ZeroedAtGamma(const ZeroedAtGamma&) = delete;
    ZeroedAtGamma& operator=(const ZeroedAtGamma&) = delete;

    const BandGrid& grid() const
    {
        return *grid_;
    }

private:
    std::vector<double> values_, gradients_;
    std::optional<BandGrid> grid_;
};

} // namespace detail

namespace
{

// A warning when the eigenvectors' gauge does not look periodic: the
// adjacent-node overlaps across the cell edge are clearly worse than next
// to it.
std::optional<std::string> gauge_warning(const blocks::GaugeCheck& g)
{
    if (std::isfinite(g.median_across_edge) &&
        g.median_across_edge < g.median_inside - 0.2)
        return fmt::format(
            "the eigenvectors do not look periodic in reduced "
            "coordinates "
            "(median subspace overlap {:.2f} across the cell edge vs "
            "{:.2f} inside); see remove_position_phases",
            g.median_across_edge, g.median_inside);
    return std::nullopt;
}

} // namespace

Index PhononRun::n_bands() const
{
    return std::count_if(
        channels.begin(), channels.end(),
        [](const Channel& c) { return c.size() == 1; });
}

std::string PhononRun::summary() const
{
    std::string out = report.summary() + "\n" + plan.summary();
    for (const auto& n : notes)
        out += "\nnote: " + n;
    for (const auto& w : warnings)
        out += "\nwarning: " + w;
    return out;
}

namespace detail
{

void add_warning(PhononRun& run, std::string w)
{
    if (std::find(run.warnings.begin(), run.warnings.end(), w) ==
        run.warnings.end())
        run.warnings.push_back(std::move(w));
}

PhononSetup phonon_setup(const PhononGrid& grid,
                         const PhononOptions& options)
{
    check_inputs(grid, options);
    const GridShape& shape = grid.bands.shape();
    const Index n_bands = grid.bands.n_bands();
    const Index n_cubes = shape.n_cubes();
    std::vector<std::string> warnings, notes;
    auto warn = [&](std::string w) {
        if (std::find(warnings.begin(), warnings.end(), w) ==
            warnings.end())
            warnings.push_back(std::move(w));
    };

    // --- Gamma: the acoustic bands checked, set to 0 at its node ----
    std::optional<std::array<Index, 3>> gamma_node;
    std::shared_ptr<ZeroedAtGamma> zeroed;
    if (options.gamma_acoustic_radius) {
        gamma_node = gamma::gamma_node(shape, grid.offset);
        const auto [gi, gj, gk] = *gamma_node;
        double at_gamma = 0.0, w_max = 0.0;
        for (Index b = 0; b < n_bands; ++b)
            for (Index p = 0; p < shape.n_nodes(); ++p) {
                const auto [i, j, k] = shape.unflat(p);
                w_max = std::max(
                    w_max, std::abs(grid.bands.value(b, i, j, k)));
            }
        std::vector<double> W_gamma;
        for (Index b = 0; b < 3; ++b) {
            W_gamma.push_back(grid.bands.value(b, gi, gj, gk));
            at_gamma = std::max(at_gamma, std::abs(W_gamma.back()));
        }
        if (at_gamma > 1e-6 * w_max)
            throw InvalidInput(fmt::format(
                "the acoustic bands are not ~0 at the node taken as "
                "Gamma "
                "({}, {}, {}) (max |W| = {:.3g}): is the grid offset "
                "right?",
                gi, gj, gk, at_gamma));
        notes.push_back(acoustic_at_gamma::note({0, 1, 2}, W_gamma));
        if (auto w = acoustic_at_gamma::warning(W_gamma, w_max))
            warn(std::move(*w));
        zeroed =
            std::make_shared<ZeroedAtGamma>(grid.bands, *gamma_node);
    }
    const BandGrid& bands = zeroed ? zeroed->grid() : grid.bands;
    const blocks::GradientOptions gradient_options{
        grid.velocities.has_value(), options.fd_order};

    // the blocks read the bands (as zeroed), eigenvectors and velocities
    std::optional<blocks::BlockInput> block_in;
    if (grid.eigenvectors)
        block_in = blocks::BlockInput{
            bands.values(), *grid.eigenvectors, grid.velocities};

    std::optional<gamma::IsolationReport> isolation;
    if (gamma_node) {
        // the nodes read: the model's box, and the stencils of the block
        // patches beyond it (radius >= 2)
        const int r = *options.gamma_acoustic_radius;
        isolation = gamma::check_isolation(
            *block_in, *gamma_node, gamma::BOX + (r >= 2 ? r : 0));
    }

    // --- detection and the per-cube plan -----------------------------
    DegeneracyReport report = diagnose_degeneracies(
        bands, options.alpha, options.max_point_span);
    const std::set<BandPair>* allowed =
        options.allowed_pairs ? &*options.allowed_pairs : nullptr;
    std::optional<std::vector<std::vector<double>>> gaps;
    if (options.resolve_conflicts)
        gaps = corner_gaps(bands);
    ChannelPlan plan = plan_channels(report, n_bands, allowed,
                                     gaps ? &*gaps : nullptr);

    // --- Gamma: the acoustic block takes over its cubes --------------
    std::optional<gamma::Model> model;
    std::vector<std::array<Index, 3>> acoustic_list;
    blocks::Block3Patches acoustic;
    if (gamma_node) {
        const blocks::BlockSource<3> block(*block_in,
                                           gamma::FIRST_BAND);
        blocks::check_block_velocities(block, bands.gradients());
        const GridMask box = gamma::box_cubes(shape, *gamma_node);
        GridMask region = gamma::gamma_region(
            shape, grid.offset, *options.gamma_acoustic_radius);
        // the window spans max(BOX, r + 1) cubes on each side of Gamma
        const Index extent = std::max<Index>(
            gamma::BOX, *options.gamma_acoustic_radius + 1);
        std::vector<int> spanned;
        for (int a = 0; a < 3; ++a)
            if (2 * extent >= shape[a])
                spanned.push_back(a);
        if (!spanned.empty())
            notes.push_back(fmt::format(
                "the acoustic window (gamma_acoustic_radius = {}) "
                "reaches the zone boundary along axes {}: the 3x3 "
                "block is meant for the cubes around Gamma, and at "
                "zone-boundary nodes where its bands touch with zero "
                "slope it can be inaccurate at energies just off "
                "theirs; "
                "a smaller radius keeps the window inside",
                *options.gamma_acoustic_radius,
                fmt::join(spanned, ", ")));
        for (Index p = 0; p < n_cubes; ++p)
            region[p] |= box[p];
        model = gamma::fit_model(*block_in, *gamma_node);
        for (Index p = 0; p < n_cubes; ++p)
            if (region[p] && !box[p])
                acoustic_list.push_back(shape.unflat(p));
        acoustic = blocks::block3_patches(
            *block_in, gamma::FIRST_BAND, acoustic_list,
            gradient_options, options.num_threads);
        if (auto w = gauge_warning(acoustic.gauge))
            warn(std::move(*w));

        GridMask keep = box;
        for (std::size_t c = 0; c < acoustic_list.size(); ++c)
            if (acoustic.overlap[c] >= options.min_overlap) {
                const auto& q = acoustic_list[c];
                keep[shape.flat(q[0], q[1], q[2])] = 1;
            }
        // The acoustic bands leave every other treatment in these cubes; a
        // pair sharing a band with them gives its other band back to the
        // per-band path there.
        for (Index b = 0; b < 3; ++b)
            for (Index p = 0; p < n_cubes; ++p)
                if (keep[p])
                    plan.single_cubes[b * n_cubes + p] = 0;
        std::map<BandPair, GridMask> pairs;
        for (auto& [pair, mask] : plan.pair_cubes) {
            if (is_acoustic(pair[0]) || is_acoustic(pair[1])) {
                for (Index b : pair)
                    if (!is_acoustic(b))
                        for (Index p = 0; p < n_cubes; ++p)
                            if (mask[p] && keep[p])
                                plan.single_cubes[b * n_cubes + p] = 1;
                for (Index p = 0; p < n_cubes; ++p)
                    if (keep[p])
                        mask[p] = 0;
            }
            if (any(mask))
                pairs.emplace(pair, std::move(mask));
        }
        plan.pair_cubes = std::move(pairs);
        GridMask rejected(n_cubes, 0);
        for (Index p = 0; p < n_cubes; ++p)
            rejected[p] = region[p] && !keep[p];
        plan.acoustic_cubes = std::move(keep);
        plan.acoustic_rejected_cubes = std::move(rejected);
    }

    // --- non-analytic at Gamma: every band but the acoustic ones ---
    std::optional<std::array<Index, 3>> polar_node;
    std::vector<Index> treated;
    if (options.nonanalytic_at_gamma) {
        std::optional<std::array<Index, 3>> node = gamma_node;
        if (!node) {
            try {
                node = gamma::gamma_node(shape, grid.offset);
            }
            catch (const InvalidInput&) {
                throw InvalidInput(
                    "nonanalytic_at_gamma needs Gamma as "
                    "a node of the grid");
            }
        }
        if (shape[0] < 7 || shape[1] < 7 || shape[2] < 7)
            throw InvalidInput("nonanalytic_at_gamma needs at least 7 "
                               "nodes along each axis");
        polar_node = node;
        // the acoustic bands (zero at Gamma) stay with their block, or
        // with the cubes without it: their value at Gamma is not fitted,
        // and a fit a hair below zero would make omega vanish away from
        // Gamma
        const auto [g0, g1, g2] = *node;
        double scale = 0.0;
        for (Index b = 0; b < n_bands; ++b)
            for (Index i = 0; i < shape[0]; ++i)
                for (Index j = 0; j < shape[1]; ++j)
                    for (Index k = 0; k < shape[2]; ++k)
                        scale = std::max(
                            scale,
                            std::abs(grid.bands.value(b, i, j, k)));
        for (Index b = gamma_node ? 3 : 0; b < n_bands; ++b)
            if (std::abs(grid.bands.value(b, g0, g1, g2)) >
                1e-6 * scale)
                treated.push_back(b);
        // more than two bands degenerate at Gamma stay with the patches
        std::vector<polar::GammaLimits> limits;
        std::vector<double> at_gamma;
        for (Index b : treated)
            limits.push_back(polar::gamma_limits(
                polar::band_model(bands, b, *node)));
        for (Index b : treated)
            at_gamma.push_back(bands.value(b, g0, g1, g2));
        std::vector<std::uint8_t> crowded(n_bands, 0);
        for (const auto& group :
             polar::crowded_at_gamma(limits, at_gamma)) {
            std::vector<Index> members;
            for (std::size_t i : group) {
                members.push_back(treated[i]);
                crowded[treated[i]] = 1;
            }
            warn(polar::crowded_warning(members));
        }
        treated.erase(
            std::remove_if(treated.begin(), treated.end(),
                           [&](Index b) { return crowded[b]; }),
            treated.end());
    }
    std::vector<polar::PairModelOf<polar::HybridModel<3>>> polar_pairs;
    if (!treated.empty()) {
        // the bands' cubes within two steps of Gamma go to their models
        // (beyond them no patch reads the Gamma node)
        const GridMask box = gamma::box_cubes(shape, *polar_node);
        auto is_treated = [&](Index b) {
            return std::find(treated.begin(), treated.end(), b) !=
                   treated.end();
        };
        // two adjacent treated bands through their block's model when it
        // follows them at the fit's nodes better than their own models do
        // (with eigenvectors, and a frame that holds over the fit's
        // nodes): the pairs disjoint, the largest gain first
        std::vector<std::uint8_t> in_pair(n_bands, 0);
        if (block_in) {
            std::vector<std::pair<
                double, polar::PairModelOf<polar::HybridModel<3>>>>
                candidates;
            for (Index b = 0; b + 1 < n_bands; ++b) {
                if (!is_treated(b) || !is_treated(b + 1))
                    continue;
                polar::PairModelOf<polar::HybridModel<3>> model =
                    polar::pair_model(bands, *block_in, b, *polar_node,
                                      gradient_options);
                if (model.overlap < options.min_overlap)
                    continue;
                const double gain = polar::pair_gain(
                    model, polar::band_model(bands, b, *polar_node),
                    polar::band_model(bands, b + 1, *polar_node));
                if (gain > 1.0)
                    candidates.push_back({gain, std::move(model)});
            }
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const auto& a, const auto& b) {
                                 return a.first > b.first;
                             });
            for (auto& [gain, model] : candidates) {
                const Index b = model.band;
                if (in_pair[b] || in_pair[b + 1])
                    continue;
                const polar::RangeCheck r = polar::check_range(model);
                if (!r.ok) {
                    warn(polar::range_warning(
                        fmt::format("the pair ({}, {})", b, b + 1), r));
                    continue;
                }
                in_pair[b] = in_pair[b + 1] = 1;
                polar_pairs.push_back(std::move(model));
            }
            treated.erase(std::remove_if(
                              treated.begin(), treated.end(),
                              [&](Index b) { return in_pair[b] != 0; }),
                          treated.end());
        }
        // a band whose model fails the range check goes through the
        // patches near Gamma
        treated.erase(
            std::remove_if(treated.begin(), treated.end(),
                           [&](Index b) {
                               const polar::RangeCheck r =
                                   polar::check_range(polar::band_model(
                                       bands, b, *polar_node));
                               if (!r.ok)
                                   warn(polar::range_warning(
                                       fmt::format("band {}", b), r));
                               return !r.ok;
                           }),
            treated.end());
        auto in_box_model = [&](Index b) {
            return is_treated(b) || in_pair[b];
        };
        // any other pair with such a band leaves the box, its bands going
        // per band there
        std::map<BandPair, GridMask> pairs;
        for (auto& [pair, mask] : plan.pair_cubes) {
            if (in_box_model(pair[0]) || in_box_model(pair[1]))
                for (Index p = 0; p < n_cubes; ++p)
                    if (mask[p] && box[p]) {
                        mask[p] = 0;
                        for (Index b : pair)
                            plan.single_cubes[b * n_cubes + p] = 1;
                    }
            if (any(mask))
                pairs.emplace(pair, std::move(mask));
        }
        plan.pair_cubes = std::move(pairs);
        for (Index b = 0; b < n_bands; ++b)
            if (in_box_model(b))
                for (Index p = 0; p < n_cubes; ++p)
                    if (box[p])
                        plan.single_cubes[b * n_cubes + p] = 0;
        // the acoustic block keeps its cubes
        if (plan.acoustic_cubes)
            for (Index b = 0; b < 3; ++b)
                for (Index p = 0; p < n_cubes; ++p)
                    if ((*plan.acoustic_cubes)[p])
                        plan.single_cubes[b * n_cubes + p] = 0;
    }

    // --- pairs: the blocks' patches, where the subspace is smooth ---
    std::map<BandPair, blocks::PairPatches> pair_patches;
    if (!plan.pair_cubes.empty() && !block_in) {
        std::vector<std::string> names;
        for (const auto& [pair, mask] : plan.pair_cubes)
            names.push_back(fmt::format("({}, {})", pair[0], pair[1]));
        warn(fmt::format("band pairs {} touch on extended sets but no "
                         "eigenvectors were "
                         "given; integrating them per band (expect "
                         "kink-induced errors "
                         "there)",
                         fmt::join(names, ", ")));
        plan.pair_cubes.clear();
        std::fill(plan.single_cubes.begin(), plan.single_cubes.end(),
                  1);
    }
    else if (!plan.pair_cubes.empty()) {
        std::map<BandPair, GridMask> kept;
        for (const auto& [pair, mask] : plan.pair_cubes) {
            blocks::check_block_velocities(
                blocks::BlockSource<2>(*block_in, pair[0]),
                bands.gradients());
            blocks::PairPatches pp = blocks::pair_patches(
                *block_in, bands.gradients(), pair[0], mask.data(),
                gradient_options, options.num_threads);
            if (auto w = gauge_warning(pp.gauge))
                warn(std::move(*w));
            GridMask keep(n_cubes, 0), rejected(n_cubes, 0);
            for (Index p = 0; p < n_cubes; ++p) {
                if (!mask[p])
                    continue;
                keep[p] = pp.overlap[p] >= options.min_overlap;
                rejected[p] = !keep[p];
                if (rejected[p])
                    for (Index b : pair)
                        plan.single_cubes[b * n_cubes + p] = 1;
            }
            plan.rejected_cubes[pair] = std::move(rejected);
            if (any(keep)) {
                kept.emplace(pair, std::move(keep));
                pair_patches.emplace(pair, std::move(pp));
            }
        }
        plan.pair_cubes = std::move(kept);
    }

    PhononSetup setup{PhononRun{{},
                                std::move(report),
                                std::move(plan),
                                {},
                                std::nullopt,
                                std::move(warnings),
                                std::move(notes)}};
    setup.zeroed = std::move(zeroed);
    setup.bands = setup.zeroed ? &setup.zeroed->grid() : &grid.bands;
    setup.gradient_options = gradient_options;
    setup.block_in = block_in;
    setup.gamma_node = gamma_node;
    setup.isolation = isolation;
    setup.model = std::move(model);
    setup.acoustic_list = std::move(acoustic_list);
    setup.acoustic = std::move(acoustic);
    setup.pair_patches = std::move(pair_patches);
    setup.polar_node = polar_node;
    setup.polar_bands = std::move(treated);
    setup.polar_pairs = std::move(polar_pairs);
    return setup;
}

} // namespace detail

namespace
{

// N, g and (with want_re_g) Re G per channel in W, and what the run did:
// the one implementation behind phonon_dos and phonon_greens.
struct PhononIntegrals : PhononRun
{
    BandArray N, dos, re_g; // (n_channels, n_W)
};

PhononIntegrals phonon_integrals(
    const PhononGrid& grid,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const PhononOptions& options, bool want_re_g)
{
    detail::PhononSetup setup = detail::phonon_setup(grid, options);
    const GridShape& shape = grid.bands.shape();
    const Index n_bands = grid.bands.n_bands();
    const Index n_cubes = shape.n_cubes();
    const Index n_e = energies.size();
    const double scale = shape.cube_volume() * options.volume_prefactor;
    const BandGrid& bands = *setup.bands;
    const ChannelPlan& plan = setup.run.plan;
    const auto& pair_patches = setup.pair_patches;
    const auto& gamma_node = setup.gamma_node;
    const auto& isolation = setup.isolation;
    const auto& model = setup.model;
    const auto& acoustic_list = setup.acoustic_list;
    const auto& acoustic = setup.acoustic;

    // --- integration -------------------------------------------------
    std::map<Channel, ChannelResult> per_channel;
    {
        const BandCubeMask single = BandCubeMask::row_major(
            plan.single_cubes.data(),
            {n_bands, shape[0], shape[1], shape[2]});
        SpectraOptions so;
        so.max_depth = options.max_depth;
        so.volume_prefactor = options.volume_prefactor;
        so.num_threads = options.num_threads;
        const BandIntegrals s =
            band_integrals(bands, energies, so, &single, want_re_g);
        for (Index b = 0; b < n_bands; ++b)
            per_channel[{b}] = {s.N.row(b).transpose(),
                                s.dos.row(b).transpose(),
                                s.re_g.row(b).transpose()};
    }

    // the bands that jump at Gamma, in the box around it
    if (!setup.polar_bands.empty()) {
        const std::vector<double> e(energies.data(),
                                    energies.data() + n_e);
        for (Index b : setup.polar_bands) {
            const polar::ModelIntegral r = polar::integrate(
                polar::band_model(bands, b, *setup.polar_node), e,
                want_re_g, options.num_threads);
            ChannelResult& c = per_channel[{b}];
            for (Index w = 0; w < n_e; ++w) {
                c.N[w] += scale * r.N[w];
                c.dos[w] += scale * r.dos[w];
                c.re_g[w] += scale * r.re_g[w];
            }
        }
    }

    std::map<BandPair, BlockStats> pair_stats;
    for (const auto& [pair, pp] : pair_patches) {
        const GridMask& mask = plan.pair_cubes.at(pair);
        std::vector<PairPatch> patches;
        for (Index p = 0; p < n_cubes; ++p)
            if (mask[p])
                patches.push_back(
                    {pp.S[p].data(),
                     {pp.v[p][0].data(), pp.v[p][1].data(),
                      pp.v[p][2].data()}});
        ChannelResult r{Eigen::VectorXd(n_e), Eigen::VectorXd(n_e),
                        Eigen::VectorXd(n_e)};
        PairScanStats st;
        scan_pair_patches(patches, energies.data(),
                          static_cast<int>(n_e), options.pair_max_depth,
                          options.num_threads, r.N.data(),
                          r.re_g.data(), r.dos.data(), &st, want_re_g);
        r.N *= scale;
        r.dos *= scale;
        r.re_g *= scale;
        per_channel[{pair[0], pair[1]}] = std::move(r);
        pair_stats[pair] = {static_cast<Index>(patches.size()),
                            st.n_leaves, st.n_uncertified,
                            st.uncertified_volume *
                                shape.cube_volume()};
    }

    std::optional<GammaStats> gamma_stats;
    if (gamma_node) {
        const gamma::ModelIntegral m = gamma::integrate_model(
            *model, shape, energies, options.volume_prefactor,
            gamma::BOX, 24, options.num_threads, want_re_g);
        ChannelResult r{m.N, m.dos, m.re_g};
        GammaStats gs;
        gs.radius = isolation->radius;
        gs.min_gap = isolation->min_gap;
        gs.min_overlap = isolation->min_overlap;
        gs.min_frame_overlap = isolation->min_frame_overlap;
        gs.fit_residual = model->residual;
        gs.n_rays = m.n_rays;
        gs.model_cubes = 8 * gamma::BOX * gamma::BOX * gamma::BOX;
        std::vector<Block3Patch> patches;
        for (std::size_t c = 0; c < acoustic_list.size(); ++c) {
            const auto& q = acoustic_list[c];
            if (!(*plan.acoustic_cubes)[shape.flat(q[0], q[1], q[2])])
                continue;
            Block3Patch patch;
            for (int k = 0; k < BLOCK3_COMPONENTS; ++k)
                patch.H[k] = acoustic.coeffs[c][k].data();
            patches.push_back(patch);
        }
        if (!patches.empty()) {
            Eigen::VectorXd N(n_e), dos(n_e), re_g(n_e);
            Block3ScanStats st;
            scan_block3_patches(
                patches, energies.data(), static_cast<int>(n_e),
                options.acoustic_max_depth, options.num_threads,
                N.data(), re_g.data(), dos.data(), &st, want_re_g);
            r.N += scale * N;
            r.dos += scale * dos;
            r.re_g += scale * re_g;
            gs.patches = {static_cast<Index>(patches.size()),
                          st.n_leaves, st.n_uncertified,
                          st.uncertified_volume * shape.cube_volume()};
        }
        per_channel[{0, 1, 2}] = std::move(r);
        gamma_stats = gs;
    }

    // the pairs through their blocks' polar fits, in the box around Gamma
    if (!setup.polar_pairs.empty()) {
        const std::vector<double> e(energies.data(),
                                    energies.data() + n_e);
        for (const polar::PairModelOf<polar::HybridModel<3>>& m :
             setup.polar_pairs) {
            const polar::ModelIntegral r =
                polar::integrate(m, e, want_re_g, options.num_threads);
            const Channel ch{m.band, m.band + 1};
            if (!per_channel.count(ch))
                per_channel[ch] = {Eigen::VectorXd::Zero(n_e),
                                   Eigen::VectorXd::Zero(n_e),
                                   Eigen::VectorXd::Zero(n_e)};
            ChannelResult& c = per_channel[ch];
            for (Index w = 0; w < n_e; ++w) {
                c.N[w] += scale * r.N[w];
                c.dos[w] += scale * r.dos[w];
                c.re_g[w] += scale * r.re_g[w];
            }
        }
    }

    // --- channels, sorted by (lowest band, size) ---------------------
    std::vector<Channel> channels;
    for (const auto& [c, r] : per_channel)
        channels.push_back(c);
    std::sort(channels.begin(), channels.end(),
              [](const Channel& a, const Channel& b) {
                  return std::make_pair(a.front(), a.size()) <
                         std::make_pair(b.front(), b.size());
              });
    const Index n_ch = static_cast<Index>(channels.size());
    BandArray N(n_ch, n_e), dos(n_ch, n_e), re_g(n_ch, n_e);
    for (Index c = 0; c < n_ch; ++c) {
        const ChannelResult& r = per_channel.at(channels[c]);
        N.row(c) = r.N.transpose();
        dos.row(c) = r.dos.transpose();
        re_g.row(c) = r.re_g.transpose();
    }
    PhononIntegrals out{std::move(setup.run), std::move(N),
                        std::move(dos), std::move(re_g)};
    out.channels = std::move(channels);
    out.pair_stats = std::move(pair_stats);
    out.gamma_stats = gamma_stats;
    return out;
}

} // namespace

PhononDos phonon_dos(const PhononGrid& grid,
                     const Eigen::Ref<const Eigen::VectorXd>& omega,
                     const PhononOptions& options)
{
    // W = omega^2 (-omega^2 for imaginary modes, as negative frequencies)
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    PhononIntegrals r = phonon_integrals(grid, W, options, false);
    PhononDos out{std::move(static_cast<PhononRun&>(r)), omega,
                  std::move(r.N), std::move(r.dos)};
    // g(omega) = g_W(W) |dW/domega| = 2 |omega| g_W(omega^2)
    for (Index e = 0; e < omega.size(); ++e)
        out.dos.col(e) *= 2.0 * std::abs(omega[e]);
    return out;
}

PhononGreens phonon_greens(const PhononGrid& grid,
                           const Eigen::Ref<const Eigen::VectorXd>& W,
                           const PhononOptions& options)
{
    PhononIntegrals r = phonon_integrals(grid, W, options, true);
    return PhononGreens{std::move(static_cast<PhononRun&>(r)), W,
                        std::move(r.re_g), -pi * r.dos};
}

PhononVelocityDos phonon_velocity_dos(
    const PhononGrid& grid,
    const Eigen::Ref<const Eigen::VectorXd>& omega,
    const PhononOptions& options)
{
    // W = omega^2 (-omega^2 for imaginary modes), as phonon_dos
    const Eigen::VectorXd W = omega.cwiseProduct(omega.cwiseAbs());
    detail::PhononSetup setup = detail::phonon_setup(grid, options);
    const GridShape& shape = grid.bands.shape();
    const Index n_bands = grid.bands.n_bands();
    const Index n_cubes = shape.n_cubes();
    const Index n_e = W.size();
    const double scale = shape.cube_volume() * options.volume_prefactor;
    const ChannelPlan& plan = setup.run.plan;
    // the scans' gradients are along the grid's index axes (a cube is one
    // step): d/du_a = N_a d/dx_a
    static constexpr int A_[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int B_[6] = {0, 1, 2, 2, 2, 1};
    double reduced[6];
    for (int q = 0; q < 6; ++q)
        reduced[q] = double(shape[A_[q]]) * double(shape[B_[q]]);

    struct Result
    {
        std::array<Eigen::VectorXd, 6> t;
        Eigen::VectorXd dos;
    };
    std::map<Channel, Result> per_channel;
    {
        const BandCubeMask single = BandCubeMask::row_major(
            plan.single_cubes.data(),
            {n_bands, shape[0], shape[1], shape[2]});
        SpectraOptions so;
        so.max_depth = options.max_depth;
        so.volume_prefactor = options.volume_prefactor;
        so.num_threads = options.num_threads;
        // already in reduced coordinates and scaled
        const BandVelocityDos v =
            band_velocity_dos(*setup.bands, W, so, &single);
        for (Index b = 0; b < n_bands; ++b) {
            Result r;
            for (int q = 0; q < 6; ++q)
                r.t[q] = v.tensor[q].row(b).transpose();
            r.dos = v.dos.row(b).transpose();
            per_channel[{b}] = std::move(r);
        }
    }
    // a scan's (6, n_e) and (n_e) in index units and cube volume
    auto from_scan = [&](const std::vector<double>& t,
                         const std::vector<double>& dos,
                         double factor) {
        Result r;
        for (int q = 0; q < 6; ++q)
            r.t[q] = factor * reduced[q] *
                     Eigen::Map<const Eigen::VectorXd>(
                         t.data() + q * n_e, n_e);
        r.dos =
            factor * Eigen::Map<const Eigen::VectorXd>(dos.data(), n_e);
        return r;
    };
    if (!setup.polar_bands.empty()) {
        const std::vector<double> e(W.data(), W.data() + n_e);
        for (Index b : setup.polar_bands) {
            const polar::ModelVelocity mv = polar::integrate_velocity(
                polar::band_model(*setup.bands, b, *setup.polar_node),
                e, options.num_threads);
            const Result add = from_scan(mv.tensor, mv.dos, scale);
            Result& r = per_channel.at({b});
            for (int q = 0; q < 6; ++q)
                r.t[q] += add.t[q];
            r.dos += add.dos;
        }
    }
    for (const auto& [pair, pp] : setup.pair_patches) {
        const GridMask& mask = plan.pair_cubes.at(pair);
        std::vector<PairPatch> patches;
        for (Index p = 0; p < n_cubes; ++p)
            if (mask[p])
                patches.push_back(
                    {pp.S[p].data(),
                     {pp.v[p][0].data(), pp.v[p][1].data(),
                      pp.v[p][2].data()}});
        std::vector<double> t(6 * n_e), dos(n_e);
        scan_pair_velocity(patches, W.data(), static_cast<int>(n_e),
                           options.pair_max_depth, options.num_threads,
                           t.data(), dos.data());
        per_channel[{pair[0], pair[1]}] = from_scan(t, dos, scale);
    }
    if (!setup.polar_pairs.empty()) {
        const std::vector<double> e(W.data(), W.data() + n_e);
        for (const polar::PairModelOf<polar::HybridModel<3>>& m :
             setup.polar_pairs) {
            const polar::ModelVelocity mv =
                polar::integrate_velocity(m, e, options.num_threads);
            const Result add = from_scan(mv.tensor, mv.dos, scale);
            const Channel ch{m.band, m.band + 1};
            if (!per_channel.count(ch)) {
                per_channel[ch] = add;
                continue;
            }
            Result& r = per_channel.at(ch);
            for (int q = 0; q < 6; ++q)
                r.t[q] += add.t[q];
            r.dos += add.dos;
        }
    }
    if (setup.gamma_node) {
        const gamma::ModelVelocity m = gamma::integrate_model_velocity(
            *setup.model, shape, W, options.volume_prefactor,
            gamma::BOX, 24, options.num_threads);
        Result r;
        for (int q = 0; q < 6; ++q)
            r.t[q] = reduced[q] * m.tensor[q];
        r.dos = m.dos;
        std::vector<Block3Patch> patches;
        for (std::size_t c = 0; c < setup.acoustic_list.size(); ++c) {
            const auto& q = setup.acoustic_list[c];
            if (!(*plan.acoustic_cubes)[shape.flat(q[0], q[1], q[2])])
                continue;
            Block3Patch patch;
            for (int k = 0; k < BLOCK3_COMPONENTS; ++k)
                patch.H[k] = setup.acoustic.coeffs[c][k].data();
            patches.push_back(patch);
        }
        if (!patches.empty()) {
            std::vector<double> t(6 * n_e), dos(n_e);
            scan_block3_velocity(
                patches, W.data(), static_cast<int>(n_e),
                options.acoustic_max_depth, options.num_threads,
                t.data(), dos.data());
            const Result b = from_scan(t, dos, scale);
            for (int q = 0; q < 6; ++q)
                r.t[q] += b.t[q];
            r.dos += b.dos;
        }
        per_channel[{0, 1, 2}] = std::move(r);
    }

    // channels as phonon_integrals'; omega: M_W / (2 |omega|), 2 |omega| g_W
    std::vector<Channel> channels;
    for (const auto& [c, r] : per_channel)
        channels.push_back(c);
    std::sort(channels.begin(), channels.end(),
              [](const Channel& a, const Channel& b) {
                  return std::make_pair(a.front(), a.size()) <
                         std::make_pair(b.front(), b.size());
              });
    const Index n_ch = static_cast<Index>(channels.size());
    PhononVelocityDos out{std::move(setup.run), omega, {}, {}};
    out.channels = channels;
    out.tensor.assign(6, BandArray::Zero(n_ch, n_e));
    out.dos = BandArray::Zero(n_ch, n_e);
    for (Index c = 0; c < n_ch; ++c) {
        const Result& r = per_channel.at(channels[c]);
        for (Index e = 0; e < n_e; ++e) {
            const double w = std::abs(omega[e]);
            if (w == 0.0)
                continue;
            for (int q = 0; q < 6; ++q)
                out.tensor[q](c, e) = r.t[q][e] / (2.0 * w);
            out.dos(c, e) = 2.0 * w * r.dos[e];
        }
    }
    return out;
}

} // namespace tres_serols
