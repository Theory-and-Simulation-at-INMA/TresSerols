#include "tres_serols/symmetry.hpp"

#include "tres_serols/errors.hpp"

#include <spglib.h>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>

namespace tres_serols
{

namespace
{

constexpr double TWO_PI = 2.0 * M_PI;
using Complex = std::complex<double>;

// spglib's dataset, freed on every path
using Dataset =
    std::unique_ptr<SpglibDataset, decltype(&spg_free_dataset)>;

// numpy.allclose (rtol 1e-5, atol 1e-8)
bool allclose(const Eigen::RowVector3d& a, const Eigen::RowVector3d& b)
{
    for (int i = 0; i < 3; ++i)
        if (std::abs(a(i) - b(i)) > 1e-8 + 1e-5 * std::abs(b(i)))
            return false;
    return true;
}

// a grid step s (node-index units) maps to the step (s/Ns) R^-1 Ns
Eigen::RowVector3d step_image(const CrystalSymmetry& sym,
                              const GridShape& shape,
                              const Eigen::RowVector3d& s, int op)
{
    Eigen::RowVector3d q;
    for (int a = 0; a < 3; ++a)
        q(a) = s(a) / static_cast<double>(shape[a]);
    Eigen::RowVector3d r = q * sym.inverse_rotation(op).cast<double>();
    for (int a = 0; a < 3; ++a)
        r(a) *= static_cast<double>(shape[a]);
    return r;
}

// the 13 grid directions up to sign
std::vector<Eigen::RowVector3d> directions()
{
    std::vector<Eigen::RowVector3d> out;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b)
            for (int c = -1; c <= 1; ++c)
                if (std::make_tuple(a, b, c) > std::make_tuple(0, 0, 0))
                    out.emplace_back(a, b, c);
    return out;
}

// cubes (row-major index) whose closed box contains the grid segment from
// node A to A + s, s in {-1, 0, 1}^3
std::vector<Index> cubes_containing_segment(
    const std::array<Index, 3>& A, const Eigen::RowVector3d& s,
    const GridShape& shape)
{
    std::array<std::vector<Index>, 3> choices;
    for (int a = 0; a < 3; ++a) {
        const int sa = static_cast<int>(std::lround(s(a)));
        if (sa != 0)
            choices[a] = {A[a] + std::min(0, sa)};
        else
            choices[a] = {A[a] - 1, A[a]};
    }
    std::vector<Index> out;
    for (Index i : choices[0])
        for (Index j : choices[1])
            for (Index k : choices[2])
                out.push_back(shape.flat(i, j, k));
    return out;
}

// (d*d) real-linear basis of d x d Hermitian matrices
std::vector<Eigen::MatrixXcd> hermitian_basis(Index d)
{
    std::vector<Eigen::MatrixXcd> basis;
    for (Index i = 0; i < d; ++i) {
        Eigen::MatrixXcd m = Eigen::MatrixXcd::Zero(d, d);
        m(i, i) = 1.0;
        basis.push_back(m);
    }
    for (Index i = 0; i < d; ++i)
        for (Index j = i + 1; j < d; ++j) {
            Eigen::MatrixXcd m = Eigen::MatrixXcd::Zero(d, d);
            m(i, j) = m(j, i) = 1.0;
            basis.push_back(m);
            m = Eigen::MatrixXcd::Zero(d, d);
            m(i, j) = Complex(0.0, 1.0);
            m(j, i) = Complex(0.0, -1.0);
            basis.push_back(m);
        }
    return basis;
}

} // namespace

// --- CrystalSymmetry ---------------------------------------------------------

CrystalSymmetry CrystalSymmetry::from_cell(
    const Eigen::Matrix3d& lattice, const Eigen::MatrixX3d& positions,
    const std::vector<int>& numbers, double symprec)
{
    const Index n_atoms = positions.rows();
    if (n_atoms < 1 || static_cast<Index>(numbers.size()) != n_atoms)
        throw InvalidInput(
            "positions (n_atoms, 3) and numbers (n_atoms) disagree");
    double lat[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            lat[i][j] =
                lattice(j, i); // spglib: lattice vectors as columns
    std::vector<double> pos(3 * n_atoms);
    for (Index a = 0; a < n_atoms; ++a)
        for (int i = 0; i < 3; ++i)
            pos[3 * a + i] = positions(a, i);
    const Dataset ds(
        spg_get_dataset(
            lat, reinterpret_cast<double (*)[3]>(pos.data()),
            numbers.data(), static_cast<int>(n_atoms), symprec),
        &spg_free_dataset);
    if (!ds)
        throw InvalidInput(fmt::format(
            "spglib could not determine the symmetry of the cell: {}",
            spg_get_error_message(spg_get_error_code())));

    CrystalSymmetry sym;
    sym.lattice_ = lattice;
    sym.positions_ = positions;
    sym.numbers_ = numbers;
    sym.international_ = ds->international_symbol;
    sym.number_ = ds->spacegroup_number;
    const Eigen::Matrix3d At = lattice.transpose();
    const Eigen::Matrix3d At_inv = At.inverse();
    const double tol = 10.0 * symprec;
    for (int k = 0; k < ds->n_operations; ++k) {
        Matrix3i R;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                R(i, j) = ds->rotations[k][i][j];
        const Eigen::Vector3d t(ds->translations[k][0],
                                ds->translations[k][1],
                                ds->translations[k][2]);
        sym.rotations_.push_back(R);
        sym.inverse_.push_back(R.cast<double>()
                                   .inverse()
                                   .array()
                                   .round()
                                   .cast<int>()
                                   .matrix());
        sym.translations_.push_back(t);
        sym.rotations_cart_.push_back(At * R.cast<double>() * At_inv);
        std::vector<Index> perm(n_atoms);
        std::vector<Eigen::Vector3i> shifts(n_atoms);
        for (Index a = 0; a < n_atoms; ++a) {
            const Eigen::Vector3d image =
                R.cast<double>() * positions.row(a).transpose() + t;
            Index found = -1, n_found = 0;
            for (Index b = 0; b < n_atoms; ++b) {
                const Eigen::Vector3d diff =
                    image - positions.row(b).transpose();
                const double off =
                    (diff - diff.array().round().matrix())
                        .cwiseAbs()
                        .maxCoeff();
                if (off < tol && numbers[b] == numbers[a]) {
                    ++n_found;
                    found = b;
                    shifts[a] =
                        diff.array().round().cast<int>().matrix();
                }
            }
            if (n_found != 1)
                throw InvalidInput(
                    fmt::format("operation {} does not map atom {} "
                                "onto a unique atom",
                                k, a));
            perm[a] = found;
        }
        sym.permutation_.push_back(std::move(perm));
        sym.lattice_shifts_.push_back(std::move(shifts));
    }
    return sym;
}

int CrystalSymmetry::identity() const
{
    for (int k = 0; k < n_ops(); ++k) {
        if (rotations_[k] != Matrix3i::Identity())
            continue;
        bool zero = true;
        for (int i = 0; i < 3; ++i) {
            double r = std::fmod(translations_[k](i) + 0.5, 1.0);
            if (r < 0)
                r += 1.0;
            zero = zero && std::abs(r - 0.5) <= 1e-8;
        }
        if (zero)
            return k;
    }
    return -1;
}

Eigen::RowVector3d CrystalSymmetry::rotate_q(
    const Eigen::RowVector3d& q, int op) const
{
    return q * inverse_[op].cast<double>();
}

Eigen::MatrixXcd CrystalSymmetry::representation(
    const Eigen::RowVector3d& q, int op, int dof) const
{
    const Eigen::RowVector3d q_new = rotate_q(q, op);
    const Eigen::MatrixXd block =
        dof == 3 ? Eigen::MatrixXd(rotations_cart_[op])
                 : Eigen::MatrixXd::Identity(dof, dof);
    const Index n = dof * n_atoms();
    Eigen::MatrixXcd G = Eigen::MatrixXcd::Zero(n, n);
    for (Index a = 0; a < n_atoms(); ++a) {
        const Index b = permutation_[op][a];
        const double phase =
            -TWO_PI *
            q_new.dot(
                lattice_shifts_[op][a].cast<double>().transpose());
        G.block(b * dof, a * dof, dof, dof) =
            std::polar(1.0, phase) * block.cast<Complex>();
    }
    return G;
}

// --- little groups, commutants, degenerate sets ----------------------------

LittleGroups little_groups_on_grid(const CrystalSymmetry& sym,
                                   const GridShape& s)
{
    const Index n = s.n_nodes();
    const int n_ops = sym.n_ops();
    LittleGroups lg{std::vector<std::uint8_t>(n * n_ops, 0),
                    std::vector<std::uint8_t>(n * n_ops, 0)};
    auto integer_mod = [&](const Eigen::RowVector3d& d) {
        for (int a = 0; a < 3; ++a) {
            if (std::abs(d(a) - std::round(d(a))) >= 1e-9)
                return false;
            if (static_cast<Index>(std::llround(d(a))) % s[a] != 0)
                return false;
        }
        return true;
    };
    for (Index p = 0; p < n; ++p) {
        const auto idx = s.unflat(p);
        const Eigen::RowVector3d x(static_cast<double>(idx[0]),
                                   static_cast<double>(idx[1]),
                                   static_cast<double>(idx[2]));
        for (int op = 0; op < n_ops; ++op) {
            const Eigen::RowVector3d img = step_image(sym, s, x, op);
            lg.unitary[p * n_ops + op] = integer_mod(img - x);
            lg.antiunitary[p * n_ops + op] = integer_mod(img + x);
        }
    }
    return lg;
}

std::vector<Eigen::MatrixXcd> hermitian_commutant(
    const std::vector<Eigen::MatrixXcd>& unitary,
    const std::vector<Eigen::MatrixXcd>& antiunitary, double tol)
{
    Index d = 1;
    if (!unitary.empty())
        d = unitary.front().rows();
    else if (!antiunitary.empty())
        d = antiunitary.front().rows();
    const auto B = hermitian_basis(d);
    const Index nb = B.size();
    const Index n_cons =
        2 * d * d *
        static_cast<Index>(unitary.size() + antiunitary.size());
    auto normalized = [](const Eigen::MatrixXcd& X) {
        return Eigen::MatrixXcd(X / X.norm());
    };
    if (n_cons == 0) {
        std::vector<Eigen::MatrixXcd> out;
        for (const auto& X : B)
            out.push_back(normalized(X));
        return out;
    }
    Eigen::MatrixXd A(n_cons, nb);
    for (Index c = 0; c < nb; ++c) {
        std::vector<Complex> r;
        for (const auto& M : unitary) {
            const Eigen::MatrixXcd D = M * B[c] - B[c] * M;
            for (Index i = 0; i < d; ++i)
                for (Index j = 0; j < d; ++j)
                    r.push_back(D(i, j));
        }
        for (const auto& M : antiunitary) {
            const Eigen::MatrixXcd D = M * B[c].conjugate() - B[c] * M;
            for (Index i = 0; i < d; ++i)
                for (Index j = 0; j < d; ++j)
                    r.push_back(D(i, j));
        }
        const Index m = r.size();
        for (Index i = 0; i < m; ++i) {
            A(i, c) = r[i].real();
            A(m + i, c) = r[i].imag();
        }
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    const auto& sv = svd.singularValues();
    const double cut =
        tol * std::max(sv.size() ? sv.maxCoeff() : 0.0, 1.0);
    Index rank = 0;
    for (Index i = 0; i < sv.size(); ++i)
        rank += sv(i) > cut;
    std::vector<Eigen::MatrixXcd> out;
    for (Index k = rank; k < nb; ++k) {
        Eigen::MatrixXcd X = Eigen::MatrixXcd::Zero(d, d);
        for (Index c = 0; c < nb; ++c)
            X += svd.matrixV()(c, k) * B[c];
        out.push_back(normalized(X));
    }
    return out;
}

std::vector<Eigen::MatrixXcd> invariant_decomposition(
    const std::vector<Eigen::MatrixXcd>& unitary,
    const std::vector<Eigen::MatrixXcd>& antiunitary, double tol,
    unsigned seed)
{
    const auto X = hermitian_commutant(unitary, antiunitary, tol);
    const Index d = X.front().rows();
    if (X.size() <= 1)
        return {Eigen::MatrixXcd::Identity(d, d)};
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal;
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(d, d);
    for (const auto& x : X)
        H += normal(rng) * x;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(H);
    const auto& w = es.eigenvalues();
    const double scale = std::max(w.cwiseAbs().maxCoeff(), 1.0);
    std::vector<Eigen::MatrixXcd> groups;
    Index start = 0;
    for (Index i = 1; i <= d; ++i)
        if (i == d || w(i) - w(i - 1) > 1e-6 * scale) {
            groups.push_back(
                es.eigenvectors().middleCols(start, i - start));
            start = i;
        }
    return groups;
}

std::vector<std::vector<Index>> degenerate_sets(
    const std::vector<double>& W, double rtol, double atol)
{
    double scale = 1e-300;
    for (double w : W)
        scale = std::max(scale, std::abs(w));
    const double tol = atol >= 0 ? atol : rtol * scale;
    std::vector<std::vector<Index>> sets{{0}};
    for (std::size_t i = 1; i < W.size(); ++i) {
        if (W[i] - W[i - 1] <= tol)
            sets.back().push_back(static_cast<Index>(i));
        else
            sets.push_back({static_cast<Index>(i)});
    }
    return sets;
}

double check_grid_symmetry(const CrystalSymmetry& sym,
                           const StridedView<const double, 4>& W)
{
    const GridShape s(W.shape(1), W.shape(2), W.shape(3));
    const Index n_bands = W.shape(0);
    double worst = 0.0, scale = 1e-300;
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto idx = s.unflat(p);
        const Eigen::RowVector3d x(static_cast<double>(idx[0]),
                                   static_cast<double>(idx[1]),
                                   static_cast<double>(idx[2]));
        for (int op = 0; op < sym.n_ops(); ++op) {
            const Eigen::RowVector3d img = step_image(sym, s, x, op);
            std::array<Index, 3> im{};
            for (int a = 0; a < 3; ++a) {
                if (std::abs(img(a) - std::round(img(a))) > 1e-9)
                    return std::numeric_limits<double>::infinity();
                im[a] =
                    s.wrap(static_cast<Index>(std::llround(img(a))), a);
            }
            for (Index b = 0; b < n_bands; ++b)
                worst = std::max(
                    worst, std::abs(W(b, im[0], im[1], im[2]) -
                                    W(b, idx[0], idx[1], idx[2])));
        }
        for (Index b = 0; b < n_bands; ++b)
            scale =
                std::max(scale, std::abs(W(b, idx[0], idx[1], idx[2])));
    }
    return worst / scale;
}

// --- symmetry-enforced contacts ------------------------------------------------

SymmetryContacts symmetry_contacts(
    const CrystalSymmetry& sym, const StridedView<const double, 4>& W,
    const StridedView<const std::complex<double>, 5>& U, int dof,
    double rtol)
{
    const GridShape s(W.shape(1), W.shape(2), W.shape(3));
    const Index n_bands = W.shape(0), n = U.shape(3);
    if (U.shape(0) != s[0] || U.shape(1) != s[1] ||
        U.shape(2) != s[2] || U.shape(4) != n || n != n_bands ||
        n != dof * sym.n_atoms())
        throw InvalidInput(
            "eigenvectors (Na, Nb, Nc, n, n) with n = n_bands = "
            "dof_per_atom * n_atoms are needed");
    const int n_ops = sym.n_ops();
    const LittleGroups lg = little_groups_on_grid(sym, s);
    const int id = sym.identity();

    // per node: degenerate sets and the representations of its little group
    struct NodeData
    {
        std::vector<std::vector<Index>> sets;
        std::map<int, Eigen::MatrixXcd> reps, reps_anti;
        Eigen::MatrixXcd U;
    };
    SymmetryContacts out;
    std::map<Index, NodeData> nodes; // only nodes with a degenerate set
    std::vector<std::vector<std::vector<Index>>> sets_at(s.n_nodes());
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto idx = s.unflat(p);
        std::vector<double> w(n_bands);
        for (Index b = 0; b < n_bands; ++b)
            w[b] = W(b, idx[0], idx[1], idx[2]);
        sets_at[p] = degenerate_sets(w, rtol);
        bool any = false;
        for (const auto& st : sets_at[p])
            if (st.size() > 1) {
                ++out.node_sets[static_cast<int>(st.size())];
                any = true;
            }
        if (!any)
            continue;
        NodeData nd;
        nd.sets = sets_at[p];
        const Eigen::RowVector3d q(double(idx[0]) / s[0],
                                   double(idx[1]) / s[1],
                                   double(idx[2]) / s[2]);
        for (int op = 0; op < n_ops; ++op) {
            if (lg.unitary[p * n_ops + op])
                nd.reps.emplace(op, sym.representation(q, op, dof));
            if (lg.antiunitary[p * n_ops + op])
                nd.reps_anti.emplace(op,
                                     sym.representation(-q, op, dof));
        }
        nd.U.resize(n, n);
        for (Index r = 0; r < n; ++r)
            for (Index c = 0; c < n; ++c)
                nd.U(r, c) = U(idx[0], idx[1], idx[2], r, c);
        for (const auto& st : nd.sets) {
            if (st.size() < 2)
                continue;
            Eigen::MatrixXcd Us(n, st.size());
            for (std::size_t c = 0; c < st.size(); ++c)
                Us.col(c) = nd.U.col(st[c]);
            std::vector<Eigen::MatrixXcd> Mu, Ma;
            for (const auto& [op, G] : nd.reps)
                Mu.push_back(Us.adjoint() * G * Us);
            for (const auto& [op, G] : nd.reps_anti)
                Ma.push_back(Us.adjoint() * G * Us.conjugate());
            if (hermitian_commutant(Mu, Ma).size() > 1)
                ++out.accidental_nodes;
        }
        nodes.emplace(p, std::move(nd));
    }

    // doublets irreducible under the segment's line group at a node; and
    // whether the node has a component of dimension >= 3 or a doublet not
    // aligned with a set
    auto line_doublets = [&](Index p, const Eigen::RowVector3d& step) {
        std::set<BandPair> pairs;
        bool higher = false;
        const NodeData& nd = nodes.at(p);
        std::vector<int> ops, ops_a;
        for (const auto& [op, G] : nd.reps)
            if (allclose(step_image(sym, s, step, op), step))
                ops.push_back(op);
        for (const auto& [op, G] : nd.reps_anti)
            if (allclose(step_image(sym, s, step, op), -step))
                ops_a.push_back(op);
        for (const auto& st : nd.sets) {
            if (st.size() < 2)
                continue;
            Eigen::MatrixXcd Us(n, st.size());
            for (std::size_t c = 0; c < st.size(); ++c)
                Us.col(c) = nd.U.col(st[c]);
            std::vector<Eigen::MatrixXcd> Mu, Ma;
            for (int op : ops)
                Mu.push_back(Us.adjoint() * nd.reps.at(op) * Us);
            for (int op : ops_a)
                Ma.push_back(Us.adjoint() * nd.reps_anti.at(op) *
                             Us.conjugate());
            const auto comps = invariant_decomposition(Mu, Ma);
            Index max_dim = 0;
            for (const auto& c : comps)
                max_dim = std::max<Index>(max_dim, c.cols());
            if (st.size() == 2 && comps.size() == 1 &&
                comps.front().cols() == 2)
                pairs.insert({st[0], st[1]});
            else if (max_dim >= 2)
                higher = true;
        }
        return std::make_pair(pairs, higher);
    };

    out.triple_cubes.assign(s.n_nodes(), 0);
    for (const auto& [p, nd] : nodes)
        for (const auto& st : nd.sets)
            if (st.size() >= 3) {
                for (Index c : cubes_containing_segment(
                         s.unflat(p), Eigen::RowVector3d::Zero(), s))
                    out.triple_cubes[c] = 1;
                break;
            }
    const auto dirs = directions();
    for (Index p = 0; p < s.n_nodes(); ++p) {
        const auto A = s.unflat(p);
        for (const auto& step : dirs) {
            // the segment's line group must be non-trivial
            bool nontrivial = false;
            for (int op = 0; op < n_ops && !nontrivial; ++op) {
                if (lg.unitary[p * n_ops + op] && op != id &&
                    allclose(step_image(sym, s, step, op), step))
                    nontrivial = true;
                if (lg.antiunitary[p * n_ops + op] &&
                    allclose(step_image(sym, s, step, op), -step))
                    nontrivial = true;
            }
            if (!nontrivial)
                continue;
            const Index q = s.flat(A[0] + static_cast<Index>(step(0)),
                                   A[1] + static_cast<Index>(step(1)),
                                   A[2] + static_cast<Index>(step(2)));
            const bool at_a = nodes.count(p), at_b = nodes.count(q);
            if (!at_a && !at_b)
                continue;
            std::set<BandPair> pa, pb;
            bool ha = false, hb = false;
            if (at_a)
                std::tie(pa, ha) = line_doublets(p, step);
            if (at_b)
                std::tie(pb, hb) = line_doublets(q, step);
            const auto cubes = cubes_containing_segment(A, step, s);
            for (const auto& pr : pa) {
                if (!pb.count(pr))
                    continue;
                ++out.n_pair_segments;
                auto& m = out.pair_cubes[pr];
                if (m.empty())
                    m.assign(s.n_nodes(), 0);
                for (Index c : cubes)
                    m[c] = 1;
            }
            bool only = false; // a doublet at one end only
            for (const auto& pr : pa)
                only = only || !pb.count(pr);
            for (const auto& pr : pb)
                only = only || !pa.count(pr);
            if (only && !ha && !hb) {
                ++out.n_crossing_segments;
                for (Index c : cubes)
                    out.triple_cubes[c] = 1;
            }
        }
    }
    return out;
}

std::string SymmetryContacts::summary(const CrystalSymmetry& sym) const
{
    auto count = [](const GridMask& m) {
        return static_cast<Index>(std::count(m.begin(), m.end(), 1));
    };
    auto percent = [](double x) {
        return fmt::format("{:.1f}%", 100.0 * x);
    };
    std::vector<std::string> sets;
    for (const auto& [d, c] : node_sets)
        sets.push_back(fmt::format("{} of dimension {}", c, d));
    fmt::memory_buffer out;
    auto it = std::back_inserter(out);
    fmt::format_to(
        it,
        "Symmetry: {} (No. {}), {} operations\n  degenerate sets at "
        "grid nodes: {}{}",
        sym.international(), sym.number(), sym.n_ops(),
        sets.empty() ? std::string("none")
                     : fmt::format("{}", fmt::join(sets, ", ")),
        accidental_nodes
            ? fmt::format(" ({} not explained by symmetry)",
                          accidental_nodes)
            : std::string(" (all enforced by symmetry)"));
    fmt::format_to(
        it,
        "\n  grid segments carrying a symmetry-enforced doublet: {}; "
        "segments where a doublet is crossed by another band: {}",
        n_pair_segments, n_crossing_segments);
    const double n_cubes = static_cast<double>(triple_cubes.size());
    for (const auto& [p, m] : pair_cubes)
        fmt::format_to(it,
                       "\n  pair ({}, {}): degenerate by symmetry in "
                       "{} cubes ({})",
                       p[0], p[1], count(m),
                       percent(count(m) / n_cubes));
    fmt::format_to(
        it,
        "\n  cubes next to a point where three or more bands meet: "
        "{} ({} of {})",
        count(triple_cubes), percent(count(triple_cubes) / n_cubes),
        triple_cubes.size());
    return fmt::to_string(out);
}

GridMask dilate_cubes(const GridMask& mask, const GridShape& s,
                      int width)
{
    GridMask out = mask;
    for (int it = 0; it < width; ++it)
        for (int axis = 0; axis < 3; ++axis) {
            GridMask next = out;
            for (Index p = 0; p < s.n_nodes(); ++p) {
                if (!out[p])
                    continue;
                auto idx = s.unflat(p);
                for (int d : {-1, 1}) {
                    auto j = idx;
                    j[axis] += d;
                    next[s.flat(j[0], j[1], j[2])] = 1;
                }
            }
            out = std::move(next);
        }
    return out;
}

ChannelPlan plan_channels_from_symmetry(
    const SymmetryContacts& contacts, const GridShape& s, Index n_bands,
    const DegeneracyReport* report, int dilate,
    const std::set<BandPair>* allowed)
{
    const Index n = s.n_nodes(), n_pairs = n_bands - 1;
    const GridMask none(n, 0);
    std::vector<GridMask> need;
    for (Index b = 0; b < n_pairs; ++b) {
        const auto it = contacts.pair_cubes.find({b, b + 1});
        need.push_back(dilate_cubes(
            it == contacts.pair_cubes.end() ? none : it->second, s,
            dilate));
    }
    const GridMask triple =
        dilate_cubes(contacts.triple_cubes, s, dilate);
    if (report) {
        GridMask explained = triple;
        for (const auto& m : need)
            for (Index p = 0; p < n; ++p)
                explained[p] = explained[p] || m[p];
        explained = dilate_cubes(explained, s, 1);
        for (Index b = 0;
             b < n_pairs &&
             b < static_cast<Index>(report->contacts.size());
             ++b) {
            const GridMask ext =
                any_corner(report->contacts[b].extended_mask, s);
            for (Index p = 0; p < n; ++p)
                need[b][p] = need[b][p] || (ext[p] && !explained[p]);
        }
    }
    ChannelPlan plan;
    plan.triple_cubes = triple;
    plan.conflict_cubes.assign(n, 0);
    for (Index b = 0; b + 1 < n_pairs; ++b)
        for (Index p = 0; p < n; ++p)
            if (need[b][p] && need[b + 1][p] && !triple[p])
                plan.conflict_cubes[p] = 1;
    plan.single_cubes.assign(n_bands * n, 1);
    for (Index b = 0; b < n_pairs; ++b) {
        const BandPair pair{b, b + 1};
        if (allowed && !allowed->count(pair))
            continue;
        GridMask isolated(n, 0);
        bool any = false;
        for (Index p = 0; p < n; ++p) {
            isolated[p] = need[b][p] && !triple[p] &&
                          !(b > 0 && need[b - 1][p]) &&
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

} // namespace tres_serols
