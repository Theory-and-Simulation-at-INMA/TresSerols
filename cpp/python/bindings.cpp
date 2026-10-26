// pybind11 module for TresSerols' C++ integration core (tres_serols._core).
//
// Exposes:
//   - band_dos / band_greens: the per-band engine's two paths
//     (tres_serols/bands.hpp) on
//     NumPy arrays of any layout, read in place.
//   - phonon_dos / phonon_greens / phonon_pdos / phonon_greens_matrix: the
//     phonon driver's paths
//     (tres_serols/phonons.hpp), and the
//     pieces it is built from (blocks, degeneracy detection, the Gamma
//     treatment, symmetry), for tests and diagnostics.
//   - find_safe_axis / build_leaf_decomposition / cardano_roots: the
//     lower-level pieces, exposed individually so tests can exercise them
//     directly rather than only end-to-end.
//   - scan_pair_cubes / build_pair_leaf_decomposition / poly_roots: the
//     joint integration of a touching band pair (pair_quadrature.hpp),
//     called from tres_serols.pairs.
//   - integrate_patches / band_patches: the per-band quadrature of given
//     patches, and the patches the engine builds (for tests).
//   - scan_gamma_cubes: the acoustic bands in the cubes touching Gamma, in
//     radial coordinates, from a polynomial model of their 3x3 block
//     (gamma_quadrature.hpp), called from tres_serols.acoustic.
//   - scan_block3_cubes / build_block3_leaf_decomposition: the joint
//     integration of three bands through their 3x3 block
//     (block3_quadrature.hpp), called from tres_serols.acoustic.
#include <fmt/format.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>

#include "bernstein_bridge.hpp"
#include "block_patches.hpp"
#include "block3_quadrature.hpp"
#include "blocks.hpp"
#include "gamma.hpp"
#include "tres_serols/gauge.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/subperiodic.hpp"
#include "tres_serols/symmetry.hpp"
#include "tres_serols/three_phonon.hpp"
#include "cardano.hpp"
#include "gamma_quadrature.hpp"
#include "pair_quadrature.hpp"
#include "poly_roots.hpp"
#include "band_integrals.hpp"
#include "band_patches.hpp"
#include "quadrature.hpp"
#include "tres_serols/bands.hpp"
#include "tres_serols/degeneracy.hpp"
#include "tres_serols/errors.hpp"

namespace py = pybind11;

namespace
{

std::optional<int> py_find_safe_axis(
    py::array_t<double, py::array::c_style | py::array::forcecast>
        coeffs,
    std::array<double, 3> lo, std::array<double, 3> hi,
    double margin_tol)
{
    auto buf = coeffs.request();
    if (buf.size != 64)
        throw std::runtime_error("coeffs must have 64 elements (a "
                                 "(4,4,4) tricubic power-basis patch)");
    tres_serols::BernsteinPatch patch(
        static_cast<const double*>(buf.ptr));
    const int axis =
        patch.find_safe_axis(lo.data(), hi.data(), margin_tol);
    if (axis < 0)
        return std::nullopt;
    return axis;
}

py::list py_build_leaf_decomposition(
    py::array_t<double, py::array::c_style | py::array::forcecast>
        coeffs,
    int max_depth)
{
    auto buf = coeffs.request();
    if (buf.size != 64)
        throw std::runtime_error("coeffs must have 64 elements (a "
                                 "(4,4,4) tricubic power-basis patch)");
    const auto leaves = tres_serols::build_leaf_decomposition(
        static_cast<const double*>(buf.ptr), max_depth);

    py::list out;
    for (const auto& leaf : leaves) {
        std::optional<int> axis;
        if (leaf.axis >= 0)
            axis = leaf.axis;
        out.append(py::make_tuple(leaf.lo, leaf.hi, axis,
                                  leaf.transverse_inner_local_axis));
    }
    return out;
}

py::tuple py_cardano_roots(double a3, double a2, double a1, double a0)
{
    const auto z = tres_serols::cardano_roots(a3, a2, a1, a0);
    return py::make_tuple(z[0], z[1], z[2]);
}

using CArray =
    py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<std::complex<double>> py_poly_roots(CArray coeffs)
{
    auto buf = coeffs.request();
    if (buf.ndim != 1 || buf.size < 1)
        throw std::runtime_error(
            "coeffs must be a non-empty 1-D array (ascending powers)");
    const int degree = static_cast<int>(buf.size) - 1;
    std::vector<std::complex<double>> roots(
        static_cast<std::size_t>(std::max(degree, 1)));
    const int n = tres_serols::poly_roots(
        static_cast<const double*>(buf.ptr), degree, roots.data());
    roots.resize(static_cast<std::size_t>(n));
    return roots;
}

py::list py_build_pair_leaf_decomposition(CArray S_coeffs,
                                          CArray V_coeffs,
                                          int max_depth)
{
    auto sb = S_coeffs.request(), vb = V_coeffs.request();
    if (sb.size != 64 || vb.size != 3 * 64)
        throw std::runtime_error("S_coeffs must have 64 elements and "
                                 "V_coeffs 3*64 (shape (3,4,4,4))");
    const double* v = static_cast<const double*>(vb.ptr);
    const tres_serols::PairPatch patch{
        static_cast<const double*>(sb.ptr), {v, v + 64, v + 128}};
    const auto leaves =
        tres_serols::build_pair_leaf_decomposition(patch, max_depth);
    py::list out;
    for (const auto& leaf : leaves)
        out.append(py::make_tuple(leaf.lo, leaf.hi, leaf.axis,
                                  leaf.certified));
    return out;
}

using MaskArray = py::array_t<std::uint8_t, py::array::c_style |
                                                py::array::forcecast>;

py::tuple py_scan_pair_cubes(CArray S_coeffs, CArray V_coeffs,
                             CArray W_query, int max_depth,
                             int num_threads,
                             std::optional<MaskArray> cube_mask,
                             bool want_re_g)
{
    auto sb = S_coeffs.request(), vb = V_coeffs.request();
    if (sb.ndim != 6 || vb.ndim != 7 || sb.shape[3] != 4 ||
        sb.shape[4] != 4 || sb.shape[5] != 4)
        throw std::runtime_error(
            "S_coeffs must have shape (Na,Nb,Nc,4,4,4) and V_coeffs "
            "(Na,Nb,Nc,3,4,4,4)");
    const long long n_cubes =
        static_cast<long long>(sb.shape[0]) * sb.shape[1] * sb.shape[2];
    const py::ssize_t v_expected[7] = {
        sb.shape[0], sb.shape[1], sb.shape[2], 3, 4, 4, 4};
    for (int d = 0; d < 7; ++d)
        if (vb.shape[d] != v_expected[d])
            throw std::runtime_error(
                "V_coeffs must have shape (Na,Nb,Nc,3,4,4,4) matching "
                "S_coeffs");
    auto wb = W_query.request();
    if (wb.ndim != 1)
        throw std::runtime_error("W_query must be 1-D");
    const int n_W = static_cast<int>(wb.shape[0]);
    const unsigned char* mask_ptr = nullptr;
    if (cube_mask) {
        auto mb = cube_mask->request();
        if (mb.size != n_cubes)
            throw std::runtime_error(
                "cube_mask must have Na*Nb*Nc entries");
        mask_ptr = static_cast<const unsigned char*>(mb.ptr);
    }

    py::array_t<double> N_out(n_W), ReG_out(n_W), dos_out(n_W);
    tres_serols::PairScanStats stats;
    double* N_ptr = static_cast<double*>(N_out.request().ptr);
    double* ReG_ptr = static_cast<double*>(ReG_out.request().ptr);
    double* dos_ptr = static_cast<double*>(dos_out.request().ptr);
    {
        py::gil_scoped_release release;
        tres_serols::scan_pair_cubes(
            static_cast<const double*>(sb.ptr),
            static_cast<const double*>(vb.ptr), n_cubes,
            static_cast<const double*>(wb.ptr), n_W, max_depth,
            num_threads, N_ptr, ReG_ptr, dos_ptr, &stats, mask_ptr,
            want_re_g);
    }
    py::dict st;
    st["n_leaves"] = stats.n_leaves;
    st["n_uncertified"] = stats.n_uncertified;
    st["uncertified_volume"] = stats.uncertified_volume;
    st["n_lines"] = stats.n_lines;
    st["seconds_decomposition"] = stats.seconds_decomposition;
    st["seconds_breakpoints"] = stats.seconds_breakpoints;
    st["seconds_lines"] = stats.seconds_lines;
    st["seconds_solves"] = stats.seconds_solves;
    st["seconds_line_roots"] = stats.seconds_line_roots;
    st["seconds_line_partial_fractions"] =
        stats.seconds_line_partial_fractions;
    st["line_root_sweeps"] = stats.line_root_sweeps;
    st["line_root_evaluations"] = stats.line_root_evaluations;
    st["line_cold_starts"] = stats.line_cold_starts;
    st["line_symmetric_fallbacks"] = stats.line_symmetric_fallbacks;
    st["n_far_lines"] = stats.n_far_lines;
    st["seconds_far_lines"] = stats.seconds_far_lines;
    st["n_leaf_energies"] = stats.n_leaf_energies;
    st["n_leaf_energies_without_breakpoints"] =
        stats.n_leaf_energies_without_breakpoints;
    return py::make_tuple(N_out, ReG_out, dos_out, st);
}

py::list py_build_block3_leaf_decomposition(CArray H_coeffs,
                                            int max_depth)
{
    auto hb = H_coeffs.request();
    if (hb.size != tres_serols::BLOCK3_COMPONENTS * 64)
        throw std::runtime_error(
            "H_coeffs must have 9*64 elements (shape (9,4,4,4))");
    const double* h = static_cast<const double*>(hb.ptr);
    tres_serols::Block3Patch patch;
    for (int c = 0; c < tres_serols::BLOCK3_COMPONENTS; ++c)
        patch.H[c] = h + c * 64;
    const auto leaves =
        tres_serols::build_block3_leaf_decomposition(patch, max_depth);
    py::list out;
    for (const auto& leaf : leaves)
        out.append(py::make_tuple(leaf.lo, leaf.hi, leaf.axis,
                                  leaf.certified));
    return out;
}

py::tuple py_scan_block3_cubes(CArray H_coeffs, CArray W_query,
                               int max_depth, int num_threads,
                               bool want_re_g)
{
    auto hb = H_coeffs.request();
    if (hb.ndim != 5 || hb.shape[1] != tres_serols::BLOCK3_COMPONENTS ||
        hb.shape[2] != 4 || hb.shape[3] != 4 || hb.shape[4] != 4)
        throw std::runtime_error(
            "H_coeffs must have shape (n_cubes,9,4,4,4)");
    const int n_cubes = static_cast<int>(hb.shape[0]);
    auto wb = W_query.request();
    if (wb.ndim != 1)
        throw std::runtime_error("W_query must be 1-D");
    const int n_W = static_cast<int>(wb.shape[0]);

    py::array_t<double> N_out(n_W), ReG_out(n_W), dos_out(n_W);
    tres_serols::Block3ScanStats stats;
    double* N_ptr = static_cast<double*>(N_out.request().ptr);
    double* ReG_ptr = static_cast<double*>(ReG_out.request().ptr);
    double* dos_ptr = static_cast<double*>(dos_out.request().ptr);
    {
        py::gil_scoped_release release;
        tres_serols::scan_block3_cubes(
            static_cast<const double*>(hb.ptr), n_cubes,
            static_cast<const double*>(wb.ptr), n_W, max_depth,
            num_threads, N_ptr, ReG_ptr, dos_ptr, &stats, want_re_g);
    }
    py::dict st;
    st["n_leaves"] = stats.n_leaves;
    st["n_uncertified"] = stats.n_uncertified;
    st["uncertified_volume"] = stats.uncertified_volume;
    st["n_far_lines"] = stats.n_far_lines;
    return py::make_tuple(N_out, ReG_out, dos_out, st);
}

py::tuple py_scan_gamma_cubes(
    CArray coeffs,
    py::array_t<int, py::array::c_style | py::array::forcecast> signs,
    CArray W_query, int n_panels, int num_threads, bool want_re_g)
{
    auto cb = coeffs.request(), sb = signs.request(),
         wb = W_query.request();
    if (cb.ndim != 4 || cb.shape[0] != tres_serols::BLOCK3_COMPONENTS ||
        cb.shape[1] != cb.shape[2] || cb.shape[1] != cb.shape[3])
        throw std::runtime_error(
            "coeffs must have shape (9, D+1, D+1, D+1)");
    if (sb.ndim != 2 || sb.shape[1] != 3)
        throw std::runtime_error("signs must have shape (n_cubes, 3)");
    if (wb.ndim != 1)
        throw std::runtime_error("W_query must be 1-D");
    const int degree = static_cast<int>(cb.shape[1]) - 1;
    if (3 * degree > tres_serols::POLY_ROOTS_MAX_DEGREE)
        throw std::runtime_error(
            "model degree too large (3 * degree must not exceed the "
            "root finder's limit)");
    const tres_serols::GammaModel model{
        static_cast<const double*>(cb.ptr), degree};
    const int n_W = static_cast<int>(wb.shape[0]);
    py::array_t<double> N_out(n_W), ReG_out(n_W), dos_out(n_W);
    tres_serols::GammaScanStats stats;
    double* N_ptr = static_cast<double*>(N_out.request().ptr);
    double* ReG_ptr = static_cast<double*>(ReG_out.request().ptr);
    double* dos_ptr = static_cast<double*>(dos_out.request().ptr);
    {
        py::gil_scoped_release release;
        tres_serols::scan_gamma_cubes(
            model, static_cast<const int*>(sb.ptr),
            static_cast<int>(sb.shape[0]),
            static_cast<const double*>(wb.ptr), n_W, n_panels,
            num_threads, N_ptr, ReG_ptr, dos_ptr, &stats, want_re_g);
    }
    py::dict st;
    st["n_rays"] = stats.n_rays;
    return py::make_tuple(N_out, ReG_out, dos_out, st);
}

// Projected moments of the Gamma model (internal, for tests): (delta, pv)
// each (n_R, n_monomials, 3, 3, n_W) complex; pv None without want_re_g.
py::tuple py_scan_gamma_moments(
    CArray coeffs,
    py::array_t<int, py::array::c_style | py::array::forcecast> signs,
    CArray W_query, const std::vector<std::array<double, 3>>& theta,
    int degree, int n_panels, int num_threads, bool want_re_g,
    bool far_rule)
{
    auto cb = coeffs.request(), sb = signs.request(),
         wb = W_query.request();
    if (cb.ndim != 4 || cb.shape[0] != tres_serols::BLOCK3_COMPONENTS ||
        cb.shape[1] != cb.shape[2] || cb.shape[1] != cb.shape[3])
        throw std::runtime_error(
            "coeffs must have shape (9, D+1, D+1, D+1)");
    if (sb.ndim != 2 || sb.shape[1] != 3)
        throw std::runtime_error("signs must have shape (n_cubes, 3)");
    if (wb.ndim != 1)
        throw std::runtime_error("W_query must be 1-D");
    const int model_degree = static_cast<int>(cb.shape[1]) - 1;
    if (3 * model_degree > tres_serols::POLY_ROOTS_MAX_DEGREE)
        throw std::runtime_error("model degree too large");
    const tres_serols::GammaModel model{
        static_cast<const double*>(cb.ptr), model_degree};
    const int n_W = static_cast<int>(wb.shape[0]);
    std::vector<std::complex<double>> pv, delta;
    {
        py::gil_scoped_release release;
        tres_serols::scan_gamma_moments(
            model, static_cast<const int*>(sb.ptr),
            static_cast<int>(sb.shape[0]),
            static_cast<const double*>(wb.ptr), n_W, n_panels, degree,
            theta, num_threads, pv, delta, nullptr, want_re_g,
            far_rule);
    }
    const py::ssize_t n_mon = static_cast<py::ssize_t>(
        tres_serols::gamma_moment_monomials(degree).size());
    auto to_numpy = [&](const std::vector<std::complex<double>>& v) {
        py::array_t<std::complex<double>> out(
            {py::ssize_t(theta.size()), n_mon, py::ssize_t(3),
             py::ssize_t(3), py::ssize_t(n_W)});
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    return py::make_tuple(to_numpy(delta),
                          want_re_g ? py::object(to_numpy(pv))
                                    : py::object(py::none()));
}


// A view of a NumPy array in place, whatever its strides (read-only or,
// for a writeable array, mutable).
template<int Rank, typename T>
tres_serols::StridedView<const T, Rank> view_of(const py::array_t<T>& a,
                                                const char* name)
{
    if (a.ndim() != Rank)
        throw tres_serols::InvalidInput(
            fmt::format("{} must have {} dimensions", name, Rank));
    std::array<tres_serols::Index, Rank> shape{}, strides{};
    for (int d = 0; d < Rank; ++d) {
        shape[d] = a.shape(d);
        if (a.strides(d) % static_cast<py::ssize_t>(sizeof(T)) != 0)
            throw tres_serols::InvalidInput(
                fmt::format("{} is not aligned to its elements", name));
        strides[d] = a.strides(d) / static_cast<py::ssize_t>(sizeof(T));
    }
    return {a.data(), shape, strides};
}

template<int Rank, typename T>
tres_serols::StridedView<T, Rank> mutable_view_of(py::array_t<T>& a,
                                                  const char* name)
{
    const auto v = view_of<Rank, T>(a, name);
    return {a.mutable_data(), v.shape(), v.strides()};
}

using MaskIn = py::array_t<std::uint8_t,
                           py::array::c_style | py::array::forcecast>;

// The per-band paths: band_dos -> (N, dos), band_greens -> (re_g, im_g),
// each (n_bands, n); band_velocity_dos -> (tensor (n_bands, n_components,
// n), dos (n_bands, n)).
enum class BandPath
{
    dos,
    greens,
    velocity
};

// The band paths over any grid (BandGrid, BandGrid2D or BandGrid1D) and its
// mask.
template<class Grid, class Mask>
py::tuple band_path_on(const Grid& bands, const CArray& energies,
                       const tres_serols::SpectraOptions& opts,
                       const Mask* m, BandPath path)
{
    using namespace tres_serols;
    auto to_numpy = [](const BandArray& a) {
        py::array_t<double> out({a.rows(), a.cols()});
        std::copy(a.data(), a.data() + a.size(), out.mutable_data());
        return out;
    };
    const Eigen::Map<const Eigen::VectorXd> e(energies.data(),
                                              energies.size());
    if (path == BandPath::velocity) {
        BandVelocityDos v;
        {
            py::gil_scoped_release release;
            v = band_velocity_dos(bands, e, opts, m);
        }
        const py::ssize_t n_b = v.dos.rows(), n_e = v.dos.cols(),
                          n_c = py::ssize_t(v.tensor.size());
        py::array_t<double> t({n_b, n_c, n_e});
        auto tt = t.mutable_unchecked<3>();
        for (py::ssize_t b = 0; b < n_b; ++b)
            for (py::ssize_t c = 0; c < n_c; ++c)
                for (py::ssize_t w = 0; w < n_e; ++w)
                    tt(b, c, w) = v.tensor[c](b, w);
        return py::make_tuple(t, to_numpy(v.dos));
    }
    if (path == BandPath::greens) {
        BandGreens s;
        {
            py::gil_scoped_release release;
            s = band_greens(bands, e, opts, m);
        }
        return py::make_tuple(to_numpy(s.re_g), to_numpy(s.im_g));
    }
    BandDos s;
    {
        py::gil_scoped_release release;
        s = band_dos(bands, e, opts, m);
    }
    return py::make_tuple(to_numpy(s.N), to_numpy(s.dos));
}

// band_delta_weights -> (start, band, node, value): the sparse weights,
// node as the row-major flat index; the grid's dimension is the rank of
// values, (n_bands, Na, Nb, Nc) or (n_bands, Na, Nb)
py::tuple py_band_delta_weights(const py::array_t<double>& values,
                                const py::array_t<double>& gradients,
                                const CArray& energies,
                                std::optional<MaskIn> mask,
                                int max_depth, double volume_prefactor,
                                double degeneracy, int num_threads)
{
    using namespace tres_serols;
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    SpectraOptions opts;
    opts.max_depth = max_depth;
    opts.volume_prefactor = volume_prefactor;
    opts.degeneracy = degeneracy;
    opts.num_threads = num_threads;
    const Eigen::Map<const Eigen::VectorXd> e(energies.data(),
                                              energies.size());
    BandDeltaWeights w;
    if (values.ndim() == 3) {
        const BandGrid2D bands(view_of<3>(values, "values"),
                               view_of<4>(gradients, "gradients"));
        std::optional<BandSquareMask> mask_view;
        if (mask) {
            if (mask->ndim() != 3)
                throw InvalidInput(
                    "mask must have shape (n_bands, Na, Nb)");
            mask_view = BandSquareMask::row_major(
                mask->data(),
                {mask->shape(0), mask->shape(1), mask->shape(2)});
        }
        py::gil_scoped_release release;
        w = band_delta_weights(bands, e, opts,
                               mask_view ? &*mask_view : nullptr);
    }
    else {
        const BandGrid bands(view_of<4>(values, "values"),
                             view_of<5>(gradients, "gradients"));
        std::optional<BandCubeMask> mask_view;
        if (mask) {
            if (mask->ndim() != 4)
                throw InvalidInput(
                    "mask must have shape (n_bands, Na, Nb, Nc)");
            mask_view = BandCubeMask::row_major(
                mask->data(), {mask->shape(0), mask->shape(1),
                               mask->shape(2), mask->shape(3)});
        }
        py::gil_scoped_release release;
        w = band_delta_weights(bands, e, opts,
                               mask_view ? &*mask_view : nullptr);
    }
    auto to_numpy = [](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        py::array_t<T> out(static_cast<py::ssize_t>(v.size()));
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    return py::make_tuple(to_numpy(w.start), to_numpy(w.band),
                          to_numpy(w.node), to_numpy(w.value));
}

// The band paths; the grid's dimension is the rank of values: (n_bands,
// Na, Nb, Nc) with gradients (..., 3), or (n_bands, N) with gradients
// (n_bands, N).
py::tuple py_band_path(const py::array_t<double>& values,
                       const py::array_t<double>& gradients,
                       const CArray& energies,
                       std::optional<MaskIn> mask, int max_depth,
                       double volume_prefactor, double degeneracy,
                       int num_threads, BandPath path)
{
    using namespace tres_serols;
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    SpectraOptions opts;
    opts.max_depth = max_depth;
    opts.volume_prefactor = volume_prefactor;
    opts.degeneracy = degeneracy;
    opts.num_threads = num_threads;
    if (values.ndim() == 2) {
        const BandGrid1D bands(view_of<2>(values, "values"),
                               view_of<2>(gradients, "gradients"));
        std::optional<BandSegmentMask> mask_view;
        if (mask) {
            if (mask->ndim() != 2)
                throw InvalidInput("mask must have shape (n_bands, N)");
            mask_view = BandSegmentMask::row_major(
                mask->data(), {mask->shape(0), mask->shape(1)});
        }
        return band_path_on(bands, energies, opts,
                            mask_view ? &*mask_view : nullptr, path);
    }
    if (values.ndim() == 3) {
        const BandGrid2D bands(view_of<3>(values, "values"),
                               view_of<4>(gradients, "gradients"));
        std::optional<BandSquareMask> mask_view;
        if (mask) {
            if (mask->ndim() != 3)
                throw InvalidInput(
                    "mask must have shape (n_bands, Na, Nb)");
            mask_view = BandSquareMask::row_major(
                mask->data(),
                {mask->shape(0), mask->shape(1), mask->shape(2)});
        }
        return band_path_on(bands, energies, opts,
                            mask_view ? &*mask_view : nullptr, path);
    }
    const BandGrid bands(view_of<4>(values, "values"),
                         view_of<5>(gradients, "gradients"));
    std::optional<BandCubeMask> mask_view;
    if (mask) {
        if (mask->ndim() != 4)
            throw InvalidInput(
                "mask must have shape (n_bands, Na, Nb, Nc)");
        mask_view = BandCubeMask::row_major(
            mask->data(), {mask->shape(0), mask->shape(1),
                           mask->shape(2), mask->shape(3)});
    }
    return band_path_on(bands, energies, opts,
                        mask_view ? &*mask_view : nullptr, path);
}

// Per-node weights of the per-band engine (internal: the projected paths'
// first stage, exposed for tests): (delta, pv) each (n_bands, Na, Nb, Nc,
// n_energies); pv is None without want_re_g.
py::tuple py_band_node_weights(const py::array_t<double>& values,
                               const py::array_t<double>& gradients,
                               const CArray& energies,
                               std::optional<MaskIn> mask,
                               int max_depth, int num_threads,
                               bool want_re_g)
{
    using namespace tres_serols;
    const BandGrid bands(view_of<4>(values, "values"),
                         view_of<5>(gradients, "gradients"));
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    SpectraOptions opts;
    opts.max_depth = max_depth;
    opts.num_threads = num_threads;
    std::optional<BandCubeMask> mask_view;
    if (mask) {
        if (mask->ndim() != 4)
            throw InvalidInput(
                "mask must have shape (n_bands, Na, Nb, Nc)");
        mask_view = BandCubeMask::row_major(
            mask->data(), {mask->shape(0), mask->shape(1),
                           mask->shape(2), mask->shape(3)});
    }
    const Eigen::Map<const Eigen::VectorXd> e(energies.data(),
                                              energies.size());
    BandNodeWeights r;
    {
        py::gil_scoped_release release;
        r = band_node_weights(bands, e, opts,
                              mask_view ? &*mask_view : nullptr,
                              want_re_g);
    }
    const GridShape& s = bands.shape();
    auto to_numpy = [&](const Eigen::MatrixXd& m) -> py::object {
        if (m.size() == 0)
            return py::none();
        py::array_t<double> out(
            {bands.n_bands(), s[0], s[1], s[2], m.cols()});
        double* p = out.mutable_data();
        for (Index row = 0; row < m.rows(); ++row)
            for (Index w = 0; w < m.cols(); ++w)
                p[row * m.cols() + w] = m(row, w);
        return out;
    };
    return py::make_tuple(to_numpy(r.delta), to_numpy(r.pv));
}

// The same with supercell phases (internal, for tests): (delta, pv) each
// (n_R, n_bands, Na, Nb, Nc, n_energies) complex; pv None without
// want_re_g.
py::tuple py_band_node_phase_weights(
    const py::array_t<double>& values,
    const py::array_t<double>& gradients, const CArray& energies,
    const std::vector<std::array<int, 3>>& lattice_vectors,
    std::optional<MaskIn> mask, int max_depth, int num_threads,
    bool want_re_g)
{
    using namespace tres_serols;
    const BandGrid bands(view_of<4>(values, "values"),
                         view_of<5>(gradients, "gradients"));
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    SpectraOptions opts;
    opts.max_depth = max_depth;
    opts.num_threads = num_threads;
    std::optional<BandCubeMask> mask_view;
    if (mask) {
        if (mask->ndim() != 4)
            throw InvalidInput(
                "mask must have shape (n_bands, Na, Nb, Nc)");
        mask_view = BandCubeMask::row_major(
            mask->data(), {mask->shape(0), mask->shape(1),
                           mask->shape(2), mask->shape(3)});
    }
    const Eigen::Map<const Eigen::VectorXd> e(energies.data(),
                                              energies.size());
    std::vector<BandNodePhaseWeights> r;
    {
        py::gil_scoped_release release;
        r = band_node_phase_weights(bands, e, lattice_vectors, opts,
                                    mask_view ? &*mask_view : nullptr,
                                    want_re_g);
    }
    const GridShape& s = bands.shape();
    const Index n_r = static_cast<Index>(r.size());
    auto to_numpy = [&](bool pv) -> py::object {
        if (pv && !want_re_g)
            return py::none();
        py::array_t<std::complex<double>> out(
            {n_r, bands.n_bands(), s[0], s[1], s[2], energies.size()});
        std::complex<double>* p = out.mutable_data();
        for (Index k = 0; k < n_r; ++k) {
            const Eigen::MatrixXcd& m = pv ? r[k].pv : r[k].delta;
            for (Index row = 0; row < m.rows(); ++row)
                for (Index w = 0; w < m.cols(); ++w)
                    *p++ = m(row, w);
        }
        return out;
    };
    return py::make_tuple(to_numpy(false), to_numpy(true));
}

// One pair patch's corner weights (internal, for tests): (delta, pv) each
// (n_R, 8, 4, n_energies) complex, cube-local volume; pv None without
// want_re_g.
py::tuple py_pair_corner_weights(
    const CArray& S, const CArray& V, const CArray& energies,
    const std::vector<std::array<double, 3>>& theta, int max_depth,
    bool want_re_g)
{
    using namespace tres_serols;
    if (S.size() != 64 || V.size() != 3 * 64)
        throw InvalidInput("S must have 64 and V 3*64 coefficients");
    const PairPatch patch{S.data(),
                          {V.data(), V.data() + 64, V.data() + 128}};
    const std::vector<double> e(energies.data(),
                                energies.data() + energies.size());
    const std::size_t n_r = theta.size(), n_e = e.size();
    std::vector<std::complex<double>> pv(n_r * 32 * n_e),
        delta(n_r * 32 * n_e);
    {
        py::gil_scoped_release release;
        const std::vector<PairLeaf> leaves =
            build_pair_leaf_decomposition(patch, max_depth);
        pair_cube_scan_phase_corners(patch, leaves, e, theta, pv, delta,
                                     want_re_g);
    }
    auto to_numpy = [&](const std::vector<std::complex<double>>& v) {
        py::array_t<std::complex<double>> out(
            {Index(n_r), Index(8), Index(4), Index(n_e)});
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    return py::make_tuple(to_numpy(delta),
                          want_re_g ? py::object(to_numpy(pv))
                                    : py::object(py::none()));
}

// One 3x3 block patch's corner weights (internal, for tests): (delta, pv)
// each (n_R, 8, 9, n_energies) complex, cube-local volume; pv None
// without want_re_g.
py::tuple py_block3_corner_weights(
    const CArray& H, const CArray& energies,
    const std::vector<std::array<double, 3>>& theta, int max_depth,
    bool want_re_g)
{
    using namespace tres_serols;
    if (H.size() != BLOCK3_COMPONENTS * 64)
        throw InvalidInput(
            "H must have 9*64 coefficients (9, 4, 4, 4)");
    Block3Patch patch;
    for (int c = 0; c < BLOCK3_COMPONENTS; ++c)
        patch.H[c] = H.data() + 64 * c;
    const std::vector<double> e(energies.data(),
                                energies.data() + energies.size());
    const std::size_t n_r = theta.size(), n_e = e.size();
    std::vector<std::complex<double>> pv(n_r * 72 * n_e),
        delta(n_r * 72 * n_e);
    {
        py::gil_scoped_release release;
        const std::vector<Block3Leaf> leaves =
            build_block3_leaf_decomposition(patch, max_depth);
        block3_cube_scan_phase_corners(patch, leaves, e, theta, pv,
                                       delta, want_re_g);
    }
    auto to_numpy = [&](const std::vector<std::complex<double>>& v) {
        py::array_t<std::complex<double>> out(
            {Index(n_r), Index(8), Index(9), Index(n_e)});
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    return py::make_tuple(to_numpy(delta),
                          want_re_g ? py::object(to_numpy(pv))
                                    : py::object(py::none()));
}

// Per-band quadrature of given power-basis patches (m, 4, 4, 4), summed over
// them, in cube-local volume units: (N, Re G, g).
py::tuple py_integrate_patches(const CArray& coeffs,
                               const CArray& energies, int max_depth)
{
    if (coeffs.size() % 64 != 0)
        throw tres_serols::InvalidInput(
            "coeffs must have shape (m, 4, 4, 4)");
    const std::vector<double> e(energies.data(),
                                energies.data() + energies.size());
    std::vector<double> N(e.size()), re_g(e.size()), dos(e.size());
    std::vector<double> vol(e.size()), regf(e.size()), g(e.size());
    for (py::ssize_t p = 0; p < coeffs.size() / 64; ++p) {
        const double* c = coeffs.data() + 64 * p;
        const auto leaves =
            tres_serols::build_leaf_decomposition(c, max_depth);
        std::fill(vol.begin(), vol.end(), 0.0);
        std::fill(regf.begin(), regf.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);
        tres_serols::cube_scan(c, leaves, e, vol, regf, g);
        for (std::size_t w = 0; w < e.size(); ++w) {
            N[w] += vol[w];
            re_g[w] += regf[w];
            dos[w] += g[w];
        }
    }
    return py::make_tuple(py::array_t<double>(N.size(), N.data()),
                          py::array_t<double>(re_g.size(), re_g.data()),
                          py::array_t<double>(dos.size(), dos.data()));
}

// The patches the per-band engine builds, for (band, i, j, k) rows of
// `which`: (m, 4, 4, 4).
py::array_t<double> py_band_patches(
    const py::array_t<double>& values,
    const py::array_t<double>& gradients,
    const py::array_t<std::int64_t,
                      py::array::c_style | py::array::forcecast>& which)
{
    using namespace tres_serols;
    const BandGrid bands(view_of<4>(values, "values"),
                         view_of<5>(gradients, "gradients"));
    if (which.ndim() != 2 || which.shape(1) != 4)
        throw InvalidInput(
            "which must have shape (m, 4): band, i, j, k");
    const BandPatches patches(bands);
    const py::ssize_t m = which.shape(0);
    py::array_t<double> out(
        {m, py::ssize_t(4), py::ssize_t(4), py::ssize_t(4)});
    for (py::ssize_t r = 0; r < m; ++r) {
        const auto* w = which.data() + 4 * r;
        const auto c =
            patches.patch(w[0], bands.shape().flat(w[1], w[2], w[3]));
        std::copy(c.begin(), c.end(), out.mutable_data() + 64 * r);
    }
    return out;
}

// --- effective blocks (pairs and the acoustic block) -------------------------

using Cd = std::complex<double>;
using CdArray = py::array_t<Cd>;
using DArray = py::array_t<double>;
using IArray = py::array_t<std::int64_t,
                           py::array::c_style | py::array::forcecast>;

template<int Rank, typename T>
std::array<py::ssize_t, Rank> dims(const py::array_t<T>& a)
{
    std::array<py::ssize_t, Rank> d{};
    for (int k = 0; k < Rank; ++k)
        d[k] = a.shape(k);
    return d;
}

tres_serols::blocks::GradientOptions gradient_options(
    bool from_velocities, int fd_order)
{
    tres_serols::blocks::GradientOptions o;
    o.from_velocities = from_velocities;
    o.fd_order = fd_order;
    return o;
}

// (m, n, M) Ub, (m, M) lam, (m, n, M) T -> (F, H, Q)
template<int M>
py::tuple frames_impl(const CdArray& Ub, const DArray& lam,
                      const CdArray& T)
{
    namespace bl = tres_serols::blocks;
    const auto u = view_of<3>(Ub, "Ub");
    const auto l = view_of<2>(lam, "lam");
    const auto t = view_of<3>(T, "T");
    const py::ssize_t m = u.shape(0), n = u.shape(1);
    CdArray F({m, n, py::ssize_t(M)}),
        H({m, py::ssize_t(M), py::ssize_t(M)}),
        Q({m, py::ssize_t(M), py::ssize_t(M)});
    auto f_ = F.mutable_unchecked<3>();
    auto h_ = H.mutable_unchecked<3>();
    auto q_ = Q.mutable_unchecked<3>();
    for (py::ssize_t p = 0; p < m; ++p) {
        bl::Vectors<M> U(n, M), R(n, M);
        bl::Values<M> w;
        for (py::ssize_t r = 0; r < n; ++r)
            for (int c = 0; c < M; ++c) {
                U(r, c) = u(p, r, c);
                R(r, c) = t(p, r, c);
            }
        for (int c = 0; c < M; ++c)
            w(c) = l(p, c);
        const auto fr = bl::closest_frame<M>(U, w, R);
        for (py::ssize_t r = 0; r < n; ++r)
            for (int c = 0; c < M; ++c)
                f_(p, r, c) = fr.F(r, c);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < M; ++c) {
                h_(p, r, c) = fr.H(r, c);
                q_(p, r, c) = fr.Q(r, c);
            }
    }
    return py::make_tuple(F, H, Q);
}

py::tuple py_frames(const CdArray& Ub, const DArray& lam,
                    const CdArray& T)
{
    if (Ub.ndim() != 3)
        throw tres_serols::InvalidInput("Ub must have shape (m, n, M)");
    if (Ub.shape(2) == 2)
        return frames_impl<2>(Ub, lam, T);
    if (Ub.shape(2) == 3)
        return frames_impl<3>(Ub, lam, T);
    throw tres_serols::InvalidInput("blocks of 2 or 3 bands only");
}

tres_serols::blocks::BlockInput block_input(
    const DArray& W, const CdArray& U, const std::optional<CdArray>& V)
{
    tres_serols::blocks::BlockInput in{view_of<4>(W, "W"),
                                       view_of<5>(U, "eigenvectors"),
                                       std::nullopt};
    if (V)
        in.velocities = view_of<6>(*V, "velocity_matrices");
    return in;
}

std::vector<std::array<tres_serols::Index, 3>> cube_list(
    const IArray& cubes)
{
    if (cubes.ndim() != 2 || cubes.shape(1) != 3)
        throw tres_serols::InvalidInput("cubes must have shape (m, 3)");
    std::vector<std::array<tres_serols::Index, 3>> out(cubes.shape(0));
    for (py::ssize_t c = 0; c < cubes.shape(0); ++c)
        for (int a = 0; a < 3; ++a)
            out[c][a] = cubes.at(c, a);
    return out;
}

// Values and gradients of the block's components over each cube's window of
// nodes: W (M', Na, Nb, Nc), U (Na, Nb, Nc, n, M'), the block at columns
// 0 .. M-1; optional V (Na, Nb, Nc, 3, M, M); optional fixed reference T
// (n, M). Returns V (m, w, w, w, C) and (g_u, g_v, g_w).
template<int M>
py::tuple window_impl(const DArray& W, const CdArray& U,
                      const std::optional<CdArray>& V,
                      const IArray& cubes, int lo, int hi,
                      bool from_velocities, int fd_order,
                      const std::optional<CdArray>& T)
{
    namespace bl = tres_serols::blocks;
    constexpr int C = bl::n_components<M>();
    const bl::BlockInput in = block_input(W, U, V);
    const bl::BlockSource<M> block(in, 0);
    const auto list = cube_list(cubes);
    std::optional<bl::Vectors<M>> ref;
    if (T) {
        const auto t = view_of<2>(*T, "T");
        ref = bl::Vectors<M>(t.shape(0), M);
        for (py::ssize_t r = 0; r < t.shape(0); ++r)
            for (int c = 0; c < M; ++c)
                (*ref)(r, c) = t(r, c);
    }
    const py::ssize_t m = list.size(), w = hi - lo + 1;
    std::array<DArray, 4> out;
    for (auto& a : out)
        a = DArray({m, w, w, w, py::ssize_t(C)});
    const auto opts = gradient_options(from_velocities, fd_order);
    for (py::ssize_t c = 0; c < m; ++c) {
        const auto wd = bl::window_data<M>(block, list[c], lo, hi, opts,
                                           ref ? &*ref : nullptr);
        for (py::ssize_t p = 0; p < w * w * w; ++p)
            for (int k = 0; k < C; ++k) {
                out[0].mutable_data()[(c * w * w * w + p) * C + k] =
                    wd.value[p](k);
                for (int a = 0; a < 3; ++a)
                    out[a + 1]
                        .mutable_data()[(c * w * w * w + p) * C + k] =
                        wd.gradient[a][p](k);
            }
    }
    return py::make_tuple(out[0],
                          py::make_tuple(out[1], out[2], out[3]));
}

py::tuple py_block_window_data(const DArray& W, const CdArray& U,
                               const std::optional<CdArray>& V,
                               const IArray& cubes, int lo, int hi,
                               bool from_velocities, int fd_order,
                               const std::optional<CdArray>& T)
{
    if (W.ndim() != 4)
        throw tres_serols::InvalidInput(
            "W must have shape (M, Na, Nb, Nc)");
    if (W.shape(0) == 2)
        return window_impl<2>(W, U, V, cubes, lo, hi, from_velocities,
                              fd_order, T);
    if (W.shape(0) == 3)
        return window_impl<3>(W, U, V, cubes, lo, hi, from_velocities,
                              fd_order, T);
    throw tres_serols::InvalidInput("blocks of 2 or 3 bands only");
}

void copy_patch(const tres_serols::hermite::Coefficients& c,
                double* out)
{
    std::copy(c.begin(), c.end(), out);
}

// S (Na, Nb, Nc, 4, 4, 4), v (Na, Nb, Nc, 3, 4, 4, 4), overlap (Na, Nb, Nc),
// (median overlap across the cell edge, inside)
py::tuple py_pair_patches(const DArray& W, const DArray& gradients,
                          const CdArray& U,
                          const std::optional<CdArray>& V,
                          tres_serols::Index b0,
                          std::optional<MaskIn> mask,
                          bool from_velocities, int fd_order,
                          int num_threads)
{
    namespace bl = tres_serols::blocks;
    const bl::BlockInput in = block_input(W, U, V);
    const auto grads = view_of<5>(gradients, "gradients");
    const auto s = dims<4>(W);
    if (mask && mask->size() != s[1] * s[2] * s[3])
        throw tres_serols::InvalidInput(
            "mask must have shape (Na, Nb, Nc)");
    bl::PairPatches pp;
    {
        py::gil_scoped_release release;
        pp = bl::pair_patches(
            in, grads, b0, mask ? mask->data() : nullptr,
            gradient_options(from_velocities, fd_order), num_threads);
    }
    DArray S({s[1], s[2], s[3], py::ssize_t(4), py::ssize_t(4),
              py::ssize_t(4)});
    DArray v({s[1], s[2], s[3], py::ssize_t(3), py::ssize_t(4),
              py::ssize_t(4), py::ssize_t(4)});
    DArray overlap({s[1], s[2], s[3]});
    for (std::size_t p = 0; p < pp.S.size(); ++p) {
        copy_patch(pp.S[p], S.mutable_data() + 64 * p);
        for (int k = 0; k < 3; ++k)
            copy_patch(pp.v[p][k], v.mutable_data() + 64 * (3 * p + k));
        overlap.mutable_data()[p] = pp.overlap[p];
    }
    return py::make_tuple(S, v, overlap,
                          py::make_tuple(pp.gauge.median_across_edge,
                                         pp.gauge.median_inside));
}

// coeffs (m, 9, 4, 4, 4), overlap (m,), (median across the edge, inside)
py::tuple py_block3_patches(const DArray& W, const CdArray& U,
                            const std::optional<CdArray>& V,
                            tres_serols::Index b0, const IArray& cubes,
                            bool from_velocities, int fd_order,
                            int num_threads)
{
    namespace bl = tres_serols::blocks;
    const bl::BlockInput in = block_input(W, U, V);
    const auto list = cube_list(cubes);
    bl::Block3Patches bp;
    {
        py::gil_scoped_release release;
        bp = bl::block3_patches(
            in, b0, list, gradient_options(from_velocities, fd_order),
            num_threads);
    }
    const py::ssize_t m = list.size();
    DArray coeffs({m, py::ssize_t(9), py::ssize_t(4), py::ssize_t(4),
                   py::ssize_t(4)});
    DArray overlap(m);
    for (py::ssize_t c = 0; c < m; ++c) {
        for (int k = 0; k < 9; ++k)
            copy_patch(bp.coeffs[c][k],
                       coeffs.mutable_data() + 64 * (9 * c + k));
        overlap.mutable_data()[c] = bp.overlap[c];
    }
    return py::make_tuple(coeffs, overlap,
                          py::make_tuple(bp.gauge.median_across_edge,
                                         bp.gauge.median_inside));
}

// (3, Na, Nb, Nc) adjacent-node overlaps of a block's eigenvectors
// U (Na, Nb, Nc, n, M)
DArray py_edge_overlaps(const CdArray& U)
{
    namespace bl = tres_serols::blocks;
    if (U.ndim() != 5)
        throw tres_serols::InvalidInput(
            "U must have shape (Na, Nb, Nc, n, M)");
    const auto s = dims<5>(U);
    std::vector<double> zeros(s[4] * s[0] * s[1] * s[2], 0.0);
    const bl::BlockInput in{
        tres_serols::StridedView<const double, 4>::row_major(
            zeros.data(), {s[4], s[0], s[1], s[2]}),
        view_of<5>(U, "U"), std::nullopt};
    std::vector<double> e;
    if (s[4] == 2)
        e = bl::edge_overlaps(bl::BlockSource<2>(in, 0));
    else if (s[4] == 3)
        e = bl::edge_overlaps(bl::BlockSource<3>(in, 0));
    else
        throw tres_serols::InvalidInput("blocks of 2 or 3 bands only");
    DArray out({py::ssize_t(3), s[0], s[1], s[2]});
    std::copy(e.begin(), e.end(), out.mutable_data());
    return out;
}

void py_remove_position_phases(CdArray& U, const DArray& q,
                               const DArray& positions,
                               int dof_per_atom)
{
    tres_serols::remove_position_phases(
        mutable_view_of<3>(U, "eigenvectors"), view_of<2>(q, "qpoints"),
        view_of<2>(positions, "positions"), dof_per_atom);
}

void py_velocity_matrices_to_periodic_gauge(CdArray& V, const DArray& W,
                                            const CdArray& U,
                                            const DArray& positions,
                                            int dof_per_atom)
{
    tres_serols::velocity_matrices_to_periodic_gauge(
        mutable_view_of<4>(V, "velocity_matrices"), view_of<2>(W, "W"),
        view_of<3>(U, "eigenvectors"),
        view_of<2>(positions, "positions"), dof_per_atom);
}

// --- degeneracy detection and the per-cube plan ------------------------------

using BArray = py::array_t<bool>;

BArray mask_array(const tres_serols::GridMask& m,
                  const tres_serols::GridShape& s)
{
    BArray out({s[0], s[1], s[2]});
    std::transform(m.begin(), m.end(), out.mutable_data(),
                   [](std::uint8_t v) { return v != 0; });
    return out;
}

DArray node_array(const std::vector<double>& v,
                  const tres_serols::GridShape& s)
{
    DArray out({s[0], s[1], s[2]});
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

py::dict pair_dict(
    const std::map<tres_serols::BandPair, tres_serols::GridMask>& pairs,
    const tres_serols::GridShape& s)
{
    py::dict out;
    for (const auto& [p, cubes] : pairs)
        out[py::make_tuple(p[0], p[1])] = mask_array(cubes, s);
    return out;
}

// ([(min_gap, min_distance, n_flagged, [(n_nodes, span, extended)],
//   extended_mask, distance)] per adjacent pair, [triple_distance], summary)
py::tuple report_tuple(const tres_serols::DegeneracyReport& rep)
{
    py::list contacts, triples;
    for (const auto& c : rep.contacts) {
        py::list comps;
        for (const auto& k : c.components)
            comps.append(py::make_tuple(k.n_nodes, k.span, k.extended));
        contacts.append(py::make_tuple(
            c.min_gap, c.min_distance, c.n_flagged, comps,
            mask_array(c.extended_mask, rep.shape),
            node_array(c.distance, rep.shape)));
    }
    for (const auto& t : rep.triple_distance)
        triples.append(node_array(t, rep.shape));
    return py::make_tuple(contacts, triples, rep.summary());
}

// ({pair: cubes}, single (n_bands, Na, Nb, Nc), triple, conflict,
//  {pair: rejected}, acoustic or None, acoustic_rejected or None, summary)
py::tuple plan_tuple(const tres_serols::ChannelPlan& plan,
                     const tres_serols::GridShape& s,
                     tres_serols::Index n_bands)
{
    BArray single({n_bands, s[0], s[1], s[2]});
    std::transform(plan.single_cubes.begin(), plan.single_cubes.end(),
                   single.mutable_data(),
                   [](std::uint8_t v) { return v != 0; });
    auto optional_mask =
        [&](const std::optional<tres_serols::GridMask>& m)
        -> py::object {
        if (!m)
            return py::none();
        return mask_array(*m, s);
    };
    return py::make_tuple(pair_dict(plan.pair_cubes, s), single,
                          mask_array(plan.triple_cubes, s),
                          mask_array(plan.conflict_cubes, s),
                          pair_dict(plan.rejected_cubes, s),
                          optional_mask(plan.acoustic_cubes),
                          optional_mask(plan.acoustic_rejected_cubes),
                          plan.summary());
}

py::tuple py_diagnose_degeneracies(const DArray& values,
                                   const DArray& gradients,
                                   double alpha,
                                   tres_serols::Index max_point_span)
{
    using namespace tres_serols;
    const BandGrid bands(view_of<4>(values, "values"),
                         view_of<5>(gradients, "gradients"));
    const DegeneracyReport rep = [&] {
        py::gil_scoped_release release;
        return diagnose_degeneracies(bands, alpha, max_point_span);
    }();
    return report_tuple(rep);
}

// extended_masks (n_pairs, Na, Nb, Nc), triple_distance (n_pairs - 1, ...)
// -> plan_tuple
py::tuple py_plan_channels(
    const py::array_t<std::uint8_t,
                      py::array::c_style | py::array::forcecast>& masks,
    const py::array_t<double, py::array::c_style |
                                  py::array::forcecast>& triple,
    double alpha, tres_serols::Index n_bands,
    const std::optional<std::vector<std::array<tres_serols::Index, 2>>>&
        allowed)
{
    using namespace tres_serols;
    if (masks.ndim() != 4 || triple.ndim() != 4)
        throw InvalidInput(
            "masks and triple distances must be (n, Na, Nb, Nc)");
    const GridShape s(masks.shape(1), masks.shape(2), masks.shape(3));
    const Index n = s.n_nodes();
    std::vector<GridMask> m(masks.shape(0));
    for (py::ssize_t k = 0; k < masks.shape(0); ++k)
        m[k].assign(masks.data() + k * n, masks.data() + (k + 1) * n);
    std::vector<std::vector<double>> t(triple.shape(0));
    for (py::ssize_t k = 0; k < triple.shape(0); ++k)
        t[k].assign(triple.data() + k * n, triple.data() + (k + 1) * n);
    std::set<BandPair> allow;
    if (allowed)
        allow.insert(allowed->begin(), allowed->end());
    const ChannelPlan plan = plan_channels(s, n_bands, m, t, alpha,
                                           allowed ? &allow : nullptr);
    return plan_tuple(plan, s, n_bands);
}

py::tuple py_periodic_components(
    const py::array_t<bool, py::array::c_style | py::array::forcecast>&
        mask)
{
    using namespace tres_serols;
    if (mask.ndim() != 3)
        throw InvalidInput("the mask must be (Na, Nb, Nc)");
    const GridShape s(mask.shape(0), mask.shape(1), mask.shape(2));
    const GridMask m(mask.data(), mask.data() + s.n_nodes());
    const auto [labels, n] = periodic_components(m, s);
    py::array_t<std::int64_t> out({s[0], s[1], s[2]});
    std::copy(labels.begin(), labels.end(), out.mutable_data());
    return py::make_tuple(out, n);
}

// --- the acoustic bands at Gamma -------------------------------------------

py::tuple py_gamma_node(const std::array<tres_serols::Index, 3>& shape,
                        const std::array<double, 3>& offset)
{
    const auto n = tres_serols::gamma::gamma_node(
        tres_serols::GridShape(shape[0], shape[1], shape[2]), offset);
    return py::make_tuple(n[0], n[1], n[2]);
}

BArray py_gamma_region(const std::array<tres_serols::Index, 3>& shape,
                       const std::array<double, 3>& offset, int radius)
{
    const tres_serols::GridShape s(shape[0], shape[1], shape[2]);
    return mask_array(
        tres_serols::gamma::gamma_region(s, offset, radius), s);
}

BArray py_gamma_box_cubes(
    const std::array<tres_serols::Index, 3>& shape,
    const std::array<tres_serols::Index, 3>& node)
{
    const tres_serols::GridShape s(shape[0], shape[1], shape[2]);
    return mask_array(tres_serols::gamma::box_cubes(s, node), s);
}

py::dict py_check_gamma_isolation(
    const DArray& W, const CdArray& U,
    const std::array<tres_serols::Index, 3>& node, int radius,
    double min_overlap, double min_frame_overlap)
{
    const auto in = block_input(W, U, std::nullopt);
    const auto r = tres_serols::gamma::check_isolation(
        in, node, radius, min_overlap, min_frame_overlap);
    py::dict out;
    out["radius"] = r.radius;
    if (!std::isnan(r.min_gap))
        out["min_gap"] = r.min_gap;
    out["min_overlap"] = r.min_overlap;
    out["min_frame_overlap"] = r.min_frame_overlap;
    return out;
}

// -> (coeffs (9, D+1, D+1, D+1), residual)
py::tuple py_fit_gamma_model(
    const DArray& W, const CdArray& U, const CdArray& V,
    const std::array<tres_serols::Index, 3>& node, int degree)
{
    const auto in = block_input(W, U, V);
    tres_serols::gamma::Model model;
    {
        py::gil_scoped_release release;
        model = tres_serols::gamma::fit_model(in, node, degree);
    }
    const py::ssize_t d1 = degree + 1;
    DArray coeffs({py::ssize_t(9), d1, d1, d1});
    std::copy(model.coeffs.begin(), model.coeffs.end(),
              coeffs.mutable_data());
    return py::make_tuple(coeffs, model.residual);
}

// -> (N, dos, re_g, n_rays), scaled by the cube volume and the prefactor
// Per-node projected weights of the Gamma model (internal, for tests):
// (nodes (n, 3), delta, pv), the weights (n_R, n_nodes, 3, 3, n_W) complex;
// pv None without want_re_g.
py::tuple py_gamma_model_node_weights(
    const CArray& coeffs,
    const std::array<tres_serols::Index, 3>& shape,
    const CArray& energies,
    const std::vector<std::array<double, 3>>& theta, int degree,
    double volume_prefactor, int extent, int n_panels, int num_threads,
    bool want_re_g)
{
    using namespace tres_serols;
    if (coeffs.ndim() != 4 || coeffs.shape(0) != 9 ||
        coeffs.shape(1) != coeffs.shape(2) ||
        coeffs.shape(1) != coeffs.shape(3))
        throw InvalidInput("coeffs must have shape (9, D+1, D+1, D+1)");
    gamma::Model model{
        static_cast<int>(coeffs.shape(1)) - 1,
        std::vector<double>(coeffs.data(),
                            coeffs.data() + coeffs.size()),
        {0, 0, 0},
        0.0};
    const GridShape s(shape[0], shape[1], shape[2]);
    const Eigen::Map<const Eigen::VectorXd> e(energies.data(),
                                              energies.size());
    gamma::ModelNodeWeights r;
    {
        py::gil_scoped_release release;
        r = gamma::model_node_weights(model, s, e, theta, degree,
                                      volume_prefactor, extent,
                                      n_panels, num_threads, want_re_g);
    }
    const py::ssize_t n = r.nodes.size();
    py::array_t<int> nodes({n, py::ssize_t(3)});
    for (py::ssize_t m = 0; m < n; ++m)
        for (int a = 0; a < 3; ++a)
            nodes.mutable_at(m, a) = r.nodes[m][a];
    auto to_numpy = [&](const std::vector<std::complex<double>>& v) {
        py::array_t<std::complex<double>> out(
            {py::ssize_t(theta.size()), n, py::ssize_t(3),
             py::ssize_t(3), py::ssize_t(e.size())});
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    return py::make_tuple(nodes, to_numpy(r.delta),
                          want_re_g ? py::object(to_numpy(r.pv))
                                    : py::object(py::none()));
}

py::tuple py_integrate_gamma_model(
    const CArray& coeffs,
    const std::array<tres_serols::Index, 3>& shape,
    const CArray& energies, double volume_prefactor, int extent,
    int n_panels, int num_threads, bool want_re_g)
{
    using namespace tres_serols;
    if (coeffs.ndim() != 4 || coeffs.shape(0) != 9 ||
        coeffs.shape(1) != coeffs.shape(2) ||
        coeffs.shape(1) != coeffs.shape(3))
        throw InvalidInput("coeffs must have shape (9, D+1, D+1, D+1)");
    gamma::Model model{
        static_cast<int>(coeffs.shape(1)) - 1,
        std::vector<double>(coeffs.data(),
                            coeffs.data() + coeffs.size()),
        {0, 0, 0},
        0.0};
    const GridShape s(shape[0], shape[1], shape[2]);
    const Eigen::Map<const Eigen::VectorXd> e(energies.data(),
                                              energies.size());
    gamma::ModelIntegral r;
    {
        py::gil_scoped_release release;
        r = gamma::integrate_model(model, s, e, volume_prefactor,
                                   extent, n_panels, num_threads,
                                   want_re_g);
    }
    auto vec = [](const Eigen::VectorXd& v) {
        DArray a(v.size());
        std::copy(v.data(), v.data() + v.size(), a.mutable_data());
        return a;
    };
    py::dict st;
    st["n_panels"] = r.stats.n_panels;
    st["seconds_breakpoints"] = r.stats.seconds_breakpoints;
    st["seconds_ray_setup"] = r.stats.seconds_ray_setup;
    st["seconds_panel_roots"] = r.stats.seconds_panel_roots;
    st["seconds_panel_rest"] = r.stats.seconds_panel_rest;
    st["n_far_panels"] = r.stats.n_far_panels;
    st["seconds_far_panels"] = r.stats.seconds_far_panels;
    return py::make_tuple(vec(r.N), vec(r.dos), vec(r.re_g), r.n_rays,
                          st);
}

// --- crystal symmetry ----------------------------------------------------------

using tres_serols::CrystalSymmetry;

std::vector<Eigen::MatrixXcd> complex_matrices(const py::list& ms)
{
    std::vector<Eigen::MatrixXcd> out;
    for (const auto& item : ms) {
        const auto a = py::cast<
            py::array_t<Cd, py::array::c_style | py::array::forcecast>>(
            item);
        if (a.ndim() != 2 || a.shape(0) != a.shape(1))
            throw tres_serols::InvalidInput(
                "operator matrices must be square");
        Eigen::MatrixXcd M(a.shape(0), a.shape(1));
        for (py::ssize_t i = 0; i < a.shape(0); ++i)
            for (py::ssize_t j = 0; j < a.shape(1); ++j)
                M(i, j) = a.at(i, j);
        out.push_back(M);
    }
    return out;
}

CdArray complex_array(const Eigen::MatrixXcd& M)
{
    CdArray a({M.rows(), M.cols()});
    for (Eigen::Index i = 0; i < M.rows(); ++i)
        for (Eigen::Index j = 0; j < M.cols(); ++j)
            a.mutable_at(i, j) = M(i, j);
    return a;
}

CrystalSymmetry py_symmetry_from_cell(const DArray& lattice,
                                      const DArray& positions,
                                      const std::vector<int>& numbers,
                                      double symprec)
{
    if (lattice.ndim() != 2 || lattice.shape(0) != 3 ||
        lattice.shape(1) != 3 || positions.ndim() != 2 ||
        positions.shape(1) != 3)
        throw tres_serols::InvalidInput(
            "lattice (3, 3) and positions (n_atoms, 3)");
    Eigen::Matrix3d A;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            A(i, j) = lattice.at(i, j);
    Eigen::MatrixX3d P(positions.shape(0), 3);
    for (py::ssize_t a = 0; a < positions.shape(0); ++a)
        for (int i = 0; i < 3; ++i)
            P(a, i) = positions.at(a, i);
    return CrystalSymmetry::from_cell(A, P, numbers, symprec);
}

py::tuple py_little_groups(
    const CrystalSymmetry& sym,
    const std::array<tres_serols::Index, 3>& shape)
{
    const tres_serols::GridShape s(shape[0], shape[1], shape[2]);
    const auto lg = tres_serols::little_groups_on_grid(sym, s);
    BArray u({s[0], s[1], s[2], py::ssize_t(sym.n_ops())}),
        a({s[0], s[1], s[2], py::ssize_t(sym.n_ops())});
    std::transform(lg.unitary.begin(), lg.unitary.end(),
                   u.mutable_data(),
                   [](std::uint8_t v) { return v != 0; });
    std::transform(lg.antiunitary.begin(), lg.antiunitary.end(),
                   a.mutable_data(),
                   [](std::uint8_t v) { return v != 0; });
    return py::make_tuple(u, a);
}

CdArray py_hermitian_commutant(const py::list& unitary,
                               const py::list& antiunitary, double tol)
{
    const auto X = tres_serols::hermitian_commutant(
        complex_matrices(unitary), complex_matrices(antiunitary), tol);
    const py::ssize_t d = X.front().rows();
    CdArray out({py::ssize_t(X.size()), d, d});
    for (std::size_t k = 0; k < X.size(); ++k)
        for (py::ssize_t i = 0; i < d; ++i)
            for (py::ssize_t j = 0; j < d; ++j)
                out.mutable_at(k, i, j) = X[k](i, j);
    return out;
}

py::list py_invariant_decomposition(const py::list& unitary,
                                    const py::list& antiunitary,
                                    double tol, unsigned seed)
{
    py::list out;
    for (const auto& block : tres_serols::invariant_decomposition(
             complex_matrices(unitary), complex_matrices(antiunitary),
             tol, seed))
        out.append(complex_array(block));
    return out;
}

py::list py_degenerate_sets(const std::vector<double>& W, double rtol,
                            double atol)
{
    py::list out;
    for (const auto& s : tres_serols::degenerate_sets(W, rtol, atol))
        out.append(py::array_t<std::int64_t>(s.size(), s.data()));
    return out;
}

double py_check_grid_symmetry(const CrystalSymmetry& sym,
                              const DArray& W)
{
    return tres_serols::check_grid_symmetry(sym, view_of<4>(W, "W"));
}

// -> (pair_cubes, triple_cubes, node_sets, n_pair_segments,
//     n_crossing_segments, accidental_nodes, summary)
py::tuple py_symmetry_contacts(const CrystalSymmetry& sym,
                               const DArray& W, const CdArray& U,
                               int dof_per_atom, double rtol)
{
    using namespace tres_serols;
    const auto w = view_of<4>(W, "W");
    const auto u = view_of<5>(U, "eigenvectors");
    const SymmetryContacts sc = [&] {
        py::gil_scoped_release release;
        return symmetry_contacts(sym, w, u, dof_per_atom, rtol);
    }();
    const GridShape s(W.shape(1), W.shape(2), W.shape(3));
    py::dict node_sets;
    for (const auto& [d, c] : sc.node_sets)
        node_sets[py::int_(d)] = c;
    return py::make_tuple(pair_dict(sc.pair_cubes, s),
                          mask_array(sc.triple_cubes, s), node_sets,
                          sc.n_pair_segments, sc.n_crossing_segments,
                          sc.accidental_nodes, sc.summary(sym));
}

tres_serols::GridMask grid_mask(
    const py::array_t<bool, py::array::c_style | py::array::forcecast>&
        m)
{
    return tres_serols::GridMask(m.data(), m.data() + m.size());
}

BArray py_dilate_cubes(
    const py::array_t<bool, py::array::c_style | py::array::forcecast>&
        mask,
    int width)
{
    if (mask.ndim() != 3)
        throw tres_serols::InvalidInput(
            "the mask must be (Na, Nb, Nc)");
    const tres_serols::GridShape s(mask.shape(0), mask.shape(1),
                                   mask.shape(2));
    return mask_array(
        tres_serols::dilate_cubes(grid_mask(mask), s, width), s);
}

// pair_cubes {(n, n+1): (Na, Nb, Nc)}, triple (Na, Nb, Nc), extended_masks
// (n_pairs, Na, Nb, Nc) or None -> ({pair: cubes}, single, triple, conflict)
py::tuple py_plan_from_symmetry(
    const py::dict& pair_cubes,
    const py::array_t<bool, py::array::c_style | py::array::forcecast>&
        triple,
    tres_serols::Index n_bands,
    const std::optional<py::array_t<
        std::uint8_t, py::array::c_style | py::array::forcecast>>&
        extended_masks,
    int dilate,
    const std::optional<std::vector<std::array<tres_serols::Index, 2>>>&
        allowed)
{
    using namespace tres_serols;
    const GridShape s(triple.shape(0), triple.shape(1),
                      triple.shape(2));
    SymmetryContacts sc;
    sc.triple_cubes = grid_mask(triple);
    for (const auto& [key, value] : pair_cubes) {
        const auto p = py::cast<std::array<Index, 2>>(key);
        sc.pair_cubes[p] = grid_mask(
            py::cast<py::array_t<bool, py::array::c_style |
                                           py::array::forcecast>>(
                value));
    }
    std::optional<DegeneracyReport> report;
    if (extended_masks) {
        report = DegeneracyReport{s, 1.0, 5, {}, {}};
        const Index n = s.n_nodes();
        for (py::ssize_t k = 0; k < extended_masks->shape(0); ++k) {
            PairContact c{};
            c.extended_mask.assign(extended_masks->data() + k * n,
                                   extended_masks->data() +
                                       (k + 1) * n);
            report->contacts.push_back(std::move(c));
        }
    }
    std::set<BandPair> allow;
    if (allowed)
        allow.insert(allowed->begin(), allowed->end());
    const ChannelPlan plan = plan_channels_from_symmetry(
        sc, s, n_bands, report ? &*report : nullptr, dilate,
        allowed ? &allow : nullptr);
    return plan_tuple(plan, s, n_bands);
}

// --- the phonon driver -----------------------------------------------------------

py::dict block_stats(const tres_serols::BlockStats& s)
{
    py::dict d;
    d["n_cubes"] = s.n_cubes;
    d["n_leaves"] = s.n_leaves;
    d["n_uncertified"] = s.n_uncertified;
    d["uncertified_fraction"] = s.uncertified_fraction;
    return d;
}

DArray rows_array(const tres_serols::BandArray& a)
{
    DArray out({a.rows(), a.cols()});
    std::copy(a.data(), a.data() + a.size(), out.mutable_data());
    return out;
}

enum class PhononPath
{
    dos,
    greens,
    pdos,
    greens_matrix,
    delta_weights,
    velocity_dos
};

// ThreePhononWeights -> dict: start, second, third, node (flat), value,
// and the cone statistics
py::dict three_phonon_dict(const tres_serols::ThreePhononWeights& w)
{
    auto to_numpy = [](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        py::array_t<T> out(static_cast<py::ssize_t>(v.size()));
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    };
    py::dict out;
    out["start"] = to_numpy(w.start);
    out["second"] = to_numpy(w.second);
    out["third"] = to_numpy(w.third);
    out["node"] = to_numpy(w.node);
    out["value"] = to_numpy(w.value);
    out["n_cone_cells"] = w.n_cone_cells;
    out["n_cone_cells_integrated"] = w.n_cone_cells_integrated;
    out["model_residual"] = w.model_residual;
    return out;
}

// three_phonon_weights -> three_phonon_dict
py::dict py_three_phonon_weights(
    const DArray& values, const DArray& gradients,
    const CdArray& eigenvectors, const CdArray& velocities,
    const std::array<double, 3>& offset,
    const std::array<tres_serols::Index, 3>& q, int sign,
    const CArray& energies, int max_depth, int cone_panels,
    double volume_prefactor, int num_threads)
{
    using namespace tres_serols;
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    PhononGrid grid{BandGrid(view_of<4>(values, "values"),
                             view_of<5>(gradients, "gradients")),
                    view_of<5>(eigenvectors, "eigenvectors"),
                    view_of<6>(velocities, "velocity_matrices"),
                    offset};
    ThreePhononOptions o;
    o.max_depth = max_depth;
    o.cone_panels = cone_panels;
    o.volume_prefactor = volume_prefactor;
    o.num_threads = num_threads;
    ThreePhononWeights w;
    {
        py::gil_scoped_release release;
        w = three_phonon_weights(grid, q, sign,
                                 Eigen::Map<const Eigen::VectorXd>(
                                     energies.data(), energies.size()),
                                 o);
    }
    return three_phonon_dict(w);
}

// ThreePhononIntegrator(values, gradients, eigenvectors,
// acoustic_velocities (5, 5, 5, 3, 3, 3), offset, options)
tres_serols::ThreePhononIntegrator py_three_phonon_integrator(
    const DArray& values, const DArray& gradients,
    const CdArray& eigenvectors, const CdArray& acoustic_velocities,
    const std::array<double, 3>& offset, int max_depth, int cone_panels,
    double volume_prefactor, int num_threads)
{
    using namespace tres_serols;
    const PhononGrid grid{BandGrid(view_of<4>(values, "values"),
                                   view_of<5>(gradients, "gradients")),
                          view_of<5>(eigenvectors, "eigenvectors"),
                          std::nullopt, offset};
    ThreePhononOptions o;
    o.max_depth = max_depth;
    o.cone_panels = cone_panels;
    o.volume_prefactor = volume_prefactor;
    o.num_threads = num_threads;
    py::gil_scoped_release release;
    return ThreePhononIntegrator(
        grid, view_of<6>(acoustic_velocities, "acoustic_velocities"),
        o);
}

// The three-phonon options in two dimensions.
tres_serols::ThreePhononOptions three_phonon_options_2d(
    int max_depth, int cone_panels, double volume_prefactor,
    int num_threads, int n_flexural, int gamma_acoustic_radius)
{
    tres_serols::ThreePhononOptions o;
    o.max_depth = max_depth;
    o.cone_panels = cone_panels;
    o.volume_prefactor = volume_prefactor;
    o.num_threads = num_threads;
    o.n_flexural = n_flexural;
    o.gamma_acoustic_radius = gamma_acoustic_radius;
    return o;
}

// A two-dimensional phonon grid (values (n, Na, Nb), gradients (n, Na,
// Nb, 2), eigenvectors (Na, Nb, n, n), velocities (Na, Nb, 2, n, n),
// mirror (n, n)).
tres_serols::PhononGrid2D phonon_grid_2d(
    const py::array_t<double>& values,
    const py::array_t<double>& gradients, const CdArray& eigenvectors,
    const std::optional<CdArray>& velocities,
    const std::optional<py::array_t<double>>& mirror,
    std::array<double, 2> offset)
{
    using namespace tres_serols;
    PhononGrid2D grid{BandGrid2D(view_of<3>(values, "values"),
                                 view_of<4>(gradients, "gradients")),
                      view_of<4>(eigenvectors, "eigenvectors"),
                      std::nullopt, offset};
    if (velocities)
        grid.velocities = view_of<5>(*velocities, "velocity_matrices");
    if (mirror)
        grid.mirror = view_of<2>(*mirror, "mirror");
    return grid;
}

// three_phonon_weights on a two-dimensional grid -> three_phonon_dict
py::dict py_three_phonon_weights_2d(
    const py::array_t<double>& values,
    const py::array_t<double>& gradients, const CdArray& eigenvectors,
    const CdArray& velocities,
    const std::optional<py::array_t<double>>& mirror,
    std::array<double, 2> offset,
    const std::array<tres_serols::Index, 2>& q, int sign,
    const CArray& energies, int max_depth, int cone_panels,
    double volume_prefactor, int num_threads, int n_flexural,
    int gamma_acoustic_radius)
{
    using namespace tres_serols;
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    const PhononGrid2D grid = phonon_grid_2d(
        values, gradients, eigenvectors, velocities, mirror, offset);
    const ThreePhononOptions o = three_phonon_options_2d(
        max_depth, cone_panels, volume_prefactor, num_threads,
        n_flexural, gamma_acoustic_radius);
    ThreePhononWeights w;
    {
        py::gil_scoped_release release;
        w = three_phonon_weights(grid, q, sign,
                                 Eigen::Map<const Eigen::VectorXd>(
                                     energies.data(), energies.size()),
                                 o);
    }
    return three_phonon_dict(w);
}

// ThreePhononIntegrator2D(values, gradients, eigenvectors,
// acoustic_velocities (2r + 1, 2r + 1, 2, 3, 3), mirror, offset, options)
tres_serols::ThreePhononIntegrator2D py_three_phonon_integrator_2d(
    const py::array_t<double>& values,
    const py::array_t<double>& gradients, const CdArray& eigenvectors,
    const CdArray& acoustic_velocities,
    const std::optional<py::array_t<double>>& mirror,
    std::array<double, 2> offset, int max_depth, int cone_panels,
    double volume_prefactor, int num_threads, int n_flexural)
{
    using namespace tres_serols;
    const PhononGrid2D grid = phonon_grid_2d(
        values, gradients, eigenvectors, std::nullopt, mirror, offset);
    const ThreePhononOptions o = three_phonon_options_2d(
        max_depth, cone_panels, volume_prefactor, num_threads,
        n_flexural, 2);
    py::gil_scoped_release release;
    return ThreePhononIntegrator2D(
        grid, view_of<5>(acoustic_velocities, "acoustic_velocities"),
        o);
}

// The phonon driver's paths -> dict: channels; N and dos or re_g and im_g
// (n_channels, n), pdos (n_modes, n), or gamma_pv and gamma_delta (n,
// dim, dim); report and plan tuples, statistics, warnings and the summary
py::dict py_phonon_path(
    const DArray& values, const DArray& gradients,
    const std::optional<CdArray>& eigenvectors,
    const std::optional<CdArray>& velocities,
    const std::array<double, 3>& offset, const CArray& energies,
    int max_depth, int pair_max_depth, int acoustic_max_depth,
    double alpha, tres_serols::Index max_point_span, double min_overlap,
    double volume_prefactor, int num_threads, int fd_order,
    const std::optional<std::vector<std::array<tres_serols::Index, 2>>>&
        allowed_pairs,
    const CrystalSymmetry* symmetry, int symmetry_dilate,
    int dof_per_atom, std::optional<int> gamma_acoustic_radius,
    const std::array<int, 3>& supercell, double projected_memory_mb,
    PhononPath path)
{
    using namespace tres_serols;
    if (energies.ndim() != 1)
        throw InvalidInput("energies must be 1-D");
    PhononGrid grid{BandGrid(view_of<4>(values, "values"),
                             view_of<5>(gradients, "gradients")),
                    std::nullopt, std::nullopt, offset};
    if (eigenvectors)
        grid.eigenvectors = view_of<5>(*eigenvectors, "eigenvectors");
    if (velocities)
        grid.velocities = view_of<6>(*velocities, "velocity_matrices");
    PhononOptions o;
    o.max_depth = max_depth;
    o.pair_max_depth = pair_max_depth;
    o.acoustic_max_depth = acoustic_max_depth;
    o.alpha = alpha;
    o.max_point_span = max_point_span;
    o.min_overlap = min_overlap;
    o.volume_prefactor = volume_prefactor;
    o.num_threads = num_threads;
    o.fd_order = fd_order;
    if (allowed_pairs)
        o.allowed_pairs.emplace(allowed_pairs->begin(),
                                allowed_pairs->end());
    o.symmetry = symmetry;
    o.symmetry_dilate = symmetry_dilate;
    o.dof_per_atom = dof_per_atom;
    o.gamma_acoustic_radius = gamma_acoustic_radius;
    o.projected_memory_mb = projected_memory_mb;

    const Eigen::Map<const Eigen::VectorXd> points(energies.data(),
                                                   energies.size());
    py::dict out;
    std::optional<PhononDos> dos;
    std::optional<PhononGreens> gr;
    std::optional<PhononPdos> pdos;
    std::optional<PhononGreensMatrix> gm;
    std::optional<PhononDeltaWeights> dw;
    std::optional<PhononVelocityDos> vd;
    {
        py::gil_scoped_release release;
        switch (path) {
            case PhononPath::dos:
                dos = phonon_dos(grid, points, o);
                break;
            case PhononPath::velocity_dos:
                vd = phonon_velocity_dos(grid, points, o);
                break;
            case PhononPath::greens:
                gr = phonon_greens(grid, points, o);
                break;
            case PhononPath::pdos:
                pdos = phonon_pdos(grid, points, o);
                break;
            case PhononPath::greens_matrix:
                gm = phonon_greens_matrix(grid, points, supercell, o);
                break;
            case PhononPath::delta_weights:
                dw = phonon_delta_weights(grid, points, o);
                break;
        }
    }
    auto matrices = [](const std::vector<Eigen::MatrixXcd>& v) {
        const py::ssize_t n = v.size(), d = n ? v[0].rows() : 0;
        py::array_t<std::complex<double>> a({n, d, d});
        auto m = a.mutable_unchecked<3>();
        for (py::ssize_t w = 0; w < n; ++w)
            for (py::ssize_t i = 0; i < d; ++i)
                for (py::ssize_t j = 0; j < d; ++j)
                    m(w, i, j) = v[w](i, j);
        return a;
    };
    const PhononRun* run = nullptr;
    switch (path) {
        case PhononPath::dos:
            out["N"] = rows_array(dos->N);
            out["dos"] = rows_array(dos->dos);
            run = &*dos;
            break;
        case PhononPath::velocity_dos: {
            // (n_channels, 6, n): the components (00, 11, 22, 12, 02, 01)
            const Index n_ch = vd->dos.rows(), n_e = vd->dos.cols();
            DArray t({n_ch, Index(6), n_e});
            auto m = t.mutable_unchecked<3>();
            for (Index c = 0; c < n_ch; ++c)
                for (int q = 0; q < 6; ++q)
                    for (Index e = 0; e < n_e; ++e)
                        m(c, q, e) = vd->tensor[q](c, e);
            out["tensor"] = t;
            out["dos"] = rows_array(vd->dos);
            run = &*vd;
            break;
        }
        case PhononPath::greens:
            out["re_g"] = rows_array(gr->re_g);
            out["im_g"] = rows_array(gr->im_g);
            run = &*gr;
            break;
        case PhononPath::pdos: {
            DArray a({pdos->pdos.rows(), pdos->pdos.cols()});
            auto m = a.mutable_unchecked<2>();
            for (Index i = 0; i < pdos->pdos.rows(); ++i)
                for (Index j = 0; j < pdos->pdos.cols(); ++j)
                    m(i, j) = pdos->pdos(i, j);
            out["pdos"] = a;
            run = &*pdos;
            break;
        }
        case PhononPath::greens_matrix:
            out["gamma_pv"] = matrices(gm->gamma_pv);
            out["gamma_delta"] = matrices(gm->gamma_delta);
            run = &*gm;
            break;
        case PhononPath::delta_weights: {
            out["gamma_pv"] = matrices(dw->gamma_pv);
            out["gamma_delta"] = matrices(dw->gamma_delta);
            auto ints = [](const std::vector<Index>& v) {
                IArray a(static_cast<py::ssize_t>(v.size()));
                std::copy(v.begin(), v.end(), a.mutable_data());
                return a;
            };
            out["start"] = ints(dw->start);
            out["node"] = ints(dw->node);
            out["row"] = ints(dw->row);
            out["col"] = ints(dw->col);
            py::array_t<std::complex<double>> value(
                static_cast<py::ssize_t>(dw->value.size()));
            std::copy(dw->value.begin(), dw->value.end(),
                      value.mutable_data());
            out["value"] = value;
            run = &*dw;
            break;
        }
    }
    const PhononRun& r = *run;
    py::list channels;
    for (const auto& c : r.channels)
        channels.append(py::tuple(py::cast(c)));
    out["channels"] = channels;
    out["report"] = report_tuple(r.report);
    out["plan"] =
        plan_tuple(r.plan, grid.bands.shape(), grid.bands.n_bands());
    py::dict pair_stats;
    for (const auto& [p, s] : r.pair_stats)
        pair_stats[py::make_tuple(p[0], p[1])] = block_stats(s);
    out["pair_stats"] = pair_stats;
    if (r.gamma_stats) {
        const GammaStats& g = *r.gamma_stats;
        py::dict isolation, model, d;
        isolation["radius"] = g.radius;
        if (!std::isnan(g.min_gap))
            isolation["min_gap"] = g.min_gap;
        isolation["min_overlap"] = g.min_overlap;
        isolation["min_frame_overlap"] = g.min_frame_overlap;
        model["n_cubes"] = g.model_cubes;
        model["n_rays"] = g.n_rays;
        model["fit_residual"] = g.fit_residual;
        d["isolation"] = isolation;
        d["gamma_cubes"] = model;
        if (g.patches.n_cubes > 0)
            d["block_cubes"] = block_stats(g.patches);
        out["gamma_stats"] = d;
    }
    else
        out["gamma_stats"] = py::none();
    out["symmetry_summary"] =
        r.symmetry_summary ? py::object(py::str(*r.symmetry_summary))
                           : py::object(py::none());
    out["warnings"] = r.warnings;
    out["summary"] = r.summary();
    return out;
}

} // namespace

py::dict acoustic_model(const tres_serols::AcousticModel1D& mo)
{
    py::dict m;
    m["band"] = mo.band;
    m["a"] = py::make_tuple(mo.a[0], mo.a[1], mo.a[2], mo.a[3]);
    m["u_max"] = mo.u_max;
    m["flexural"] = mo.flexural;
    m["misfit"] = mo.misfit;
    return m;
}

py::dict acoustic_model(const tres_serols::AcousticModel2D& mo)
{
    py::dict m;
    m["band"] = mo.band;
    m["degree"] = mo.degree;
    m["c"] = py::tuple(py::cast(mo.c));
    m["u_max"] = py::make_tuple(mo.u_max[0], mo.u_max[1]);
    m["flexural"] = mo.flexural;
    m["misfit"] = mo.misfit;
    return m;
}

// The joint model of the acoustic bands (two dimensions), or None.
py::object joint_model(const tres_serols::PhononRun1D&)
{
    return py::none();
}

py::object joint_model(const tres_serols::PhononRun2D& run)
{
    if (!run.joint)
        return py::none();
    py::dict m;
    m["bands"] = py::tuple(py::cast(run.joint->bands));
    m["block"] = run.joint->block;
    m["u_max"] =
        py::make_tuple(run.joint->u_max[0], run.joint->u_max[1]);
    m["degree"] = run.joint->degree;
    m["misfit"] = run.joint->misfit;
    return m;
}

// The touching pairs' squares (two dimensions): {(b, b + 1): n_squares}.
py::dict pair_squares(const tres_serols::PhononRun1D&)
{
    return {};
}

py::dict pair_squares(const tres_serols::PhononRun2D& run)
{
    py::dict out;
    for (const auto& [pair, n] : run.pair_squares)
        out[py::make_tuple(pair[0], pair[1])] = n;
    return out;
}

std::vector<std::string> notes(const tres_serols::PhononRun1D&)
{
    return {};
}

std::vector<tres_serols::Index> sectors(const tres_serols::PhononRun1D&)
{
    return {};
}

std::vector<tres_serols::Index> sectors(
    const tres_serols::PhononRun2D& run)
{
    return run.sectors;
}

std::vector<std::string> notes(const tres_serols::PhononRun2D& run)
{
    return run.notes;
}

// The one- and two-dimensional phonon paths (points: omega for the DOS and
// pdos paths, W for the others): a dict with the path's values (as the
// three-dimensional paths': N and dos, re_g and im_g, pdos, gamma_pv and
// gamma_delta, the delta weights), the channels, the acoustic models,
// warnings and the summary.
template<class Grid, class Supercell>
py::dict low_dim_path(const Grid& grid, const CArray& points,
                      const tres_serols::PhononOptions& o,
                      PhononPath path, const Supercell& supercell)
{
    using namespace tres_serols;
    if (points.ndim() != 1)
        throw InvalidInput("points must be 1-D");
    const Eigen::Map<const Eigen::VectorXd> p(points.data(),
                                              points.size());
    auto bands = [](const BandArray& a) {
        py::array_t<double> out({a.rows(), a.cols()});
        std::copy(a.data(), a.data() + a.size(), out.mutable_data());
        return out;
    };
    auto matrices = [](const std::vector<Eigen::MatrixXcd>& v) {
        const py::ssize_t n = v.size(), d = n ? v[0].rows() : 0;
        py::array_t<std::complex<double>> a({n, d, d});
        auto m = a.mutable_unchecked<3>();
        for (py::ssize_t w = 0; w < n; ++w)
            for (py::ssize_t i = 0; i < d; ++i)
                for (py::ssize_t j = 0; j < d; ++j)
                    m(w, i, j) = v[w](i, j);
        return a;
    };
    auto ints = [](const std::vector<Index>& v) {
        IArray a(static_cast<py::ssize_t>(v.size()));
        std::copy(v.begin(), v.end(), a.mutable_data());
        return a;
    };
    py::dict out;
    auto finish = [&](const auto& run) {
        py::list channels, models;
        for (const auto& c : run.channels)
            channels.append(py::tuple(py::cast(c)));
        for (const auto& mo : run.acoustic)
            models.append(acoustic_model(mo));
        out["channels"] = channels;
        out["acoustic_models"] = models;
        out["acoustic_joint"] = joint_model(run);
        out["pair_squares"] = pair_squares(run);
        out["sectors"] = py::cast(sectors(run));
        out["notes"] = py::cast(notes(run));
        out["warnings"] = py::cast(run.warnings);
        out["summary"] = run.summary();
    };
    std::optional<decltype(phonon_dos(grid, p, o))> dos;
    std::optional<decltype(phonon_greens(grid, p, o))> greens;
    std::optional<decltype(phonon_pdos(grid, p, o))> pdos;
    std::optional<decltype(phonon_greens_matrix(grid, p, supercell, o))>
        gm;
    std::optional<decltype(phonon_delta_weights(grid, p, o))> dw;
    std::optional<decltype(phonon_velocity_dos(grid, p, o))> vd;
    {
        py::gil_scoped_release release;
        switch (path) {
            case PhononPath::dos:
                dos = phonon_dos(grid, p, o);
                break;
            case PhononPath::greens:
                greens = phonon_greens(grid, p, o);
                break;
            case PhononPath::pdos:
                pdos = phonon_pdos(grid, p, o);
                break;
            case PhononPath::greens_matrix:
                gm = phonon_greens_matrix(grid, p, supercell, o);
                break;
            case PhononPath::delta_weights:
                dw = phonon_delta_weights(grid, p, o);
                break;
            case PhononPath::velocity_dos:
                vd = phonon_velocity_dos(grid, p, o);
                break;
        }
    }
    switch (path) {
        case PhononPath::velocity_dos: {
            // (n_channels, n_components, n)
            const Index n_ch = vd->dos.rows(), n_e = vd->dos.cols(),
                        n_c = Index(vd->tensor.size());
            DArray t({n_ch, n_c, n_e});
            auto m = t.mutable_unchecked<3>();
            for (Index c = 0; c < n_ch; ++c)
                for (Index q = 0; q < n_c; ++q)
                    for (Index e = 0; e < n_e; ++e)
                        m(c, q, e) = vd->tensor[q](c, e);
            out["tensor"] = t;
            out["dos"] = bands(vd->dos);
            finish(*vd);
            break;
        }
        case PhononPath::dos:
            out["N"] = bands(dos->N);
            out["dos"] = bands(dos->dos);
            finish(*dos);
            break;
        case PhononPath::greens:
            out["re_g"] = bands(greens->re_g);
            out["im_g"] = bands(greens->im_g);
            finish(*greens);
            break;
        case PhononPath::pdos: {
            DArray a({pdos->pdos.rows(), pdos->pdos.cols()});
            auto m = a.mutable_unchecked<2>();
            for (Index i = 0; i < pdos->pdos.rows(); ++i)
                for (Index j = 0; j < pdos->pdos.cols(); ++j)
                    m(i, j) = pdos->pdos(i, j);
            out["pdos"] = a;
            finish(*pdos);
            break;
        }
        case PhononPath::greens_matrix:
            out["gamma_pv"] = matrices(gm->gamma_pv);
            out["gamma_delta"] = matrices(gm->gamma_delta);
            finish(*gm);
            break;
        case PhononPath::delta_weights: {
            out["gamma_pv"] = matrices(dw->gamma_pv);
            out["gamma_delta"] = matrices(dw->gamma_delta);
            out["start"] = ints(dw->start);
            out["node"] = ints(dw->node);
            out["row"] = ints(dw->row);
            out["col"] = ints(dw->col);
            py::array_t<std::complex<double>> value(
                static_cast<py::ssize_t>(dw->value.size()));
            std::copy(dw->value.begin(), dw->value.end(),
                      value.mutable_data());
            out["value"] = value;
            finish(*dw);
            break;
        }
    }
    return out;
}

// The one-dimensional phonon paths.
py::dict py_phonon_path_1d(const py::array_t<double>& values,
                           const py::array_t<double>& gradients,
                           const std::optional<CdArray>& eigenvectors,
                           double offset, const CArray& points,
                           double volume_prefactor, int num_threads,
                           std::optional<int> gamma_acoustic_radius,
                           const std::set<tres_serols::Index>& flexural,
                           int n_flexural, int supercell,
                           double projected_memory_mb, PhononPath path)
{
    using namespace tres_serols;
    PhononGrid1D grid{BandGrid1D(view_of<2>(values, "values"),
                                 view_of<2>(gradients, "gradients")),
                      std::nullopt, std::nullopt, offset};
    if (eigenvectors)
        grid.eigenvectors = view_of<3>(*eigenvectors, "eigenvectors");
    PhononOptions o;
    o.volume_prefactor = volume_prefactor;
    o.num_threads = num_threads;
    o.gamma_acoustic_radius = gamma_acoustic_radius;
    o.flexural_bands = flexural;
    o.n_flexural = n_flexural;
    o.projected_memory_mb = projected_memory_mb;
    return low_dim_path(grid, points, o, path, supercell);
}

// The two-dimensional phonon paths.
py::dict py_phonon_path_2d(
    const py::array_t<double>& values,
    const py::array_t<double>& gradients,
    const std::optional<CdArray>& eigenvectors,
    const std::optional<CdArray>& velocities,
    std::array<double, 2> offset, const CArray& points,
    double volume_prefactor, int max_depth, int num_threads,
    std::optional<int> gamma_acoustic_radius,
    const std::set<tres_serols::Index>& flexural, int n_flexural,
    const std::array<int, 2>& supercell, double projected_memory_mb,
    double alpha, double min_overlap, int fd_order,
    const std::optional<std::vector<std::array<tres_serols::Index, 2>>>&
        allowed_pairs,
    const std::optional<py::array_t<double>>& mirror, PhononPath path)
{
    using namespace tres_serols;
    PhononGrid2D grid{BandGrid2D(view_of<3>(values, "values"),
                                 view_of<4>(gradients, "gradients")),
                      std::nullopt, std::nullopt, offset};
    if (eigenvectors)
        grid.eigenvectors = view_of<4>(*eigenvectors, "eigenvectors");
    if (velocities)
        grid.velocities = view_of<5>(*velocities, "velocity_matrices");
    if (mirror)
        grid.mirror = view_of<2>(*mirror, "mirror");
    PhononOptions o;
    o.volume_prefactor = volume_prefactor;
    o.max_depth = max_depth;
    o.num_threads = num_threads;
    o.gamma_acoustic_radius = gamma_acoustic_radius;
    o.flexural_bands = flexural;
    o.n_flexural = n_flexural;
    o.projected_memory_mb = projected_memory_mb;
    o.alpha = alpha;
    o.min_overlap = min_overlap;
    o.fd_order = fd_order;
    if (allowed_pairs)
        o.allowed_pairs.emplace(allowed_pairs->begin(),
                                allowed_pairs->end());
    return low_dim_path(grid, points, o, path, supercell);
}

PYBIND11_MODULE(_core, m)
{
    m.doc() = "TresSerols C++ integration core";
    // errors from the library arrive as the classes of tres_serols.exceptions
    py::register_exception_translator([](std::exception_ptr p) {
        auto raise = [](const char* name, const char* what) {
            const py::object cls =
                py::module_::import("tres_serols.exceptions")
                    .attr(name);
            PyErr_SetString(cls.ptr(), what);
        };
        try {
            if (p)
                std::rethrow_exception(p);
        }
        catch (const tres_serols::GammaIsolationError& e) {
            raise("GammaIsolationError", e.what());
        }
        catch (const tres_serols::InvalidInput& e) {
            raise("InvalidInput", e.what());
        }
        catch (const tres_serols::Error& e) {
            raise("IntegrationError", e.what());
        }
    });

    m.def("find_safe_axis", &py_find_safe_axis, py::arg("coeffs"),
          py::arg("lo"), py::arg("hi"), py::arg("margin_tol") = 0.0);
    m.def("build_leaf_decomposition", &py_build_leaf_decomposition,
          py::arg("coeffs"), py::arg("max_depth") = 2);
    m.def("cardano_roots", &py_cardano_roots, py::arg("a3"),
          py::arg("a2"), py::arg("a1"), py::arg("a0"));
    for (const bool greens : {false, true})
        m.def(
            greens ? "band_greens" : "band_dos",
            [greens](const py::array_t<double>& values,
                     const py::array_t<double>& gradients,
                     const CArray& energies, std::optional<MaskIn> mask,
                     int max_depth, double volume_prefactor,
                     double degeneracy, int num_threads) {
                return py_band_path(
                    values, gradients, energies, mask, max_depth,
                    volume_prefactor, degeneracy, num_threads,
                    greens ? BandPath::greens : BandPath::dos);
            },
            py::arg("values"), py::arg("gradients"),
            py::arg("energies"), py::arg("mask") = py::none(),
            py::arg("max_depth") = 6, py::arg("volume_prefactor") = 1.0,
            py::arg("degeneracy") = 1.0, py::arg("num_threads") = 0,
            greens ? "The Green's-function path per band: (re_g, "
                     "im_g), each "
                     "(n_bands, n_energies), over all cubes or the "
                     "(band,i,j,k) selected by mask."
                   : "The DOS path per band: (N, dos), each (n_bands, "
                     "n_energies), over all cubes or the (band,i,j,k) "
                     "selected by mask.");
    m.def(
        "band_velocity_dos",
        [](const py::array_t<double>& values,
           const py::array_t<double>& gradients, const CArray& energies,
           std::optional<MaskIn> mask, int max_depth,
           double volume_prefactor, double degeneracy,
           int num_threads) {
            return py_band_path(values, gradients, energies, mask,
                                max_depth, volume_prefactor, degeneracy,
                                num_threads, BandPath::velocity);
        },
        py::arg("values"), py::arg("gradients"), py::arg("energies"),
        py::arg("mask") = py::none(), py::arg("max_depth") = 6,
        py::arg("volume_prefactor") = 1.0, py::arg("degeneracy") = 1.0,
        py::arg("num_threads") = 0,
        "The velocity-weighted DOS per band in reduced coordinates: "
        "(tensor (n_bands, n_components, n_energies), dos (n_bands, "
        "n_energies)), components (00, 11, 22, 12, 02, 01), (00, 11, "
        "01) "
        "or (00) by dimension.");
    m.def(
        "band_delta_weights", &py_band_delta_weights, py::arg("values"),
        py::arg("gradients"), py::arg("energies"),
        py::arg("mask") = py::none(), py::arg("max_depth") = 6,
        py::arg("volume_prefactor") = 1.0, py::arg("degeneracy") = 1.0,
        py::arg("num_threads") = 0,
        "The delta-function weights of the bands at the nodes, sparse: "
        "(start, band, node, value), the entries of energy w being "
        "start[w]:start[w+1], node the row-major flat index.");
    m.def(
        "three_phonon_weights", &py_three_phonon_weights,
        py::arg("values"), py::arg("gradients"),
        py::arg("eigenvectors"), py::arg("velocity_matrices"),
        py::arg("offset"), py::arg("q"), py::arg("sign"),
        py::arg("energies"), py::arg("max_depth") = 6,
        py::arg("cone_panels") = 10, py::arg("volume_prefactor") = 1.0,
        py::arg("num_threads") = 0,
        "The delta-function weights of the three-phonon processes of "
        "the "
        "incoming node q and the sign: dict with start, second, third, "
        "node (flat), value and statistics.");
    m.def(
        "band_node_weights", &py_band_node_weights, py::arg("values"),
        py::arg("gradients"), py::arg("energies"),
        py::arg("mask") = py::none(), py::arg("max_depth") = 6,
        py::arg("num_threads") = 0, py::arg("want_re_g") = true,
        "Per-node weights of the per-band engine for trilinearly "
        "interpolated quantities: (delta, pv), each (n_bands, Na, Nb, "
        "Nc, n_energies) (pv None without want_re_g).");
    m.def("band_node_phase_weights", &py_band_node_phase_weights,
          py::arg("values"), py::arg("gradients"), py::arg("energies"),
          py::arg("lattice_vectors"), py::arg("mask") = py::none(),
          py::arg("max_depth") = 6, py::arg("num_threads") = 0,
          py::arg("want_re_g") = true,
          "Per-node weights with supercell phases e^{2 pi i q.R}: "
          "(delta, "
          "pv), each (n_R, n_bands, Na, Nb, Nc, n_energies) complex, "
          "without the nodes' own phases e^{2 pi i q_node.R}.");
    m.def("pair_corner_weights", &py_pair_corner_weights, py::arg("S"),
          py::arg("V"), py::arg("energies"), py::arg("theta"),
          py::arg("max_depth") = 1, py::arg("want_re_g") = true,
          "One pair patch's trilinear corner weights with phases: "
          "(delta, pv), each (n_R, 8, 4, n_energies) complex; the four "
          "moments of corner c weigh W - S/2 and v_x, v_y, v_z.");
    m.def("block3_corner_weights", &py_block3_corner_weights,
          py::arg("H"), py::arg("energies"), py::arg("theta"),
          py::arg("max_depth") = 2, py::arg("want_re_g") = true,
          "One 3x3 block patch's trilinear corner weights with phases: "
          "(delta, pv), each (n_R, 8, 9, n_energies) complex; entry "
          "3i+j weighs adj(W - H)_ij.");
    m.def("integrate_patches", &py_integrate_patches, py::arg("coeffs"),
          py::arg("energies"), py::arg("max_depth") = 6,
          "Per-band quadrature of power-basis patches (m,4,4,4), "
          "summed, in "
          "cube-local volume units. Returns (N, re_g, dos).");
    m.def("band_patches", &py_band_patches, py::arg("values"),
          py::arg("gradients"), py::arg("which"),
          "The per-band engine's patches for the (band,i,j,k) rows of "
          "which.");
    m.def("frames", &py_frames, py::arg("Ub"), py::arg("lam"),
          py::arg("T"),
          "Frames of blocks of 2 or 3 bands closest to T: (F, H, Q) "
          "for Ub "
          "(m,n,M), lam (m,M), T (m,n,M).");
    m.def(
        "block_window_data", &py_block_window_data, py::arg("W"),
        py::arg("U"), py::arg("V"), py::arg("cubes"), py::arg("lo"),
        py::arg("hi"), py::arg("from_velocities"),
        py::arg("fd_order") = 4, py::arg("T") = py::none(),
        "Values and gradients of a block's components over each cube's "
        "window of nodes: W (M,Na,Nb,Nc), U (Na,Nb,Nc,n,M), V "
        "(Na,Nb,Nc,3,M,M) or None. Returns (V, (g_u, g_v, g_w)).");
    m.def("pair_patches", &py_pair_patches, py::arg("W"),
          py::arg("gradients"), py::arg("U"), py::arg("V"),
          py::arg("b0"), py::arg("mask"), py::arg("from_velocities"),
          py::arg("fd_order") = 4, py::arg("num_threads") = 0,
          "Patches of the pair (b0, b0+1): (S, v, overlap, gauge "
          "medians).");
    m.def("block3_patches", &py_block3_patches, py::arg("W"),
          py::arg("U"), py::arg("V"), py::arg("b0"), py::arg("cubes"),
          py::arg("from_velocities"), py::arg("fd_order") = 4,
          py::arg("num_threads") = 0,
          "Patches of the 3x3 block (b0..b0+2) in the listed cubes: "
          "(coeffs, overlap, gauge medians).");
    m.def(
        "edge_overlaps", &py_edge_overlaps, py::arg("U"),
        "Adjacent-node overlaps (3,Na,Nb,Nc) of a block's eigenvectors "
        "(Na,Nb,Nc,n,M).");
    using tres_serols::ThreePhononIntegrator;
    using tres_serols::ThreePhononWeights;
    py::class_<ThreePhononIntegrator>(
        m, "ThreePhononIntegrator",
        "The grid prepared once for many three-phonon queries "
        "(frequencies, "
        "patches, the acoustic block's model).")
        .def(py::init(&py_three_phonon_integrator), py::arg("values"),
             py::arg("gradients"), py::arg("eigenvectors"),
             py::arg("acoustic_velocities"), py::arg("offset"),
             py::arg("max_depth") = 6, py::arg("cone_panels") = 10,
             py::arg("volume_prefactor") = 1.0,
             py::arg("num_threads") = 0)
        .def(
            "weights",
            [](const ThreePhononIntegrator& it,
               const std::array<tres_serols::Index, 3>& q, int sign,
               const CArray& energies) {
                if (energies.ndim() != 1)
                    throw tres_serols::InvalidInput(
                        "energies must be 1-D");
                ThreePhononWeights w;
                {
                    py::gil_scoped_release release;
                    w = it.weights(
                        q, sign,
                        Eigen::Map<const Eigen::VectorXd>(
                            energies.data(), energies.size()));
                }
                return three_phonon_dict(w);
            },
            py::arg("q"), py::arg("sign"), py::arg("energies"),
            "The weights of the incoming node q with the sign (+1 or "
            "-1): "
            "a dict as three_phonon_weights.")
        .def_property_readonly("model_residual",
                               &ThreePhononIntegrator::model_residual);
    m.def(
        "three_phonon_weights_2d", &py_three_phonon_weights_2d,
        py::arg("values"), py::arg("gradients"),
        py::arg("eigenvectors"), py::arg("velocity_matrices"),
        py::arg("mirror"), py::arg("offset"), py::arg("q"),
        py::arg("sign"), py::arg("energies"), py::arg("max_depth") = 6,
        py::arg("cone_panels") = 10, py::arg("volume_prefactor") = 1.0,
        py::arg("num_threads") = 0, py::arg("n_flexural") = 0,
        py::arg("gamma_acoustic_radius") = 2,
        "The three-phonon weights on a two-dimensional grid: a dict as "
        "three_phonon_weights (node i Nb + j).");
    using tres_serols::ThreePhononIntegrator2D;
    py::class_<ThreePhononIntegrator2D>(
        m, "ThreePhononIntegrator2D",
        "The two-dimensional grid prepared once for many three-phonon "
        "queries.")
        .def(py::init(&py_three_phonon_integrator_2d),
             py::arg("values"), py::arg("gradients"),
             py::arg("eigenvectors"), py::arg("acoustic_velocities"),
             py::arg("mirror"), py::arg("offset"),
             py::arg("max_depth") = 6, py::arg("cone_panels") = 10,
             py::arg("volume_prefactor") = 1.0,
             py::arg("num_threads") = 0, py::arg("n_flexural") = 0)
        .def(
            "weights",
            [](const ThreePhononIntegrator2D& it,
               const std::array<tres_serols::Index, 2>& q, int sign,
               const CArray& energies) {
                if (energies.ndim() != 1)
                    throw tres_serols::InvalidInput(
                        "energies must be 1-D");
                ThreePhononWeights w;
                {
                    py::gil_scoped_release release;
                    w = it.weights(
                        q, sign,
                        Eigen::Map<const Eigen::VectorXd>(
                            energies.data(), energies.size()));
                }
                return three_phonon_dict(w);
            },
            py::arg("q"), py::arg("sign"), py::arg("energies"),
            "The weights of the incoming node q = (i, j) with the "
            "sign: a "
            "dict as three_phonon_weights.")
        .def_property_readonly("model_residual",
                               &ThreePhononIntegrator2D::model_residual)
        .def_property_readonly("warnings",
                               &ThreePhononIntegrator2D::warnings);
    py::class_<CrystalSymmetry>(
        m, "CrystalSymmetry",
        R"(The space group of a crystal, from spglib: operations
:math:`\{R \mid \mathbf t\}` on fractional coordinates
(:math:`\mathbf x' = R\mathbf x + \mathbf t`), the atom permutation and
lattice shifts of each, and the representation on eigenvectors. Build with
:meth:`from_cell`.)")
        .def_static(
            "from_cell", &py_symmetry_from_cell, py::arg("lattice"),
            py::arg("positions"), py::arg("numbers"),
            py::arg("symprec") = 1e-5,
            "The symmetry of a cell: lattice vectors as rows "
            "(3, 3), fractional positions (n_atoms, 3), species "
            "numbers. Raises InvalidInput if spglib finds no "
            "symmetry or an operation does not map the atoms "
            "onto themselves.")
        .def_property_readonly("n_ops", &CrystalSymmetry::n_ops)
        .def_property_readonly("n_atoms", &CrystalSymmetry::n_atoms)
        .def_property_readonly("international",
                               &CrystalSymmetry::international)
        .def_property_readonly("number", &CrystalSymmetry::number)
        .def_property_readonly("identity", &CrystalSymmetry::identity)
        .def_property_readonly(
            "rotations",
            [](const CrystalSymmetry& s) {
                py::array_t<int> a({py::ssize_t(s.n_ops()),
                                    py::ssize_t(3), py::ssize_t(3)});
                for (int k = 0; k < s.n_ops(); ++k)
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            a.mutable_at(k, i, j) =
                                s.rotations()[k](i, j);
                return a;
            })
        .def_property_readonly(
            "translations",
            [](const CrystalSymmetry& s) {
                DArray a({py::ssize_t(s.n_ops()), py::ssize_t(3)});
                for (int k = 0; k < s.n_ops(); ++k)
                    for (int i = 0; i < 3; ++i)
                        a.mutable_at(k, i) = s.translations()[k](i);
                return a;
            })
        .def_property_readonly(
            "rotations_cart",
            [](const CrystalSymmetry& s) {
                DArray a({py::ssize_t(s.n_ops()), py::ssize_t(3),
                          py::ssize_t(3)});
                for (int k = 0; k < s.n_ops(); ++k)
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            a.mutable_at(k, i, j) =
                                s.rotations_cart()[k](i, j);
                return a;
            })
        .def_property_readonly(
            "permutation",
            [](const CrystalSymmetry& s) {
                py::array_t<std::int64_t> a(
                    {py::ssize_t(s.n_ops()), py::ssize_t(s.n_atoms())});
                for (int k = 0; k < s.n_ops(); ++k)
                    for (tres_serols::Index b = 0; b < s.n_atoms(); ++b)
                        a.mutable_at(k, b) = s.permutation(k, b);
                return a;
            })
        .def_property_readonly(
            "lattice_shifts",
            [](const CrystalSymmetry& s) {
                py::array_t<std::int64_t> a({py::ssize_t(s.n_ops()),
                                             py::ssize_t(s.n_atoms()),
                                             py::ssize_t(3)});
                for (int k = 0; k < s.n_ops(); ++k)
                    for (tres_serols::Index b = 0; b < s.n_atoms(); ++b)
                        for (int i = 0; i < 3; ++i)
                            a.mutable_at(k, b, i) =
                                s.lattice_shift(k, b)(i);
                return a;
            })
        .def_property_readonly(
            "lattice",
            [](const CrystalSymmetry& s) {
                DArray a({py::ssize_t(3), py::ssize_t(3)});
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        a.mutable_at(i, j) = s.lattice()(i, j);
                return a;
            })
        .def_property_readonly(
            "positions",
            [](const CrystalSymmetry& s) {
                DArray a({py::ssize_t(s.n_atoms()), py::ssize_t(3)});
                for (tres_serols::Index b = 0; b < s.n_atoms(); ++b)
                    for (int i = 0; i < 3; ++i)
                        a.mutable_at(b, i) = s.positions()(b, i);
                return a;
            })
        .def_property_readonly("numbers",
                               [](const CrystalSymmetry& s) {
                                   return py::array_t<int>(
                                       s.numbers().size(),
                                       s.numbers().data());
                               })
        .def(
            "representation",
            [](const CrystalSymmetry& s, const std::array<double, 3>& q,
               int op, int dof) {
                return complex_array(s.representation(
                    Eigen::RowVector3d(q[0], q[1], q[2]), op, dof));
            },
            py::arg("q"), py::arg("op"), py::arg("dof_per_atom") = 3,
            "The (n, n) representation of operation op at q (periodic "
            "gauge).");
    m.def("little_groups_on_grid", &py_little_groups, py::arg("sym"),
          py::arg("shape"),
          "Little co-groups of the grid nodes: (unitary, antiunitary), "
          "each "
          "(Na, Nb, Nc, n_ops) bool.");
    m.def("hermitian_commutant", &py_hermitian_commutant,
          py::arg("unitary"), py::arg("antiunitary"),
          py::arg("tol") = 1e-8,
          "Orthonormal basis (k, d, d) of the Hermitian commutant.");
    m.def("invariant_decomposition", &py_invariant_decomposition,
          py::arg("unitary"), py::arg("antiunitary"),
          py::arg("tol") = 1e-8, py::arg("seed") = 0,
          "Invariant subspaces as (d, d_i) column blocks.");
    m.def("degenerate_sets", &py_degenerate_sets, py::arg("W"),
          py::arg("rtol") = 1e-7, py::arg("atol") = -1.0,
          "Runs of numerically equal sorted eigenvalues.");
    m.def("check_grid_symmetry", &py_check_grid_symmetry,
          py::arg("sym"), py::arg("W"),
          "Largest relative symmetry violation of band data on the "
          "grid.");
    m.def("symmetry_contacts", &py_symmetry_contacts, py::arg("sym"),
          py::arg("W"), py::arg("U"), py::arg("dof_per_atom") = 3,
          py::arg("rtol") = 1e-7,
          "Symmetry-enforced contacts on a Gamma-centred grid.");
    m.def("dilate_cubes", &py_dilate_cubes, py::arg("mask"),
          py::arg("width"),
          "Periodic (Chebyshev) dilation of a cube mask.");
    m.def(
        "plan_channels_from_symmetry", &py_plan_from_symmetry,
        py::arg("pair_cubes"), py::arg("triple_cubes"),
        py::arg("n_bands"), py::arg("extended_masks"),
        py::arg("dilate"), py::arg("allowed") = py::none(),
        "Per-cube plan from symmetry contacts: ({pair: cubes}, single, "
        "triple, conflict).");
    const std::pair<PhononPath, const char*> paths[] = {
        {PhononPath::dos,
         "The phonon driver's DOS path (points: omega): a dict with "
         "the "
         "channels, N and dos (n_channels, n), the report and plan "
         "tuples, statistics, warnings and the summary."},
        {PhononPath::greens,
         "The phonon driver's Green's-function path (points: W): a "
         "dict "
         "with the channels, re_g and im_g (n_channels, n), the report "
         "and plan "
         "tuples, statistics, warnings and the summary."},
        {PhononPath::pdos,
         "The projected DOS path (points: omega): as phonon_dos, with "
         "pdos (n_modes, n) instead of N and dos."},
        {PhononPath::greens_matrix, "The supercell Green's matrix path "
                                    "(points: W): as phonon_greens, "
                                    "with gamma_pv and gamma_delta (n, "
                                    "dim, dim) instead of re_g and "
                                    "im_g."},
        {PhononPath::delta_weights,
         "The delta-function weights path (points: W): as "
         "phonon_greens_matrix for one cell, plus the sparse node "
         "weights "
         "start (n + 1), node (flat), row, col and value (nnz)."},
        {PhononPath::velocity_dos, "The velocity-weighted DOS path "
                                   "(points: omega): as phonon_dos, "
                                   "with tensor (n_channels, 6, n) "
                                   "(reduced coordinates, components "
                                   "00, 11, 22, 12, 02, 01) and dos "
                                   "(n_channels, n) instead of N and "
                                   "dos."}};
    const char* names[] = {
        "phonon_dos",           "phonon_greens",
        "phonon_pdos",          "phonon_greens_matrix",
        "phonon_delta_weights", "phonon_velocity_dos"};
    for (int k = 0; k < 6; ++k) {
        const PhononPath path = paths[k].first;
        m.def(
            names[k],
            [path](const DArray& values, const DArray& gradients,
                   const std::optional<CdArray>& eigenvectors,
                   const std::optional<CdArray>& velocities,
                   const std::array<double, 3>& offset,
                   const CArray& points, int max_depth,
                   int pair_max_depth, int acoustic_max_depth,
                   double alpha, tres_serols::Index max_point_span,
                   double min_overlap, double volume_prefactor,
                   int num_threads, int fd_order,
                   const std::optional<
                       std::vector<std::array<tres_serols::Index, 2>>>&
                       allowed_pairs,
                   const CrystalSymmetry* symmetry, int symmetry_dilate,
                   int dof_per_atom,
                   std::optional<int> gamma_acoustic_radius,
                   const std::array<int, 3>& supercell,
                   double projected_memory_mb) {
                return py_phonon_path(
                    values, gradients, eigenvectors, velocities, offset,
                    points, max_depth, pair_max_depth,
                    acoustic_max_depth, alpha, max_point_span,
                    min_overlap, volume_prefactor, num_threads,
                    fd_order, allowed_pairs, symmetry, symmetry_dilate,
                    dof_per_atom, gamma_acoustic_radius, supercell,
                    projected_memory_mb, path);
            },
            py::arg("values"), py::arg("gradients"),
            py::arg("eigenvectors"), py::arg("velocity_matrices"),
            py::arg("offset"), py::arg("points"),
            py::arg("max_depth") = 6, py::arg("pair_max_depth") = 1,
            py::arg("acoustic_max_depth") = 2, py::arg("alpha") = 1.0,
            py::arg("max_point_span") = 5, py::arg("min_overlap") = 0.5,
            py::arg("volume_prefactor") = 1.0,
            py::arg("num_threads") = 0, py::arg("fd_order") = 4,
            py::arg("allowed_pairs") = py::none(),
            py::arg("symmetry") = py::none(),
            py::arg("symmetry_dilate") = 0, py::arg("dof_per_atom") = 3,
            py::arg("gamma_acoustic_radius") = py::none(),
            py::arg("supercell") = std::array<int, 3>{1, 1, 1},
            py::arg("projected_memory_mb") = 512.0, paths[k].second);
    }
    const std::pair<PhononPath, const char*> low_dim_paths[] = {
        {PhononPath::dos, "dos"},
        {PhononPath::greens, "greens"},
        {PhononPath::pdos, "pdos"},
        {PhononPath::greens_matrix, "greens_matrix"},
        {PhononPath::delta_weights, "delta_weights"},
        {PhononPath::velocity_dos, "velocity_dos"}};
    for (const auto& [path, name] : low_dim_paths) {
        m.def(
            fmt::format("phonon_{}_1d", name).c_str(),
            [path = path](
                const py::array_t<double>& values,
                const py::array_t<double>& gradients, double offset,
                const CArray& points,
                const std::optional<CdArray>& eigenvectors,
                double volume_prefactor, int num_threads,
                std::optional<int> gamma_acoustic_radius,
                const std::set<tres_serols::Index>& flexural_bands,
                int n_flexural, int supercell,
                double projected_memory_mb) {
                return py_phonon_path_1d(
                    values, gradients, eigenvectors, offset, points,
                    volume_prefactor, num_threads,
                    gamma_acoustic_radius, flexural_bands, n_flexural,
                    supercell, projected_memory_mb, path);
            },
            py::arg("values"), py::arg("gradients"), py::arg("offset"),
            py::arg("points"), py::arg("eigenvectors") = py::none(),
            py::arg("volume_prefactor") = 1.0,
            py::arg("num_threads") = 0,
            py::arg("gamma_acoustic_radius") = py::none(),
            py::arg("flexural_bands") = std::set<tres_serols::Index>{},
            py::arg("n_flexural") = 0, py::arg("supercell") = 1,
            py::arg("projected_memory_mb") = 512.0,
            "A one-dimensional phonon path (see phonons_1d.hpp).");
        m.def(
            fmt::format("phonon_{}_2d", name).c_str(),
            [path = path](
                const py::array_t<double>& values,
                const py::array_t<double>& gradients,
                std::array<double, 2> offset, const CArray& points,
                const std::optional<CdArray>& eigenvectors,
                const std::optional<CdArray>& velocity_matrices,
                double volume_prefactor, int max_depth, int num_threads,
                std::optional<int> gamma_acoustic_radius,
                const std::set<tres_serols::Index>& flexural_bands,
                int n_flexural, const std::array<int, 2>& supercell,
                double projected_memory_mb, double alpha,
                double min_overlap, int fd_order,
                const std::optional<std::vector<
                    std::array<tres_serols::Index, 2>>>& allowed_pairs,
                const std::optional<py::array_t<double>>& mirror) {
                return py_phonon_path_2d(
                    values, gradients, eigenvectors, velocity_matrices,
                    offset, points, volume_prefactor, max_depth,
                    num_threads, gamma_acoustic_radius, flexural_bands,
                    n_flexural, supercell, projected_memory_mb, alpha,
                    min_overlap, fd_order, allowed_pairs, mirror, path);
            },
            py::arg("values"), py::arg("gradients"), py::arg("offset"),
            py::arg("points"), py::arg("eigenvectors") = py::none(),
            py::arg("velocity_matrices") = py::none(),
            py::arg("volume_prefactor") = 1.0, py::arg("max_depth") = 6,
            py::arg("num_threads") = 0,
            py::arg("gamma_acoustic_radius") = py::none(),
            py::arg("flexural_bands") = std::set<tres_serols::Index>{},
            py::arg("n_flexural") = 0,
            py::arg("supercell") = std::array<int, 2>{1, 1},
            py::arg("projected_memory_mb") = 512.0,
            py::arg("alpha") = 1.0, py::arg("min_overlap") = 0.5,
            py::arg("fd_order") = 4,
            py::arg("allowed_pairs") = py::none(),
            py::arg("mirror") = py::none(),
            "A two-dimensional phonon path (see phonons_2d.hpp).");
    }
    // the subperiodic helpers (subperiodic.hpp), on flattened arrays
    m.def(
        "reduced_gradients",
        [](const py::array_t<double, py::array::c_style |
                                         py::array::forcecast>& omega,
           const py::array_t<double, py::array::c_style |
                                         py::array::forcecast>& v,
           const py::array_t<double, py::array::c_style |
                                         py::array::forcecast>& b) {
            using namespace tres_serols;
            if (v.ndim() != 2 || v.shape(1) != 3 || b.ndim() != 2 ||
                b.shape(1) != 3 || omega.ndim() != 1)
                throw InvalidInput("omega (n,), v (n, 3) and b (d, 3)");
            const Eigen::MatrixXd r = reduced_gradients(
                Eigen::Map<const Eigen::VectorXd>(omega.data(),
                                                  omega.shape(0)),
                Eigen::Map<const CartesianRows>(v.data(), v.shape(0),
                                                3),
                Eigen::Map<const CartesianRows>(b.data(), b.shape(0),
                                                3));
            py::array_t<double> out({r.rows(), r.cols()});
            auto o = out.mutable_unchecked<2>();
            for (Index i = 0; i < r.rows(); ++i)
                for (Index a = 0; a < r.cols(); ++a)
                    o(i, a) = r(i, a);
            return out;
        },
        py::arg("omega"), py::arg("v"), py::arg("b"));
    m.def(
        "reduced_velocity_matrices",
        [](const py::array_t<Cd, py::array::c_style |
                                     py::array::forcecast>& V,
           const py::array_t<double, py::array::c_style |
                                         py::array::forcecast>& b) {
            using namespace tres_serols;
            if (V.ndim() != 4 || V.shape(1) != 3 ||
                V.shape(2) != V.shape(3) || b.ndim() != 2 ||
                b.shape(1) != 3)
                throw InvalidInput(
                    "V (n, 3, n_bands, n_bands), b (d, 3)");
            const py::ssize_t n = V.shape(0), nb = V.shape(2),
                              d = b.shape(0);
            const Eigen::Map<const CartesianRows> bb(b.data(), d, 3);
            py::array_t<Cd> out({n, d, nb, nb});
            auto in = V.unchecked<4>();
            auto o = out.mutable_unchecked<4>();
            for (py::ssize_t k = 0; k < n; ++k) {
                std::array<Eigen::MatrixXcd, 3> c;
                for (int a = 0; a < 3; ++a) {
                    c[a].resize(nb, nb);
                    for (py::ssize_t i = 0; i < nb; ++i)
                        for (py::ssize_t j = 0; j < nb; ++j)
                            c[a](i, j) = in(k, a, i, j);
                }
                const auto r = reduced_velocity_matrices(c, bb);
                for (py::ssize_t a = 0; a < d; ++a)
                    for (py::ssize_t i = 0; i < nb; ++i)
                        for (py::ssize_t j = 0; j < nb; ++j)
                            o(k, a, i, j) = r[a](i, j);
            }
            return out;
        },
        py::arg("V"), py::arg("b"));
    m.def(
        "zone_section",
        [](const std::array<double, 3>& q0,
           const std::vector<std::array<int, 3>>& G,
           const std::vector<tres_serols::Index>& shape) {
            const tres_serols::CartesianRows r =
                tres_serols::zone_section(q0, G, shape);
            py::array_t<double> out({r.rows(), Eigen::Index(3)});
            std::copy(r.data(), r.data() + r.size(),
                      out.mutable_data());
            return out;
        },
        py::arg("q0"), py::arg("G"), py::arg("shape"));
    m.def(
        "section_vectors",
        [](const std::vector<std::array<int, 3>>& G,
           const py::array_t<double, py::array::c_style |
                                         py::array::forcecast>& B) {
            if (B.ndim() != 2 || B.shape(0) != 3 || B.shape(1) != 3)
                throw tres_serols::InvalidInput("B must be (3, 3)");
            const tres_serols::CartesianRows r =
                tres_serols::section_vectors(
                    G, Eigen::Map<const Eigen::Matrix<double, 3, 3,
                                                      Eigen::RowMajor>>(
                           B.data()));
            py::array_t<double> out({r.rows(), Eigen::Index(3)});
            std::copy(r.data(), r.data() + r.size(),
                      out.mutable_data());
            return out;
        },
        py::arg("G"), py::arg("B"));
    m.def("gamma_node", &py_gamma_node, py::arg("shape"),
          py::arg("offset"),
          "The node at Gamma (raises InvalidInput if Gamma is not a "
          "node).");
    m.def("gamma_region", &py_gamma_region, py::arg("shape"),
          py::arg("offset"), py::arg("radius"),
          "Cubes within radius cubes of Gamma.");
    m.def("gamma_box_cubes", &py_gamma_box_cubes, py::arg("shape"),
          py::arg("node"), "The cubes of the Gamma model's box.");
    m.def("check_gamma_isolation", &py_check_gamma_isolation,
          py::arg("W"), py::arg("U"), py::arg("node"),
          py::arg("radius"), py::arg("min_overlap") = 0.5,
          py::arg("min_frame_overlap") = 0.1,
          "Rule 4 at the nodes within radius of Gamma; raises "
          "GammaIsolationError, else returns the worst values.");
    m.def("fit_gamma_model", &py_fit_gamma_model, py::arg("W"),
          py::arg("U"), py::arg("V"), py::arg("node"),
          py::arg("degree") = 8,
          "The polynomial model of the acoustic block: (coeffs, "
          "residual).");
    m.def("integrate_gamma_model", &py_integrate_gamma_model,
          py::arg("coeffs"), py::arg("shape"), py::arg("energies"),
          py::arg("volume_prefactor") = 1.0, py::arg("extent") = 2,
          py::arg("n_panels") = 24, py::arg("num_threads") = 0,
          py::arg("want_re_g") = true,
          "The model integrated radially over its box: (N, dos, re_g, "
          "n_rays).");
    m.def(
        "gamma_model_node_weights", &py_gamma_model_node_weights,
        py::arg("coeffs"), py::arg("shape"), py::arg("energies"),
        py::arg("theta"), py::arg("degree") = 4,
        py::arg("volume_prefactor") = 1.0, py::arg("extent") = 2,
        py::arg("n_panels") = 24, py::arg("num_threads") = 0,
        py::arg("want_re_g") = true,
        "Per-node projected weights of the model over its box: (nodes, "
        "delta, pv), weights (n_R, n_nodes, 3, 3, n_W) complex; the "
        "node's share of int Tr[A~ (W - H)^-1] is sum_ij A~_ij Wt[ji]. "
        "theta: per R, 2 pi R_a / N_a.");
    m.def("gamma_box_fit_operator",
          &tres_serols::gamma::box_fit_operator, py::arg("extent"),
          py::arg("degree"),
          "Least-squares fit operator (n_monomials, n_nodes) over the "
          "box's nodes.");
    m.def("diagnose_degeneracies", &py_diagnose_degeneracies,
          py::arg("values"), py::arg("gradients"),
          py::arg("alpha") = 1.0, py::arg("max_point_span") = 5,
          "Contacts of adjacent band pairs: per pair (min_gap, "
          "min_distance, "
          "n_flagged, components, extended_mask, distance), and the "
          "triple "
          "distances.");
    m.def("plan_channels", &py_plan_channels, py::arg("extended_masks"),
          py::arg("triple_distance"), py::arg("alpha"),
          py::arg("n_bands"), py::arg("allowed") = py::none(),
          "Per-cube plan: ({pair: cubes}, single, triple, conflict).");
    m.def("periodic_components", &py_periodic_components,
          py::arg("mask"),
          "Periodic 26-connected components of a node mask: (labels, "
          "n).");
    m.def("remove_position_phases", &py_remove_position_phases,
          py::arg("eigenvectors"), py::arg("qpoints"),
          py::arg("positions"), py::arg("dof_per_atom") = 3,
          "In place: eigenvectors (nq,n,n) to the periodic gauge.");
    m.def("velocity_matrices_to_periodic_gauge",
          &py_velocity_matrices_to_periodic_gauge,
          py::arg("velocity_matrices"), py::arg("W"),
          py::arg("eigenvectors"), py::arg("positions"),
          py::arg("dof_per_atom") = 3,
          "In place: velocity matrices (nq,3,n,n) to the periodic "
          "gauge.");

    m.def("poly_roots", &py_poly_roots, py::arg("coeffs"),
          "All complex roots of a real polynomial given in ascending "
          "powers (Aberth-Ehrlich); "
          "negligible leading coefficients are trimmed, so fewer roots "
          "than the nominal degree may be returned.");
    m.def("build_pair_leaf_decomposition",
          &py_build_pair_leaf_decomposition, py::arg("S_coeffs"),
          py::arg("V_coeffs"), py::arg("max_depth") = 4,
          "Leaf decomposition of one cube for a band pair; returns "
          "(lo, hi, axis, certified) tuples.");
    m.def("scan_pair_cubes", &py_scan_pair_cubes, py::arg("S_coeffs"),
          py::arg("V_coeffs"), py::arg("W_query"),
          py::arg("max_depth") = 4, py::arg("num_threads") = 0,
          py::arg("cube_mask") = py::none(),
          py::arg("want_re_g") = true,
          "Joint N, Re G and DOS of a band pair from tricubic patches "
          "of its effective 2x2 block "
          "H_eff = (S/2) 1 + (1/2) v.sigma (S and the three components "
          "of v), in cube-local volume "
          "units. Returns (N, ReG, dos, stats). With cube_mask "
          "(Na,Nb,Nc), only the selected cubes.");
    m.def("build_block3_leaf_decomposition",
          &py_build_block3_leaf_decomposition, py::arg("H_coeffs"),
          py::arg("max_depth") = 2,
          "Leaf decomposition of one cube for a 3x3 block; returns "
          "(lo, hi, axis, certified) tuples.");
    m.def("scan_block3_cubes", &py_scan_block3_cubes,
          py::arg("H_coeffs"), py::arg("W_query"),
          py::arg("max_depth") = 2, py::arg("num_threads") = 0,
          py::arg("want_re_g") = true,
          "Joint N, Re G and DOS of three bands from tricubic patches "
          "of the nine real components of "
          "their Hermitian 3x3 block (H11, H22, H33, Re H12, Im H12, "
          "Re H13, Im H13, Re H23, Im H23), "
          "for the given cubes only (shape (n_cubes,9,4,4,4)), in "
          "cube-local volume units. "
          "Returns (N, ReG, dos, stats).");
    m.def("scan_gamma_cubes", &py_scan_gamma_cubes, py::arg("coeffs"),
          py::arg("signs"), py::arg("W_query"),
          py::arg("n_panels") = 24, py::arg("num_threads") = 0,
          py::arg("want_re_g") = true,
          "Joint N, Re G and DOS of the three acoustic bands in the "
          "cubes touching Gamma (signs (n_cubes,3): "
          "the octant of each cube), from a polynomial model of their "
          "3x3 block (coeffs (9,D+1,D+1,D+1) in "
          "grid-index offsets from Gamma), in radial coordinates; in "
          "grid-index volume units (one cube = 1). "
          "Returns (N, ReG, dos, stats).");
    m.def(
        "scan_gamma_moments", &py_scan_gamma_moments, py::arg("coeffs"),
        py::arg("signs"), py::arg("W_query"), py::arg("theta"),
        py::arg("degree") = 4, py::arg("n_panels") = 24,
        py::arg("num_threads") = 0, py::arg("want_re_g") = true,
        py::arg("far_rule") = true,
        "Projected moments of the Gamma model over the cubes (as "
        "scan_gamma_cubes): (delta, pv), each (n_R, n_monomials, 3, 3, "
        "n_W) complex, int u^beta e^{i theta.u} adj(W - H)_ij K; pv "
        "None without want_re_g. Monomials: gamma_moment_monomials. "
        "far_rule=False: no far-panel rule (tests).");
    m.def("gamma_moment_monomials",
          &tres_serols::gamma_moment_monomials, py::arg("degree"),
          "The monomial exponents of scan_gamma_moments, in order.");
}
