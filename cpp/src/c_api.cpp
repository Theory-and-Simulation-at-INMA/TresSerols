#include "tres_serols/tres_serols.h"

#include "tres_serols/bands.hpp"
#include "tres_serols/errors.hpp"
#include "tres_serols/phonons.hpp"
#include "tres_serols/subperiodic.hpp"
#include "tres_serols/three_phonon.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

namespace
{

thread_local std::string last_error;

// A progress callback's nonzero return.
struct Stopped : std::runtime_error
{
    Stopped() : std::runtime_error("stopped by the progress callback")
    {
    }
};

// Run `f`, turning exceptions into a status and the thread's last error.
template<typename F> tsrls_status guarded(F&& f)
{
    try {
        last_error.clear();
        f();
        return TSRLS_OK;
    }
    catch (const tres_serols::InvalidInput& e) {
        last_error = e.what();
        return TSRLS_INVALID_INPUT;
    }
    catch (const Stopped& e) {
        last_error = e.what();
        return TSRLS_STOPPED;
    }
    catch (const std::bad_alloc&) {
        last_error = "out of memory";
        return TSRLS_OUT_OF_MEMORY;
    }
    catch (const std::exception& e) {
        last_error = e.what();
        return TSRLS_ERROR;
    }
    catch (...) {
        last_error = "unknown error";
        return TSRLS_ERROR;
    }
}

template<std::size_t N>
std::array<tres_serols::Index, N> indices(const int64_t* v)
{
    std::array<tres_serols::Index, N> out{};
    for (std::size_t a = 0; a < N; ++a)
        out[a] = static_cast<tres_serols::Index>(v[a]);
    return out;
}

tres_serols::BandGrid band_grid(const tsrls_band_grid& b)
{
    using namespace tres_serols;
    if (!b.values || !b.gradients)
        throw InvalidInput("null pointer argument");
    const std::array<Index, 4> shape4{
        static_cast<Index>(b.n_bands), static_cast<Index>(b.shape[0]),
        static_cast<Index>(b.shape[1]), static_cast<Index>(b.shape[2])};
    const std::array<Index, 5> shape5{shape4[0], shape4[1], shape4[2],
                                      shape4[3], 3};
    return BandGrid(
        StridedView<const double, 4>(b.values, shape4,
                                     indices<4>(b.values_strides)),
        StridedView<const double, 5>(b.gradients, shape5,
                                     indices<5>(b.gradients_strides)));
}

} // namespace

struct tsrls_band_weights
{
    tres_serols::BandDeltaWeights weights;
};

struct tsrls_three_phonon_result
{
    tres_serols::ThreePhononWeights weights;
};

struct tsrls_three_phonon_integrator
{
    tres_serols::ThreePhononIntegrator integrator;
};

struct tsrls_three_phonon_integrator_2d
{
    tres_serols::ThreePhononIntegrator2D integrator;
};

struct tsrls_phonon_result
{
    // one of these, by the path that made the result
    std::optional<tres_serols::PhononDos> dos;
    std::optional<tres_serols::PhononGreens> greens;
    std::optional<tres_serols::PhononPdos> pdos;
    std::optional<tres_serols::PhononGreensMatrix> matrix;
    std::optional<tres_serols::PhononDeltaWeights> weights;
    std::optional<tres_serols::PhononVelocityDos> velocity;
    // the one-dimensional paths
    std::optional<tres_serols::PhononDos1D> dos_1d;
    std::optional<tres_serols::PhononGreens1D> greens_1d;
    std::optional<tres_serols::PhononPdos1D> pdos_1d;
    std::optional<tres_serols::PhononGreensMatrix1D> matrix_1d;
    std::optional<tres_serols::PhononDeltaWeights1D> weights_1d;
    std::optional<tres_serols::PhononVelocityDos1D> velocity_1d;
    // the two-dimensional paths
    std::optional<tres_serols::PhononDos2D> dos_2d;
    std::optional<tres_serols::PhononGreens2D> greens_2d;
    std::optional<tres_serols::PhononPdos2D> pdos_2d;
    std::optional<tres_serols::PhononGreensMatrix2D> matrix_2d;
    std::optional<tres_serols::PhononDeltaWeights2D> weights_2d;
    std::optional<tres_serols::PhononVelocityDos2D> velocity_2d;
    std::string summary;

    const std::vector<tres_serols::Channel>& channels() const
    {
        if (dos_1d)
            return dos_1d->channels;
        if (greens_1d)
            return greens_1d->channels;
        if (pdos_1d)
            return pdos_1d->channels;
        if (matrix_1d)
            return matrix_1d->channels;
        if (weights_1d)
            return weights_1d->channels;
        if (velocity_1d)
            return velocity_1d->channels;
        if (dos_2d)
            return dos_2d->channels;
        if (greens_2d)
            return greens_2d->channels;
        if (pdos_2d)
            return pdos_2d->channels;
        if (matrix_2d)
            return matrix_2d->channels;
        if (weights_2d)
            return weights_2d->channels;
        if (velocity_2d)
            return velocity_2d->channels;
        return run().channels;
    }
    // the projected DOS of the pdos path in any dimension, or nullptr
    const Eigen::MatrixXd* pdos_values() const
    {
        if (pdos)
            return &pdos->pdos;
        if (pdos_1d)
            return &pdos_1d->pdos;
        if (pdos_2d)
            return &pdos_2d->pdos;
        return nullptr;
    }
    // the Green's matrices of the greens_matrix and delta_weights paths in
    // any dimension, and their dimension (the pointers null otherwise)
    struct Matrices
    {
        const std::vector<Eigen::MatrixXcd>* pv = nullptr;
        const std::vector<Eigen::MatrixXcd>* delta = nullptr;
        int64_t dim = -1;
    };
    Matrices matrices() const
    {
        auto of = [](const auto& m, int64_t dim) {
            return Matrices{&m.pv, &m.delta, dim};
        };
        if (const auto* m = greens_matrix())
            return of(*m, static_cast<int64_t>(m->n_bands()) *
                              m->supercell[0] * m->supercell[1] *
                              m->supercell[2]);
        // in one and two dimensions: the bands of the channels
        int64_t n = 0;
        for (const auto& c : channels())
            for (const auto b : c)
                n = std::max(n, static_cast<int64_t>(b) + 1);
        if (matrix_1d)
            return of(*matrix_1d, n * matrix_1d->supercell);
        if (weights_1d)
            return of(*weights_1d, n);
        if (matrix_2d)
            return of(*matrix_2d, n * matrix_2d->supercell[0] *
                                      matrix_2d->supercell[1]);
        if (weights_2d)
            return of(*weights_2d, n);
        return {};
    }
    // the delta-function weights in any dimension (null otherwise)
    struct Weights
    {
        const std::vector<tres_serols::Index>*start = nullptr,
              *node = nullptr, *row = nullptr, *col = nullptr;
        const std::vector<std::complex<double>>* value = nullptr;
    };
    Weights delta_weights() const
    {
        auto of = [](const auto& d) {
            return Weights{&d.start, &d.node, &d.row, &d.col, &d.value};
        };
        if (weights)
            return of(*weights);
        if (weights_1d)
            return of(*weights_1d);
        if (weights_2d)
            return of(*weights_2d);
        return {};
    }
    // N and dos, or re_g and im_g, of the DOS or Green's-function path in any
    // dimension (nullptr if the result comes from another path)
    const tres_serols::BandArray* values(int which) const
    {
        if (dos)
            return which == 0 ? &dos->N : &dos->dos;
        if (dos_1d)
            return which == 0 ? &dos_1d->N : &dos_1d->dos;
        if (dos_2d)
            return which == 0 ? &dos_2d->N : &dos_2d->dos;
        if (greens)
            return which == 2 ? &greens->re_g : &greens->im_g;
        if (greens_1d)
            return which == 2 ? &greens_1d->re_g : &greens_1d->im_g;
        if (greens_2d)
            return which == 2 ? &greens_2d->re_g : &greens_2d->im_g;
        return nullptr;
    }

    const tres_serols::PhononRun& run() const
    {
        if (dos)
            return *dos;
        if (greens)
            return *greens;
        if (pdos)
            return *pdos;
        if (weights)
            return *weights;
        if (velocity)
            return *velocity;
        return *matrix;
    }
    // the Green's matrices of the greens_matrix and delta_weights paths
    const tres_serols::PhononGreensMatrix* greens_matrix() const
    {
        if (matrix)
            return &*matrix;
        return weights ? &*weights : nullptr;
    }
};

namespace
{

// The inputs of tsrls_band_dos and tsrls_band_greens.
struct BandCall
{
    tres_serols::BandGrid grid;
    tres_serols::SpectraOptions options;
    std::optional<tres_serols::BandCubeMask> mask;
};

BandCall band_call(const tsrls_band_grid* bands, const double* energies,
                   int64_t n_energies,
                   const tsrls_spectra_options* options,
                   const uint8_t* mask, const double* out1,
                   const double* out2)
{
    using namespace tres_serols;
    if (!bands || (n_energies > 0 && (!energies || !out1 || !out2)))
        throw InvalidInput("null pointer argument");
    if (n_energies < 0)
        throw InvalidInput("n_energies must be >= 0");
    BandCall call{band_grid(*bands), {}, std::nullopt};
    if (options) {
        call.options.max_depth = options->max_depth;
        call.options.volume_prefactor = options->volume_prefactor;
        call.options.degeneracy = options->degeneracy;
        call.options.num_threads = options->num_threads;
    }
    if (mask)
        call.mask = BandCubeMask::row_major(
            mask, {call.grid.n_bands(), call.grid.shape()[0],
                   call.grid.shape()[1], call.grid.shape()[2]});
    return call;
}

void copy_out(const tres_serols::BandArray& a, double* out)
{
    if (out)
        std::copy(a.data(), a.data() + a.size(), out);
}

// The velocity-weighted DOS tensor as (n_bands, n_components, n_energies),
// row-major.
template<class V> void copy_tensor(const V& v, double* out)
{
    if (!out)
        return;
    const auto n_c = static_cast<tres_serols::Index>(v.tensor.size());
    const tres_serols::Index n_b = v.dos.rows(), n_e = v.dos.cols();
    for (tres_serols::Index b = 0; b < n_b; ++b)
        for (tres_serols::Index c = 0; c < n_c; ++c)
            for (tres_serols::Index w = 0; w < n_e; ++w)
                out[(b * n_c + c) * n_e + w] = v.tensor[c](b, w);
}

} // namespace

extern "C" {

const char* tsrls_last_error(void)
{
    return last_error.c_str();
}

const char* tsrls_version(void)
{
    return TRES_SEROLS_VERSION;
}

void tsrls_spectra_options_default(tsrls_spectra_options* options)
{
    if (!options)
        return;
    const tres_serols::SpectraOptions d;
    options->max_depth = d.max_depth;
    options->volume_prefactor = d.volume_prefactor;
    options->degeneracy = d.degeneracy;
    options->num_threads = d.num_threads;
}

tsrls_status tsrls_band_dos(const tsrls_band_grid* bands,
                            const double* energies, int64_t n_energies,
                            const tsrls_spectra_options* options,
                            const uint8_t* mask, double* N, double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall call = band_call(bands, energies, n_energies,
                                        options, mask, N, dos);
        const BandDos s = band_dos(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_out(s.N, N);
        copy_out(s.dos, dos);
    });
}

tsrls_status tsrls_band_greens(const tsrls_band_grid* bands,
                               const double* energies,
                               int64_t n_energies,
                               const tsrls_spectra_options* options,
                               const uint8_t* mask, double* re_g,
                               double* im_g)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall call = band_call(bands, energies, n_energies,
                                        options, mask, re_g, im_g);
        const BandGreens s = band_greens(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_out(s.re_g, re_g);
        copy_out(s.im_g, im_g);
    });
}

} // extern "C"

namespace
{

// The inputs of tsrls_band_dos_1d and tsrls_band_greens_1d.
struct BandCall1D
{
    tres_serols::BandGrid1D grid;
    tres_serols::SpectraOptions options;
    std::optional<tres_serols::BandSegmentMask> mask;
};

BandCall1D band_call_1d(const tsrls_band_grid_1d* bands,
                        const double* energies, int64_t n_energies,
                        const tsrls_spectra_options* options,
                        const uint8_t* mask, const double* out1,
                        const double* out2)
{
    using namespace tres_serols;
    if (!bands || !bands->values || !bands->gradients ||
        (n_energies > 0 && (!energies || !out1 || !out2)))
        throw InvalidInput("null pointer argument");
    if (n_energies < 0)
        throw InvalidInput("n_energies must be >= 0");
    const std::array<Index, 2> shape{
        static_cast<Index>(bands->n_bands),
        static_cast<Index>(bands->n_nodes)};
    BandCall1D call{
        BandGrid1D(StridedView<const double, 2>(
                       bands->values, shape,
                       indices<2>(bands->values_strides)),
                   StridedView<const double, 2>(
                       bands->gradients, shape,
                       indices<2>(bands->gradients_strides))),
        {},
        std::nullopt};
    if (options) {
        call.options.max_depth = options->max_depth;
        call.options.volume_prefactor = options->volume_prefactor;
        call.options.degeneracy = options->degeneracy;
        call.options.num_threads = options->num_threads;
    }
    if (mask)
        call.mask = BandSegmentMask::row_major(mask, shape);
    return call;
}

} // namespace

extern "C" {

tsrls_status tsrls_band_dos_1d(const tsrls_band_grid_1d* bands,
                               const double* energies,
                               int64_t n_energies,
                               const tsrls_spectra_options* options,
                               const uint8_t* mask, double* N,
                               double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall1D call = band_call_1d(
            bands, energies, n_energies, options, mask, N, dos);
        const BandDos s = band_dos(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_out(s.N, N);
        copy_out(s.dos, dos);
    });
}

tsrls_status tsrls_band_greens_1d(const tsrls_band_grid_1d* bands,
                                  const double* energies,
                                  int64_t n_energies,
                                  const tsrls_spectra_options* options,
                                  const uint8_t* mask, double* re_g,
                                  double* im_g)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall1D call = band_call_1d(
            bands, energies, n_energies, options, mask, re_g, im_g);
        const BandGreens s = band_greens(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_out(s.re_g, re_g);
        copy_out(s.im_g, im_g);
    });
}

} // extern "C"

namespace
{

// The inputs of tsrls_band_dos_2d and tsrls_band_greens_2d.
struct BandCall2D
{
    tres_serols::BandGrid2D grid;
    tres_serols::SpectraOptions options;
    std::optional<tres_serols::BandSquareMask> mask;
};

BandCall2D band_call_2d(const tsrls_band_grid_2d* bands,
                        const double* energies, int64_t n_energies,
                        const tsrls_spectra_options* options,
                        const uint8_t* mask, const double* out1,
                        const double* out2)
{
    using namespace tres_serols;
    if (!bands || !bands->values || !bands->gradients ||
        (n_energies > 0 && (!energies || !out1 || !out2)))
        throw InvalidInput("null pointer argument");
    if (n_energies < 0)
        throw InvalidInput("n_energies must be >= 0");
    const std::array<Index, 3> shape{
        static_cast<Index>(bands->n_bands),
        static_cast<Index>(bands->shape[0]),
        static_cast<Index>(bands->shape[1])};
    const std::array<Index, 4> gshape{shape[0], shape[1], shape[2], 2};
    BandCall2D call{
        BandGrid2D(StridedView<const double, 3>(
                       bands->values, shape,
                       indices<3>(bands->values_strides)),
                   StridedView<const double, 4>(
                       bands->gradients, gshape,
                       indices<4>(bands->gradients_strides))),
        {},
        std::nullopt};
    if (options) {
        call.options.max_depth = options->max_depth;
        call.options.volume_prefactor = options->volume_prefactor;
        call.options.degeneracy = options->degeneracy;
        call.options.num_threads = options->num_threads;
    }
    if (mask)
        call.mask = BandSquareMask::row_major(mask, shape);
    return call;
}

// "2 h 05 min", "4 min 10 s", "12 s" (tsrls_progress_stderr; outside the
// extern "C" blocks, since it returns a C++ type)
std::string duration(double s)
{
    const long t = std::lround(std::max(s, 0.0));
    if (t >= 3600)
        return fmt::format("{} h {:02} min", t / 3600, t % 3600 / 60);
    if (t >= 60)
        return fmt::format("{} min {:02} s", t / 60, t % 60);
    return fmt::format("{} s", t);
}

} // namespace

extern "C" {

tsrls_status tsrls_band_dos_2d(const tsrls_band_grid_2d* bands,
                               const double* energies,
                               int64_t n_energies,
                               const tsrls_spectra_options* options,
                               const uint8_t* mask, double* N,
                               double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall2D call = band_call_2d(
            bands, energies, n_energies, options, mask, N, dos);
        const BandDos s = band_dos(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_out(s.N, N);
        copy_out(s.dos, dos);
    });
}

tsrls_status tsrls_band_greens_2d(const tsrls_band_grid_2d* bands,
                                  const double* energies,
                                  int64_t n_energies,
                                  const tsrls_spectra_options* options,
                                  const uint8_t* mask, double* re_g,
                                  double* im_g)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall2D call = band_call_2d(
            bands, energies, n_energies, options, mask, re_g, im_g);
        const BandGreens s = band_greens(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_out(s.re_g, re_g);
        copy_out(s.im_g, im_g);
    });
}

tsrls_status tsrls_band_velocity_dos(
    const tsrls_band_grid* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, double* tensor, double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall call = band_call(bands, energies, n_energies,
                                        options, mask, tensor, dos);
        const BandVelocityDos v = band_velocity_dos(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_tensor(v, tensor);
        copy_out(v.dos, dos);
    });
}

tsrls_status tsrls_band_velocity_dos_2d(
    const tsrls_band_grid_2d* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, double* tensor, double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall2D call = band_call_2d(
            bands, energies, n_energies, options, mask, tensor, dos);
        const BandVelocityDos v = band_velocity_dos(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_tensor(v, tensor);
        copy_out(v.dos, dos);
    });
}

tsrls_status tsrls_band_velocity_dos_1d(
    const tsrls_band_grid_1d* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, double* tensor, double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        const BandCall1D call = band_call_1d(
            bands, energies, n_energies, options, mask, tensor, dos);
        const BandVelocityDos v = band_velocity_dos(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        copy_tensor(v, tensor);
        copy_out(v.dos, dos);
    });
}

tsrls_status tsrls_band_delta_weights(
    const tsrls_band_grid* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, tsrls_band_weights** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        // no caller-allocated outputs: the energies stand in for them
        const BandCall call =
            band_call(bands, energies, n_energies, options, mask,
                      energies, energies);
        auto result = std::make_unique<tsrls_band_weights>();
        result->weights = band_delta_weights(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        *out = result.release();
    });
}

tsrls_status tsrls_band_delta_weights_2d(
    const tsrls_band_grid_2d* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, tsrls_band_weights** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        // no caller-allocated outputs: the energies stand in for them
        const BandCall2D call =
            band_call_2d(bands, energies, n_energies, options, mask,
                         energies, energies);
        auto result = std::make_unique<tsrls_band_weights>();
        result->weights = band_delta_weights(
            call.grid,
            Eigen::Map<const Eigen::VectorXd>(energies, n_energies),
            call.options, call.mask ? &*call.mask : nullptr);
        *out = result.release();
    });
}

void tsrls_band_weights_free(tsrls_band_weights* weights)
{
    delete weights;
}

int64_t tsrls_band_weights_count(const tsrls_band_weights* weights)
{
    if (!weights)
        return -1;
    return static_cast<int64_t>(weights->weights.value.size());
}

tsrls_status tsrls_band_weights_get(const tsrls_band_weights* weights,
                                    int64_t* start, int64_t* band,
                                    int64_t* node, double* value)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!weights)
            throw InvalidInput("null pointer argument");
        const BandDeltaWeights& d = weights->weights;
        auto copy = [](const std::vector<Index>& v, int64_t* o) {
            if (o)
                std::copy(v.begin(), v.end(), o);
        };
        copy(d.start, start);
        copy(d.band, band);
        copy(d.node, node);
        if (value)
            std::copy(d.value.begin(), d.value.end(), value);
    });
}

void tsrls_phonon_options_default(tsrls_phonon_options* options)
{
    if (!options)
        return;
    const tres_serols::PhononOptions d;
    options->max_depth = d.max_depth;
    options->pair_max_depth = d.pair_max_depth;
    options->acoustic_max_depth = d.acoustic_max_depth;
    options->alpha = d.alpha;
    options->max_point_span = d.max_point_span;
    options->resolve_conflicts = d.resolve_conflicts ? 1 : 0;
    options->min_overlap = d.min_overlap;
    options->volume_prefactor = d.volume_prefactor;
    options->num_threads = d.num_threads;
    options->fd_order = d.fd_order;
    options->allowed_pairs = nullptr;
    options->n_allowed_pairs = -1;
    options->gamma_acoustic_radius = -1;
    options->projected_memory_mb = d.projected_memory_mb;
    options->flexural_bands = nullptr;
    options->n_flexural_bands = 0;
    options->n_flexural = 0;
    options->progress = nullptr;
    options->progress_data = nullptr;
    options->progress_interval = d.progress_interval;
    options->average_degenerate = d.average_degenerate ? 1 : 0;
    options->degenerate_tolerance = d.degenerate_tolerance;
    options->nonanalytic_at_gamma = d.nonanalytic_at_gamma ? 1 : 0;
}

int tsrls_progress_stderr(const tsrls_phonon_progress* p, void*)
{
    if (!p)
        return 0;
    std::string line = fmt::format("tres_serols: {}", p->stage);
    if (p->n_chunks > 0)
        line +=
            fmt::format(", chunk {}/{} (energies {}/{})",
                        std::min(p->chunk + 1, p->n_chunks),
                        p->n_chunks, p->energies_done, p->n_energies);
    line += fmt::format(", {:.1f} %, {} elapsed", 100.0 * p->fraction,
                        duration(p->elapsed));
    if (p->fraction > 0.0 && p->fraction < 1.0)
        line += fmt::format(
            ", about {} left",
            duration(p->elapsed * (1.0 - p->fraction) / p->fraction));
    fmt::print(stderr, "{}\n", line);
    std::fflush(stderr);
    return 0;
}

} // extern "C"

namespace
{

enum class PhononPath
{
    dos,
    greens,
    pdos,
    greens_matrix,
    delta_weights,
    velocity_dos
};

// The flexural bands of the C options.
std::set<tres_serols::Index> flexural_bands(
    const tsrls_phonon_options& o)
{
    if (o.n_flexural_bands < 0)
        throw tres_serols::InvalidInput(
            "n_flexural_bands must be >= 0");
    if (o.n_flexural_bands > 0 && !o.flexural_bands)
        throw tres_serols::InvalidInput("null pointer argument");
    return {o.flexural_bands, o.flexural_bands + o.n_flexural_bands};
}

// The allowed pairs of the C options (by lower band; none given: any).
std::optional<std::set<tres_serols::BandPair>> allowed_pairs(
    const tsrls_phonon_options& o)
{
    using tres_serols::Index;
    if (o.n_allowed_pairs < 0)
        return std::nullopt;
    if (o.n_allowed_pairs > 0 && !o.allowed_pairs)
        throw tres_serols::InvalidInput("null pointer argument");
    std::set<tres_serols::BandPair> out;
    for (int64_t p = 0; p < o.n_allowed_pairs; ++p)
        out.insert({static_cast<Index>(o.allowed_pairs[p]),
                    static_cast<Index>(o.allowed_pairs[p] + 1)});
    return out;
}

// The progress callback of the C options, into po.
void set_progress(const tsrls_phonon_options& o,
                  tres_serols::PhononOptions& po)
{
    if (o.progress)
        po.progress = [cb = o.progress, data = o.progress_data](
                          const tres_serols::PhononProgress& p) {
            const tsrls_phonon_progress c{
                p.stage,      p.chunk,    p.n_chunks, p.energies_done,
                p.n_energies, p.fraction, p.elapsed};
            if (cb(&c, data) != 0)
                throw Stopped();
        };
    po.progress_interval = o.progress_interval;
}

// The degenerate groups' averaging and the treatment of bands
// non-analytic at Gamma of the C options, into po.
void set_degenerate(const tsrls_phonon_options& o,
                    tres_serols::PhononOptions& po)
{
    po.average_degenerate = o.average_degenerate != 0;
    po.degenerate_tolerance = o.degenerate_tolerance;
    po.nonanalytic_at_gamma = o.nonanalytic_at_gamma != 0;
}

// The C description of the phonon grid as views (the caller's arrays).
tres_serols::PhononGrid phonon_grid(const tsrls_phonon_grid& grid)
{
    using namespace tres_serols;
    const tsrls_band_grid& b = grid.bands;
    const Index n = static_cast<Index>(b.n_bands);
    const std::array<Index, 3> s = indices<3>(b.shape);
    PhononGrid pg{band_grid(b),
                  std::nullopt,
                  std::nullopt,
                  {grid.offset[0], grid.offset[1], grid.offset[2]}};
    if (grid.eigenvectors)
        pg.eigenvectors = StridedView<const std::complex<double>, 5>(
            reinterpret_cast<const std::complex<double>*>(
                grid.eigenvectors),
            {s[0], s[1], s[2], n, n},
            indices<5>(grid.eigenvectors_strides));
    if (grid.velocities)
        pg.velocities = StridedView<const std::complex<double>, 6>(
            reinterpret_cast<const std::complex<double>*>(
                grid.velocities),
            {s[0], s[1], s[2], 3, n, n},
            indices<6>(grid.velocities_strides));
    return pg;
}

// The body of the three-dimensional paths: tsrls_phonon_dos,
// tsrls_phonon_velocity_dos and tsrls_phonon_pdos (omega), and
// tsrls_phonon_greens, tsrls_phonon_greens_matrix and
// tsrls_phonon_delta_weights (W).
tsrls_status phonon_path(const tsrls_phonon_grid* grid,
                         const double* energies, int64_t n_energies,
                         const tsrls_phonon_options* options,
                         tsrls_phonon_result** out, PhononPath path,
                         const int* supercell = nullptr)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        if (!grid || (n_energies > 0 && !energies))
            throw InvalidInput("null pointer argument");
        if (n_energies < 0)
            throw InvalidInput("n_energies must be >= 0");
        const PhononGrid pg = phonon_grid(*grid);

        tsrls_phonon_options o;
        tsrls_phonon_options_default(&o);
        if (options)
            o = *options;
        PhononOptions po;
        po.max_depth = o.max_depth;
        po.pair_max_depth = o.pair_max_depth;
        po.acoustic_max_depth = o.acoustic_max_depth;
        po.alpha = o.alpha;
        po.max_point_span = static_cast<Index>(o.max_point_span);
        po.resolve_conflicts = o.resolve_conflicts != 0;
        po.min_overlap = o.min_overlap;
        po.volume_prefactor = o.volume_prefactor;
        po.num_threads = o.num_threads;
        po.fd_order = o.fd_order;
        po.allowed_pairs = allowed_pairs(o);
        if (o.gamma_acoustic_radius >= 0)
            po.gamma_acoustic_radius = o.gamma_acoustic_radius;
        po.projected_memory_mb = o.projected_memory_mb;
        po.flexural_bands = flexural_bands(o);
        po.n_flexural = o.n_flexural;
        set_progress(o, po);
        set_degenerate(o, po);

        const Eigen::Map<const Eigen::VectorXd> points(energies,
                                                       n_energies);
        auto result = std::make_unique<tsrls_phonon_result>();
        switch (path) {
            case PhononPath::dos:
                result->dos = phonon_dos(pg, points, po);
                break;
            case PhononPath::greens:
                result->greens = phonon_greens(pg, points, po);
                break;
            case PhononPath::pdos:
                result->pdos = phonon_pdos(pg, points, po);
                break;
            case PhononPath::greens_matrix:
                if (!supercell)
                    throw InvalidInput("null pointer argument");
                result->matrix = phonon_greens_matrix(
                    pg, points,
                    {supercell[0], supercell[1], supercell[2]}, po);
                break;
            case PhononPath::delta_weights:
                result->weights = phonon_delta_weights(pg, points, po);
                break;
            case PhononPath::velocity_dos:
                result->velocity = phonon_velocity_dos(pg, points, po);
                break;
        }
        result->summary = result->run().summary();
        *out = result.release();
    });
}

// The body of the one-dimensional paths (supercell: greens_matrix only).
tsrls_status phonon_path_1d(const tsrls_phonon_grid_1d* grid,
                            const double* points, int64_t n,
                            const tsrls_phonon_options* options,
                            tsrls_phonon_result** out, PhononPath path,
                            int supercell = 1)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        if (!grid || !grid->bands.values || !grid->bands.gradients ||
            (n > 0 && !points))
            throw InvalidInput("null pointer argument");
        if (n < 0)
            throw InvalidInput("n_energies must be >= 0");
        const tsrls_band_grid_1d& b = grid->bands;
        const std::array<Index, 2> shape{static_cast<Index>(b.n_bands),
                                         static_cast<Index>(b.n_nodes)};
        PhononGrid1D pg{
            BandGrid1D(
                StridedView<const double, 2>(
                    b.values, shape, indices<2>(b.values_strides)),
                StridedView<const double, 2>(
                    b.gradients, shape,
                    indices<2>(b.gradients_strides))),
            std::nullopt, grid->offset};
        const std::array<Index, 3> mshape{shape[1], shape[0], shape[0]};
        if (grid->eigenvectors)
            pg.eigenvectors =
                StridedView<const std::complex<double>, 3>(
                    reinterpret_cast<const std::complex<double>*>(
                        grid->eigenvectors),
                    mshape, indices<3>(grid->eigenvectors_strides));
        tsrls_phonon_options o;
        tsrls_phonon_options_default(&o);
        if (options)
            o = *options;
        PhononOptions po;
        po.volume_prefactor = o.volume_prefactor;
        po.num_threads = o.num_threads;
        if (o.gamma_acoustic_radius >= 0)
            po.gamma_acoustic_radius = o.gamma_acoustic_radius;
        po.flexural_bands = flexural_bands(o);
        po.n_flexural = o.n_flexural;
        po.projected_memory_mb = o.projected_memory_mb;
        set_progress(o, po);
        set_degenerate(o, po);
        const Eigen::Map<const Eigen::VectorXd> p(points, n);
        auto result = std::make_unique<tsrls_phonon_result>();
        auto keep = [&](auto& slot, auto&& value) {
            slot = std::move(value);
            result->summary = slot->summary();
        };
        switch (path) {
            case PhononPath::dos:
                keep(result->dos_1d, phonon_dos(pg, p, po));
                break;
            case PhononPath::greens:
                keep(result->greens_1d, phonon_greens(pg, p, po));
                break;
            case PhononPath::pdos:
                keep(result->pdos_1d, phonon_pdos(pg, p, po));
                break;
            case PhononPath::greens_matrix:
                keep(result->matrix_1d,
                     phonon_greens_matrix(pg, p, supercell, po));
                break;
            case PhononPath::delta_weights:
                keep(result->weights_1d,
                     phonon_delta_weights(pg, p, po));
                break;
            case PhononPath::velocity_dos:
                keep(result->velocity_1d,
                     phonon_velocity_dos(pg, p, po));
                break;
        }
        *out = result.release();
    });
}

// The C description of a two-dimensional phonon grid in C++.
tres_serols::PhononGrid2D phonon_grid_2d(
    const tsrls_phonon_grid_2d& grid)
{
    using namespace tres_serols;
    if (!grid.bands.values || !grid.bands.gradients)
        throw InvalidInput("null pointer argument");
    const tsrls_band_grid_2d& b = grid.bands;
    const std::array<Index, 3> shape{static_cast<Index>(b.n_bands),
                                     static_cast<Index>(b.shape[0]),
                                     static_cast<Index>(b.shape[1])};
    const std::array<Index, 4> gshape{shape[0], shape[1], shape[2], 2};
    PhononGrid2D pg{
        BandGrid2D(
            StridedView<const double, 3>(b.values, shape,
                                         indices<3>(b.values_strides)),
            StridedView<const double, 4>(
                b.gradients, gshape, indices<4>(b.gradients_strides))),
        std::nullopt,
        std::nullopt,
        {grid.offset[0], grid.offset[1]}};
    if (grid.eigenvectors)
        pg.eigenvectors = StridedView<const std::complex<double>, 4>(
            reinterpret_cast<const std::complex<double>*>(
                grid.eigenvectors),
            {shape[1], shape[2], shape[0], shape[0]},
            indices<4>(grid.eigenvectors_strides));
    if (grid.velocities)
        pg.velocities = StridedView<const std::complex<double>, 5>(
            reinterpret_cast<const std::complex<double>*>(
                grid.velocities),
            {shape[1], shape[2], 2, shape[0], shape[0]},
            indices<5>(grid.velocities_strides));
    if (grid.mirror)
        pg.mirror = StridedView<const double, 2>(
            grid.mirror, {shape[0], shape[0]},
            indices<2>(grid.mirror_strides));
    return pg;
}

// The body of the two-dimensional paths (supercell: greens_matrix only).
tsrls_status phonon_path_2d(const tsrls_phonon_grid_2d* grid,
                            const double* points, int64_t n,
                            const tsrls_phonon_options* options,
                            tsrls_phonon_result** out, PhononPath path,
                            const int* supercell = nullptr)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        if (!grid || !grid->bands.values || !grid->bands.gradients ||
            (n > 0 && !points))
            throw InvalidInput("null pointer argument");
        if (n < 0)
            throw InvalidInput("n_energies must be >= 0");
        const PhononGrid2D pg = phonon_grid_2d(*grid);
        tsrls_phonon_options o;
        tsrls_phonon_options_default(&o);
        if (options)
            o = *options;
        PhononOptions po;
        po.max_depth = o.max_depth;
        po.volume_prefactor = o.volume_prefactor;
        po.num_threads = o.num_threads;
        if (o.gamma_acoustic_radius >= 0)
            po.gamma_acoustic_radius = o.gamma_acoustic_radius;
        po.flexural_bands = flexural_bands(o);
        po.n_flexural = o.n_flexural;
        po.projected_memory_mb = o.projected_memory_mb;
        po.alpha = o.alpha;
        po.min_overlap = o.min_overlap;
        po.fd_order = o.fd_order;
        po.allowed_pairs = allowed_pairs(o);
        set_progress(o, po);
        set_degenerate(o, po);
        const Eigen::Map<const Eigen::VectorXd> p(points, n);
        auto result = std::make_unique<tsrls_phonon_result>();
        auto keep = [&](auto& slot, auto&& value) {
            slot = std::move(value);
            result->summary = slot->summary();
        };
        switch (path) {
            case PhononPath::dos:
                keep(result->dos_2d, phonon_dos(pg, p, po));
                break;
            case PhononPath::greens:
                keep(result->greens_2d, phonon_greens(pg, p, po));
                break;
            case PhononPath::pdos:
                keep(result->pdos_2d, phonon_pdos(pg, p, po));
                break;
            case PhononPath::greens_matrix:
                if (!supercell)
                    throw InvalidInput("null pointer argument");
                keep(result->matrix_2d,
                     phonon_greens_matrix(
                         pg, p, {supercell[0], supercell[1]}, po));
                break;
            case PhononPath::delta_weights:
                keep(result->weights_2d,
                     phonon_delta_weights(pg, p, po));
                break;
            case PhononPath::velocity_dos:
                keep(result->velocity_2d,
                     phonon_velocity_dos(pg, p, po));
                break;
        }
        *out = result.release();
    });
}

} // namespace

extern "C" {

tsrls_status tsrls_phonon_dos(const tsrls_phonon_grid* grid,
                              const double* omega, int64_t n,
                              const tsrls_phonon_options* options,
                              tsrls_phonon_result** out)
{
    return phonon_path(grid, omega, n, options, out, PhononPath::dos);
}

tsrls_status tsrls_phonon_velocity_dos(
    const tsrls_phonon_grid* grid, const double* omega, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out)
{
    return phonon_path(grid, omega, n, options, out,
                       PhononPath::velocity_dos);
}

tsrls_status tsrls_phonon_greens(const tsrls_phonon_grid* grid,
                                 const double* W, int64_t n,
                                 const tsrls_phonon_options* options,
                                 tsrls_phonon_result** out)
{
    return phonon_path(grid, W, n, options, out, PhononPath::greens);
}

tsrls_status tsrls_phonon_pdos(const tsrls_phonon_grid* grid,
                               const double* omega, int64_t n,
                               const tsrls_phonon_options* options,
                               tsrls_phonon_result** out)
{
    return phonon_path(grid, omega, n, options, out, PhononPath::pdos);
}

tsrls_status tsrls_phonon_greens_matrix(
    const tsrls_phonon_grid* grid, const double* W, int64_t n,
    const int* supercell, const tsrls_phonon_options* options,
    tsrls_phonon_result** out)
{
    return phonon_path(grid, W, n, options, out,
                       PhononPath::greens_matrix, supercell);
}

tsrls_status tsrls_phonon_delta_weights(
    const tsrls_phonon_grid* grid, const double* W, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out)
{
    return phonon_path(grid, W, n, options, out,
                       PhononPath::delta_weights);
}

void tsrls_three_phonon_options_default(
    tsrls_three_phonon_options* options)
{
    if (!options)
        return;
    const tres_serols::ThreePhononOptions d;
    options->max_depth = d.max_depth;
    options->cone_panels = d.cone_panels;
    options->volume_prefactor = d.volume_prefactor;
    options->num_threads = d.num_threads;
    options->n_flexural = d.n_flexural;
    options->gamma_acoustic_radius = d.gamma_acoustic_radius;
    options->nonanalytic_at_gamma = d.nonanalytic_at_gamma ? 1 : 0;
    options->acoustic_block = d.acoustic_block ? 1 : 0;
}

} // extern "C"

namespace
{

tres_serols::ThreePhononOptions three_phonon_options(
    const tsrls_three_phonon_options* options)
{
    tres_serols::ThreePhononOptions o;
    if (options) {
        o.max_depth = options->max_depth;
        o.cone_panels = options->cone_panels;
        o.volume_prefactor = options->volume_prefactor;
        o.num_threads = options->num_threads;
        o.n_flexural = options->n_flexural;
        o.gamma_acoustic_radius = options->gamma_acoustic_radius;
        o.nonanalytic_at_gamma = options->nonanalytic_at_gamma != 0;
        o.acoustic_block = options->acoustic_block != 0;
    }
    return o;
}

} // namespace

extern "C" {

tsrls_status tsrls_three_phonon_weights(
    const tsrls_phonon_grid* grid, const int64_t* q, int sign,
    const double* omega, int64_t n,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_result** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!grid || !q || !out || (n > 0 && !omega))
            throw InvalidInput("null pointer argument");
        if (n < 0)
            throw InvalidInput("n must be >= 0");
        *out = nullptr;
        auto result = std::make_unique<tsrls_three_phonon_result>();
        result->weights = three_phonon_weights(
            phonon_grid(*grid), indices<3>(q), sign,
            Eigen::Map<const Eigen::VectorXd>(omega, n),
            three_phonon_options(options));
        *out = result.release();
    });
}

tsrls_status tsrls_three_phonon_integrator_create(
    const tsrls_phonon_grid* grid, const double* acoustic_velocities,
    const int64_t* acoustic_velocities_strides,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_integrator** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!grid || !acoustic_velocities ||
            !acoustic_velocities_strides || !out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        const StridedView<const std::complex<double>, 6> v(
            reinterpret_cast<const std::complex<double>*>(
                acoustic_velocities),
            {5, 5, 5, 3, 3, 3},
            indices<6>(acoustic_velocities_strides));
        *out = new tsrls_three_phonon_integrator{ThreePhononIntegrator(
            phonon_grid(*grid), v, three_phonon_options(options))};
    });
}

void tsrls_three_phonon_integrator_free(
    tsrls_three_phonon_integrator* integrator)
{
    delete integrator;
}

tsrls_status tsrls_three_phonon_integrator_weights(
    const tsrls_three_phonon_integrator* integrator, const int64_t* q,
    int sign, const double* omega, int64_t n,
    tsrls_three_phonon_result** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!integrator || !q || !out || (n > 0 && !omega))
            throw InvalidInput("null pointer argument");
        if (n < 0)
            throw InvalidInput("n must be >= 0");
        *out = nullptr;
        auto result = std::make_unique<tsrls_three_phonon_result>();
        result->weights = integrator->integrator.weights(
            indices<3>(q), sign,
            Eigen::Map<const Eigen::VectorXd>(omega, n));
        *out = result.release();
    });
}

void tsrls_three_phonon_result_free(tsrls_three_phonon_result* result)
{
    delete result;
}

int64_t tsrls_three_phonon_result_count(
    const tsrls_three_phonon_result* result)
{
    if (!result)
        return -1;
    return static_cast<int64_t>(result->weights.value.size());
}

tsrls_status tsrls_three_phonon_result_get(
    const tsrls_three_phonon_result* result, int64_t* start,
    int64_t* second, int64_t* third, int64_t* node, double* value)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        const ThreePhononWeights& w = result->weights;
        auto copy = [](const std::vector<Index>& v, int64_t* o) {
            if (o)
                std::copy(v.begin(), v.end(), o);
        };
        copy(w.start, start);
        copy(w.second, second);
        copy(w.third, third);
        copy(w.node, node);
        if (value)
            std::copy(w.value.begin(), w.value.end(), value);
    });
}

tsrls_status tsrls_three_phonon_result_stats(
    const tsrls_three_phonon_result* result, int64_t* n_cone_cells,
    int64_t* n_cone_cells_integrated, double* model_residual)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        if (n_cone_cells)
            *n_cone_cells = result->weights.n_cone_cells;
        if (n_cone_cells_integrated)
            *n_cone_cells_integrated =
                result->weights.n_cone_cells_integrated;
        if (model_residual)
            *model_residual = result->weights.model_residual;
    });
}

tsrls_status tsrls_phonon_dos_1d(const tsrls_phonon_grid_1d* grid,
                                 const double* omega, int64_t n,
                                 const tsrls_phonon_options* options,
                                 tsrls_phonon_result** out)
{
    return phonon_path_1d(grid, omega, n, options, out,
                          PhononPath::dos);
}

tsrls_status tsrls_phonon_velocity_dos_1d(
    const tsrls_phonon_grid_1d* grid, const double* omega, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out)
{
    return phonon_path_1d(grid, omega, n, options, out,
                          PhononPath::velocity_dos);
}

tsrls_status tsrls_phonon_greens_1d(const tsrls_phonon_grid_1d* grid,
                                    const double* W, int64_t n,
                                    const tsrls_phonon_options* options,
                                    tsrls_phonon_result** out)
{
    return phonon_path_1d(grid, W, n, options, out, PhononPath::greens);
}

tsrls_status tsrls_three_phonon_weights_2d(
    const tsrls_phonon_grid_2d* grid, const int64_t* q, int sign,
    const double* omega, int64_t n,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_result** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!grid || !q || !out || (n > 0 && !omega))
            throw InvalidInput("null pointer argument");
        if (n < 0)
            throw InvalidInput("n must be >= 0");
        *out = nullptr;
        auto result = std::make_unique<tsrls_three_phonon_result>();
        result->weights = three_phonon_weights(
            phonon_grid_2d(*grid), indices<2>(q), sign,
            Eigen::Map<const Eigen::VectorXd>(omega, n),
            three_phonon_options(options));
        *out = result.release();
    });
}

tsrls_status tsrls_three_phonon_integrator_2d_create(
    const tsrls_phonon_grid_2d* grid, const double* acoustic_velocities,
    int64_t box, const int64_t* acoustic_velocities_strides,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_integrator_2d** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!grid || !acoustic_velocities ||
            !acoustic_velocities_strides || !out)
            throw InvalidInput("null pointer argument");
        *out = nullptr;
        if (box < 3 || box % 2 == 0)
            throw InvalidInput("box must be 2r + 1 with r >= 1");
        const StridedView<const std::complex<double>, 5> v(
            reinterpret_cast<const std::complex<double>*>(
                acoustic_velocities),
            {box, box, 2, 3, 3},
            indices<5>(acoustic_velocities_strides));
        *out = new tsrls_three_phonon_integrator_2d{
            ThreePhononIntegrator2D(phonon_grid_2d(*grid), v,
                                    three_phonon_options(options))};
    });
}

void tsrls_three_phonon_integrator_2d_free(
    tsrls_three_phonon_integrator_2d* integrator)
{
    delete integrator;
}

tsrls_status tsrls_three_phonon_integrator_2d_weights(
    const tsrls_three_phonon_integrator_2d* integrator,
    const int64_t* q, int sign, const double* omega, int64_t n,
    tsrls_three_phonon_result** out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!integrator || !q || !out || (n > 0 && !omega))
            throw InvalidInput("null pointer argument");
        if (n < 0)
            throw InvalidInput("n must be >= 0");
        *out = nullptr;
        auto result = std::make_unique<tsrls_three_phonon_result>();
        result->weights = integrator->integrator.weights(
            indices<2>(q), sign,
            Eigen::Map<const Eigen::VectorXd>(omega, n));
        *out = result.release();
    });
}

tsrls_status tsrls_phonon_dos_2d(const tsrls_phonon_grid_2d* grid,
                                 const double* omega, int64_t n,
                                 const tsrls_phonon_options* options,
                                 tsrls_phonon_result** out)
{
    return phonon_path_2d(grid, omega, n, options, out,
                          PhononPath::dos);
}

tsrls_status tsrls_phonon_velocity_dos_2d(
    const tsrls_phonon_grid_2d* grid, const double* omega, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out)
{
    return phonon_path_2d(grid, omega, n, options, out,
                          PhononPath::velocity_dos);
}

tsrls_status tsrls_phonon_greens_2d(const tsrls_phonon_grid_2d* grid,
                                    const double* W, int64_t n,
                                    const tsrls_phonon_options* options,
                                    tsrls_phonon_result** out)
{
    return phonon_path_2d(grid, W, n, options, out, PhononPath::greens);
}

tsrls_status tsrls_phonon_pdos_1d(const tsrls_phonon_grid_1d* grid,
                                  const double* omega, int64_t n,
                                  const tsrls_phonon_options* options,
                                  tsrls_phonon_result** out)
{
    return phonon_path_1d(grid, omega, n, options, out,
                          PhononPath::pdos);
}

tsrls_status tsrls_phonon_greens_matrix_1d(
    const tsrls_phonon_grid_1d* grid, const double* W, int64_t n,
    int supercell, const tsrls_phonon_options* options,
    tsrls_phonon_result** out)
{
    return phonon_path_1d(grid, W, n, options, out,
                          PhononPath::greens_matrix, supercell);
}

tsrls_status tsrls_phonon_delta_weights_1d(
    const tsrls_phonon_grid_1d* grid, const double* W, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out)
{
    return phonon_path_1d(grid, W, n, options, out,
                          PhononPath::delta_weights);
}

tsrls_status tsrls_phonon_pdos_2d(const tsrls_phonon_grid_2d* grid,
                                  const double* omega, int64_t n,
                                  const tsrls_phonon_options* options,
                                  tsrls_phonon_result** out)
{
    return phonon_path_2d(grid, omega, n, options, out,
                          PhononPath::pdos);
}

tsrls_status tsrls_phonon_greens_matrix_2d(
    const tsrls_phonon_grid_2d* grid, const double* W, int64_t n,
    const int* supercell, const tsrls_phonon_options* options,
    tsrls_phonon_result** out)
{
    return phonon_path_2d(grid, W, n, options, out,
                          PhononPath::greens_matrix, supercell);
}

tsrls_status tsrls_phonon_delta_weights_2d(
    const tsrls_phonon_grid_2d* grid, const double* W, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out)
{
    return phonon_path_2d(grid, W, n, options, out,
                          PhononPath::delta_weights);
}

void tsrls_phonon_result_free(tsrls_phonon_result* result)
{
    delete result;
}

int64_t tsrls_phonon_result_n_channels(
    const tsrls_phonon_result* result)
{
    return result ? static_cast<int64_t>(result->channels().size())
                  : -1;
}

int64_t tsrls_phonon_result_channel(const tsrls_phonon_result* result,
                                    int64_t c, int64_t* bands)
{
    if (!result || !bands || c < 0 ||
        c >= static_cast<int64_t>(result->channels().size()))
        return -1;
    const auto& ch = result->channels()[static_cast<std::size_t>(c)];
    std::copy(ch.begin(), ch.end(), bands);
    return static_cast<int64_t>(ch.size());
}

tsrls_status tsrls_phonon_result_dos(const tsrls_phonon_result* result,
                                     double* N, double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        if (!result->dos && !result->dos_1d && !result->dos_2d)
            throw InvalidInput("the result comes from another path");
        copy_out(*result->values(0), N);
        copy_out(*result->values(1), dos);
    });
}

tsrls_status tsrls_phonon_result_velocity_dos(
    const tsrls_phonon_result* result, double* tensor, double* dos)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        if (result->velocity) {
            copy_tensor(*result->velocity, tensor);
            copy_out(result->velocity->dos, dos);
        }
        else if (result->velocity_2d) {
            copy_tensor(*result->velocity_2d, tensor);
            copy_out(result->velocity_2d->dos, dos);
        }
        else if (result->velocity_1d) {
            copy_tensor(*result->velocity_1d, tensor);
            copy_out(result->velocity_1d->dos, dos);
        }
        else
            throw InvalidInput("the result comes from another path");
    });
}

tsrls_status tsrls_phonon_result_greens(
    const tsrls_phonon_result* result, double* re_g, double* im_g)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        if (!result->greens && !result->greens_1d && !result->greens_2d)
            throw InvalidInput("the result comes from another path");
        copy_out(*result->values(2), re_g);
        copy_out(*result->values(3), im_g);
    });
}

tsrls_status tsrls_phonon_result_pdos(const tsrls_phonon_result* result,
                                      double* pdos)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result || !pdos)
            throw InvalidInput("null pointer argument");
        if (!result->pdos_values())
            throw InvalidInput("the result comes from another path");
        const Eigen::MatrixXd& p = *result->pdos_values();
        for (Index i = 0; i < p.rows(); ++i)
            for (Index j = 0; j < p.cols(); ++j)
                pdos[i * p.cols() + j] = p(i, j);
    });
}

int64_t tsrls_phonon_result_matrix_dim(
    const tsrls_phonon_result* result)
{
    return result ? result->matrices().dim : -1;
}

tsrls_status tsrls_phonon_result_greens_matrix(
    const tsrls_phonon_result* result, double* pv, double* delta)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        const auto m = result->matrices();
        if (!m.pv)
            throw InvalidInput("the result comes from another path");
        auto copy = [](const std::vector<Eigen::MatrixXcd>& v,
                       double* out) {
            if (!out)
                return;
            std::size_t k = 0;
            for (const Eigen::MatrixXcd& G : v)
                for (Index i = 0; i < G.rows(); ++i)
                    for (Index j = 0; j < G.cols(); ++j) {
                        out[k++] = G(i, j).real();
                        out[k++] = G(i, j).imag();
                    }
        };
        copy(*m.pv, pv);
        copy(*m.delta, delta);
    });
}

int64_t tsrls_phonon_result_n_delta_weights(
    const tsrls_phonon_result* result)
{
    if (!result || !result->delta_weights().value)
        return -1;
    return static_cast<int64_t>(result->delta_weights().value->size());
}

tsrls_status tsrls_phonon_result_delta_weights(
    const tsrls_phonon_result* result, int64_t* start, int64_t* node,
    int64_t* row, int64_t* col, double* value)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!result)
            throw InvalidInput("null pointer argument");
        const auto d = result->delta_weights();
        if (!d.value)
            throw InvalidInput("the result comes from another path");
        auto copy = [](const std::vector<Index>& v, int64_t* out) {
            if (out)
                std::copy(v.begin(), v.end(), out);
        };
        copy(*d.start, start);
        copy(*d.node, node);
        copy(*d.row, row);
        copy(*d.col, col);
        if (value)
            for (std::size_t e = 0; e < d.value->size(); ++e) {
                value[2 * e] = (*d.value)[e].real();
                value[2 * e + 1] = (*d.value)[e].imag();
            }
    });
}

const char* tsrls_phonon_result_summary(
    const tsrls_phonon_result* result)
{
    return result ? result->summary.c_str() : "";
}

} // extern "C"

namespace
{

tres_serols::CartesianRows rows_of(const double* b, int d)
{
    if (d < 1 || d > 3)
        throw tres_serols::InvalidInput("d must be between 1 and 3");
    if (!b)
        throw tres_serols::InvalidInput("null pointer argument");
    return Eigen::Map<const tres_serols::CartesianRows>(b, d, 3);
}

std::vector<std::array<int, 3>> section_of(const int* G, int d)
{
    if (d < 1 || d > 3)
        throw tres_serols::InvalidInput("d must be between 1 and 3");
    if (!G)
        throw tres_serols::InvalidInput("null pointer argument");
    std::vector<std::array<int, 3>> out(static_cast<std::size_t>(d));
    for (int a = 0; a < d; ++a)
        for (int i = 0; i < 3; ++i)
            out[static_cast<std::size_t>(a)][i] = G[3 * a + i];
    return out;
}

} // namespace

extern "C" {

tsrls_status tsrls_reduced_gradients(int64_t n, const double* omega,
                                     const double* v, int d,
                                     const double* b, double* out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (n < 0)
            throw InvalidInput("n must be >= 0");
        if (n > 0 && (!omega || !v || !out))
            throw InvalidInput("null pointer argument");
        const Eigen::MatrixXd r = reduced_gradients(
            Eigen::Map<const Eigen::VectorXd>(omega, n),
            Eigen::Map<const CartesianRows>(v, n, 3), rows_of(b, d));
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>>(out, n, d) = r;
    });
}

tsrls_status tsrls_reduced_velocity_matrices(int64_t n, int64_t n_bands,
                                             const double* cartesian,
                                             int d, const double* b,
                                             double* out)
{
    using namespace tres_serols;
    using RowMatrix =
        Eigen::Matrix<std::complex<double>, Eigen::Dynamic,
                      Eigen::Dynamic, Eigen::RowMajor>;
    return guarded([&] {
        if (n < 0 || n_bands < 1)
            throw InvalidInput("n must be >= 0 and n_bands >= 1");
        if (n > 0 && (!cartesian || !out))
            throw InvalidInput("null pointer argument");
        const CartesianRows bb = rows_of(b, d);
        const auto* in =
            reinterpret_cast<const std::complex<double>*>(cartesian);
        auto* res = reinterpret_cast<std::complex<double>*>(out);
        const int64_t nn = n_bands * n_bands;
        for (int64_t k = 0; k < n; ++k) {
            std::array<Eigen::MatrixXcd, 3> c;
            for (int a = 0; a < 3; ++a)
                c[a] = Eigen::Map<const RowMatrix>(
                    in + (3 * k + a) * nn, n_bands, n_bands);
            const auto r = reduced_velocity_matrices(c, bb);
            for (int a = 0; a < d; ++a)
                Eigen::Map<RowMatrix>(res + (d * k + a) * nn, n_bands,
                                      n_bands) = r[a];
        }
    });
}

tsrls_status tsrls_zone_section(const double* q0, int d, const int* G,
                                const int64_t* shape, double* points)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!q0 || !shape || !points)
            throw InvalidInput("null pointer argument");
        const auto g = section_of(G, d);
        const CartesianRows r =
            zone_section({q0[0], q0[1], q0[2]}, g,
                         std::vector<Index>(shape, shape + d));
        std::copy(r.data(), r.data() + r.size(), points);
    });
}

tsrls_status tsrls_section_vectors(int d, const int* G, const double* B,
                                   double* out)
{
    using namespace tres_serols;
    return guarded([&] {
        if (!B || !out)
            throw InvalidInput("null pointer argument");
        const auto g = section_of(G, d);
        const CartesianRows r = section_vectors(
            g,
            Eigen::Map<
                const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(B));
        std::copy(r.data(), r.data() + r.size(), out);
    });
}

} // extern "C"
