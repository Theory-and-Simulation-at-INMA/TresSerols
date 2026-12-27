/** @file
 * C interface of libtres_serols.
 *
 * Arrays are passed as a pointer plus strides in elements (not bytes), one
 * per axis, so row-major (C) and column-major (Fortran) arrays, or slices,
 * are read in place. Every function returns a tsrls_status; on failure,
 * tsrls_last_error() describes the error (per thread, valid until the next
 * call on that thread). */
#ifndef TRES_SEROLS_H
#define TRES_SEROLS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** What every function returns. */
typedef enum
{
    TSRLS_OK = 0,
    /** inconsistent shapes, sizes, values, options */
    TSRLS_INVALID_INPUT = 1,
    /** any other failure of the computation */
    TSRLS_ERROR = 2,
    TSRLS_OUT_OF_MEMORY = 3,
    /** by the progress callback (nonzero return) */
    TSRLS_STOPPED = 4
} tsrls_status;

/** Description of the last error on this thread ("" if none). */
const char* tsrls_last_error(void);

/** The library version, e.g. "1.0.0". */
const char* tsrls_version(void);

/** A band structure on a periodic Na x Nb x Nc grid (see bands.hpp):
 * - `values[b, i, j, k]` = \f$E_b\f$ at node \f$(i/N_a, j/N_b, k/N_c)\f$
 * - `gradients[b, i, j, k, a]` = \f$\partial E_b/\partial u_a\f$ (reduced
 *   coordinates)
 *
 * with element strides values_strides[4] and gradients_strides[5]. */
typedef struct
{
    int64_t n_bands;
    int64_t shape[3];
    const double* values;
    int64_t values_strides[4];
    const double* gradients;
    int64_t gradients_strides[5];
} tsrls_band_grid;

typedef struct
{
    /** default 6 */
    int max_depth;
    /** default 1 */
    double volume_prefactor;
    /** states per band and wave vector, default 1 */
    double degeneracy;
    /** 0: OpenMP's default */
    int num_threads;
} tsrls_spectra_options;

/** Fill `options` with the defaults.
 *
 * An options struct passed to the library must be filled by this first,
 * and then changed only in the fields wanted: the defaults are not zero,
 * and the fields a later version adds get theirs too. Passing NULL as the
 * options uses the defaults. */
void tsrls_spectra_options_default(tsrls_spectra_options* options);

/* The DOS and Green's-function paths, each costing only what it returns
 * (see bands.hpp).
 * The outputs are caller-allocated, n_bands * n_energies each, row-major
 * (band, energy); `mask` is NULL or a row-major (n_bands, Na, Nb, Nc) array
 * of flags selecting the (band, cube) pairs to integrate. `options` may be
 * NULL for the defaults. */

/** The DOS path: per-band \f$N(E)\f$ and \f$g(E)\f$. */
tsrls_status tsrls_band_dos(const tsrls_band_grid* bands,
                            const double* energies, int64_t n_energies,
                            const tsrls_spectra_options* options,
                            const uint8_t* mask, double* N,
                            double* dos);

/** The Green's-function path: per-band \f$\re G(E)\f$ and
 * \f$\im G(E) = -\pi g(E)\f$. */
tsrls_status tsrls_band_greens(const tsrls_band_grid* bands,
                               const double* energies,
                               int64_t n_energies,
                               const tsrls_spectra_options* options,
                               const uint8_t* mask, double* re_g,
                               double* im_g);

/** The delta-function weights of the bands at the nodes (see bands.hpp,
 * BandDeltaWeights): for each energy, the weights such that the integral of
 * a quantity interpolated trilinearly from its node values times
 * \f$\delta(E - E_n)\f$ is their sum with the node values. They are kept in
 * `*out` (release with tsrls_band_weights_free) and read with
 * tsrls_band_weights_count and tsrls_band_weights_get. `options` and `mask`
 * as for tsrls_band_dos. */
typedef struct tsrls_band_weights tsrls_band_weights;
tsrls_status tsrls_band_delta_weights(
    const tsrls_band_grid* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, tsrls_band_weights** out);
void tsrls_band_weights_free(tsrls_band_weights* weights);
/** The number of weights (all energies), or -1 for a null handle. */
int64_t tsrls_band_weights_count(const tsrls_band_weights* weights);
/** The weights, caller-allocated (any may be NULL): start (n_energies + 1;
 * the entries of energy w are start[w] .. start[w + 1] - 1, sorted by band
 * and node), and per entry the band (0-based), the node (the row-major flat
 * index of node (i, j, k)) and the value. */
tsrls_status tsrls_band_weights_get(const tsrls_band_weights* weights,
                                    int64_t* start, int64_t* band,
                                    int64_t* node, double* value);

/* --- one dimension (see bands_1d.hpp) ----------------------------------- */

/** A band structure on a periodic grid of N nodes \f$u = i/N\f$:
 * - `values[b, i]` = \f$E_b\f$ at node i
 * - `gradients[b, i]` = \f$\partial E_b/\partial u\f$ (reduced coordinate)
 *
 * with element strides values_strides[2] and gradients_strides[2]. */
typedef struct
{
    int64_t n_bands;
    int64_t n_nodes;
    const double* values;
    int64_t values_strides[2];
    const double* gradients;
    int64_t gradients_strides[2];
} tsrls_band_grid_1d;

/** The one-dimensional DOS and Green's-function paths, as tsrls_band_dos and
 * tsrls_band_greens: outputs (n_bands, n_energies) row-major; `mask` NULL or a
 * row-major (n_bands, N) array of flags selecting the (band, segment) pairs
 * (segment i joins nodes i and i + 1 mod N). */
tsrls_status tsrls_band_dos_1d(const tsrls_band_grid_1d* bands,
                               const double* energies,
                               int64_t n_energies,
                               const tsrls_spectra_options* options,
                               const uint8_t* mask, double* N,
                               double* dos);
tsrls_status tsrls_band_greens_1d(const tsrls_band_grid_1d* bands,
                                  const double* energies,
                                  int64_t n_energies,
                                  const tsrls_spectra_options* options,
                                  const uint8_t* mask, double* re_g,
                                  double* im_g);

/* --- two dimensions (see bands_2d.hpp) ---------------------------------- */

/** A band structure on a periodic Na x Nb grid, nodes \f$(i/N_a, j/N_b)\f$:
 * - `values[b, i, j]` = \f$E_b\f$ at node (i, j)
 * - `gradients[b, i, j, a]` = \f$\partial E_b/\partial u_a\f$ (reduced
 *   coordinates)
 *
 * with element strides values_strides[3] and gradients_strides[4]. */
typedef struct
{
    int64_t n_bands;
    int64_t shape[2];
    const double* values;
    int64_t values_strides[3];
    const double* gradients;
    int64_t gradients_strides[4];
} tsrls_band_grid_2d;

/** The two-dimensional DOS and Green's-function paths, as tsrls_band_dos and
 * tsrls_band_greens: outputs (n_bands, n_energies) row-major; `mask` NULL or a
 * row-major (n_bands, Na, Nb) array of flags selecting the (band, square)
 * pairs (square (i, j) has node (i, j) as its lowest corner). */
tsrls_status tsrls_band_dos_2d(const tsrls_band_grid_2d* bands,
                               const double* energies,
                               int64_t n_energies,
                               const tsrls_spectra_options* options,
                               const uint8_t* mask, double* N,
                               double* dos);
tsrls_status tsrls_band_greens_2d(const tsrls_band_grid_2d* bands,
                                  const double* energies,
                                  int64_t n_energies,
                                  const tsrls_spectra_options* options,
                                  const uint8_t* mask, double* re_g,
                                  double* im_g);
/** The two-dimensional delta-function weights, as tsrls_band_delta_weights
 * (node: the row-major flat index i Nb + j of node (i, j)); `mask` as for
 * tsrls_band_dos_2d. */
tsrls_status tsrls_band_delta_weights_2d(
    const tsrls_band_grid_2d* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, tsrls_band_weights** out);

/* --- velocity-weighted DOS (see bands.hpp, BandVelocityDos) ------------- */

/** The tensor \f$M_{ab}(E) = \int (\partial E_n/\partial u_a)(\partial
 * E_n/\partial u_b) \delta(E - E_n) d^d u\f$ per band, in reduced
 * coordinates, from the gradient of each band's own patch at the quadrature
 * points of the delta function. `tensor` is (n_bands, n_components,
 * n_energies) row-major, the components being (00, 11, 22, 12, 02, 01) in
 * three dimensions, (00, 11, 01) in two and (00) in one; `dos`, (n_bands,
 * n_energies), is \f$g(E)\f$ from the same points. With the direct lattice
 * vectors as the rows of A, the Cartesian tensor in \f$\mathbf k = 2\pi
 * \mathbf q\f$ is \f$A^T M A / (2\pi)^2\f$. `options` and `mask` as for the
 * DOS path of the same dimension. */
tsrls_status tsrls_band_velocity_dos(
    const tsrls_band_grid* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, double* tensor, double* dos);
tsrls_status tsrls_band_velocity_dos_2d(
    const tsrls_band_grid_2d* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, double* tensor, double* dos);
tsrls_status tsrls_band_velocity_dos_1d(
    const tsrls_band_grid_1d* bands, const double* energies,
    int64_t n_energies, const tsrls_spectra_options* options,
    const uint8_t* mask, double* tensor, double* dos);

/* --- phonons (see phonons.hpp) ------------------------------------------ */

/** The phonon bands: \f$W = \omega^2\f$ and its gradients as `bands` (sorted
 * by value at each node), plus optionally
 * - `eigenvectors[i, j, k, r, n]` (Na, Nb, Nc, n_bands, n_bands)
 * - `velocities[i, j, k, a, m, n]` (Na, Nb, Nc, 3, n_bands, n_bands)
 *
 * (NULL if absent), complex numbers as interleaved (real, imaginary) pairs
 * -- the layout of C99 double complex, Fortran complex(c_double_complex)
 * and std::complex<double> -- with strides in complex elements. `offset`
 * is the reduced position of node (0, 0, 0). */
typedef struct
{
    tsrls_band_grid bands;
    const double* eigenvectors;
    int64_t eigenvectors_strides[5];
    const double* velocities;
    int64_t velocities_strides[6];
    double offset[3];
} tsrls_phonon_grid;

/** The progress of a projected path (tsrls_phonon_pdos,
 * tsrls_phonon_greens_matrix, tsrls_phonon_delta_weights, and their _1d and
 * _2d forms); see phonons.hpp, PhononProgress. */
typedef struct
{
    /** "setup"; per chunk of energies "Gamma model" and "cubes" (three
     * dimensions) or "weights" and "contraction" (one and two); "done" */
    const char* stage;
    /** the chunk of energies, 0-based */
    int64_t chunk;
    /** 0 during the setup */
    int64_t n_chunks;
    /** the energies of the chunks finished */
    int64_t energies_done;
    int64_t n_energies;
    /** of the work (an estimate): cubes, or energies in one and two
     * dimensions */
    double fraction;
    /** seconds since the call started */
    double elapsed;
} tsrls_phonon_progress;

/** Called with the progress and the options' progress_data; a nonzero
 * return stops the computation (status TSRLS_STOPPED). */
typedef int (*tsrls_progress_callback)(
    const tsrls_phonon_progress* progress, void* user_data);

/** A progress callback that prints a line to stderr per call (stage,
 * chunk, percentage done, elapsed time and an estimate of the time left);
 * returns 0. */
int tsrls_progress_stderr(const tsrls_phonon_progress* progress,
                          void* user_data);

typedef struct
{
    /** octant subdivision depth of the per-band cubes, default 6 */
    int max_depth;
    /** octant subdivision depth of the pairs' cubes, default 1 */
    int pair_max_depth;
    /** octant subdivision depth of the acoustic block's cubes, default 2 */
    int acoustic_max_depth;
    /** contact detection: a node is flagged when its estimated distance to
     * a contact is less than alpha cells, default 1 */
    double alpha;
    /** contact detection: a cluster of flagged nodes spanning more than
     * max_point_span nodes along an axis is an extended contact, otherwise
     * a point contact; default 5 */
    int64_t max_point_span;
    /** three dimensions only: nonzero (default 1): a cube needing two
     * pairs that share a band keeps the one with the smaller gap at its
     * corners; zero: it integrates the three bands on their own */
    int resolve_conflicts;
    /** default 0.5 */
    double min_overlap;
    double volume_prefactor;
    int num_threads;
    /** 2 or 4, default 4 */
    int fd_order;
    /** pairs (lo, lo + 1) allowed the pair treatment: n_allowed_pairs lows;
     * n_allowed_pairs < 0 (default) means any pair */
    const int64_t* allowed_pairs;
    int64_t n_allowed_pairs;
    /** the acoustic treatment at \f$\Gamma\f$: patches up to this many cubes
     * from \f$\Gamma\f$ (\f$< 2\f$: the model's box only); negative
     * (default): off */
    int gamma_acoustic_radius;
    /** projected paths: memory for the per-node weights held at once (the
     * energies are processed in chunks), default 512 */
    double projected_memory_mb;
    /** one and two dimensions only: the n_flexural_bands flexural acoustic
     * bands (0-based), whose model at \f$\Gamma\f$ has no \f$q^2\f$ term;
     * default none */
    const int64_t* flexural_bands;
    int64_t n_flexural_bands;
    /** one and two dimensions only, instead of flexural_bands: this many
     * acoustic bands are flexural, those growing fastest next to
     * \f$\Gamma\f$; default 0 */
    int n_flexural;
    /** projected paths (one, two and three dimensions): called at the start of each
     * stage of each chunk of energies and, within a stage, at most every
     * progress_interval seconds (default 10), always on the calling thread;
     * default NULL (none) */
    tsrls_progress_callback progress;
    void* progress_data;
    double progress_interval;
    /** projected paths (one, two and three dimensions): nonzero: at a node
     * where bands are degenerate, the weights of the bands integrated one
     * by one are replaced by their mean over the band's group, which
     * makes the results independent of the eigensolver's basis there;
     * default 1 (on). A group: consecutive bands whose W differ by at
     * most degenerate_tolerance (default 1e-8) times the largest |W| on
     * the grid */
    int average_degenerate;
    double degenerate_tolerance;
    /** nonzero: bands non-analytic at \f$\Gamma\f$ (polar crystals): within
     * two steps of \f$\Gamma\f$, every band but the acoustic ones (zero at
     * \f$\Gamma\f$) is taken as its direction-dependent part plus patches
     * of the remainder (see PhononOptions); needs \f$\Gamma\f$ as a node
     * and at least 7 nodes along each axis; default 0 (off) */
    int nonanalytic_at_gamma;
} tsrls_phonon_options;

/** Fill `options` with the defaults, as tsrls_spectra_options_default. */
void tsrls_phonon_options_default(tsrls_phonon_options* options);

/** The result of a path: channels (a band alone, a pair, or the acoustic
 * bands) and the path's values. Release with tsrls_phonon_result_free. */
typedef struct tsrls_phonon_result tsrls_phonon_result;

/** The DOS path at n frequencies \f$\omega\f$ (\f$W = \omega^2\f$; negative
 * \f$\omega\f$ for imaginary modes, \f$W = -\omega^2\f$): \f$N(\omega)\f$ and
 * \f$g(\omega)\f$ per channel.
 * `options` may be NULL for the defaults. On success *out owns a new
 * result. */
tsrls_status tsrls_phonon_dos(const tsrls_phonon_grid* grid,
                              const double* omega, int64_t n,
                              const tsrls_phonon_options* options,
                              tsrls_phonon_result** out);
/** The velocity-weighted DOS at n frequencies \f$\omega\f$, per channel:
 * the six components (00, 11, 22, 12, 02, 01) of \f$\sum_\lambda \int
 * (\partial\omega_\lambda/\partial u_a) (\partial\omega_\lambda/
 * \partial u_b) \delta(\omega - \omega_\lambda) d^3u\f$ in reduced
 * coordinates, and \f$g(\omega)\f$ from the same points (see
 * tres_serols::PhononVelocityDos); read with
 * tsrls_phonon_result_velocity_dos (and tsrls_phonon_velocity_dos_1d,
 * _2d for wires and layers). The Cartesian
 * tensor in \f$\nabla_{\mathbf k} \omega\f$ is \f$A^T M A / (2\pi)^2\f$,
 * with the direct lattice vectors as the rows of \f$A\f$. */
tsrls_status tsrls_phonon_velocity_dos(
    const tsrls_phonon_grid* grid, const double* omega, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out);
/** The Green's-function path at n values of \f$W\f$: \f$\re G(W)\f$ and
 * \f$\im G(W)\f$ per channel;
 * `options` and `out` as for tsrls_phonon_dos. */
tsrls_status tsrls_phonon_greens(const tsrls_phonon_grid* grid,
                                 const double* W, int64_t n,
                                 const tsrls_phonon_options* options,
                                 tsrls_phonon_result** out);
/** The projected DOS path at n frequencies \f$\omega\f$: per mode (a row of
 * the eigenvectors) the DOS weighted by \f$\lvert U_{an} \rvert^2\f$ (see
 * phonons.hpp, PhononPdos); needs the eigenvectors. `options` and
 * `out` as for tsrls_phonon_dos. */
tsrls_status tsrls_phonon_pdos(const tsrls_phonon_grid* grid,
                               const double* omega, int64_t n,
                               const tsrls_phonon_options* options,
                               tsrls_phonon_result** out);
/** The supercell Green's matrix path at n values of \f$W\f$: for a supercell
 * of supercell[0] x supercell[1] x supercell[2] unit cells, the Hermitian
 * \f$\Gamma^{PV}\f$ and \f$\Gamma^\delta\f$ of \f$G = (W - D)^{-1} =
 * \Gamma^{PV} - i \pi \Gamma^\delta\f$ (see phonons.hpp,
 * PhononGreensMatrix); needs the eigenvectors. `options` and `out`
 * as for tsrls_phonon_dos. */
tsrls_status tsrls_phonon_greens_matrix(
    const tsrls_phonon_grid* grid, const double* W, int64_t n,
    const int* supercell, const tsrls_phonon_options* options,
    tsrls_phonon_result** out);
/** The delta-function weights path at n values of \f$W\f$ (see phonons.hpp,
 * PhononDeltaWeights): the one-cell \f$\Gamma^{PV}\f$ and
 * \f$\Gamma^\delta\f$ (read with tsrls_phonon_result_greens_matrix, dim =
 * n_bands) and the sparse quadrature weights of \f$\delta(W - D)\f$ at the
 * nodes (tsrls_phonon_result_delta_weights); needs the eigenvectors.
 * `options` and `out` as for tsrls_phonon_dos. */
tsrls_status tsrls_phonon_delta_weights(
    const tsrls_phonon_grid* grid, const double* W, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out);

/* --- three-phonon processes (see three_phonon.hpp) ---------------------- */

typedef struct
{
    /** default 6 */
    int max_depth;
    /** radial panels around a cone, default 10 */
    int cone_panels;
    /** default 1 */
    double volume_prefactor;
    /** 0: OpenMP's default */
    int num_threads;
    /** two dimensions only: the flexural acoustic bands, default 0 */
    int n_flexural;
    /** two dimensions only, tsrls_three_phonon_weights_2d: the acoustic
     * model's window around \f$\Gamma\f$, default 2 */
    int gamma_acoustic_radius;
    /** nonzero: as nonanalytic_at_gamma in tsrls_phonon_options, for the
     * composite bands near the nodes where a band outside the acoustic
     * block has \f$\Gamma\f$ as its argument; default 0 (off) */
    int nonanalytic_at_gamma;
    /** three dimensions only: 0: no model of the acoustic block, every
     * cube through the per-band patches; default 1 */
    int acoustic_block;
} tsrls_three_phonon_options;

/** Fill `options` with the defaults, as tsrls_spectra_options_default. */
void tsrls_three_phonon_options_default(
    tsrls_three_phonon_options* options);

/** The delta-function weights of the three-phonon processes of the incoming
 * node q (grid indices i, j, k) with sign +1 (absorption) or -1 (emission),
 * at n frequencies \f$\omega\f$ (see three_phonon.hpp,
 * ThreePhononWeights); the grid needs the eigenvectors and the velocity
 * matrices. `options` may be NULL for the defaults. On success *out owns a
 * new result: read it with tsrls_three_phonon_result_count,
 * tsrls_three_phonon_result_get and tsrls_three_phonon_result_stats, and
 * release it with tsrls_three_phonon_result_free. */
typedef struct tsrls_three_phonon_result tsrls_three_phonon_result;
tsrls_status tsrls_three_phonon_weights(
    const tsrls_phonon_grid* grid, const int64_t* q, int sign,
    const double* omega, int64_t n,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_result** out);
void tsrls_three_phonon_result_free(tsrls_three_phonon_result* result);
/** The number of weights (all frequencies), or -1 for a null handle. */
int64_t tsrls_three_phonon_result_count(
    const tsrls_three_phonon_result* result);
/** The weights, caller-allocated (any may be NULL): start (n + 1; the
 * entries of frequency w are start[w] .. start[w + 1] - 1, sorted by second
 * band, third band and node), and per entry the bands of the second and
 * third phonons (0-based), the node of the second phonon (the row-major
 * flat index of node (i, j, k)) and the value. */
tsrls_status tsrls_three_phonon_result_get(
    const tsrls_three_phonon_result* result, int64_t* start,
    int64_t* second, int64_t* third, int64_t* node, double* value);
/** The cells around the cones (built, and integrated) and the relative RMS
 * misfit of the acoustic block's model; any may be NULL. */
tsrls_status tsrls_three_phonon_result_stats(
    const tsrls_three_phonon_result* result, int64_t* n_cone_cells,
    int64_t* n_cone_cells_integrated, double* model_residual);

/** The grid prepared once for many queries (see three_phonon.hpp,
 * ThreePhononIntegrator): built from `grid` (W, gradients and eigenvectors;
 * its velocities are not read) and `acoustic_velocities[i, j, k, a, m, n]`
 * (5, 5, 5, 3, 3, 3; complex, interleaved, strides in complex elements):
 * the acoustic block of \f$U^\dagger (\partial D/\partial u_a) U\f$ at the
 * node \f$\Gamma\f$ + (i - 2, j - 2, k - 2), in the basis of the
 * eigenvectors in `grid`. The grid's arrays are not needed afterward.
 * `options` may be NULL for the defaults. Release with
 * tsrls_three_phonon_integrator_free. */
typedef struct tsrls_three_phonon_integrator
    tsrls_three_phonon_integrator;
tsrls_status tsrls_three_phonon_integrator_create(
    const tsrls_phonon_grid* grid, const double* acoustic_velocities,
    const int64_t* acoustic_velocities_strides,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_integrator** out);
void tsrls_three_phonon_integrator_free(
    tsrls_three_phonon_integrator* integrator);
/** The weights of the incoming node q with the sign at n frequencies, as
 * tsrls_three_phonon_weights. */
tsrls_status tsrls_three_phonon_integrator_weights(
    const tsrls_three_phonon_integrator* integrator, const int64_t* q,
    int sign, const double* omega, int64_t n,
    tsrls_three_phonon_result** out);
/** The phonon bands on a one-dimensional grid (see phonons_1d.hpp):
 * \f$W = \omega^2\f$ and \f$dW/du\f$ as `bands`, optionally the eigenvectors
 * `[i, r, n]` (N, n_bands, n_bands; complex, interleaved, strides in
 * complex elements; NULL if absent), and the reduced position of node 0. */
typedef struct
{
    tsrls_band_grid_1d bands;
    const double* eigenvectors;
    int64_t eigenvectors_strides[3];
    double offset;
} tsrls_phonon_grid_1d;

/** The one-dimensional DOS path (at n frequencies) and Green's-function
 * path (at n values of \f$W\f$): per band (channel c is band c), read with
 * tsrls_phonon_result_dos or tsrls_phonon_result_greens. Of the options, only
 * volume_prefactor, num_threads, gamma_acoustic_radius (the acoustic
 * model's window at \f$\Gamma\f$, in segments; negative: no model) and
 * flexural_bands or n_flexural (which need the model) apply (see
 * phonons_1d.hpp). On success *out owns a new result. */
tsrls_status tsrls_phonon_dos_1d(const tsrls_phonon_grid_1d* grid,
                                 const double* omega, int64_t n,
                                 const tsrls_phonon_options* options,
                                 tsrls_phonon_result** out);
/** The one-dimensional velocity-weighted DOS (one component), read with
 * tsrls_phonon_result_velocity_dos. */
tsrls_status tsrls_phonon_velocity_dos_1d(
    const tsrls_phonon_grid_1d* grid, const double* omega, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out);
tsrls_status tsrls_phonon_greens_1d(const tsrls_phonon_grid_1d* grid,
                                    const double* W, int64_t n,
                                    const tsrls_phonon_options* options,
                                    tsrls_phonon_result** out);

/** The phonon bands on a two-dimensional grid (see phonons_2d.hpp):
 * \f$W = \omega^2\f$ and its gradients as `bands`, optionally the
 * eigenvectors `[i, j, r, n]` (Na, Nb, n_bands, n_bands) and \f$U^\dagger
 * (\partial D/\partial u_a) U\f$ `[i, j, a, r, n]` (Na, Nb, 2, n_bands,
 * n_bands) (complex, interleaved, strides in complex elements; NULL if
 * absent), and the reduced coordinates of node (0, 0). */
typedef struct
{
    tsrls_band_grid_2d bands;
    const double* eigenvectors;
    int64_t eigenvectors_strides[4];
    const double* velocities;
    int64_t velocities_strides[5];
    double offset[2];
    /** optionally the horizontal mirror's representation on the modes
     * `[r, c]` (n_bands, n_bands), real: the bands are then sorted within
     * its even and odd sectors (see PhononGrid2D); NULL if absent */
    const double* mirror;
    int64_t mirror_strides[2];
} tsrls_phonon_grid_2d;

/** The two-dimensional DOS path (at n frequencies) and Green's-function
 * path (at n values of \f$W\f$), per channel as in three dimensions (each band where
 * it is integrated alone, the acoustic bands in their joint model's window
 * at \f$\Gamma\f$, a pair of bands that touch in its block's squares; the
 * rows are partial and add up to the totals; see
 * tsrls_phonon_result_channel). Of the options, only max_depth,
 * volume_prefactor, num_threads, gamma_acoustic_radius (the acoustic
 * model's window at \f$\Gamma\f$, in squares; negative: no model),
 * flexural_bands and n_flexural (which need the model), and, for the
 * touching pairs (with the eigenvectors), alpha, min_overlap, fd_order and
 * allowed_pairs apply. */
tsrls_status tsrls_phonon_dos_2d(const tsrls_phonon_grid_2d* grid,
                                 const double* omega, int64_t n,
                                 const tsrls_phonon_options* options,
                                 tsrls_phonon_result** out);
/** The two-dimensional velocity-weighted DOS (components 00, 11, 01), read
 * with tsrls_phonon_result_velocity_dos. */
tsrls_status tsrls_phonon_velocity_dos_2d(
    const tsrls_phonon_grid_2d* grid, const double* omega, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out);
tsrls_status tsrls_phonon_greens_2d(const tsrls_phonon_grid_2d* grid,
                                    const double* W, int64_t n,
                                    const tsrls_phonon_options* options,
                                    tsrls_phonon_result** out);

/** The projected paths in one and two dimensions (see phonons_1d.hpp and
 * phonons_2d.hpp), read as their three-dimensional counterparts' with
 * tsrls_phonon_result_pdos, tsrls_phonon_result_greens_matrix and
 * tsrls_phonon_result_delta_weights (the node: its index, i in one
 * dimension, i Nb + j in two); they need the eigenvectors. The options
 * of the DOS and Green's-function paths apply, and projected_memory_mb,
 * average_degenerate, degenerate_tolerance and the progress callback.
 * The supercell has `supercell` cells in one dimension, supercell[0] x supercell[1] in
 * two. */
tsrls_status tsrls_phonon_pdos_1d(const tsrls_phonon_grid_1d* grid,
                                  const double* omega, int64_t n,
                                  const tsrls_phonon_options* options,
                                  tsrls_phonon_result** out);
tsrls_status tsrls_phonon_greens_matrix_1d(
    const tsrls_phonon_grid_1d* grid, const double* W, int64_t n,
    int supercell, const tsrls_phonon_options* options,
    tsrls_phonon_result** out);
tsrls_status tsrls_phonon_delta_weights_1d(
    const tsrls_phonon_grid_1d* grid, const double* W, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out);
tsrls_status tsrls_phonon_pdos_2d(const tsrls_phonon_grid_2d* grid,
                                  const double* omega, int64_t n,
                                  const tsrls_phonon_options* options,
                                  tsrls_phonon_result** out);
tsrls_status tsrls_phonon_greens_matrix_2d(
    const tsrls_phonon_grid_2d* grid, const double* W, int64_t n,
    const int* supercell, const tsrls_phonon_options* options,
    tsrls_phonon_result** out);
tsrls_status tsrls_phonon_delta_weights_2d(
    const tsrls_phonon_grid_2d* grid, const double* W, int64_t n,
    const tsrls_phonon_options* options, tsrls_phonon_result** out);

/** The three-phonon weights in two dimensions (see three_phonon.hpp,
 * ThreePhononIntegrator2D), as tsrls_three_phonon_weights on a layer's
 * grid: q = (i, j), node the flat index i Nb + j; with the grid's mirror,
 * the composite bands built from the bands sorted within its sectors (the
 * weights still in the grid's band numbering). The one-shot function needs
 * the eigenvectors and the velocity matrices; the integrator, the
 * eigenvectors (its grid's velocities are not read) and
 * `acoustic_velocities[i, j, a, m, n]`, shape (2r + 1, 2r + 1, 2, 3, 3)
 * with r >= 1 (complex, interleaved, strides in complex elements; `box` =
 * 2r + 1): the block of the three lowest bands of \f$U^\dagger (\partial
 * D/\partial u_a) U\f$ at the node \f$\Gamma\f$ + (i - r, j - r), in the
 * basis of the grid's eigenvectors. Read the results with the
 * tsrls_three_phonon_result_* functions. */
tsrls_status tsrls_three_phonon_weights_2d(
    const tsrls_phonon_grid_2d* grid, const int64_t* q, int sign,
    const double* omega, int64_t n,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_result** out);
typedef struct tsrls_three_phonon_integrator_2d
    tsrls_three_phonon_integrator_2d;
tsrls_status tsrls_three_phonon_integrator_2d_create(
    const tsrls_phonon_grid_2d* grid, const double* acoustic_velocities,
    int64_t box, const int64_t* acoustic_velocities_strides,
    const tsrls_three_phonon_options* options,
    tsrls_three_phonon_integrator_2d** out);
void tsrls_three_phonon_integrator_2d_free(
    tsrls_three_phonon_integrator_2d* integrator);
tsrls_status tsrls_three_phonon_integrator_2d_weights(
    const tsrls_three_phonon_integrator_2d* integrator,
    const int64_t* q, int sign, const double* omega, int64_t n,
    tsrls_three_phonon_result** out);

void tsrls_phonon_result_free(tsrls_phonon_result* result);

/** The number of channels, or -1 for a null result. */
int64_t tsrls_phonon_result_n_channels(
    const tsrls_phonon_result* result);
/** The bands of channel c (at most 3) into bands[]; returns their number, or
 * -1 if c is out of range. */
int64_t tsrls_phonon_result_channel(const tsrls_phonon_result* result,
                                    int64_t c, int64_t* bands);
/** The values per channel: caller-allocated, n_channels * n each, row-major
 * (channel, point); either may be NULL. TSRLS_INVALID_INPUT if the result
 * comes from another path. */
tsrls_status tsrls_phonon_result_dos(const tsrls_phonon_result* result,
                                     double* N, double* dos);
tsrls_status tsrls_phonon_result_greens(
    const tsrls_phonon_result* result, double* re_g, double* im_g);
/** The velocity-weighted DOS: caller-allocated, tensor n_channels * n_c * n
 * row-major (channel, component, point; n_c = 6, 3 or 1 in three, two or
 * one dimensions), dos n_channels * n (channel,
 * point); either may be NULL. TSRLS_INVALID_INPUT if the result comes from
 * another path. */
tsrls_status tsrls_phonon_result_velocity_dos(
    const tsrls_phonon_result* result, double* tensor, double* dos);
/** The projected DOS: caller-allocated, n_modes * n, row-major (mode,
 * point). TSRLS_INVALID_INPUT if the result comes from another path. */
tsrls_status tsrls_phonon_result_pdos(const tsrls_phonon_result* result,
                                      double* pdos);
/** The supercell matrices' dimension (n_modes times the number of cells;
 * n_modes for tsrls_phonon_delta_weights), or -1 if the result comes from
 * another path. */
int64_t tsrls_phonon_result_matrix_dim(
    const tsrls_phonon_result* result);
/** \f$\Gamma^{PV}\f$ and \f$\Gamma^\delta\f$: caller-allocated, n * dim *
 * dim complex numbers each (interleaved real, imaginary), row-major (point,
 * row, column); either may be NULL. TSRLS_INVALID_INPUT if the result comes
 * from another path. */
tsrls_status tsrls_phonon_result_greens_matrix(
    const tsrls_phonon_result* result, double* pv, double* delta);
/** The number of nonzero delta-function weights (all energies), or -1 if
 * the result comes from another path. */
int64_t tsrls_phonon_result_n_delta_weights(
    const tsrls_phonon_result* result);
/** The delta-function weights, caller-allocated (any may be NULL): start
 * (n + 1; the entries of energy w are start[w] .. start[w + 1] - 1), and
 * per entry the node (the row-major flat index of node (i, j, k)), its row
 * and column bands (0-based) and the value (complex, interleaved real,
 * imaginary). TSRLS_INVALID_INPUT if the result comes from another path. */
tsrls_status tsrls_phonon_result_delta_weights(
    const tsrls_phonon_result* result, int64_t* start, int64_t* node,
    int64_t* row, int64_t* col, double* value);
/** The diagnosis, the plan and any warnings (valid
 * while the result lives). */
const char* tsrls_phonon_result_summary(
    const tsrls_phonon_result* result);

/* Subperiodic systems and sections of a zone (see subperiodic.hpp):
 * Cartesian derivatives to reduced ones, and the nodes of a section. `b`
 * holds the d (1 to 3) periodic reciprocal vectors as rows, (d, 3), in the
 * units of the wave vector of the derivatives. */

/** dW/du_a = 2 |omega| v . b_a at n points: omega (n), v (n, 3) Cartesian
 * group velocities, out (n, d). */
tsrls_status tsrls_reduced_gradients(int64_t n, const double* omega,
                                     const double* v, int d,
                                     const double* b, double* out);
/** U^H (dD/du_a) U = sum_c b_ac U^H (dD/dq_c) U at n points: cartesian (n,
 * 3, n_bands, n_bands), out (n, d, n_bands, n_bands), both complex
 * (interleaved real, imaginary). */
tsrls_status tsrls_reduced_velocity_matrices(int64_t n, int64_t n_bands,
                                             const double* cartesian,
                                             int d, const double* b,
                                             double* out);
/** The nodes of a section, q0 + sum_a (i_a / n_a) G_a in the crystal's
 * reduced coordinates: q0 (3), G (d, 3) linearly independent integer
 * vectors, shape (d); points (n_1 ... n_d, 3), row-major in (i_1, ...,
 * i_d). */
tsrls_status tsrls_zone_section(const double* q0, int d, const int* G,
                                const int64_t* shape, double* points);
/** The section's Cartesian reciprocal vectors G_a B, (d, 3), from the
 * crystal's reciprocal vectors B (3, 3) as rows. */
tsrls_status tsrls_section_vectors(int d, const int* G, const double* B,
                                   double* out);

#ifdef __cplusplus
}
#endif

#endif /* TRES_SEROLS_H */
