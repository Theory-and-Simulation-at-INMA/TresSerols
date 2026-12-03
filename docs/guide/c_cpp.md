# Using the library from C and C++

The C++ library, libtres_serols, is built with CMake. The simplest way to
use it from another CMake project is as a subproject, linking against the
`tres_serols::tres_serols` target:

```cmake
add_subdirectory(path/to/tres_serols)   # or FetchContent
target_link_libraries(my_program PRIVATE tres_serols::tres_serols)
```

## C++

The arrays are passed as {cpp:class}`tres_serols::StridedView`s of your own
memory, never copied. The per-band engine:

```cpp
#include "tres_serols/bands.hpp"

#include <Eigen/Core>
#include <vector>

using namespace tres_serols;

// values (n_bands, Na, Nb, Nc) and gradients (n_bands, Na, Nb, Nc, 3),
// row-major, filled by the caller
std::vector<double> values(n_bands * na * nb * nc);
std::vector<double> gradients(3 * values.size());

const BandGrid grid(
    StridedView<const double, 4>::row_major(values.data(),
                                            {n_bands, na, nb, nc}),
    StridedView<const double, 5>::row_major(gradients.data(),
                                            {n_bands, na, nb, nc, 3}));

const Eigen::VectorXd energies = Eigen::VectorXd::LinSpaced(500, e_min, e_max);
SpectraOptions options;
options.degeneracy = 2.0;

const BandDos d = band_dos(grid, energies, options);     // d.N, d.dos
const BandGreens g = band_greens(grid, energies, options); // g.re_g, g.im_g
const Eigen::VectorXd total_dos = d.total_dos();
```

Results are `Eigen` arrays of shape (n_bands, n_energies).
{cpp:func}`tres_serols::band_velocity_dos` returns, in a
{cpp:struct}`tres_serols::BandVelocityDos`, the velocity-weighted DOS
$\int (\partial E/\partial u_a)(\partial E/\partial u_b)\,\delta(E - E_n)$
in reduced coordinates: one such array per component,
(00, 11, 22, 12, 02, 01) in three dimensions, (00, 11, 01) in two and 00 in
one, and $g$ from the same points. The Cartesian tensor in $\nabla_{\mathbf k} E$ is
$A^T M A / (2\pi)^2$, with the direct lattice vectors as the rows of $A$.

For phonons,
build a {cpp:struct}`tres_serols::PhononGrid` (the bands plus optional
eigenvectors and velocity matrices) and call
{cpp:func}`tres_serols::phonon_dos` with frequencies or
{cpp:func}`tres_serols::phonon_greens` with values of $W$, with a
{cpp:struct}`tres_serols::PhononOptions`; {cpp:func}`tres_serols::phonon_pdos`
and {cpp:func}`tres_serols::phonon_greens_matrix` are the projected paths
(per-mode DOS, supercell Green's matrix), and
{cpp:func}`tres_serols::phonon_delta_weights` returns the per-node weights
they contract (the delta function's quadrature weights at the nodes), and
{cpp:func}`tres_serols::phonon_velocity_dos` the velocity-weighted DOS per
channel (in C, `tsrls_phonon_velocity_dos` and its `_2d` and `_1d`
variants, read with `tsrls_phonon_result_velocity_dos`).

Invalid input throws {cpp:class}`tres_serols::InvalidInput`.

## C

The C interface takes explicit strides, in elements, so Fortran-order
arrays work as well:

```c
#include "tres_serols/tres_serols.h"

#include <stdio.h>

tsrls_band_grid g = {0};
g.n_bands = n_bands;
g.shape[0] = na; g.shape[1] = nb; g.shape[2] = nc;
g.values = values;                     /* row-major (n_bands, na, nb, nc) */
g.values_strides[0] = na * nb * nc;
g.values_strides[1] = nb * nc;
g.values_strides[2] = nc;
g.values_strides[3] = 1;
g.gradients = gradients;               /* row-major (..., 3) */
g.gradients_strides[0] = 3 * na * nb * nc;
g.gradients_strides[1] = 3 * nb * nc;
g.gradients_strides[2] = 3 * nc;
g.gradients_strides[3] = 3;
g.gradients_strides[4] = 1;

tsrls_spectra_options options;
tsrls_spectra_options_default(&options);
options.degeneracy = 2.0;

/* caller-allocated outputs, (n_bands, n_energies) row-major */
if (tsrls_band_dos(&g, energies, n_energies, &options, NULL, N, dos) != TSRLS_OK)
    fprintf(stderr, "tres_serols: %s\n", tsrls_last_error());
```

An options struct (`tsrls_spectra_options`, `tsrls_phonon_options`,
`tsrls_three_phonon_options`) must be filled by its `_default` function
before its fields are changed, as above: the defaults are not zero, so a
struct left uninitialized or zeroed gives other results or is rejected,
and fields added by later versions get their defaults this way. Passing
`NULL` as the options uses the defaults; the C++ and Fortran interfaces
fill them by themselves.

The phonon driver returns an opaque result, read with the accessor of its
path and then released:

```c
tsrls_phonon_result* result = NULL;
if (tsrls_phonon_dos(&phonon_grid, omega, n, NULL, &result) == TSRLS_OK) {
    const int64_t n_channels = tsrls_phonon_result_n_channels(result);
    /* N and dos: n_channels * n each, caller-allocated */
    tsrls_phonon_result_dos(result, N, dos);
    puts(tsrls_phonon_result_summary(result));
    tsrls_phonon_result_free(result);
}
```

See the {doc}`../api/c` for every function and structure.
