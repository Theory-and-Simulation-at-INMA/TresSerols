# Using the library from Fortran

The Fortran interface is a layer over the {doc}`C interface <../api/c>`,
written in Fortran 2018 with `iso_c_binding`. It has two modules:

- **`tres_serols`**, for most programs: Fortran arrays in their natural
  order, read in place; options as derived types with defaults; results
  as derived types with allocatable components; errors through optional
  `stat` and `errmsg` arguments.
- **`tres_serols_c`**, the C interface itself: the C structures as
  `bind(C)` derived types, the functions as `bind(C)` interfaces, the
  opaque handles as `type(c_ptr)`.

## Building

```bash
cmake -S . -B build/cpp -G Ninja -DTRES_SEROLS_BUILD_FORTRAN=ON
ninja -C build/cpp && ctest --test-dir build/cpp -R Fortran
```

This needs a Fortran 2018 compiler; with gfortran, version 13 or later.
The build makes `libtres_serols_fortran`, with the module files in
`build/cpp/fortran/modules`, and the example program
`tres_serols_tight_binding` (`examples/fortran/tight_binding.f90`).

Module files are specific to a compiler (and often to its version), so
compile your program with the same Fortran compiler as the library. With
OpenMP, use the same compiler family for the C++ library too (e.g. GCC's
`g++` with `gfortran`), so that both use the same OpenMP runtime. From
another CMake project, link against the `tres_serols::fortran` target,
which carries the module directory:

```cmake
add_subdirectory(path/to/tres_serols)   # with TRES_SEROLS_BUILD_FORTRAN=ON
target_link_libraries(my_program PRIVATE tres_serols::fortran)
```

or, with TresSerols installed (see {doc}`installation`), from a project
that needs no C++ compiler of its own:

```cmake
find_package(tres_serols CONFIG REQUIRED COMPONENTS fortran)
target_link_libraries(my_program PRIVATE tres_serols::fortran)
```

The installed modules are in `include/tres_serols/fortran` under the
prefix; `tres_serols_Fortran_COMPILER` names the compiler that built them.

## Arrays

Arrays are taken in their natural Fortran order and read in place,
never copied (a non-contiguous section is first copied by the compiler,
as for any `contiguous` argument). For a grid of `Na x Nb x Nc` nodes,
node `(i, j, k)` at reduced coordinates `((i-1)/Na, (j-1)/Nb, (k-1)/Nc)`
(plus the phonons' `offset`):

| Argument | Shape | Contents |
|---|---|---|
| `values` | `(Na, Nb, Nc, n_bands)` | $E_b$ (for phonons $W = \omega^2$), sorted by value at each node |
| `gradients` | `(3, Na, Nb, Nc, n_bands)` | $\partial E_b / \partial u_a$, reduced coordinates |
| `eigenvectors` | `(n, n, Na, Nb, Nc)` | column `(:, b, i, j, k)`: band $b$'s eigenvector, in a gauge periodic in reduced coordinates |
| `velocities` | `(n, n, 3, Na, Nb, Nc)` | $U^\dagger (\partial D/\partial u_a) U$ at each node |

with `n = n_bands`, complex arrays `complex(c_double_complex)` and real
ones `real(c_double)` (the same kind as `real64` with gfortran).

Results are arrays with the energy first, `(n_energies, n_bands)` or
`(n_energies, n_channels)`, so that each spectrum is contiguous. Bands,
channels and modes are numbered from 1.

## Bands

```fortran
use tres_serols

real(c_double), allocatable :: n(:, :), dos(:, :), re_g(:, :), im_g(:, :)
type(spectra_options_t) :: options

options%degeneracy = 2  ! spin
call band_dos(values, gradients, energies, n, dos, options)      ! N(E), g(E)
call band_greens(values, gradients, energies, re_g, im_g, options) ! Re G, Im G
```

`spectra_options_t` has the C library's defaults (`max_depth = 6`,
`volume_prefactor = 1`, `degeneracy = 1`, `num_threads = 0`, which is
OpenMP's default). An optional logical `mask(Na, Nb, Nc, n_bands)`
selects the (cube, band) pairs integrated, cube `(i, j, k)` being the one
whose lowest corner is node `(i, j, k)`. See
`examples/fortran/tight_binding.f90` for a complete program.

`band_velocity_dos(values, gradients, energies, tensor, dos, options,
mask)` returns the velocity-weighted DOS in reduced coordinates,
`tensor(3, 3, n_E, n_bands)` $= \int (\partial E/\partial u_a)(\partial
E/\partial u_b)\,\delta(E - E_n)$, and $g$ from the same points,
`dos(n_E, n_bands)`; the Cartesian tensor is $A^T M A / (2\pi)^2$, with the
direct lattice vectors as the rows of $A$.

`band_dos`, `band_greens` and `band_velocity_dos` are generic: with `values(Na, Nb, n_bands)`
and `gradients(2, Na, Nb, n_bands)` (and `mask(Na, Nb, n_bands)`) they
integrate a two-dimensional grid, and with `values(N, n_bands)` and
`gradients(N, n_bands)` (and `mask(N, n_bands)`) a one-dimensional one
(see {doc}`low_dimensional`).

## Phonons

The four paths take the grid's arrays, the energies and a result:

```fortran
type(phonon_options_t) :: options
type(crystal_symmetry_t) :: symmetry
type(phonon_dos_result_t) :: d
type(phonon_greens_result_t) :: g

call symmetry%init(lattice, positions, numbers)  ! lattice(:, i): i-th vector
options%gamma_acoustic_radius = 2

call phonon_dos(W, grad_W, omega, d, eigenvectors=U, velocities=V, &
                options=options, symmetry=symmetry)
call phonon_greens(W, grad_W, W_query, g, eigenvectors=U, velocities=V, &
                  options=options, symmetry=symmetry)
print "(a)", d%summary
total_dos = d%total_dos()           ! or sum(d%dos, dim=2)
```

| Path | Result | Values |
|---|---|---|
| `phonon_dos(..., omega, result, ...)` | `phonon_dos_result_t` | `n`, `dos`: `(n_omega, n_channels)` |
| `phonon_greens(..., W, result, ...)` | `phonon_greens_result_t` | `re_g`, `im_g`: `(n_W, n_channels)` |
| `phonon_pdos(..., omega, result, ...)` | `phonon_pdos_result_t` | `pdos`: `(n_omega, n_modes)` |
| `phonon_greens_matrix(..., W, supercell, result, ...)` | `phonon_greens_matrix_result_t` | `gamma_pv`, `gamma_delta`: `(dim, dim, n_W)` complex |
| `phonon_delta_weights(..., W, result, ...)` | `phonon_delta_weights_result_t` | `gamma_pv`, `gamma_delta`: `(n, n, n_W)`; the node weights `first`, `nodes(3, :)`, `bands(2, :)`, `weights(:)` |
| `phonon_velocity_dos(..., omega, result, ...)` | `phonon_velocity_dos_result_t` | `tensor`: `(3, 3, n_omega, n_channels)` (reduced coordinates; `(2, 2, ...)` and `(1, 1, ...)` for layers and wires), `dos`: `(n_omega, n_channels)` |
| `three_phonon_weights(..., q, sign, omega, result, ...)` | `three_phonon_weights_result_t` | the node weights of three-phonon processes: `first`, `nodes(3, :)` (the second phonon's), `bands(2, :)` (second, third), `weights(:)` |

Every result also has `channels(:)` (each with `bands(:)`: a band alone,
a touching pair, or the acoustic bands at $\Gamma$) and the `summary`
(the diagnosis, the plan, the symmetry contacts and any warnings).
The node weights of `phonon_delta_weights` are the quadrature weights of
$\delta(W - D)$ (see {doc}`phonons`): the entries of energy `w` are
`first(w):first(w + 1) - 1`, entry `e` being element
`(bands(1, e), bands(2, e))` of the band-space matrix at node
`nodes(:, e)`, in the basis of that node's eigenvectors.
`three_phonon_weights(values, gradients, eigenvectors, velocities, q,
sign, omega, result, offset, options, stat, errmsg)` takes the incoming
node `q = [i, j, k]` (1-based), `sign` +1 (absorption) or -1 (emission)
and `three_phonon_options_t` (`max_depth`, `cone_panels`,
`volume_prefactor`, `num_threads`); its weights integrate any quantity
interpolated trilinearly between the nodes times
$\delta(\omega - \omega_k(\mathbf q + s\mathbf q') + s\,\omega_j(\mathbf
q'))$ (see {doc}`phonons`). For many queries, `three_phonon_integrator_t`
prepares the grid once: `call integrator%init(values, gradients,
eigenvectors, acoustic_velocities, offset, options, stat, errmsg)`, with
`acoustic_velocities(3, 3, 3, 5, 5, 5)` the acoustic block `(m, n, a)` of
$U^\dagger (\partial D/\partial u_a) U$ at the node $\Gamma + (i - 3, j -
3, k - 3)$, in the basis of `eigenvectors`; then `call
integrator%weights(q, sign, omega, result, stat, errmsg)` per query, and
`integrator%free()` (also on finalization). Like `crystal_symmetry_t`, it
cannot be copied once set. Both are generic over two-dimensional grids
(layers; see {doc}`low_dimensional`): `values(Na, Nb, n)`,
`eigenvectors(n, n, Na, Nb)`, `q = [i, j]`, `nodes(2, :)`, an optional
`mirror(n, n)`, and for the integrator `acoustic_velocities(3, 3, 2, 2r +
1, 2r + 1)`, the block of the three lowest bands at the node $\Gamma + (i
- r - 1, j - r - 1)$; `three_phonon_options_t` then also has `n_flexural`
and (for the one-shot function) `gamma_acoustic_radius`.
`phonon_pdos`, `phonon_greens_matrix` and `phonon_delta_weights` need the
eigenvectors. Negative
frequencies stand for imaginary modes ($W = -\omega^2$).

`phonon_options_t` has the C library's defaults. Its `allowed_pairs`, if
allocated, restricts the pair treatment to the pairs `(p, p + 1)` with
`p` in it (an empty array: no pairs); `gamma_acoustic_radius < 0`
(default) leaves the acoustic treatment at $\Gamma$ off.

`phonon_dos` and `phonon_greens` are generic too: with
`values(Na, Nb, n_bands)`, `gradients(2, Na, Nb, n_bands)` and
`offset(2)` they run the two-dimensional paths, and with
`values(N, n_bands)`, `gradients(N, n_bands)` and a scalar `offset` the
one-dimensional ones, per band and with the acoustic models at $\Gamma$
(see {doc}`low_dimensional`). There, `options%flexural_bands` (if
allocated) names the flexural acoustic bands, whose models have no
$q^2$ term. `phonon_pdos`, `phonon_greens_matrix` and
`phonon_delta_weights` are generic the same way, with
`eigenvectors(n, n, N)` or `(n, n, Na, Nb)` (a required argument there),
a scalar `supercell` in one dimension and `supercell(2)` in two; the
delta weights' `nodes` are then `(1, nnz)` or `(2, nnz)`. In two
dimensions every phonon path also takes optional `eigenvectors` and
`velocities(n, n, 2, Na, Nb)` (the matrices $U^\dagger \partial D /
\partial u_a\, U$): with them the acoustic bands are modelled jointly at
$\Gamma$, as their effective block.

`crystal_symmetry_t` holds a C handle: `init` sets it up (replacing any
previous one), `free` releases it, and so does a finalizer when the
variable goes out of scope. It cannot be copied once set (assignment
stops the program): pass it by argument.

## Errors

Every procedure that can fail takes two optional arguments, as the
intrinsic `allocate` does:

```fortran
integer :: stat
character(:), allocatable :: errmsg

call band_dos(values, gradients, energies, n, dos, stat=stat, errmsg=errmsg)
if (stat /= 0) print "(a)", errmsg
```

- With `stat` present, a failure sets it to a nonzero code
  (`tsrls_invalid_input`, `tsrls_error` or `tsrls_out_of_memory`), `errmsg` (if
  present) to its description, and leaves the outputs unallocated. On
  success, `stat = 0` and `errmsg = ""`.
- With `stat` absent, a failure stops the program (`error stop`) with
  its description.

The checks of the Fortran layer (the shapes of the arrays) are reported
the same way. The library has no global settings, and its error messages
are per thread, so it can be called from several threads at once.

## Style

The Fortran sources follow ShengBTE's coding conventions (lowercase
`snake_case`, `_t` types, fprettify through pre-commit), with the
differences listed in `fortran/STYLE.md` (Fortran 2018, four-space
indentation and spaces around the arithmetic operators as in the C++
sources, kinds from `iso_c_binding`).

## The C interface from Fortran

`tres_serols_c` is a direct transcription of `tres_serols.h`: pointers
and strides in elements are those of the C header, indices are 0-based,
and the arguments that the header allows to be `NULL` are `optional`.
`c_string(ptr)` converts the C strings (`tsrls_last_error()`,
`tsrls_version()`, the summary) to Fortran strings.

```fortran
use tres_serols_c

type(tsrls_band_grid) :: grid
grid%n_bands = n_bands
grid%shape = [na, nb, nc]
grid%values = c_loc(values)     ! values(Na, Nb, Nc, n_bands), TARGET
grid%values_strides = [na * nb * nc, 1, na, na * nb]  ! C's (b, i, j, k)
...
if (tsrls_band_dos(grid, energies, int(n_e, c_int64_t), n=n, dos=dos) &
    /= tsrls_ok) &
    print "(a)", c_string(tsrls_last_error())
```
