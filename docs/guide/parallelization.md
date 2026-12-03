# Parallelization

The library parallelizes with OpenMP inside each call, over the pieces of
the Brillouin zone its integrals are made of, and is otherwise
single-threaded: it starts no threads of its own outside a call, and its
linear algebra (OpenBLAS, behind Eigen) runs on one thread per call.

## Threads

Every call takes a `num_threads` option; 0 (the default) uses OpenMP's
default, normally the `OMP_NUM_THREADS` environment variable or the number
of cores.

What runs in parallel:

| Work | Split over | Combined by |
|---|---|---|
| Per-band integrals, 3D and 2D (`band_dos`, `band_greens`, `band_velocity_dos`, and the phonon paths' per-band parts) | chunks of one band's cubes or squares, dynamically scheduled | each chunk's sum in order, the chunks' sums added in order |
| Per-band integrals, 1D | bands | each band's row by one thread |
| Pairs and the acoustic block at $\Gamma$ (3D) | chunks of cubes, dynamically scheduled | each chunk's sum in order, the chunks' sums added in order |
| The acoustic model at $\Gamma$ (3D) | (energy, pyramid) tasks, then fixed sets of rays, dynamically scheduled | each task's own slots, added in a fixed order |
| Delta-function weights (`band_delta_weights`, the three-phonon weights) | cubes or cells, dynamically scheduled | the threads' entries, sorted, then merged in order |
| Patches (the tricubic coefficients) | bands and cubes | each patch by one thread |
| Node weights of the projected paths (3D) | cubes, in color classes that share no node | each node's weights from one cube at a time, in a fixed order |
| Node weights of the projected paths (1D, 2D) | energies | each energy's weights by one thread |
| Acoustic models in one and two dimensions | energies | each energy by one thread |

The work per piece varies widely (a cube that a band crosses at many
energies costs far more than one it does not cross), hence the dynamic
scheduling.

The products that contract node weights with eigenvectors (the projected
paths) are made by BLAS as single large matrix products, outside the
parallel loops: the per-node work that feeds them is parallel, the product
itself is one call.

## Linear algebra: OpenBLAS

The bundled OpenBLAS (see {doc}`installation`) is built **single-threaded**
and **with locking**:

- **Single-threaded**, because a multithreaded BLAS chooses how to split
  (and therefore how to sum) a product by the context of its first call:
  the same calculation then gives different results depending on what
  ran before it in the process, and the quadratures amplify such
  rounding-level differences (to about $10^{-7}$ relative, near band
  edges). The library's own OpenMP threads provide the parallelism
  instead.
- **With locking** (`USE_LOCKING`), because Eigen sends products and
  decompositions to BLAS and LAPACK also from inside the library's
  parallel loops (e.g. the overlaps of eigenvector blocks between nodes,
  with a dynamic number of bands), so several threads call OpenBLAS at
  once. A single-threaded OpenBLAS built without locking shares its work
  buffers between such calls: it may then print `BLAS : Bad memory
  unallocation!`, or silently give wrong results. Locking serializes only
  the buffer management; each call still runs on its own thread, with the
  same summation order.

With `-DTRES_SEROLS_WITH_OPENBLAS=OFF`, Eigen uses its own kernels
(slower for the large products of the projected paths, with the same
results up to rounding). If you link the C++ library against a BLAS of
your own instead, it must be safe to call from several threads at once
(for OpenBLAS: `USE_THREAD=0 USE_LOCKING=1`, or a threaded build with its
thread count set to 1).

## Reproducibility

Results are reproducible bit for bit: on a given build and machine, they
do not change from run to run or with the number of threads. Where the
threads' work adds into common results (the integrals over cubes or
squares), it is split into chunks whose number depends only on the size
of the problem (the bands, the cubes and the energies), never on the
threads; each chunk adds its terms in order, and the chunks' sums are
added in order. The chunks' sums take up to 128 MiB of memory (more only
when a single chunk per band already needs more). The
node weights, the three-phonon weights, the one- and two-dimensional
models and the moments of the three-dimensional model at Γ are combined
in a fixed order too. Another build (compiler, flags, BLAS) or another
processor can change the last digits. Near a van Hove singularity (where
$g$ diverges) a value evaluated exactly at the singular energy is large,
and so are the changes of its last digits.

## Calling from several threads

The library has no global state, and its error messages (the C
interface's `tsrls_last_error`, and what the C++, Python and Fortran layers
report) are per thread, so independent calls can run concurrently. Each
call started from a thread of your own starts its own OpenMP team of
`num_threads` threads (all the cores by default), so share the cores
explicitly (e.g. 4 calls with `num_threads=8` on 32 cores). A call made
from inside an OpenMP parallel region of your own is nested parallelism,
which OpenMP runtimes by default run on a single thread.

The Python bindings release the global interpreter lock while the C++
code runs, so Python threads can overlap calls. Use the same compiler
family (and so the same OpenMP runtime) for the library and any
Fortran or C++ program that calls it, as {doc}`fortran` notes: two
runtimes in one process each start their own thread pools.
