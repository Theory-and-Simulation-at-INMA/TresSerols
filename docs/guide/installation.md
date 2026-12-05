# Installation

## Python package

The source distribution is on [PyPI](https://pypi.org/project/tres-serols/):

```bash
pip install tres-serols
```

This compiles the library on the spot, with the same requirements as a
build from the repository (below) and network access to fetch the C and
C++ dependencies; the first build takes a few minutes.

For development, with [uv](https://docs.astral.sh/uv/), from the
repository root:

```bash
uv sync
```

This builds the C++ library and the Python module (with
[scikit-build-core](https://scikit-build-core.readthedocs.io) and
[pybind11](https://pybind11.readthedocs.io)), and installs the pinned
development tools (pytest and pytest-xdist, phonopy, matplotlib, pre-commit;
`uv.lock`).

Building needs a C++17 compiler with OpenMP, CMake ≥ 3.24 and network
access on the first build: the C and C++ dependencies are fetched at pinned versions
(checked by SHA-256) into the build directory, and nothing is installed
system-wide. To keep the archives between builds, or to build offline,
point `TRES_SEROLS_DOWNLOAD_DIR` (a CMake option, or an environment
variable of that name) at a directory: an archive already there with the
right checksum is not downloaded again.

| Dependency | Version | Used for |
|---|---|---|
| [Eigen](https://eigen.tuxfamily.org) | 5.0.1 | linear algebra |
| [OpenBLAS](https://www.openblas.net) | 0.3.34 | behind Eigen; built from source without Fortran, single-threaded, with locking |
| [fmt](https://fmt.dev) | 12.2.0 | string formatting |
| [Boost.Math](https://www.boost.org/libs/math) | 1.90.0 | mathematical constants; header-only, standalone (the rest of Boost is not needed) |
| [GoogleTest](https://github.com/google/googletest) | 1.18.0 | C++ tests only |
| [Boost.Multiprecision](https://www.boost.org/libs/multiprecision) | ≥ 1.71, installed | `tres_serols_oracle` only (`-DTRES_SEROLS_BUILD_ORACLE=ON`) |

OpenMP is required (with clang, LLVM's runtime, libomp, must be
installed): the library parallelizes over cubes, which is why OpenBLAS
stays single-threaded (for reproducible results), and calls OpenBLAS
from several threads at once, which is why it is built with locking (see {doc}`parallelization`;
`-DTRES_SEROLS_WITH_OPENBLAS=OFF` leaves Eigen on its own kernels).

The library and its tests are checked with GCC, with clang and flang
(LLVM's OpenMP runtime) and with Intel's oneAPI compilers (icx, icpx,
ifx). Intel's compilers default to fast floating point (reassociation, no
NaN or infinity), which costs the root finders accuracy, so the build
gives them `-fp-model=precise`, for OpenBLAS too. A compiler's fast-math
options (`-ffast-math`, `-Ofast`) do the same harm: do not add them.

The editable install does not rebuild on import. After changing C++
sources, run

```bash
uv sync --reinstall-package tres-serols
```

## Build options

`-DTRES_SEROLS_NATIVE=ON`
: compiles for the build machine's CPU (`-march=native`, fixed at compile
  time: the binary then runs only on CPUs with the same instruction set).
  It is off by default: on Si it gives no speed-up, and it changes the
  rounding (Eigen's vectorized paths), which moves $g$ and
  $\mathrm{Re}\,G$ by up to ~1e-3 of their maxima at single energies
  where the quadrature is ill-conditioned, so results would depend on the
  machine. Floating-point contraction is always off
  (`-ffp-contract=off`) for the same reason.

## The C++ library alone

```bash
cmake -S . -B build/cpp -G Ninja && ninja -C build/cpp && ctest --test-dir build/cpp
```

To install it (the shared library, its headers, the Fortran modules if
built, and a CMake package):

```bash
cmake -S . -B build/cpp -G Ninja -DCMAKE_INSTALL_PREFIX=$HOME/.local
ninja -C build/cpp && cmake --install build/cpp
```

Another CMake project then finds it with `find_package(tres_serols CONFIG)`
(with the prefix in `CMAKE_PREFIX_PATH`) and links against
`tres_serols::tres_serols` or, for Fortran, `tres_serols::fortran`
(`find_package(tres_serols CONFIG COMPONENTS fortran)` requires it). The
installed library carries OpenBLAS, fmt and the OpenMP runtime inside
it; C++ users of its headers need Eigen 5.0.1 on their include path.

See {doc}`c_cpp` to use it from C or C++. With
`-DTRES_SEROLS_BUILD_FORTRAN=ON` (needs a Fortran 2018 compiler, e.g.
gfortran ≥ 13, flang 21 or ifx), the build also makes the Fortran interface: see
{doc}`fortran`.

## Tests

```bash
uv run pytest tests/                                   # Python, end to end
ctest --test-dir build/cpp                             # C++ (and Fortran)
```

With `-DTRES_SEROLS_BUILD_ORACLE=ON` (off by default; it needs the
header-only Boost.Multiprecision, 1.71 or later) the C++ build also makes
`tres_serols_oracle`, an independent and slow reference for the certified
leaves' transverse quadrature (not run by `ctest`; see `CONTRIBUTING.md`).

## This documentation

```bash
uv run --group docs sphinx-build docs docs/_build/html
```

The build also needs [Doxygen](https://www.doxygen.nl), which it runs on
the public headers for the C and C++ API pages, and a LaTeX installation
with `dvisvgm` (e.g. TeX Live, with the `amsmath`, `amssymb`, `bm` and
`doublestroke` packages), which renders every formula to SVG.
