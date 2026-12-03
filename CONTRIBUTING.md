# Contributing to TresSerols

## Building and testing

```
uv sync --all-groups                         # the library, the Python module, the tools
OMP_NUM_THREADS=4 uv run pytest -n 4         # Python suite: 4 workers, 4 threads each
cmake -S . -B build/cpp -G Ninja && ninja -C build/cpp
ctest --test-dir build/cpp                   # C++ suite
cmake -S . -B build/fortran -G Ninja -DTRES_SEROLS_BUILD_FORTRAN=ON
ninja -C build/fortran && ctest --test-dir build/fortran   # Fortran suite
```

The editable Python install does not rebuild on import: after changing
C++ sources, run `uv sync --reinstall-package tres-serols`. The
documentation, with the gallery's examples run, builds with
`uv run --group docs sphinx-build -W docs docs/_build/html` (Doxygen and
LaTeX with dvisvgm are needed).

All three suites must pass before a change is merged. The CI runs only
by hand ("Run workflow" on the repository's Actions page, or
`gh workflow run <name>.yml`), on any commit, with four workflows:

| Workflow | Toolchain | Runs |
|---|---|---|
| `gnu.yml` | GCC and gfortran | all three suites |
| `llvm.yml` | clang, flang and LLVM's OpenMP (21) | C++ and Fortran |
| `intel.yml` | Intel oneAPI (icx, icpx, ifx), installed on each run | C++ and Fortran |
| `docs.yml` | — | the documentation, as a check; with `deploy`, also publishes it on GitHub Pages |

## Reference data

`tests/test_reference.py` compares five cases with `tests/reference/*.npz`
to 1e-2 relative by default: a few ulps of difference in the inputs move
g and Re G by up to 2.3e-4 near critical points, so only the machine that
generated the data reproduces them to rounding level. There, set
`TRES_SEROLS_REFERENCE_RTOL=1e-9` to check that a change moves nothing.
It is a change detector; correctness
is the business of the other tests, which compare with closed forms and
independent references at tolerances that hold on any machine. The test
data must not depend on the machine either: where bands are degenerate,
the eigenvectors an eigensolver returns are arbitrary, so the fixtures
fix the basis (`tests/test_basis_invariance.py`). When a change of
results is intended, check it first
(against a closed form, an independent reference or a finer grid), then
regenerate the affected cases with `tests/reference/generate.py` and say
in the commit what moved and by how much.

## Independent references for the quadrature

`cpp/tests/transverse_oracle.cpp` integrates single cubes with an
error-controlled adaptive rule in extended precision; it judges the
certified-leaf quadrature where closed forms do not exist. It needs
Boost.Multiprecision (header-only) and is off by default:

```
cmake -S . -B build/cpp -DTRES_SEROLS_BUILD_ORACLE=ON && ninja -C build/cpp tres_serols_oracle
```

`validation/` holds the comparisons with other codes (see its README).

## Style

- C++17; `clang-format` (`.clang-format`, 72 columns); output through
  fmt; Google Test.
- Python: black and isort at 79 columns; NumPy-style docstrings.
- Fortran 2018: [fortran/STYLE.md](fortran/STYLE.md), formatted by
  fprettify (`.fprettify.rc`).
- Comments say what the code does and why, not how it came to be; the
  history belongs in the commit messages.

The formatters run as pre-commit hooks (`uv run pre-commit install`).

## Commits

One logical change per commit, with a subject in the imperative (or a
noun phrase) of at most about 60 characters and a body that says why,
with the numbers that support it where results change.
