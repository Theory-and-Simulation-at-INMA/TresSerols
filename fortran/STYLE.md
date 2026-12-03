# Coding style of the Fortran interface

The Fortran sources (`fortran/` and `examples/fortran/`) follow the
conventions of ShengBTE's `docs/STYLE.md`, with the differences listed at
the end.

## Language

- Standard Fortran 2018, checked by the compiler (`-std=f2018` for
  gfortran); new warnings about non-standard code are fixed, not silenced.
- C interoperability through `iso_c_binding` only.

## Naming

Fortran is case-insensitive, so names are written in lowercase
`snake_case` everywhere: variables, named constants, procedures, modules,
types and their components.

| Entity | Rule | Examples |
|---|---|---|
| Module | `tres_serols` prefix; the file has its name | `tres_serols_c` in `tres_serols_c.f90` |
| Derived type | `_t` suffix | `phonon_options_t`, `phonon_dos_result_t` |
| Number of things | `n_` prefix and a descriptive noun | `n_bands`, `n_nodes` |
| Logical | Reads as a statement when possible | `is_set` |
| Named constant | Lowercase, `parameter` | `tsrls_ok`, `tsrls_invalid_input` |

Short names are fine for loop indices and for standard symbols: `omega`,
`w` (for W = omega^2), `n` (the cumulative count), `dos`, `re_g`,
`im_g`, `u` (a reduced coordinate).

## Layout

- Indentation of 4 spaces, no tabs; lowercase keywords and intrinsic
  names; lines of at most 132 characters.
- `end subroutine <name>`, `end function <name>`, `end module <name>`,
  `end type <name>`.
- One space around assignment, relational, logical and arithmetic
  operators (`=`, `==`, `.and.`, `+`, `-`, `*`, `/`), as in the C++
  sources, and after commas; none around `**`, the component selector `%`
  or the concatenation `//` (fprettify removes spaces there).

## Declarations

- `implicit none` in every module and program, and in every interface
  body.
- Every dummy argument has an `intent` (`value` ones too).
- Modules are `private` by default and list their public entities
  explicitly.
- Arrays that must not be copied when passed are declared `contiguous`.

## Formatting

The layout rules are applied with fprettify, configured in `.fprettify.rc`
at the root of the repository, through pre-commit (`pre-commit run
fprettify --all-files`).

A `use, intrinsic :: module, only:` list that needs more than one line
starts on the line after `only: &`:

```fortran
use, intrinsic :: iso_c_binding, only: &
    c_double, c_double_complex, c_int, c_int64_t, c_loc, c_ptr, &
    c_null_ptr, c_associated
```

fprettify 0.3.7 aligns the continuation lines of a list that starts on
the `only:` line under the first name, but it counts every colon of the
statement, those of `::` too, and indents them by about 74 columns more.

## Differences from ShengBTE's rules

- **Fortran 2018** instead of 2008 (non-constant `error stop` messages,
  optional arguments of interoperable procedures).
- **Indentation of 4 spaces** instead of 3, as in the library's C++ and
  Python.
- **Spaces around `*` and `/`** too (fprettify's whitespace level 3
  instead of 2), as around the other operators and as in the C++ sources.
- **Kinds from `iso_c_binding`** (`c_double`, `c_double_complex`,
  `c_int64_t`, ...) instead of `iso_fortran_env`: every value crosses into
  the C library, and these are the kinds that are guaranteed to match it.
- **Procedure names** follow the library's cross-language API
  (`band_dos`, `phonon_greens`, ... as in C++, C and Python) rather than
  starting with a verb.
- **The C transcription** (`tres_serols_c`) keeps the names of the C header
  (`tsrls_band_grid`, `tsrls_phonon_dos`, ...), without the `_t` suffix, so
  that it reads as the header does.
- **Phonon result types extend a common type** (`phonon_run_t`: the
  channels and the summary); result types hold results, not data used in
  computations, and some have type-bound accessors (the totals).
