# C API

`#include <tres_serols/tres_serols.h>`: plain C, with the same two paths
as the C++ and Python interfaces. The Fortran interface is built on it
(see {doc}`../guide/fortran`; its module `tres_serols_c` transcribes this
header).

- Complex arrays are interleaved (real, imaginary) pairs, the layout of
  C99 `double complex`, Fortran `complex(c_double_complex)` and
  `std::complex<double>`, with strides in complex elements.
- Outputs are caller-allocated. Phonon results live in an opaque
  {c:type}`tsrls_phonon_result`, released with
  {c:func}`tsrls_phonon_result_free`.
- The structures (grids and options) are listed at the end of the page.

See {doc}`../guide/c_cpp` for a worked example.

```{doxygenfile} tres_serols.h
```
