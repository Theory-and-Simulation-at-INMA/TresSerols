# C++ API

The public headers live in `cpp/include/tres_serols/`; everything is in
namespace `tres_serols`. Arrays are passed as non-owning
{cpp:class}`tres_serols::StridedView`s of the caller's memory, with strides
in elements, so C-order, Fortran-order and sliced arrays are read in place.
Errors are thrown as {cpp:class}`tres_serols::InvalidInput` (or its
subclass {cpp:class}`tres_serols::GammaIsolationError`).

See {doc}`../guide/c_cpp` for a worked example.

## Band structures: `bands.hpp`

```{doxygenfile} bands.hpp
```

## One dimension: `bands_1d.hpp`

Included by `bands.hpp`: the same functions, overloaded on the grid type.

```{doxygenfile} bands_1d.hpp
```

## Two dimensions: `bands_2d.hpp`

Included by `bands.hpp`: the same functions, overloaded on the grid type.

```{doxygenfile} bands_2d.hpp
```

## Phonons: `phonons.hpp`

```{doxygenfile} phonons.hpp
```

## Three-phonon processes: `three_phonon.hpp`

```{doxygenfile} three_phonon.hpp
```

## Phonons in one dimension: `phonons_1d.hpp`

Included by `phonons.hpp`: the same functions, overloaded on the grid type.

```{doxygenfile} phonons_1d.hpp
```

## Phonons in two dimensions: `phonons_2d.hpp`

Included by `phonons.hpp`: the same functions, overloaded on the grid type.

```{doxygenfile} phonons_2d.hpp
```

## Subperiodic systems and sections of a zone: `subperiodic.hpp`

```{doxygenfile} subperiodic.hpp
```

## Grids and views: `grid.hpp`, `strided_view.hpp`

```{doxygenfile} grid.hpp
```

```{doxygenfile} strided_view.hpp
```

## Errors: `errors.hpp`

```{doxygenfile} errors.hpp
```

## Degeneracy detection: `degeneracy.hpp`

```{doxygenfile} degeneracy.hpp
```

## Crystal symmetry: `symmetry.hpp`

```{doxygenfile} symmetry.hpp
```

## Periodic gauge: `gauge.hpp`

```{doxygenfile} gauge.hpp
```
