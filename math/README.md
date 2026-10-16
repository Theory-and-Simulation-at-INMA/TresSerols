# The Mathematics of TresSerols

A textbook on the mathematics behind the library, written in LuaLaTeX.

## Building

From this directory:

```sh
sh fetch_fonts.sh   # once: downloads the fonts into fonts/ (not tracked)
latexmk             # writes build/tres_serols_math.pdf
```

`fetch_fonts.sh` fetches Source Sans 3, Source Serif 4, Source Code Pro and
Noto Sans Math 3.000 at pinned versions and checks their SHA-256 sums. A
TeX Live with LuaLaTeX, biber and latexmk is needed.

## Figure data

The plots read plain tables from `data/`, which are tracked so that the
book builds without running anything else. The scripts in `scripts/`
regenerate them by running the library. They are grouped by the part of the
book they serve; `scripts/common.py` (paths and table I/O) and
`scripts/model_bands.py` (the exact model densities of states) are shared
by all of them:

| directory | part of the book | scripts |
|---|---|---|
| `problem/` | I, the problem | `si_dispersion.py`, `si_spectra.py` |
| `integration/` | II, numerical integration | `primer.py`, `tetrahedron.py`, `kpm.py` |
| `interpolation/` | III, interpolation | `interpolation.py`, `smoothness.py` |
| `engine/` | IV, the per-band engine | `engine.py`, `electrons.py` |
| `phonons/` | V, phonons | `phonon_parts.py` |
| `beyond/` | VI, beyond the DOS | `beyond.py` |
| `lowdim/` | VII, one and two dimensions | `lowdim.py`, `lowdim_real.py`, `triangles.py`, `decimation.py` |
| `validation/` | VIII, validation | `lowfreq.py` |

From the repository root, in this order (later scripts read the tables of
`si_spectra.py`):

```sh
uv run --no-sync python math/scripts/model_bands.py
uv run --no-sync python math/scripts/problem/si_dispersion.py
uv run --no-sync python math/scripts/problem/si_spectra.py        # several minutes
uv run --no-sync python math/scripts/integration/primer.py
uv run --no-sync python math/scripts/integration/tetrahedron.py   # about a minute
uv run --no-sync python math/scripts/integration/kpm.py           # a few minutes
uv run --no-sync python math/scripts/interpolation/interpolation.py
uv run --no-sync python math/scripts/interpolation/smoothness.py
uv run --no-sync python math/scripts/engine/engine.py
uv run --no-sync python math/scripts/phonons/phonon_parts.py      # several minutes
uv run --no-sync python math/scripts/beyond/beyond.py             # about ten minutes
uv run --no-sync python math/scripts/lowdim/lowdim.py
uv run --no-sync python math/scripts/lowdim/lowdim_real.py        # tens of minutes
uv run --no-sync python math/scripts/lowdim/triangles.py
uv run --no-sync python math/scripts/lowdim/decimation.py       # about two minutes
uv run --no-sync python math/scripts/validation/lowfreq.py        # a few minutes
```

The force constants of the low-dimensional systems are in `lowdim_data/` at
the repository root. `engine/electrons.py` also needs BoltzTraP2 and its
data directory (`BOLTZTRAP2_DATA`, by default `../boltztrap2/data`; in a
clone of BoltzTraP2 it is extracted from `data.tar.xz`):

```sh
uv run --no-sync --with-editable ../boltztrap2 python math/scripts/engine/electrons.py
```

`fetch_fonts.sh` fetches Source Sans 3, Source Serif 4, Source Code Pro and
Noto Sans Math 3.000 at pinned versions and checks their SHA-256 sums. A
TeX Live with LuaLaTeX, biber and latexmk is needed.

## Figure data

The plots read plain tables from `data/`, which are tracked so that the
book builds without running anything else. The scripts in `scripts/`
regenerate them by running the library; from the repository root:

```sh
uv run --no-sync python math/scripts/problem/si_dispersion.py
uv run --no-sync python math/scripts/model_bands.py
uv run --no-sync python math/scripts/integration/primer.py
uv run --no-sync python math/scripts/integration/tetrahedron.py  # about a minute
uv run --no-sync python math/scripts/interpolation/interpolation.py
uv run --no-sync python math/scripts/interpolation/smoothness.py
uv run --no-sync python math/scripts/engine/engine.py       # after si_spectra.py
uv run --no-sync python math/scripts/phonons/phonon_parts.py # several minutes
uv run --no-sync python math/scripts/beyond/beyond.py       # about ten minutes
uv run --no-sync python math/scripts/lowdim/lowdim.py
uv run --no-sync python math/scripts/lowdim/lowdim_real.py  # tens of minutes
uv run --no-sync python math/scripts/validation/lowfreq.py      # a few minutes
uv run --no-sync python math/scripts/problem/si_spectra.py   # several minutes
uv run --no-sync python math/scripts/alternatives.py # after si_spectra.py; a few minutes
BOLTZTRAP2_DATA=../boltztrap2/data uv run --no-sync --with-editable ../boltztrap2 python math/scripts/engine/electrons.py
```
