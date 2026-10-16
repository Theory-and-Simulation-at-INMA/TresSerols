"""Helpers shared by the scripts that produce the book's data.

Every script writes plain whitespace-separated tables into math/data/, which
pgfplots reads. Run them from the repository root, e.g.

    uv run python math/scripts/problem/si_dispersion.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
REPO = os.path.dirname(os.path.dirname(HERE))
SI_DATA = os.path.join(REPO, "examples", "si_phonopy_data")


def write_table(name: str, columns: dict, comment: str = "") -> None:
    """Writes the columns (equal-length 1D arrays) to math/data/<name>.dat
    with a header line of column names, as pgfplots expects."""
    os.makedirs(DATA, exist_ok=True)
    keys = list(columns)
    table = np.column_stack([np.asarray(columns[k], float) for k in keys])
    path = os.path.join(DATA, name + ".dat")
    with open(path, "w", encoding="utf-8") as f:
        for line in comment.splitlines():
            f.write(f"# {line}\n")
        f.write(" ".join(keys) + "\n")
        for row in table:
            f.write(" ".join(f"{x:.10g}" for x in row) + "\n")
    print(f"wrote {os.path.relpath(path, REPO)}", file=sys.stderr)


def read_table(name: str) -> dict:
    """Reads math/data/<name>.dat as written by write_table: a dict of
    columns by name."""
    with open(os.path.join(DATA, name + ".dat"), encoding="utf-8") as f:
        lines = [
            ln.split() for ln in f if ln.strip() and not ln.startswith("#")
        ]
    keys = lines[0]
    rows = np.array(lines[1:], float)
    return {k: rows[:, i] for i, k in enumerate(keys)}


def load_silicon():
    """phonopy's Si example (vendored in examples/si_phonopy_data), no
    non-analytic correction (Si is non-polar)."""
    import phonopy

    return phonopy.load(
        unitcell_filename=os.path.join(SI_DATA, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(SI_DATA, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )


def silicon_omega(ph, q: np.ndarray) -> np.ndarray:
    """Angular frequencies omega = 2 pi f (rad/ps) at the reduced q-points
    q (n_q, 3), sorted, shape (n_q, n_bands); imaginary ones negative."""
    ph.run_qpoints(q)
    return 2.0 * np.pi * ph.qpoints.frequencies
