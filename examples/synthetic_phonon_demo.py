"""
Example: a synthetic 6-branch "phonon-like" model (3 acoustic + 3 optical,
loosely representative of a 2-atom unit cell), run through TresSerols on
an N = 12 grid and compared with phonopy's linear tetrahedron method on the
same 12^3 grid and on a 31^3 grid (the reference).

The model (tests/fixtures.py) defines each branch as its own smooth,
periodic cosine function, and the grid is offset from Gamma (delta = 0.037)
so that no critical point sits exactly on a node. Branches defined one by
one have no degeneracies that need eigenvectors, so the automatic driver
(tres_serols.phonon_dos, tres_serols.phonon_greens) reduces here to the
per-band path, which this example calls directly.

This script is meant to be read as much as run: it shows the intended
usage pattern of the per-band engine (values and gradients on a periodic
grid -> BandGrid -> band_dos, or band_greens for G).

Run from the repository root:  python3 examples/synthetic_phonon_demo.py
(needs the optional "phonopy" dependency: pip install -e ".[phonopy-example]")
Produces tres_serols_demo.png and .pdf in the current directory.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fixtures import make_six_band_model, sample_on_grid
from phonopy.phonon.grid import BZGrid
from phonopy.phonon.spectrum import TetrahedronDOSAccumulator

from tres_serols import BandGrid, band_dos

N = 12
N_REFERENCE = 31
DELTA = 0.037  # grid-origin offset: keeps Gamma and other critical points off the nodes


def tetrahedron_dos(W_grid: np.ndarray, W_query: np.ndarray) -> np.ndarray:
    """Total g(W) by phonopy's linear tetrahedron method, from the band values
    W_grid (n_bands, M, M, M) on a periodic grid, in the package's natural
    units (each band holds one state). The method only uses the values at the
    nodes and how the nodes connect, so the grid's offset does not matter; the
    unit cell of the synthetic model is cubic in reduced coordinates."""
    M = W_grid.shape[1]
    bz_grid = BZGrid([M, M, M], lattice=np.eye(3), is_time_reversal=False)
    address = bz_grid.addresses[bz_grid.grg2bzg] % M  # (M**3, 3)
    values = W_grid[
        :, address[:, 0], address[:, 1], address[:, 2]
    ].T  # (M**3, n_bands)
    result = TetrahedronDOSAccumulator(
        values, bz_grid, sampling_points=W_query
    ).result
    return result.density[0, :, 0]


def main():
    branches = make_six_band_model()
    labels = (
        "acoustic-1",
        "acoustic-2",
        "acoustic-3",
        "optical-1",
        "optical-2",
        "optical-3",
    )

    W, grad_W = sample_on_grid(branches, N, DELTA)
    grid = BandGrid(W, grad_W, labels=labels)
    W_query = np.linspace(W.min() - 0.5, W.max() + 0.5, 800)
    result = band_dos(grid, W_query)
    print("Sum rule error per band:", np.abs(result.N.per_band[:, -1] - 1.0))

    g_tet = tetrahedron_dos(W, W_query)
    W_ref, _ = sample_on_grid(branches, N_REFERENCE, DELTA)
    g_ref = tetrahedron_dos(W_ref, W_query)
    for name, g in (
        ("TresSerols", result.dos.total),
        (f"tetrahedron {N}^3", g_tet),
    ):
        rel = np.sqrt(
            np.trapezoid((g - g_ref) ** 2, W_query)
            / np.trapezoid(g_ref**2, W_query)
        )
        print(
            f"{name:16s} vs tetrahedron {N_REFERENCE}^3 (relative L2): {rel:.2%}"
        )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(8, 7),
        sharex=True,
        gridspec_kw=dict(height_ratios=[3, 2]),
    )
    curves = (
        (
            f"tetrahedron, {N}³ grid",
            g_tet,
            dict(color="#2a78d6", lw=1.2, ls="--"),
        ),
        (
            f"TresSerols, {N}³ grid",
            result.dos.total,
            dict(color="#eb6834", lw=1.4),
        ),
    )
    ax = axes[0]
    ax.plot(
        W_query,
        g_ref,
        color="#3d3d3a",
        lw=2.6,
        alpha=0.5,
        label=f"reference: tetrahedron, {N_REFERENCE}³ grid",
    )
    for label, g, style in curves:
        ax.plot(W_query, g, label=label, **style)
    ax.set_ylabel("g(W)")
    ax.set_title(
        "Synthetic 6-branch model: total DOS (offset grid)", loc="left"
    )
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.axhline(0.0, color="0.6", lw=0.8)
    for label, g, style in curves:
        ax.plot(W_query, g - g_ref, label=label, **style)
    ax.set_ylabel("g − reference")
    ax.set_xlabel("W = ω²")
    for ax in axes:
        ax.grid(True, color="0.9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            f"tres_serols_demo.{ext}", dpi=150 if ext == "png" else None
        )
    print("Saved tres_serols_demo.png and .pdf")


if __name__ == "__main__":
    main()
