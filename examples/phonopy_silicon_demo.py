"""
Example: real silicon phonons from phonopy, integrated with TresSerols on
a Gamma-centred N = 12 grid, compared with phonopy's tetrahedron method on
the same 12^3 grid and with the reference: phonopy's tetrahedron method on
a 64^3 grid (its Hilbert transform for Re G).

TresSerols uses the grid data only (nothing denser than 12^3): W, grad W,
the eigenvectors and the velocity matrices at the nodes, through
``tres_serols.phonon_greens`` (Re G and Im G in W), which

- integrates bands that touch along lines (the two TA bands along Gamma-X
  and Gamma-L, ...) jointly through their effective 2x2 blocks
  (docs/change_of_basis.md), with exact block gradients from the velocity
  matrices;
- integrates the three acoustic bands jointly through their effective 3x3
  block in the cubes within ``GAMMA_RADIUS`` cubes of Gamma, where all three
  meet at W = 0 and neither the bands nor the TA pair's block are smooth
  (docs/acoustic_gamma_block.md);
- integrates every other (band, cube) per band.

Plots (tres_serols_phonopy_silicon_demo.png / .pdf): the DOS as a function
of omega; Im G and Re G as functions of W over the whole spectrum; Im G at
low W (below the first van Hove point, W ~ 450 (rad/ps)^2).

Data: ``examples/si_phonopy_data/`` vendors phonopy's own Si example
(POSCAR-unitcell and FORCE_SETS from a VASP finite-displacement calculation
in a 2x2x2 supercell, https://github.com/phonopy/phonopy/tree/main/example/Si).

Units and conventions:

- phonopy reports ordinary frequency f in THz; here omega = 2 pi f in
  rad/ps, so W = omega**2 is in (rad/ps)**2 (the eigenvalues of the
  dynamical matrix scaled accordingly), and a DOS in f converts as
  g(W) = g(f) / (4 pi sqrt(W)), g(omega) = 2 omega g(W).
- Gradients are with respect to reduced coordinates u:
  dW/du_i = 2 omega grad_q(omega) . b_i with b_i phonopy's (2 pi-free)
  reciprocal vectors; phonopy's group velocities give grad_q(omega).
- phonopy's dynamical matrix and eigenvectors carry atomic-position phases;
  ``remove_position_phases`` and ``velocity_matrices_to_periodic_gauge`` put
  them in the periodic gauge the blocks need.
- Bands are sorted by value at each q (phonopy's default).

Runtime: about 5 minutes on a 20-core machine.

Run from the repository root:  python3 examples/phonopy_silicon_demo.py
(needs the optional "phonopy" dependency: pip install -e ".[phonopy-example]")
"""

from __future__ import annotations

import os
import time

import matplotlib
import numpy as np
import phonopy
from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tres_serols import PhononGrid, phonon_greens
from tres_serols.pairs import (
    remove_position_phases,
    velocity_matrices_to_periodic_gauge,
)
from tres_serols.validation import hilbert_transform_re

N = 12
REFERENCE_MESH = 64
GAMMA_RADIUS = 2  # cubes around Gamma where the acoustic 3x3 block is used
LOW_W_MAX = 450.0  # (rad/ps)^2: the first van Hove point of the TA bands

_DATA_DIR = os.path.join(os.path.dirname(__file__), "si_phonopy_data")
_OUTPUT_STEM = "tres_serols_phonopy_silicon"


def load_silicon_calculator() -> phonopy.Phonopy:
    return phonopy.load(
        unitcell_filename=os.path.join(_DATA_DIR, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],  # matches the vendored dataset
        primitive_matrix="auto",
        force_sets_filename=os.path.join(_DATA_DIR, "FORCE_SETS"),
        is_nac=False,  # silicon is non-polar: no LO-TO splitting
        log_level=0,
    )


def grid_qpoints(shape) -> np.ndarray:
    """(Na Nb Nc, 3) reduced coordinates of the Gamma-centred grid (``shape``:
    an int N for N^3, or three ints), C order."""
    axes = [np.arange(n) / n for n in mesh_shape(shape)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def sample_bands_on_grid(ph: phonopy.Phonopy, shape, chunk: int = 20000):
    """W (n, Na, Nb, Nc) and grad_W (n, Na, Nb, Nc, 3) at the grid nodes,
    from phonopy's frequencies and group velocities."""
    shape = mesh_shape(shape)
    b = np.linalg.inv(ph.primitive.cell).T  # rows b_i, 2 pi-free
    q = grid_qpoints(shape)
    n = 3 * len(ph.primitive)
    omega = np.empty((len(q), n))
    grad_omega = np.empty((len(q), n, 3))
    for k in range(0, len(q), chunk):
        ph.run_qpoints(q[k : k + chunk], with_group_velocities=True)
        omega[k : k + chunk] = 2.0 * np.pi * ph.qpoints.frequencies
        grad_omega[k : k + chunk] = np.einsum(
            "qna,ia->qni", 2.0 * np.pi * ph.qpoints.group_velocities, b
        )
    W = np.moveaxis((omega**2).reshape(*shape, n), -1, 0)
    grad_W = np.moveaxis(
        (2.0 * omega[..., None] * grad_omega).reshape(*shape, n, 3), -2, 0
    )
    return W, grad_W


def grid_eigenvectors_and_velocity_matrices(
    ph: phonopy.Phonopy, shape, chunk: int = 4096
):
    """Eigenvectors (Na, Nb, Nc, n, n) and velocity matrices U^H (dD/du_a) U
    (Na, Nb, Nc, 3, n, n) at the grid nodes, reduced coordinates, W units, in
    the periodic gauge (converted chunk by chunk, which keeps the memory
    footprint at the size of the output on dense grids)."""
    shape = mesh_shape(shape)
    scale = (
        2.0 * np.pi * ph.unit_conversion_factor
    ) ** 2  # eigenvalues -> W in (rad/ps)^2
    b = np.linalg.inv(ph.primitive.cell).T
    positions = ph.primitive.scaled_positions
    dm = ph.dynamical_matrix
    ddm = DerivativeOfDynamicalMatrix(dm)
    q = grid_qpoints(shape)
    n = 3 * len(ph.primitive)
    U = np.empty((len(q), n, n), dtype=complex)
    V = np.empty((len(q), 3, n, n), dtype=complex)
    for k0 in range(0, len(q), chunk):
        qc = q[k0 : k0 + chunk]
        Wc = np.empty((len(qc), n))
        Uc = U[k0 : k0 + chunk]
        Vc = V[k0 : k0 + chunk]
        for k, qk in enumerate(qc):
            dm.run(qk)
            Wc[k], Uc[k] = np.linalg.eigh(dm.dynamical_matrix * scale)
            ddm.run(qk)
            dD = (
                np.einsum("ia,anm->inm", b, ddm.d_dynamical_matrix) * scale
            )  # dD/du_i
            Vc[k] = np.conj(Uc[k].T)[None] @ dD @ Uc[k][None]
        Vc[...] = velocity_matrices_to_periodic_gauge(Vc, Wc, Uc, positions)
        Uc[...] = remove_position_phases(Uc, qc, positions)
    return U.reshape(*shape, n, n), V.reshape(*shape, 3, n, n)


def mesh_shape(mesh) -> tuple:
    """An int n means n x n x n."""
    return (
        (int(mesh),) * 3 if np.isscalar(mesh) else tuple(int(m) for m in mesh)
    )


def mesh_label(mesh) -> str:
    m = mesh_shape(mesh)
    return f"{m[0]}³" if len(set(m)) == 1 else "×".join(str(x) for x in m)


def tetrahedron_dos(
    ph: phonopy.Phonopy, mesh, W: np.ndarray, pitch: float = 0.005
) -> np.ndarray:
    """phonopy's tetrahedron-method total DOS on a Gamma-centred grid (``mesh``:
    an int n for n^3, or three ints), as g(W) on the given W (>= 0). Computed
    in 1-THz chunks, which keeps phonopy's weight array small for large meshes.
    """
    ph.run_mesh(list(mesh_shape(mesh)), is_gamma_center=True)
    f_max = np.sqrt(W.max()) / (2.0 * np.pi)
    f_parts, g_parts = [], []
    for lo in np.arange(0.0, f_max, 1.0):
        ph.run_total_dos(
            freq_min=lo, freq_max=lo + 1.0 - pitch, freq_pitch=pitch
        )
        f_parts.append(ph.total_dos.frequency_points)
        g_parts.append(ph.total_dos.dos)
    f, g_f = np.concatenate(f_parts), np.concatenate(g_parts)
    sqrt_W = np.sqrt(np.clip(W, 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            sqrt_W > 0,
            np.interp(sqrt_W / (2.0 * np.pi), f, g_f, left=0.0, right=0.0)
            / (4.0 * np.pi * sqrt_W),
            0.0,
        )


def global_comparison(
    ph: phonopy.Phonopy,
    title: str,
    output_stem: str,
    reference_mesh=REFERENCE_MESH,
    low_W_max: float = LOW_W_MAX,
    band_labels=None,
    grid=N,
    gamma_radius: int = GAMMA_RADIUS,
    n_W: int = 800,
    n_W_low: int = 200,
):
    """TresSerols on the Gamma-centred ``grid`` (an int N for N^3, or three
    ints) against phonopy's tetrahedron method on the same grid and on
    ``reference_mesh`` (the reference; Re G by the Hilbert transform): DOS vs omega,
    Im G and Re G vs W, Im G below low_W_max. Saves {output_stem}_demo.png /
    .pdf."""
    grid_label = mesh_label(grid)
    t0 = time.perf_counter()
    W, grad_W = sample_bands_on_grid(ph, grid)
    U, V = grid_eigenvectors_and_velocity_matrices(ph, grid)
    data = PhononGrid(
        W,
        grad_W,
        labels=band_labels,
        eigenvectors=U,
        velocity_matrices=V,
    )
    del grad_W, U, V
    print(f"grid data ({grid_label}): {time.perf_counter() - t0:.1f} s")

    W_max = W.max() * 1.05
    W_full = np.linspace(0.0, W_max, n_W)
    W_low = np.linspace(0.0, low_W_max, n_W_low)[1:]
    t0 = time.perf_counter()
    result = phonon_greens(
        data,
        np.concatenate([W_full, W_low]),
        max_depth=3,
        gamma_acoustic_radius=gamma_radius,
    )
    del data
    n_full = len(W_full)
    g_W = -result.im_g.total / np.pi
    print(
        f"TresSerols, {grid_label}: {time.perf_counter() - t0:.0f} s, "
        "sum rule (trapezoid int g dW - n_bands): "
        f"{np.trapezoid(g_W[:n_full], W_full) - result.n_bands:.1e}"
    )
    print(result.plan.summary())
    tricubic = dict(
        g=g_W[:n_full],
        ReG=result.re_g.total[:n_full],
        g_low=g_W[n_full:],
    )

    # Tetrahedron results on a fine W grid, also dense below low_W_max (the
    # zoom); Re G by the Hilbert transform of g.
    W_fine = np.union1d(
        np.linspace(0.0, W_max, 6000), np.linspace(0.0, low_W_max, 1000)
    )
    curves = {}
    for key, mesh in (("tetra", grid), ("reference", reference_mesh)):
        t0 = time.perf_counter()
        g_fine = tetrahedron_dos(ph, mesh, W_fine)
        curves[key] = dict(
            g=np.interp(W_full, W_fine, g_fine),
            ReG=np.interp(
                W_full, W_fine, hilbert_transform_re(W_fine, g_fine)
            ),
            g_low=np.interp(W_low, W_fine, g_fine),
        )
        print(
            f"tetrahedron {mesh_label(mesh)}: {time.perf_counter() - t0:.0f} s"
        )
    reference, tetra = curves["reference"], curves["tetra"]

    def rel(a, b, x):
        return np.sqrt(np.trapezoid((a - b) ** 2, x) / np.trapezoid(b**2, x))

    print(
        f"\nrelative L2 deviation from the reference (tetrahedron {mesh_label(reference_mesh)}):"
    )
    for name, c in (
        (f"TresSerols, {grid_label}", tricubic),
        (f"tetrahedron, {grid_label}", tetra),
    ):
        print(
            f"  {name:18s} g (= Im G / -pi): {rel(c['g'], reference['g'], W_full):.2%}   "
            f"Re G: {rel(c['ReG'], reference['ReG'], W_full):.2%}   "
            f"g below W = {low_W_max:g}: {rel(c['g_low'], reference['g_low'], W_low):.2%}"
        )

    styles = {
        "reference": dict(
            color="#3d3d3a",
            lw=2.6,
            alpha=0.5,
            label=f"reference: tetrahedron, {mesh_label(reference_mesh)} grid",
        ),
        "tetra": dict(
            color="#2a78d6",
            lw=1.1,
            ls="--",
            label=f"tetrahedron, {grid_label} grid",
        ),
        "tricubic": dict(
            color="#eb6834", lw=1.3, label=f"TresSerols, {grid_label} grid"
        ),
    }
    series = (
        ("reference", reference),
        ("tetra", tetra),
        ("tricubic", tricubic),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    omega = np.sqrt(W_full)
    for key, c in series:
        ax.plot(
            omega, 2.0 * omega * c["g"], **styles[key]
        )  # g(omega) = 2 omega g(W)
    ax.set_xlabel("ω  [rad/ps]")
    ax.set_ylabel("g(ω)  [states / (rad/ps)]")
    ax.set_title("DOS", loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for key, c in series:
        ax.plot(W_full, -np.pi * c["g"], **styles[key])
    ax.set_xlabel("W = ω²  [(rad/ps)²]")
    ax.set_ylabel("Im G(W)")
    ax.set_title("Im G", loc="left")

    ax = axes[1, 0]
    ax.axhline(0.0, color="0.8", lw=0.8)
    for key, c in series:
        ax.plot(W_full, c["ReG"], **styles[key])
    ax.set_xlabel("W = ω²  [(rad/ps)²]")
    ax.set_ylabel("Re G(W)")
    ax.set_title("Re G", loc="left")

    ax = axes[1, 1]
    for key, c in series:
        ax.plot(W_low, -np.pi * c["g_low"], **styles[key])
    ax.set_xlabel("W = ω²  [(rad/ps)²]")
    ax.set_ylabel("Im G(W)")
    ax.set_title(f"Im G, low frequency (W < {low_W_max:g})", loc="left")

    for ax in axes.ravel():
        ax.grid(True, color="0.9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"{title}, Γ-centred {grid_label} grid", x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fname = f"{output_stem}_demo.{ext}"
        fig.savefig(fname, dpi=150 if ext == "png" else None)
        print(f"Saved {fname}")


def main():
    global_comparison(
        load_silicon_calculator(),
        "Silicon (phonopy force constants)",
        _OUTPUT_STEM,
        band_labels=(
            "acoustic-1",
            "acoustic-2",
            "acoustic-3",
            "optical-1",
            "optical-2",
            "optical-3",
        ),
    )


if __name__ == "__main__":
    main()
