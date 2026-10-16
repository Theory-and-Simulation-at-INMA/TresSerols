"""
Example: TresSerols' one-dimensional path against almaBTE's
Green1d_factory, on the same line through a zone with the same data.

The line: graphene's zone (treated as a crystal's, as almaBTE does) along
b1 at the transverse coordinate u2 = 0.37, q = (u, 0.37, 0), with
graphene's 9 x 9 x 1 force constants (lowdim_data/graphene). Both codes
interpolate each band by cubic Hermite segments from its values and
derivatives at N nodes (almaBTE's formulation, which TresSerols'
one-dimensional engine follows), and give the Green's function G = (omega^2
- D)^-1 between the modes of a supercell of L = 8 cells along a1, in
(rad/ps)^-2, with almaBTE's mass of carbon and its unit conversion (with
phonopy's, which differ by 3e-5 and 3e-7, the van Hove singularities move
by more than the codes differ). They differ in the phase between cells:
almaBTE weights the nodes with their own phase e^{i q R}, TresSerols
integrates it exactly along each segment. So:

1. Within a cell (no phase) the two agree to rounding (1e-11): the same
   interpolation, integrated the same way.
2. Between cells 0 and 7, where the phase turns 7 times across the zone,
   both converge to the same limit (TresSerols on 4N nodes), TresSerols
   faster: mean errors (over omega, relative) of 7.8e-2 against 5.9e-1 on
   16 nodes, 1.2e-2 against 5.3e-2 on 64.

almaBTE's phase origin on the line is the projection of q0 on it,
2 pi (G . q0) / |G|^2, while the phase between cells along a1 is 2 pi
q0 . a1 / (2 pi) = 2 pi q0_1 in reduced coordinates; on a hexagonal lattice
with q0 off the line these differ by a constant, removed here before the
comparison (it multiplies every block between cells).

Needs almaBTE built, and examples/almabte/greens1d_driver.cpp compiled
against it (see that file). Run from the repository root:

    python3 examples/almabte_line_crosscheck.py path/to/greens1d_driver

-> tres_serols_almabte_line_crosscheck.pdf
"""

from __future__ import annotations

import argparse
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from lowdim_phonopy import LOWDIM_DATA, Section, load  # noqa: E402

from tres_serols import phonon_greens_matrix  # noqa: E402

SUPERCELL = (9, 9, 1)
Q0 = (0.0, 0.37, 0.0)
G = (1, 0, 0)
OMEGA = np.linspace(4.0, 310.0, 154)  # rad/ps; graphene's top: ~ 300
#: the supercell: L cells along a1; compared between cells 0 and L - 1
L = 8
#: (rad/ps)^2 per eV / (Angstrom^2 amu), with almaBTE's constants
ALMABTE_EV_A2_AMU = 1.602176565e-19 / 1.660538921e-27 * 1e-4


def almabte(driver, poscar, fc, n, ndof, b):
    """Within cell 0 and between cells 0 and L - 1 (the diagonals), aligned
    with TresSerols' phase origin."""
    args = [driver, poscar, fc, *map(str, SUPERCELL), *map(str, Q0)]
    args += [*map(str, G), str(n), str(L), *(f"{w:.12g}" for w in OMEGA)]
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = np.array(
        [
            [float(x) for x in line.split()]
            for line in out.stdout.splitlines()
            if line[:1].isdigit()
        ]
    )
    v = rows[:, 1::2] + 1j * rows[:, 2::2]
    q0 = np.asarray(Q0) @ b  # Cartesian (the reciprocal vectors' units)
    g = np.asarray(G) @ b
    shift = 2 * np.pi * (g @ q0 / (g @ g) - Q0[0]) * (L - 1)
    return v[:, :ndof], v[:, L * ndof :] * np.exp(-1j * shift)


def ours(section, n):
    """The same, from TresSerols: block (L - 1, 0) is almaBTE's (0, L -
    1)."""
    gm = phonon_greens_matrix(section.grid(n), OMEGA**2, supercell=L)
    Gm = gm.gamma_pv - 1j * np.pi * gm.gamma_delta
    ndof = Gm.shape[1] // L
    return (
        np.diagonal(Gm[:, :ndof, :ndof], axis1=1, axis2=2),
        np.diagonal(Gm[:, (L - 1) * ndof :, :ndof], axis1=1, axis2=2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("driver", help="the compiled greens1d_driver")
    p.add_argument("--nodes", type=int, nargs="+", default=[16, 32, 64])
    args = p.parse_args()
    data = os.path.join(LOWDIM_DATA, "graphene")
    poscar = os.path.join(data, "POSCAR")
    fc = os.path.join(data, "FORCE_CONSTANTS")
    ph = load(poscar, fc, SUPERCELL)
    # almaBTE's inputs: its isotope-averaged mass of carbon and its unit
    # conversion (phonopy's differ by 3e-5 and 3e-7, enough to move the van
    # Hove singularities by more than the codes differ)
    m = 12.0 * 0.989 + 13.003355 * 0.011
    ph.masses = [m] * len(ph.primitive.masses)
    section = Section(ph, Q0, [G], unit="rad/ps")
    section.scale = ALMABTE_EV_A2_AMU
    b = np.linalg.inv(ph.primitive.cell).T
    ndof = 3 * len(ph.primitive.masses)
    ref = ours(section, 4 * max(args.nodes))
    scale = [np.abs(r).max() for r in ref]

    def mean_error(e, r):
        # the mean absolute error over omega relative to the reference's
        # (the van Hove singularities, 1/sqrt, dominate any maximum or RMS)
        return np.mean(np.abs(e)) / np.mean(np.abs(r))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for k, n in enumerate(args.nodes):
        a = almabte(args.driver, poscar, fc, n, ndof, b)
        t = ours(section, n)
        same = np.abs(a[0] - t[0]).max() / scale[0]
        err_a = np.abs(a[1] - ref[1]).max(axis=1) / scale[1]
        err_t = np.abs(t[1] - ref[1]).max(axis=1) / scale[1]
        print(
            f"N = {n}: within a cell, almaBTE vs TresSerols {same:.1e} "
            f"(largest, relative); between cells 0 and {L - 1}, mean error "
            f"{mean_error(a[1] - ref[1], ref[1]):.1e} (almaBTE) and "
            f"{mean_error(t[1] - ref[1], ref[1]):.1e} (TresSerols)"
        )
        axes[1].semilogy(
            OMEGA, err_a, "--", color=f"C{k}", label=f"almaBTE, N = {n}"
        )
        axes[1].semilogy(
            OMEGA, err_t, color=f"C{k}", label=f"TresSerols, N = {n}"
        )
    tr = ref[0].sum(axis=1)
    axes[0].plot(OMEGA, tr.real, label=r"Re Tr $G_{00}$")
    axes[0].plot(OMEGA, tr.imag, label=r"Im Tr $G_{00}$")
    axes[0].set(
        xlabel=r"$\omega$ (rad/ps)",
        ylabel=r"(rad/ps)$^{-2}$",
        title=f"within a cell (TresSerols, N = {4 * max(args.nodes)})",
    )
    axes[0].legend()
    axes[1].set(
        xlabel=r"$\omega$ (rad/ps)",
        ylabel="largest error, relative",
        title=f"cells 0 and {L - 1}, against N = {4 * max(args.nodes)}",
    )
    axes[1].legend(fontsize=8)
    fig.savefig("tres_serols_almabte_line_crosscheck.pdf")


if __name__ == "__main__":
    main()
