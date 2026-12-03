"""
Example: the electronic DOS of silicon from VASP band energies and
velocities (LVEL = .TRUE.), TresSerols' per-band engine against
BoltzTraP2, both from the same 17 x 17 x 17 calculation.

The data: Si.vasp in BoltzTraP2's data directory, a Gamma-centered 17^3 mesh
(165 irreducible points, 8 bands) with the band velocities.

- BoltzTraP2: its smoothed-Fourier interpolation fitted to the energies
  and the velocities (fitde3D with the derivatives), evaluated on its FFT
  mesh and histogrammed (BTPDOS).
- TresSerols: band_dos on the full Gamma-centered 17^3 mesh. The energies
  and reduced-coordinate gradients at its nodes come from the same fit,
  which passes through the DFT data (the energies to 1e-7 eV, and the
  velocities except at degeneracies, where VASP's per-band velocities split
  the subspace arbitrarily), so the fit only unfolds the irreducible points
  onto the full mesh; on the mesh it is a Fourier series, evaluated
  exactly by FFT.

-> tres_serols_si_dos.pdf

Needs BoltzTraP2, of the dev dependency group (`uv sync` installs it), and
the data directory of its source tree (https://gitlab.com/sousaw/BoltzTraP2;
the package does not ship it). Run from the repository root, e.g. with that
tree next to it:

    uv run python validation/boltztrap2_si_dos.py ../boltztrap2/data
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from BoltzTraP2 import bandlib as BL  # noqa: E402
from BoltzTraP2 import dft, fite, sphere  # noqa: E402
from BoltzTraP2.units import eV  # noqa: E402

from tres_serols import BandGrid, band_dos  # noqa: E402

#: BoltzTraP2's usual ratio of interpolation coefficients to k-points
LPFAC = 5
N = 17
#: the two curves' colors, and the text's
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#2b2b29"


def nodes(eq, coeffs, n):
    """Energies (eV) and reduced-coordinate gradients (eV) of the fit on the
    Gamma-centered n^3 mesh, as a BandGrid: E(u) = sum_s c_s / |s| sum_{R in
    s} exp(2 pi i u . R) over the stars s, on the mesh u = j / n an FFT of
    the coefficients folded to R mod n (and dE/du_a one of 2 pi i R_a times
    them)."""
    R = np.vstack(eq)
    w = np.concatenate([np.full(len(s), 1.0 / len(s)) for s in eq])
    star = np.concatenate([np.full(len(s), i) for i, s in enumerate(eq)])
    idx = tuple(np.mod(R, n).astype(int).T)

    def fold(x):
        a = np.zeros((n, n, n), dtype=complex)
        np.add.at(a, idx, x)
        return np.fft.ifftn(a).real * n**3

    E, G = [], []
    for c in coeffs:
        cw = c[star] * w
        E.append(fold(cw))
        G.append(
            np.stack(
                [fold(2j * np.pi * R[:, k] * cw) for k in range(3)], axis=-1
            )
        )
    return BandGrid(np.array(E) / eV, np.array(G) / eV)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("data", help="BoltzTraP2's data directory")
    args = p.parse_args()

    data = dft.DFTData(os.path.join(args.data, "Si.vasp"), derivatives=True)
    eq = sphere.get_equivalences(
        data.atoms, data.magmom, LPFAC * len(data.kpoints)
    )
    coeffs = fite.fitde3D(data, eq)
    lattvec = data.get_lattvec()

    # the fit at the DFT points, and the FFT nodes against getBands
    e, v = fite.getBands(data.kpoints, eq, lattvec, coeffs)
    dv = np.abs(v.transpose(2, 1, 0) - data.mommat.real).max(axis=2) / eV
    print(
        f"fit against DFT: energies within "
        f"{np.abs(e - data.ebands).max() / eV:.1e} eV; velocities within "
        f"{np.median(dv):.1e} eV bohr (median), {dv.max():.1e} (largest, "
        f"at degenerate points)"
    )
    grid = nodes(eq, coeffs, N)
    j = np.random.default_rng(0).integers(0, N, size=(50, 3))
    e, _ = fite.getBands(j / N, eq, lattvec, coeffs)
    print(
        "FFT nodes against getBands: {:.1e} eV".format(
            np.abs(grid.values[:, j[:, 0], j[:, 1], j[:, 2]] - e / eV).max()
        )
    )

    vbm = data.ebands[: int(data.nelect) // 2].max() / eV
    E = np.linspace(-13.0, 5.0, 1801)  # eV from the valence-band maximum
    tri = band_dos(grid, E + vbm).dos.total

    # BoltzTraP2's DOS on its FFT mesh, per eV and band as TresSerols',
    # with the bins it chooses itself
    eband, vvband, _ = fite.getBTPbands(eq, coeffs, lattvec)
    eps, dos, _, _ = BL.BTPDOS(
        eband, vvband, erange=((E[0] + vbm) * eV, (E[-1] + vbm) * eV)
    )
    eps = eps / eV - vbm
    dos = dos * eV
    print(
        f"BoltzTraP2: {eband.shape[1]} points on its FFT mesh, "
        f"{eps.size} bins of {(eps[1] - eps[0]) * 1000:.0f} meV"
    )
    for name, x, d in (("TresSerols", E, tri), ("BoltzTraP2", eps, dos)):
        print(
            f"{name}: states below E_VBM "
            f"{d[x <= 0].sum() * (x[1] - x[0]):.4f} (4 valence bands)"
        )

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": "#9a9a95",
            "axes.labelcolor": INK,
            "xtick.color": "#5c5c58",
            "ytick.color": "#5c5c58",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    top, low = fig.subfigures(2, 1, height_ratios=[1.35, 1])
    ax = top.subplots()
    zoom = low.subplots(1, 2)
    # (BTPDOS returns the bins' centers)
    edges = np.append(
        eps - 0.5 * (eps[1] - eps[0]), eps[-1] + 0.5 * (eps[1] - eps[0])
    )
    btp_label = (
        f"BoltzTraP2: histogram of {eband.shape[1]} FFT points, "
        f"{(eps[1] - eps[0]) * 1000:.0f} meV bins"
    )
    tri_label = f"TresSerols: {N}³ nodes"
    for a, lo, hi in (
        (ax, E[0], E[-1]),
        (zoom[0], -1.5, 0.2),
        (zoom[1], 0.4, 2.0),
    ):
        a.stairs(dos, edges, color=ORANGE, lw=0.9, label=btp_label)
        a.plot(E, tri, color=BLUE, lw=1.1, label=tri_label)
        a.axvline(0.0, color="#c9c8c2", lw=0.8, zorder=0)
        a.grid(axis="y", color="#ebeae6", lw=0.6)
        a.set(
            xlim=(lo, hi), ylim=(0, None), xlabel=r"$E - E_\mathrm{VBM}$ (eV)"
        )
    ax.set(
        ylabel="DOS (states/eV per band and cell)",
        title="Si: electronic DOS from VASP energies and velocities "
        f"on a {N}³ mesh",
    )
    ax.legend(frameon=False, loc="upper left")
    zoom[0].set(
        ylabel="DOS (states/eV per band and cell)",
        title="valence-band edge",
        ylim=(0, 0.45),
    )
    zoom[1].set(title="conduction-band edge", ylim=(0, 0.45))
    fig.savefig("tres_serols_si_dos.pdf")


if __name__ == "__main__":
    main()
