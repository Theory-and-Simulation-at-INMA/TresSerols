"""Data for the section on electronic bands (chapter 13): the electronic
density of states of silicon from the VASP energies and velocities on a
Gamma-centred 17^3 mesh (BoltzTraP2's data/Si.vasp), by the library's
per-band engine and by BoltzTraP2's histogram, as in
examples/boltztrap2_si_dos.py.

Writes to math/data/:
  el_si_dos.dat   E - E_VBM (eV); the library's DOS (states per eV and
                  cell, one state per band, spin not counted)
  el_si_btp.dat   the centres of BoltzTraP2's bins and its DOS, same units

Needs BoltzTraP2 and its data directory, given by the environment variable
BOLTZTRAP2_DATA (default ../boltztrap2/data); run from the repository root
with BoltzTraP2 installed, e.g.

    uv run --no-sync --with-editable ../boltztrap2 python math/scripts/engine/electrons.py
"""

import os
import sys

import numpy as np
from BoltzTraP2 import bandlib as BL
from BoltzTraP2 import dft, fite, sphere
from BoltzTraP2.units import eV

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, write_table  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from boltztrap2_si_dos import LPFAC, N, nodes  # noqa: E402

from tres_serols import band_dos  # noqa: E402


def main():
    data_dir = os.environ.get(
        "BOLTZTRAP2_DATA", os.path.join(REPO, "..", "boltztrap2", "data")
    )
    data = dft.DFTData(os.path.join(data_dir, "Si.vasp"), derivatives=True)
    eq = sphere.get_equivalences(
        data.atoms, data.magmom, LPFAC * len(data.kpoints)
    )
    coeffs = fite.fitde3D(data, eq)
    lattvec = data.get_lattvec()

    e, v = fite.getBands(data.kpoints, eq, lattvec, coeffs)
    dv = np.abs(v.transpose(2, 1, 0) - data.mommat.real).max(axis=2) / eV
    print(
        f"{len(data.kpoints)} irreducible points, {data.ebands.shape[0]} bands, "
        f"{len(eq)} stars; fit against DFT: energies within "
        f"{np.abs(e - data.ebands).max() / eV:.1e} eV, velocities within "
        f"{np.median(dv):.1e} eV bohr (median), {dv.max():.1e} (largest)",
        file=sys.stderr,
    )
    grid = nodes(eq, coeffs, N)

    vbm = data.ebands[: int(data.nelect) // 2].max() / eV
    cbm = data.ebands[int(data.nelect) // 2 :].min() / eV
    E = np.linspace(-13.0, 5.0, 1801)
    tri = band_dos(grid, E + vbm).dos.total

    eband, vvband, _ = fite.getBTPbands(eq, coeffs, lattvec)
    eps, dos, _, _ = BL.BTPDOS(
        eband, vvband, erange=((E[0] + vbm) * eV, (E[-1] + vbm) * eV)
    )
    eps = eps / eV - vbm
    dos = dos * eV
    de = eps[1] - eps[0]
    print(
        f"gap on the DFT mesh {cbm - vbm:.3f} eV; BoltzTraP2: "
        f"{eband.shape[1]} FFT points, {eps.size} bins of {de * 1000:.0f} meV",
        file=sys.stderr,
    )
    for name, x, d, w in (
        ("TresSerols", E, tri, E[1] - E[0]),
        ("BoltzTraP2", eps, dos, de),
    ):
        print(
            f"{name}: states below E_VBM {d[x <= 0].sum() * w:.4f}",
            file=sys.stderr,
        )
    write_table(
        "el_si_dos",
        {"E": E, "g": tri},
        "Si electrons, VASP 17^3 energies and velocities: the library's DOS\n"
        "(states per eV and cell, one per band) against E - E_VBM (eV)",
    )
    write_table(
        "el_si_btp",
        {"E": eps, "g": dos},
        "Si electrons, the same data: BoltzTraP2's histogram DOS (bin centres)",
    )


if __name__ == "__main__":
    main()
