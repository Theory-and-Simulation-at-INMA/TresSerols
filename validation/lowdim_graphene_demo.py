"""
Example: graphene's phonon DOS from 24 x 24 nodes in two dimensions.

TresSerols' two-dimensional path, with the acoustic model at Gamma (ZA
marked flexural: n_flexural=1), the bands sorted within the sectors of
graphene's horizontal mirror (layer_mirror: the out-of-plane ZA and ZO
apart from the in-plane bands, which they cross exactly), and the pairs of
bands that touch within a sector through their 2 x 2 blocks (the
eigenvectors and velocity matrices on the nodes), against phonopy's
tetrahedron method on the same 24 x 24 nodes and on 600 x 600 (the
reference):

1. The DOS over the whole spectrum, and its error.
2. The in-plane and out-of-plane projected DOS (x + y and z over both
   atoms), against phonopy's on 600 x 600.
3. At low frequency, the count N(f) of the three acoustic branches
   (dominated by the flexural ZA, whose W ~ q^4 no bicubic patch can follow
   from Gamma) against an exact ray-by-ray reference from the dynamical
   matrix: with the model (with the eigenvectors, the acoustic bands'
   block) and without it (plain patches).

-> tres_serols_lowdim_graphene_demo.pdf

Data: data/graphene. Run from the repository root:

    python3 validation/lowdim_graphene_demo.py
"""

from __future__ import annotations

import dataclasses
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from lowdim_phonopy import (  # noqa: E402
    LOWDIM_DATA,
    Section,
    channels_N,
    layer_dos,
    layer_ray_N,
    load,
)

from tres_serols import layer_mirror, phonon_dos, phonon_pdos  # noqa: E402

N = 24
N_REF = 600
SUPERCELL = (9, 9, 1)


def main():
    data = os.path.join(LOWDIM_DATA, "graphene")
    ph = load(
        os.path.join(data, "POSCAR"),
        os.path.join(data, "FORCE_CONSTANTS"),
        SUPERCELL,
    )
    grid = dataclasses.replace(
        Section(ph, [0, 0, 0], [[1, 0, 0], [0, 1, 0]]).grid((N, N)),
        mirror=layer_mirror(
            ph.primitive.cell,
            ph.primitive.scaled_positions,
            ph.primitive.numbers,
        ),
    )
    f = np.linspace(0.05, 50.0, 1000)  # THz
    kw = dict(gamma_acoustic_radius=2, n_flexural=1)
    d = phonon_dos(grid, f, **kw)
    print(d.summary())
    ref = layer_dos(ph, N_REF, f)
    tet = layer_dos(ph, N, f)
    norm = np.mean(np.abs(ref))
    print(
        f"mean DOS error against phonopy on {N_REF}^2, relative: "
        f"{np.mean(np.abs(d.dos.total - ref)) / norm:.2e} (TresSerols, "
        f"{N}^2), {np.mean(np.abs(tet - ref)) / norm:.2e} (tetrahedra, "
        f"{N}^2)"
    )

    p = phonon_pdos(grid, f, **kw)
    proj = layer_dos(ph, N_REF, f, projected=True)
    inplane = p.pdos[[0, 1, 3, 4]].sum(axis=0)
    out = p.pdos[[2, 5]].sum(axis=0)
    ref_in = proj[[0, 1, 3, 4]].sum(axis=0)
    ref_out = proj[[2, 5]].sum(axis=0)

    low = np.geomspace(0.05, 2.0, 12)
    exact = sum(layer_ray_N(ph, low, band=b) for b in range(3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the plain patches' warning
        plain = phonon_dos(grid, low)
    model = phonon_dos(grid, low, **kw)

    # the acoustic bands, in the run's numbering (by sector: TA and LA
    # first, modelled jointly, ZA first among the odd bands)
    bands = [m.band for m in model.lowdim.acoustic_models]
    if model.lowdim.acoustic_joint:
        bands += list(model.lowdim.acoustic_joint.bands)

    def acoustic(r):
        return channels_N(r, bands)

    for name, r in (("model", model), ("plain", plain)):
        e = np.abs(acoustic(r) / exact - 1)
        print(
            f"acoustic N(f), {name}: relative errors "
            + " ".join(f"{x:.1e}" for x in e)
        )

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    ax[0, 0].plot(f, ref, "k", lw=1, label=f"phonopy, {N_REF}$^2$")
    ax[0, 0].plot(f, tet, lw=0.8, label=f"phonopy, {N}$^2$")
    ax[0, 0].plot(f, d.dos.total, lw=0.8, label=f"TresSerols, {N}$^2$")
    ax[0, 0].set(xlabel=r"$f$ (THz)", ylabel="DOS (1/THz)", title="graphene")
    ax[0, 0].legend()
    ax[0, 1].plot(f, np.abs(tet - ref), lw=0.8, label=f"phonopy, {N}$^2$")
    ax[0, 1].plot(
        f, np.abs(d.dos.total - ref), lw=0.8, label=f"TresSerols, {N}$^2$"
    )
    ax[0, 1].set(
        xlabel=r"$f$ (THz)",
        yscale="log",
        ylabel=f"|DOS - DOS({N_REF}$^2$)| (1/THz)",
    )
    ax[0, 1].legend()
    ax[1, 0].plot(f, ref_in, "k", lw=1, label="in plane, phonopy")
    ax[1, 0].plot(f, inplane, lw=0.8, label="in plane, TresSerols")
    ax[1, 0].plot(f, ref_out, "k--", lw=1, label="out of plane, phonopy")
    ax[1, 0].plot(f, out, lw=0.8, label="out of plane, TresSerols")
    ax[1, 0].set(xlabel=r"$f$ (THz)", ylabel="projected DOS (1/THz)")
    ax[1, 0].legend()
    ax[1, 1].loglog(
        low, np.abs(acoustic(model) / exact - 1), "o-", label="acoustic model"
    )
    ax[1, 1].loglog(
        low,
        np.abs(acoustic(plain) / exact - 1),
        "s-",
        label="plain bicubic patches",
    )
    ax[1, 1].set(
        xlabel=r"$f$ (THz)",
        ylabel=r"acoustic: $|N / N_\mathrm{exact} - 1|$",
        title=f"{N}$^2$ nodes",
    )
    ax[1, 1].legend()
    fig.savefig("tres_serols_lowdim_graphene_demo.pdf")


if __name__ == "__main__":
    main()
