"""
Example: a WS2 (6,6) armchair nanotube, a one-dimensional system of 36
atoms (108 branches), periodic along z.

Four acoustic branches meet at Gamma: longitudinal and torsional (W ~ q^2)
and a flexural doublet (W ~ q^4), which no cubic segment from Gamma can
follow (along the tube the Hermite cubic through W = W' = 0 is 2x^3 - x^2,
negative). With gamma_acoustic_radius=2 and n_flexural=2, TresSerols'
one-dimensional path models them next to Gamma, the flexural pair without
a q^2 term. On N nodes along the tube:

1. The acoustic count N(f) at low frequency (the four lowest branches)
   against dense sampling of the dynamical matrix: with the model, without
   it (plain cubic segments), and phonopy's linear tetrahedra on the same
   nodes.
2. The DOS over the whole spectrum against phonopy's tetrahedron method on
   the same nodes and on 1 x 1 x 4096 (the reference).

-> tres_serols_lowdim_ws2_nanotube_demo.pdf

Data: lowdim_data/WS2_nanotube_6_6 (the force constants corrected for the
invariances of a quasi-one-dimensional system, see its README). Run from
the repository root:

    python3 validation/lowdim_ws2_nanotube_demo.py
"""

from __future__ import annotations

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from lowdim_phonopy import LOWDIM_DATA, Section, load, mesh_dos  # noqa: E402

from tres_serols import phonon_dos  # noqa: E402

N = 64
N_REF = 4096
SUPERCELL = (1, 1, 4)


def acoustic_N(ph, f, n=8000):
    """The four lowest branches' count N(f) (up to 4), sampling half
    the zone densely (the other half by time reversal)."""
    dm = ph.dynamical_matrix
    factor = ph.unit_conversion_factor
    low = []
    for u in (np.arange(n) + 0.5) / (2 * n):
        dm.run([0.0, 0.0, u])
        w = np.linalg.eigvalsh(dm.dynamical_matrix)[:4]
        low.append(np.sign(w) * np.sqrt(abs(w)) * factor)
    low = np.array(low)
    return np.array([(low < w).sum() / n for w in f])


def main():
    data = os.path.join(LOWDIM_DATA, "WS2_nanotube_6_6")
    ph = load(
        os.path.join(data, "POSCAR"),
        os.path.join(data, "FORCE_CONSTANTS_pure.continuum"),
        SUPERCELL,
    )
    grid = Section(ph, [0, 0, 0], [[0, 0, 1]]).grid(N)
    kw = dict(gamma_acoustic_radius=2, n_flexural=2)

    low = np.geomspace(0.005, 0.3, 14)  # THz
    model = phonon_dos(grid, low, **kw)
    print(model.summary())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the plain segments' warning
        plain = phonon_dos(grid, low)
    exact = acoustic_N(ph, low)
    pitch = 1e-4
    w_tet = np.arange(low[0] - 0.5 * pitch, low[-1] + pitch, pitch)
    tet_dos = mesh_dos(ph, [1, 1, N], w_tet)
    tet_N = np.interp(low, w_tet, np.cumsum(tet_dos) * pitch)

    def acoustic(r):  # bands 0 to 3
        return sum(
            r.N.per_channel[c]
            for c, ch in enumerate(r.channels)
            if len(ch) == 1 and ch[0] < 4
        )

    for name, n_ in (
        ("model", acoustic(model)),
        ("plain", acoustic(plain)),
        ("tetrahedra", tet_N),
    ):
        print(
            f"acoustic N / exact - 1, {name}: "
            + " ".join(f"{x:+.1e}" for x in n_ / exact - 1)
        )

    f = np.linspace(0.005, 14.0, 1400)
    d = phonon_dos(grid, f, **kw)
    ref = mesh_dos(ph, [1, 1, N_REF], f)
    tet = mesh_dos(ph, [1, 1, N], f)
    norm = np.mean(np.abs(ref))
    print(
        f"mean DOS error against phonopy on {N_REF} nodes, relative: "
        f"{np.mean(np.abs(d.dos.total - ref)) / norm:.2e} (TresSerols, "
        f"{N}), {np.mean(np.abs(tet - ref)) / norm:.2e} (tetrahedra, {N})"
    )

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax[0].loglog(
        low, np.abs(acoustic(model) / exact - 1), "o-", label="acoustic model"
    )
    ax[0].loglog(
        low,
        np.abs(acoustic(plain) / exact - 1),
        "s-",
        label="plain cubic segments",
    )
    ax[0].loglog(
        low, np.abs(tet_N / exact - 1), "^-", label="phonopy tetrahedra"
    )
    ax[0].set(
        xlabel=r"$f$ (THz)",
        ylabel=r"acoustic $|N / N_\mathrm{exact} - 1|$",
        title=f"{N} nodes",
    )
    ax[0].legend()
    ax[1].plot(f, ref, "k", lw=1, label=f"phonopy, {N_REF}")
    ax[1].plot(f, tet, lw=0.8, label=f"phonopy, {N}")
    ax[1].plot(f, d.dos.total, lw=0.8, label=f"TresSerols, {N}")
    ax[1].set(
        xlabel=r"$f$ (THz)",
        ylabel="DOS (1/THz)",
        title="WS$_2$ (6,6) nanotube",
        yscale="log",
        ylim=(1e-2, None),
    )
    ax[1].legend()
    fig.savefig("tres_serols_lowdim_ws2_nanotube_demo.pdf")


if __name__ == "__main__":
    main()
