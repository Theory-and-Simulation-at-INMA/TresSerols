"""
Example: a MoS2 monolayer with force constants that break rotational
invariance, and the same constants corrected.

The raw constants (lowdim_data/MoS2_monolayer/FORCE_CONSTANTS.fixed)
satisfy the translational sum rule but not the rotational ones (Born-Huang,
Huang): the flexural ZA branch comes out imaginary and linear next to
Gamma instead of W ~ q^4. TresSerols cannot fix the constants, but its
two-dimensional path detects it and warns; FORCE_CONSTANTS.rotational has
the rotational sum rules enforced with hiphive (see the data's README), and
then the run is clean. On 24 x 24 nodes, with the acoustic model at Gamma
(n_flexural=1):

1. The ZA branch along Gamma-M next to Gamma, raw and corrected (negative:
   imaginary).
2. The acoustic bands' count N(f) at low frequency (dominated by ZA)
   against the exact ray-by-ray
   reference from the corrected dynamical matrix: corrected with the model,
   corrected with plain bicubic patches, and raw with the model (the
   spurious imaginary region inflates it).
3. The DOS over the whole spectrum (corrected) against phonopy's
   tetrahedron method on the same nodes and on 600 x 600.

-> tres_serols_lowdim_mos2_demo.pdf

Data: lowdim_data/MoS2_monolayer. Run from the repository root:

    python3 validation/lowdim_mos2_demo.py
"""

from __future__ import annotations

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

from tres_serols import phonon_dos  # noqa: E402

N = 24
N_REF = 600
SUPERCELL = (7, 7, 1)


def za_along(ph, u):
    """Band 0's frequency (THz, negative when imaginary) at (u, 0, 0)."""
    dm = ph.dynamical_matrix
    out = []
    for x in u:
        dm.run([x, 0.0, 0.0])
        w = np.linalg.eigvalsh(dm.dynamical_matrix)[0]
        out.append(np.sign(w) * np.sqrt(abs(w)) * ph.unit_conversion_factor)
    return np.array(out)


def main():
    data = os.path.join(LOWDIM_DATA, "MoS2_monolayer")
    poscar = os.path.join(data, "POSCAR")
    raw = load(poscar, os.path.join(data, "FORCE_CONSTANTS.fixed"), SUPERCELL)
    fixed = load(
        poscar, os.path.join(data, "FORCE_CONSTANTS.rotational"), SUPERCELL
    )
    grids = {
        name: Section(ph, [0, 0, 0], [[1, 0, 0], [0, 1, 0]]).grid((N, N))
        for name, ph in (("raw", raw), ("corrected", fixed))
    }
    kw = dict(gamma_acoustic_radius=2, n_flexural=1)

    low = np.geomspace(0.03, 1.0, 10)  # THz
    runs = {}
    for name, grid in grids.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runs[name] = phonon_dos(grid, low, **kw)
        print(f"{name}: {len(caught)} warnings")
        for w in caught:
            print("   ", w.message)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = phonon_dos(grids["corrected"], low)
    exact = sum(layer_ray_N(fixed, low, band=b) for b in range(3))

    def za(r):  # the three acoustic bands, jointly modelled at Gamma
        return channels_N(r, range(3))

    for name, r in (
        ("corrected, model", runs["corrected"]),
        ("corrected, plain", plain),
        ("raw, model", runs["raw"]),
    ):
        print(
            f"acoustic N / exact - 1, {name}: "
            + " ".join(f"{x:+.1e}" for x in za(r) / exact - 1)
        )

    f = np.linspace(0.05, 15.0, 600)
    d = phonon_dos(grids["corrected"], f, **kw)
    ref = layer_dos(fixed, N_REF, f)
    tet = layer_dos(fixed, N, f)
    norm = np.mean(np.abs(ref))
    print(
        f"mean DOS error against phonopy on {N_REF}^2, relative: "
        f"{np.mean(np.abs(d.dos.total - ref)) / norm:.2e} (TresSerols, "
        f"{N}^2), {np.mean(np.abs(tet - ref)) / norm:.2e} (tetrahedra, "
        f"{N}^2)"
    )

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    u = np.linspace(0.0, 0.08, 81)
    ax[0].plot(u, za_along(raw, u), label="raw")
    ax[0].plot(u, za_along(fixed, u), label="corrected")
    ax[0].axhline(0.0, color="k", lw=0.5)
    ax[0].set(
        xlabel=r"$u_1$ (reduced, $\Gamma$ to M)",
        ylabel="ZA frequency (THz; < 0: imaginary)",
    )
    ax[0].legend()
    ax[1].loglog(low, za(runs["corrected"]), "o-", label="corrected, model")
    ax[1].loglog(low, za(plain), "s-", label="corrected, plain patches")
    ax[1].loglog(low, za(runs["raw"]), "^-", label="raw, model")
    ax[1].loglog(low, exact, "k--", label="exact (corrected)")
    ax[1].set(
        xlabel=r"$f$ (THz)",
        ylabel=r"acoustic count $N(f)$",
        title=f"{N}$^2$ nodes",
    )
    ax[1].legend()
    ax[2].plot(f, ref, "k", lw=1, label=f"phonopy, {N_REF}$^2$")
    ax[2].plot(f, tet, lw=0.8, label=f"phonopy, {N}$^2$")
    ax[2].plot(f, d.dos.total, lw=0.8, label=f"TresSerols, {N}$^2$")
    ax[2].set(
        xlabel=r"$f$ (THz)", ylabel="DOS (1/THz)", title="MoS$_2$, corrected"
    )
    ax[2].legend()
    fig.savefig("tres_serols_lowdim_mos2_demo.pdf")


if __name__ == "__main__":
    main()
