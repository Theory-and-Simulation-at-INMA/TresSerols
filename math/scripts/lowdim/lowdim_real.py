"""Data for the one- and two-dimensional chapters on real materials:
graphene, an MoS2 monolayer (raw and corrected force constants) and a WS2
(6,6) nanotube, from the repository's lowdim_data directory, with the
helpers of
examples/lowdim_phonopy.py. Frequencies f in THz, as phonopy gives them;
densities of states per THz and per cell.

Writes to math/data/:
  real_gr_dos.dat       f; graphene DOS: phonopy's tetrahedra on 600^2 and
                        24^2, the library on 24^2 with and without the mirror
                        sectors
  real_gr_pdos.dat      f; in-plane and out-of-plane projected DOS, phonopy
                        on 600^2 and the library on 24^2
  real_gr_low.dat       f; the three acoustic branches' N: exact (rays),
                        the library with the acoustic model and plain
  real_mos2_za.dat      u; the ZA branch along Gamma-M, raw and corrected
  real_mos2_low.dat     f; acoustic N: exact (corrected), corrected with the
                        model, plain, and raw with the model
  real_mos2_dos.dat     f; MoS2 (corrected) DOS: phonopy 600^2, 24^2, library
  real_ws2_low.dat      f; the four acoustic branches' N: dense sampling,
                        library with model, plain, phonopy's tetrahedra
  real_ws2_dos.dat      f; nanotube DOS: phonopy 4096 and 64, library 64
  real_summary.dat      the mean relative DOS errors (one row per case)
Takes tens of minutes and a few GB of memory (phonopy's 600^2 weights).
"""

import dataclasses
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, write_table  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from lowdim_mos2_demo import za_along  # noqa: E402
from lowdim_phonopy import (  # noqa: E402
    LOWDIM_DATA,
    Section,
    channels_N,
    layer_dos,
    layer_ray_N,
    load,
    mesh_dos,
)
from lowdim_ws2_nanotube_demo import acoustic_N  # noqa: E402

from tres_serols import layer_mirror, phonon_dos, phonon_pdos  # noqa: E402

SUMMARY = {"case": [], "library": [], "tetrahedra": []}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def rel(a, ref):
    return np.mean(np.abs(a - ref)) / np.mean(np.abs(ref))


def acoustic_bands(r):
    bands = [m["band"] for m in r.acoustic_models]
    if r.acoustic_joint:
        bands += list(r.acoustic_joint["bands"])
    return bands


def graphene():
    data = os.path.join(LOWDIM_DATA, "graphene")
    ph = load(
        os.path.join(data, "POSCAR"),
        os.path.join(data, "FORCE_CONSTANTS"),
        (9, 9, 1),
    )
    t0 = time.perf_counter()
    plain_grid = Section(ph, [0, 0, 0], [[1, 0, 0], [0, 1, 0]]).grid((24, 24))
    grid = dataclasses.replace(
        plain_grid,
        mirror=layer_mirror(
            ph.primitive.cell,
            ph.primitive.scaled_positions,
            ph.primitive.numbers,
        ),
    )
    kw = dict(gamma_acoustic_radius=2, n_flexural=1)
    f = np.linspace(0.05, 50.0, 1000)
    d = phonon_dos(grid, f, **kw)
    log(d.summary())
    d_nomirror = quiet(phonon_dos, plain_grid, f, **kw)
    ref = layer_dos(ph, 600, f)
    tet = layer_dos(ph, 24, f)
    log(f"graphene DOS: {time.perf_counter() - t0:.0f} s")
    write_table(
        "real_gr_dos",
        {
            "f": f,
            "ref": ref,
            "tet": tet,
            "ts": d.dos.total,
            "ts_nomirror": d_nomirror.dos.total,
        },
        "graphene, DOS (1/THz, 6 bands): phonopy tetrahedra on 600^2 (ref) and\n"
        "24^2 (tet), the library on 24^2 with the mirror sectors (ts) and without",
    )
    for case, a in (
        ("graphene 24^2", d.dos.total),
        ("graphene 24^2, no mirror sectors", d_nomirror.dos.total),
    ):
        SUMMARY["case"].append(case)
        SUMMARY["library"].append(rel(a, ref))
        SUMMARY["tetrahedra"].append(rel(tet, ref))
        log(f"{case}: {rel(a, ref):.2e}, tetrahedra {rel(tet, ref):.2e}")

    t0 = time.perf_counter()
    p = phonon_pdos(grid, f, **kw)
    proj = layer_dos(ph, 600, f, projected=True)
    write_table(
        "real_gr_pdos",
        {
            "f": f,
            "ref_in": proj[[0, 1, 3, 4]].sum(0),
            "ref_out": proj[[2, 5]].sum(0),
            "ts_in": p.pdos[[0, 1, 3, 4]].sum(0),
            "ts_out": p.pdos[[2, 5]].sum(0),
        },
        "graphene, projected DOS (1/THz): in plane (x, y of both atoms) and out\n"
        "of plane (z), phonopy on 600^2 and the library on 24^2",
    )
    log(f"graphene projected: {time.perf_counter() - t0:.0f} s")

    t0 = time.perf_counter()
    low = np.geomspace(0.05, 2.0, 12)
    exact = sum(layer_ray_N(ph, low, band=b) for b in range(3))
    model = phonon_dos(grid, low, **kw)
    plain = quiet(phonon_dos, grid, low)
    write_table(
        "real_gr_low",
        {
            "f": low,
            "exact": exact,
            "model": channels_N(model, acoustic_bands(model)),
            "plain": channels_N(plain, acoustic_bands(model)),
        },
        "graphene, N of the three acoustic branches: exact by rays, the library\n"
        "on 24^2 with the acoustic model (ZA flexural) and with plain patches",
    )
    log(f"graphene low frequency: {time.perf_counter() - t0:.0f} s")


def mos2():
    data = os.path.join(LOWDIM_DATA, "MoS2_monolayer")
    poscar = os.path.join(data, "POSCAR")
    raw = load(poscar, os.path.join(data, "FORCE_CONSTANTS.fixed"), (7, 7, 1))
    fixed = load(
        poscar, os.path.join(data, "FORCE_CONSTANTS.rotational"), (7, 7, 1)
    )
    u = np.linspace(0.0, 0.08, 81)
    write_table(
        "real_mos2_za",
        {"u": u, "raw": za_along(raw, u), "fixed": za_along(fixed, u)},
        "MoS2: ZA frequency (THz, negative when imaginary) along (u, 0, 0),\n"
        "raw force constants and corrected for rotational invariance",
    )
    t0 = time.perf_counter()
    grids = {
        name: Section(ph, [0, 0, 0], [[1, 0, 0], [0, 1, 0]]).grid((24, 24))
        for name, ph in (("raw", raw), ("fixed", fixed))
    }
    kw = dict(gamma_acoustic_radius=2, n_flexural=1)
    low = np.geomspace(0.03, 1.0, 10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw_model = phonon_dos(grids["raw"], low, **kw)
    for w in caught:
        log(f"MoS2 raw warning: {w.message}")
    model = phonon_dos(grids["fixed"], low, **kw)
    plain = quiet(phonon_dos, grids["fixed"], low)
    exact = sum(layer_ray_N(fixed, low, band=b) for b in range(3))
    write_table(
        "real_mos2_low",
        {
            "f": low,
            "exact": exact,
            "model": channels_N(model, range(3)),
            "plain": channels_N(plain, range(3)),
            "raw_model": channels_N(raw_model, range(3)),
        },
        "MoS2, N of the three acoustic branches (corrected constants): exact by\n"
        "rays, the library on 24^2 with the model and plain; the raw constants\n"
        "with the model",
    )
    f = np.linspace(0.05, 15.0, 600)
    d = phonon_dos(grids["fixed"], f, **kw)
    ref = layer_dos(fixed, 600, f)
    tet = layer_dos(fixed, 24, f)
    write_table(
        "real_mos2_dos",
        {"f": f, "ref": ref, "tet": tet, "ts": d.dos.total},
        "MoS2 (corrected), DOS (1/THz): phonopy 600^2 and 24^2, library 24^2",
    )
    SUMMARY["case"].append("MoS2 24^2 (corrected)")
    SUMMARY["library"].append(rel(d.dos.total, ref))
    SUMMARY["tetrahedra"].append(rel(tet, ref))
    log(
        f"MoS2: {rel(d.dos.total, ref):.2e}, tetrahedra {rel(tet, ref):.2e}, "
        f"{time.perf_counter() - t0:.0f} s"
    )


def ws2():
    data = os.path.join(LOWDIM_DATA, "WS2_nanotube_6_6")
    ph = load(
        os.path.join(data, "POSCAR"),
        os.path.join(data, "FORCE_CONSTANTS_pure.continuum"),
        (1, 1, 4),
    )
    t0 = time.perf_counter()
    grid = Section(ph, [0, 0, 0], [[0, 0, 1]]).grid(64)
    kw = dict(gamma_acoustic_radius=2, n_flexural=2)
    low = np.geomspace(0.005, 0.3, 14)
    model = phonon_dos(grid, low, **kw)
    log(model.summary())
    plain = quiet(phonon_dos, grid, low)
    exact = acoustic_N(ph, low)
    pitch = 1e-4
    w_tet = np.arange(low[0] - 0.5 * pitch, low[-1] + pitch, pitch)
    tet_N = np.interp(
        low, w_tet, np.cumsum(mesh_dos(ph, [1, 1, 64], w_tet)) * pitch
    )

    def acoustic(r):
        return sum(
            r.N.per_channel[c]
            for c, ch in enumerate(r.channels)
            if len(ch) == 1 and ch[0] < 4
        )

    write_table(
        "real_ws2_low",
        {
            "f": low,
            "exact": exact,
            "model": acoustic(model),
            "plain": acoustic(plain),
            "tet": tet_N,
        },
        "WS2 (6,6) nanotube, N of the four acoustic branches: dense sampling\n"
        "(8000 points), the library on 64 nodes with the model (two flexural)\n"
        "and plain, phonopy's tetrahedra on 64",
    )
    f = np.linspace(0.005, 14.0, 1400)
    d = phonon_dos(grid, f, **kw)
    ref = mesh_dos(ph, [1, 1, 4096], f)
    tet = mesh_dos(ph, [1, 1, 64], f)
    write_table(
        "real_ws2_dos",
        {"f": f, "ref": ref, "tet": tet, "ts": d.dos.total},
        "WS2 (6,6) nanotube, DOS (1/THz, 108 bands): phonopy 4096 and 64,\n"
        "library 64",
    )
    SUMMARY["case"].append("WS2 nanotube, 64 nodes")
    SUMMARY["library"].append(rel(d.dos.total, ref))
    SUMMARY["tetrahedra"].append(rel(tet, ref))
    log(
        f"WS2: {rel(d.dos.total, ref):.2e}, tetrahedra {rel(tet, ref):.2e}, "
        f"{time.perf_counter() - t0:.0f} s"
    )


def graphene_errors():
    """The DOS errors of real_gr_dos.dat averaged over windows of 0.5 THz
    (20 points), for plotting: real_gr_err.dat."""
    from common import read_table

    d = read_table("real_gr_dos")
    k = 20
    n = len(d["f"]) // k * k

    def avg(x):
        return np.abs(x[:n]).reshape(-1, k).mean(1)

    write_table(
        "real_gr_err",
        {
            "f": d["f"][:n].reshape(-1, k).mean(1),
            "tet": avg(d["tet"] - d["ref"]),
            "ts": avg(d["ts"] - d["ref"]),
            "ts_nomirror": avg(d["ts_nomirror"] - d["ref"]),
        },
        "graphene: |DOS - DOS(600^2)| averaged over windows of 0.5 THz",
    )


def main():
    graphene()
    graphene_errors()
    mos2()
    ws2()
    for k, v in zip(SUMMARY["case"], SUMMARY["library"]):
        log(f"summary: {k}: {v:.3e}")
    write_table(
        "real_summary",
        {
            "case": np.arange(len(SUMMARY["case"])),
            "library": SUMMARY["library"],
            "tetrahedra": SUMMARY["tetrahedra"],
        },
        "mean relative DOS errors against phonopy's dense reference:\n"
        + "\n".join(f"case {i}: {c}" for i, c in enumerate(SUMMARY["case"])),
    )


if __name__ == "__main__":
    main()
