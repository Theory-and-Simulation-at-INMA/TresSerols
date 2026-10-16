"""Si phonon dispersion along Γ–X–W–K–Γ–L (fcc high-symmetry path).

Writes math/data/si_dispersion.dat: the path coordinate s (in Å⁻¹, with the
2π-free reciprocal vectors of the code) and omega_1..omega_6 in rad/ps, and
math/data/si_dispersion_ticks.dat: the positions of the labelled points.
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import load_silicon, silicon_omega, write_table  # noqa: E402

POINTS = {
    "G": (0.0, 0.0, 0.0),
    "X": (0.5, 0.0, 0.5),
    "W": (0.5, 0.25, 0.75),
    "K": (0.375, 0.375, 0.75),
    "L": (0.5, 0.5, 0.5),
}
PATH = ["G", "X", "W", "K", "G", "L"]
PER_SEGMENT = 120


def main():
    ph = load_silicon()
    b = np.linalg.inv(ph.primitive.cell).T  # rows: reciprocal vectors, 1/Å
    q, s, ticks = [], [], [0.0]
    s0 = 0.0
    for a, c in zip(PATH[:-1], PATH[1:]):
        qa, qc = np.array(POINTS[a]), np.array(POINTS[c])
        length = np.linalg.norm((qc - qa) @ b)
        t = np.linspace(0.0, 1.0, PER_SEGMENT + 1)
        q.append(qa + t[:, None] * (qc - qa))
        s.append(s0 + t * length)
        s0 += length
        ticks.append(s0)
    q, s = np.concatenate(q), np.concatenate(s)
    omega = silicon_omega(ph, q)
    cols = {"s": s}
    for n in range(omega.shape[1]):
        cols[f"w{n + 1}"] = omega[:, n]
    write_table(
        "si_dispersion",
        cols,
        "Si phonon dispersion (phonopy example data), omega in rad/ps,\n"
        "s along G-X-W-K-G-L in 1/Angstrom (2pi-free reciprocal vectors)",
    )
    write_table("si_dispersion_ticks", {"s": np.array(ticks)})


if __name__ == "__main__":
    main()
