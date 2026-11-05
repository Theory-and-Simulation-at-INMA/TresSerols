"""The per-band engine against algoim's quadrature (R. I. Saye, J. Comput.
Phys. 448, 110720 (2022)) on 60 Si cubes, from captured data: no algoim
here.

tests/reference/algoim_si_cubes.npz holds the patches (value-sorted bands
of Si on a Γ-centred 12³ grid, phonopy force constants), 12 energies each,
and algoim's N and g of each whole cube at q = 24 and q = 40 (their
difference is algoim's own error: below 6e-8 in N and 3e-4 of the cube's
largest g). The first 40 cubes are certified at max_depth = 6, the last 20
have uncertified leaves there. Captured with algoim at commit da1d814 of
github.com/algoim/algoim by math/scripts/engine/algoim_reference.py on the
branch fold-aware-leaves (956b78f), which builds the oracle.
"""

import os

import numpy as np

from tres_serols import _core

DATA = os.path.join(
    os.path.dirname(__file__), "reference", "algoim_si_cubes.npz"
)


def _errors(rows):
    d = np.load(DATA)
    eN, eg = [], []
    for c, e, n40, g40 in zip(
        d["coeffs"][rows], d["energies"][rows], d["N40"][rows], d["g40"][rows]
    ):
        N, _, g = _core.integrate_patches(c[None], e, 6)
        eN.append(np.abs(np.asarray(N) - n40).max())
        eg.append((np.abs(np.asarray(g) - g40) / g40.max()).max())
    return max(eN), max(eg)


def test_certified_cubes_match_algoim():
    # N in units of the cube's volume, g of the cube's largest g
    eN, eg = _errors(slice(0, 40))
    assert eN < 1e-4
    assert eg < 2e-3


def test_cubes_with_uncertified_leaves_match_algoim():
    eN, eg = _errors(slice(40, 60))
    assert eN < 1e-5
    assert eg < 5e-3
