"""Measurements behind BlockOptions(resolve_conflicts): per-cube
interpolation errors of the per-band patches and of the pair model
against the exact bands, the gain of each pair in each cube, the plan
without the rule (cubes needing two pairs that share a band integrated
per band) rebuilt from the pairs' needs, and the best choice of pairs.

Crystals: silicon (data/silicon), BAs (data/bas, untracked), TiNiSn
(data/tinisn, untracked); 12^3 grids."""

import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [os.path.join(ROOT, "tests")]

from tres_serols import BandGrid  # noqa: E402
from tres_serols import _core  # noqa: E402
from tres_serols._degeneracy import (  # noqa: E402
    diagnose_degeneracies,
    plan_channels,
)

# 4-point Gauss-Legendre on [0, 1]
_x, _ = np.polynomial.legendre.leggauss(4)
PTS = 0.5 * (_x + 1.0)
POW = PTS[:, None] ** np.arange(4)[None, :]  # (4 points, 4 powers)


def evaluate(c):
    """Tricubic power-basis patches c (..., 4, 4, 4) at the 4^3 points."""
    return np.einsum("...ijk,ai,bj,ck->...abc", c, POW, POW, POW)


def load_silicon():
    import phonopy

    data = os.path.join(ROOT, "data", "silicon")
    return phonopy.load(
        unitcell_filename=os.path.join(data, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(data, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )


def load_bas():
    """Pristine cubic BAs (data/bas: Fava et al. 2021, 5x5x5 supercell),
    force constants symmetrized by phonopy."""
    import phonopy
    from phonopy.interface.calculator import read_crystal_structure

    data = os.path.join(ROOT, "data", "bas")
    cell, _ = read_crystal_structure(os.path.join(data, "POSCAR"))
    # the POSCAR cell is the primitive one: keep its basis
    ph = phonopy.Phonopy(
        cell,
        supercell_matrix=np.diag([5, 5, 5]),
        primitive_matrix="P",
        log_level=0,
    )
    ph.force_constants = np.load(os.path.join(data, "FORCE_CONSTANTS.npz"))[
        "force_constants"
    ]
    ph.symmetrize_force_constants()
    return ph


def load_tinisn():
    """TiNiSn (PhononDB, data/tinisn, not distributed), as in
    validation/phonopy_tinisn_demo.py (no non-analytic correction)."""
    import phonopy

    return phonopy.load(
        os.path.join(ROOT, "data", "tinisn", "phonopy_params.yaml.xz"),
        is_nac=False,
        log_level=0,
    )


LOADERS = {"silicon": load_silicon, "bas": load_bas, "tinisn": load_tinisn}


def phonopy_case(ph, N=12, radius=2):
    """Grid data on N^3 and the exact bands at any q."""
    from tres_serols import phonopy_grid

    g = phonopy_grid(ph, N)
    scale = (2.0 * np.pi * ph.unit_conversion_factor) ** 2
    dm = ph.dynamical_matrix
    n = g.values.shape[0]

    def exact(q):
        out = np.empty((len(q), n))
        for i, qi in enumerate(q):
            dm.run(qi)
            out[i] = np.linalg.eigvalsh(dm.dynamical_matrix) * scale
        return out

    return (
        g.values,
        g.gradients,
        g.eigenvectors,
        g.velocity_matrices,
        exact,
        radius,
    )


def cases(name):
    return phonopy_case(LOADERS[name]())


def best_pairs(gain):
    """Per cube, the set of pairs (b, b+1) sharing no band with the largest
    total gain: gain (n_pairs, n_cubes), >= 0. Returns the chosen mask."""
    n_pairs, nc = gain.shape
    # value[b + 1]: the best total with pairs 0..b-1 (path matching:
    # taking pair b excludes pair b-1, which shares band b)
    value = np.zeros((n_pairs + 1, nc))
    take = np.zeros((n_pairs, nc), bool)
    for b in range(n_pairs):
        with_b = (value[b - 1] if b >= 1 else 0.0) + gain[b]
        without = value[b]
        take[b] = with_b > without
        value[b + 1] = np.maximum(with_b, without)
    chosen = np.zeros((n_pairs, nc), bool)
    for c in range(nc):
        b = n_pairs - 1
        while b >= 0:
            if take[b, c]:
                chosen[b, c] = True
                b -= 2
            else:
                b -= 1
    return chosen


def measure(name):
    """The grid data, the per-band errors (n, n_cubes), the gain of each
    pair in each cube (n - 1, n_cubes; 0 where not isolated), the
    diagnosis and the plan without the rule."""
    W, gW, U, V, exact, radius = cases(name)
    n = W.shape[0]
    shape = W.shape[1:]
    nc = int(np.prod(shape))
    idx = np.stack(np.unravel_index(np.arange(nc), shape), -1)
    u = np.stack(np.meshgrid(PTS, PTS, PTS, indexing="ij"), -1).reshape(-1, 3)
    q = ((idx[:, None, :] + u[None]) / np.array(shape)).reshape(-1, 3)
    Wex = np.moveaxis(exact(q).reshape(nc, 4, 4, 4, n), -1, 0)
    P = _core.band_patches(
        W,
        gW,
        np.array([[b, *i] for b in range(n) for i in idx], dtype=np.int64),
    ).reshape(n, nc, 4, 4, 4)
    e_band = np.abs(evaluate(P) - Wex).max(axis=(-3, -2, -1))

    # the acoustic block's cubes: within `radius` cubes of Gamma
    d = np.minimum(idx, np.array(shape) - 1 - idx)
    acoustic = (
        d.max(axis=1) < radius + 1 if radius >= 1 else (np.zeros(nc, bool))
    )

    gain = np.zeros((n - 1, nc))
    for b in range(n - 1):
        S, v, overlap, _ = _core.pair_patches(W, gW, U, V, b, None, True)
        Sv = evaluate(S.reshape(nc, 4, 4, 4))
        vv = np.sqrt((evaluate(v.reshape(nc, 3, 4, 4, 4)) ** 2).sum(1))
        e_lo = np.abs(0.5 * (Sv - vv) - Wex[b]).max(axis=(-3, -2, -1))
        e_hi = np.abs(0.5 * (Sv + vv) - Wex[b + 1]).max(axis=(-3, -2, -1))
        ok = overlap.reshape(-1) >= 0.5
        if b <= 2:  # a pair with an acoustic band
            ok &= ~acoustic
        gain[b] = np.where(ok, e_band[b] + e_band[b + 1] - e_lo - e_hi, 0)

    report = diagnose_degeneracies(BandGrid(W, gW))
    plan = plan_channels(report, n)
    return dict(
        W=W,
        U=U,
        shape=shape,
        e_band=e_band,
        gain=gain,
        report=report,
        plan=plan,
    )


def corners(shape):
    """(n_cubes, 8) flat node indices of each cube's corners."""
    nc = int(np.prod(shape))
    idx = np.stack(np.unravel_index(np.arange(nc), shape), -1)
    out = []
    for d in np.ndindex(2, 2, 2):
        c = (idx + np.array(d)) % np.array(shape)
        out.append(np.ravel_multi_index(c.T, shape))
    return np.stack(out, -1)


def resolve(need, decide):
    """The plan from per-pair needs (n_pairs, n_cubes): a cube needing two
    adjacent pairs asks decide(b, mask) -> (keep_lower, keep_upper,
    triple), masks over the cubes needing pairs b and b+1; a pair is kept
    where no adjacent pair is still needed. Returns (selected, triple,
    conflict)."""
    need = need.copy()
    n_pairs, nc = need.shape
    triple = np.zeros(nc, bool)
    for b in range(n_pairs - 1):
        both = need[b] & need[b + 1]
        keep_lo, keep_hi, tri = decide(b, both)
        triple |= both & tri
        need[b + 1] &= ~(both & keep_lo & ~tri)
        need[b] &= ~(both & keep_hi & ~tri)
    selected = need.copy()
    conflict = np.zeros(nc, bool)
    for b in range(n_pairs):
        clash = np.zeros(nc, bool)
        if b > 0:
            clash |= need[b - 1]
        if b + 1 < n_pairs:
            clash |= need[b + 1]
        selected[b] &= ~clash & ~triple
        conflict |= need[b] & clash
    return selected, triple, conflict & ~triple


def pair_needs(report, shape):
    """(n_pairs, n_cubes): whether each pair needs each cube (a corner in
    the pair's extended contact)."""
    corner = corners(shape)
    return np.stack(
        [
            np.asarray(c.extended_mask, bool).reshape(-1)[corner].any(1)
            for c in report.contacts
        ]
    )


def corner_gaps(W, shape):
    """(n_pairs, n_cubes): the smallest gap of each pair at each cube's
    corners."""
    n = W.shape[0]
    flat = W.reshape(n, -1)
    corner = corners(shape)
    return np.stack(
        [(flat[b + 1] - flat[b])[corner].min(1) for b in range(n - 1)]
    )
