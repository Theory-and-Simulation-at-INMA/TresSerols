"""
End-to-end tests on non-cubic (Na, Nb, Nc) grids: the automatic driver
with pair blocks, the acoustic block at Gamma and symmetry-based detection,
on a tetragonal spring crystal (c/a = 1.6) where a grid with fewer points
along c* is the natural choice.
"""

import numpy as np
import pytest
from fixtures import per_band, phonon_both, tetragonal_crystal

from tres_serols import BandGrid, PhononGrid
from tres_serols.symmetry import CrystalSymmetry, check_grid_symmetry

SHAPE = (
    8,
    8,
    6,
)  # even: odd sizes hit a separate, pre-existing sum-rule issue (zone-boundary extrema mid-cube)


def _brute_force_N(crystal, Wq, M=(48, 48, 30)):
    """N(W) of all bands by dense midpoint sampling of the exact bands."""
    axes = [(np.arange(m) + 0.5) / m for m in M]
    ev = []
    for x in axes[0]:
        q = np.stack(
            np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1
        ).reshape(-1, 3)
        ev.append(np.linalg.eigvalsh(crystal.dynmat(q)).ravel())
    ev = np.sort(np.concatenate(ev))
    return np.searchsorted(ev, Wq) / np.prod(M)


@pytest.fixture(scope="module")
def tetragonal():
    crystal = tetragonal_crystal()
    W, gW, U, V = crystal.grid_data(SHAPE)
    data = BandGrid(W, gW)
    Wq = np.linspace(-0.05, W.max() * 1.05, 40)
    return crystal, data, U, V, Wq


def test_grid_symmetry_needs_a_compatible_grid(tetragonal):
    crystal, data, *_ = tetragonal
    sym = CrystalSymmetry.from_cell(
        crystal.lattice, crystal.positions, crystal.numbers
    )
    assert check_grid_symmetry(sym, data.values) < 1e-9
    W, *_ = crystal.grid_data(
        (8, 6, 6)
    )  # a != b: the four-fold axis does not map the grid
    assert check_grid_symmetry(sym, W) == np.inf


@pytest.mark.parametrize("use_symmetry", [False, True])
def test_auto_on_a_non_cubic_grid(tetragonal, use_symmetry):
    crystal, data, U, V, Wq = tetragonal
    # radius 0: the Gamma treatment reads the nodes within 2 steps of Gamma
    # (with radius 2, 4 steps: along c that is past the zone boundary, where
    # an acoustic band meets an optical one on this coarse grid -- rejected)
    kw = dict(max_depth=3, gamma_acoustic_radius=0)
    if use_symmetry:
        kw["symmetry"] = CrystalSymmetry.from_cell(
            crystal.lattice, crystal.positions, crystal.numbers
        )
    r = phonon_both(
        PhononGrid(
            data.values, data.gradients, eigenvectors=U, velocity_matrices=V
        ),
        Wq,
        **kw,
    )
    assert r.sum_rule_error() < 1e-9
    plan = r.plan
    # every (band, cube) integrated exactly once
    covered = plan.single_cubes.astype(int)
    for p, m in plan.pair_cubes.items():
        for b in p:
            covered[b] += m
    covered[:3] += plan.acoustic_cubes
    assert covered.shape[1:] == SHAPE and np.all(covered == 1)
    assert plan.acoustic_cubes.sum() == 64  # the box around Gamma
    # close to the per-band result, and as close to a brute-force count of the
    # exact bands as a cubic grid with the same in-plane density (8^3: both
    # are ~0.055 off at this coarse density, converging with N)
    old = per_band(data, Wq, max_depth=3)
    assert np.abs(r.N.total - old.N.total).max() < 2e-2
    ref = _brute_force_N(crystal, Wq, M=(64, 64, 40))
    W8, gW8, *_ = crystal.grid_data(8)
    cubic = per_band(BandGrid(W8, gW8), Wq, max_depth=3)
    assert (
        np.abs(r.N.total - ref).max() < 1.2 * np.abs(cubic.N.total - ref).max()
    )
