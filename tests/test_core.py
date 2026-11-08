"""Core unit tests for TresSerols' building blocks (fast, no full BZ scan)."""

import numpy as np
import pytest
from fixtures import make_six_band_model, sample_on_grid

from tres_serols import (
    BandGrid,
    PhononGrid,
    _core,
    band_dos,
    band_patches,
    phonon_dos,
    phonon_greens,
)
from tres_serols.exceptions import GridShapeError

# (i, j, k) of the power-basis coefficients c[i, j, k] of x^i y^j z^k
IJK = np.array(list(np.ndindex(4, 4, 4)))


def test_cardano_roots_residual():
    rng = np.random.default_rng(1)
    n = 500
    a3 = rng.uniform(0.5, 2.0, n)
    a2 = rng.uniform(-3, 3, n)
    a1 = rng.uniform(-3, 3, n)
    a0 = rng.uniform(-3, 3, n)
    for i in range(n):
        z1, z2, z3 = _core._testing.cardano_roots(a3[i], a2[i], a1[i], a0[i])
        for z in (z1, z2, z3):
            residual = a3[i] * z**3 + a2[i] * z**2 + a1[i] * z + a0[i]
            assert abs(residual) < 1e-6


def test_find_safe_axis_certification_is_sound():
    # find_safe_axis must never claim monotonicity where none exists: for
    # every axis it certifies, a dense sample of the actual polynomial's
    # derivative along that axis must indeed keep a single sign throughout
    # the box (soundness of the Bernstein range-enclosure certificate).
    rng = np.random.default_rng(2)
    lin = np.linspace(0, 1, 40)
    XI, ETA, ZETA = np.meshgrid(lin, lin, lin, indexing="ij")

    n_certified = 0
    for trial in range(30):
        c = rng.uniform(-2, 2, (4, 4, 4))
        axis = _core._testing.find_safe_axis(
            c, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        )
        if axis is None:
            continue
        n_certified += 1

        powers = [XI, ETA, ZETA]
        basis = [[p**0, p**1, p**2, p**3] for p in powers]
        dbasis = [
            [np.zeros_like(p), np.ones_like(p), 2 * p, 3 * p**2]
            for p in powers
        ]
        terms = list(basis)
        terms[axis] = dbasis[axis]

        deriv = np.zeros_like(XI)
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    deriv += (
                        c[i, j, k] * terms[0][i] * terms[1][j] * terms[2][k]
                    )
        assert deriv.min() > 0 or deriv.max() < 0

    assert (
        n_certified > 0
    )  # the test should actually exercise the certified branch


def test_leaf_decomposition_normal_cube_single_leaf():
    # a strongly-monotonic-in-zeta polynomial should resolve in one leaf
    c = np.zeros((4, 4, 4))
    c[0, 0, 0] = 1.0
    c[0, 0, 1] = 5.0  # dominant linear term in zeta -> safe axis = 2
    leaves = _core._testing.build_leaf_decomposition(c, 2)
    assert len(leaves) == 1
    lo, hi, axis, transverse_axis = leaves[0]
    assert axis == 2
    assert transverse_axis in (
        0,
        1,
    )  # always a concrete choice, never "uncertified"


def test_transverse_scheme_matches_dense_reference_near_band_edge():
    # A cube known (from prior investigation) to contain the synthetic
    # six-band fixture's acoustic band-0 minimum right in its interior --
    # exactly the case the exact transverse breakpoint-splitting scheme in
    # quadrature.cpp (replacing a flat, fixed Gauss-Legendre transverse
    # grid) exists for: a fixed grid cannot track the W-dependent "clip
    # boundary" this cube's leaves have, producing large (order-1) ripple
    # right at the band edge. Checks N(W) here agrees with a dense
    # direct-sampling reference to tight tolerance, and that g(W) --
    # computed directly, not
    # by differentiating N(W) -- stays close to a clean monotonic rise
    # (no large dip) and integrates back up to match N(W), both of which
    # the pre-fix flat-grid scheme failed.
    branches = make_six_band_model()
    N = 8
    W, grad_W = sample_on_grid(branches, N, delta=0.037)
    c = band_patches(BandGrid(W, grad_W), [(0, 7, 7, 7)])[0]

    W_query = np.linspace(-0.001, 0.03, 400)
    n, _, g = _core._testing.integrate_patches(c[None], W_query, 6)

    # Dense direct-sampling reference for the same single cube.
    n_sample = 120
    lin = np.linspace(0.0, 1.0, n_sample)
    U, V, Wc = np.meshgrid(lin, lin, lin, indexing="ij")
    Wvals = np.zeros_like(U)
    for n_idx, (i, j, k) in enumerate(IJK):
        Wvals += c.reshape(-1)[n_idx] * U**i * V**j * Wc**k
    box_vol = 1.0
    ref = np.array([(Wvals < w).mean() * box_vol for w in W_query])

    # atol set by the dense reference's own O(1/n_sample) midpoint-rule
    # discretization error (sampling a discontinuous indicator), not by
    # TresSerols' accuracy -- TresSerols' own quadrature is exact per leaf.
    np.testing.assert_allclose(n, ref, atol=5e-3)

    # g(W) shares no code path with n's accumulation beyond the same
    # per-node roots (see dos_from_roots in quadrature.cpp), so trapezoidal
    # integration of g reproducing n is a genuine, independent cross-check.
    n_from_g = np.concatenate(
        ([0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(W_query)))
    )
    np.testing.assert_allclose(n_from_g, n - n[0], atol=3e-3)

    dips = np.diff(g[(W_query > 0) & (W_query < 0.02)])
    max_dip = -dips.min() if dips.min() < 0 else 0.0
    assert (
        max_dip < 0.05
    )  # was ~0.16 (via spline differentiation) with the old flat transverse grid


def test_patches_wrap_around_the_grid():
    # the last cube along each axis joins the last nodes to the first ones
    rng = np.random.default_rng(3)
    N = 5
    W = rng.uniform(-1, 1, (2, N, N, N))
    gW = rng.uniform(-1, 1, (2, N, N, N, 3))
    c = band_patches(BandGrid(W, gW), [(1, N - 1, N - 1, N - 1)])[0]
    # value at the cube's far corner (1, 1, 1) is the node (0, 0, 0)
    assert np.isclose(c.sum(), W[1, 0, 0, 0])
    assert np.isclose(c[0, 0, 0], W[1, N - 1, N - 1, N - 1])


def test_phonon_grid_validates_shapes():
    with pytest.raises(GridShapeError):
        PhononGrid(np.zeros((3, 4, 5, 4)), np.zeros((3, 4, 4, 4, 3)))
    with pytest.raises(GridShapeError):
        PhononGrid(np.zeros((3, 4, 4, 4)), np.zeros((3, 4, 4, 4, 2)))
    # grid sizes below 2 and eigenvectors of the wrong shape: from the core
    with pytest.raises(GridShapeError, match=">= 2"):
        phonon_dos(
            PhononGrid(np.zeros((3, 1, 1, 1)), np.zeros((3, 1, 1, 1, 3))),
            [0.0],
        )
    with pytest.raises(GridShapeError, match="eigenvectors"):
        phonon_greens(
            PhononGrid(
                np.zeros((3, 4, 4, 4)),
                np.zeros((3, 4, 4, 4, 3)),
                eigenvectors=np.zeros((4, 4, 4, 3, 2)),
            ),
            [0.0],
        )
    d = PhononGrid(
        np.zeros((3, 4, 5, 6)), np.zeros((3, 4, 5, 6, 3)), offset=0.5
    )
    assert d.shape == (4, 5, 6) and np.isclose(d.cube_volume, 1 / 120)
    assert d.offset == (0.5, 0.5, 0.5) and d.eigenvectors is None


def test_non_cubic_patches_reproduce_corner_values_and_gradients():
    # each spacing must go with its own axis: at every cube corner the patch
    # equals W and its local derivative along axis a equals h_a dW/du_a
    branches = make_six_band_model()[:2]
    shape = (7, 5, 9)
    W, gW = sample_on_grid(branches, shape, delta=0.037)
    grid = BandGrid(W, gW)
    c = band_patches(grid)
    h = grid.spacings
    powers = np.arange(4)
    for corner in [(a, b, d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]:
        pw = [corner[a] ** powers.astype(float) for a in range(3)]
        dpw = [
            np.where(
                powers > 0,
                powers * float(corner[a]) ** np.maximum(powers - 1, 0),
                0.0,
            )
            for a in range(3)
        ]
        val = np.einsum("...ijk,i,j,k->...", c, *pw)
        shifted = np.roll(W, tuple(-x for x in corner), axis=(1, 2, 3))
        assert np.allclose(val, shifted, atol=1e-12)
        for a in range(3):
            f = [dpw[b] if b == a else pw[b] for b in range(3)]
            deriv = np.einsum("...ijk,i,j,k->...", c, *f)
            g = np.roll(gW[..., a], tuple(-x for x in corner), axis=(1, 2, 3))
            assert np.allclose(deriv, h[a] * g, atol=1e-12)


def test_non_cubic_grid_agrees_with_a_cubic_one():
    branches = make_six_band_model()[:2]
    Wq = np.linspace(-0.3, 7.5, 30)  # covers both bands (sum rule)
    res = {}
    for shape in ((12, 12, 12), (12, 12, 8), (8, 12, 10)):
        W, gW = sample_on_grid(branches, shape, delta=0.037)
        res[shape] = band_dos(BandGrid(W, gW), Wq, max_depth=3)
        assert np.abs(res[shape].N.per_band[:, -1] - 1).max() < 1e-9
    ref = res[(12, 12, 12)]
    for shape in ((12, 12, 8), (8, 12, 10)):
        assert np.abs(res[shape].N.total - ref.N.total).max() < 2e-3
        assert (
            np.abs(res[shape].dos.total - ref.dos.total).max()
            < 0.03 * ref.dos.total.max()
        )
