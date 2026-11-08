"""
Tests for the joint integration of touching band pairs through their
effective 2x2 block (tres_serols._pairs, pair_quadrature.cpp), from grid
data only (W, grad W and eigenvectors at the nodes).

The synthetic model (fixtures.TouchingPairModel) is a 2x2 Hermitian
"dynamical matrix" whose two bands touch along whole lines with a conical
profile across them, like the TA pair of a cubic crystal; a 3-band version
embeds it next to a well-separated third band through a fixed unitary
mixing.
"""

import numpy as np
import pytest
from fixtures import (
    DELTA,
    CosineBranch,
    TouchingPairModel,
    per_band,
    phonon_both,
)

from tres_serols import BandGrid, PhononGrid, _core
from tres_serols._pairs import (
    PairGridData,
    compute_pair_integral,
    edge_overlaps,
    pair_patches,
    pauli_components,
    remove_position_phases,
    velocity_matrices_to_periodic_gauge,
)
from tres_serols._validation import hilbert_transform_re

THIRD = CosineBranch(0.8, 0.1, 0.05, 6.0)


def model_data(model, N):
    W, gW = model.bands_on_grid(N)
    return BandGrid(W, gW), model.eigenvectors_on_grid(N)


def test_poly_roots_matches_numpy():
    rng = np.random.default_rng(0)
    for _ in range(300):
        deg = int(rng.integers(1, 7))
        a = rng.normal(size=deg + 1) * 10.0 ** rng.uniform(-2, 2, size=deg + 1)
        r = np.array(_core._testing.poly_roots(a))
        for x in np.roots(a[::-1]):
            assert np.min(np.abs(r - x)) < 1e-8 * (1 + abs(x))


def test_poly_roots_trims_negligible_leading_coefficients():
    r = sorted(np.real(_core._testing.poly_roots([2.0, -3.0, 1.0, 1e-20])))
    assert np.allclose(r, [1.0, 2.0])


def test_pauli_components_round_trip():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(50, 2, 2)) + 1j * rng.normal(size=(50, 2, 2))
    H = A + A.conj().swapaxes(-1, -2)
    S, v = pauli_components(H)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1, -1])
    rebuilt = 0.5 * (
        S[:, None, None] * np.eye(2)
        + v[:, 0, None, None] * sx
        + v[:, 1, None, None] * sy
        + v[:, 2, None, None] * sz
    )
    assert np.allclose(rebuilt, H)


def _patch_at(coeffs, t):
    pw = [np.array([1.0, ti, ti * ti, ti**3]) for ti in t]
    return np.einsum("...ijk,i,j,k->...", coeffs, *pw)


@pytest.mark.parametrize("fd_order", [2, 4])
def test_patches_reproduce_the_bands_at_the_cube_corners(fd_order):
    # The Hermite patch of S and the local-frame patch of v must give back
    # (S -/+ |v|)/2 = the two bands exactly at each cube's 8 corners.
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    N = 6
    data, E = model_data(model, N)
    S_c, V_c, overlap = pair_patches(
        PairGridData.from_band_data(data, E, (0, 1)), fd_order=fd_order
    )
    for corner in [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]:
        S = _patch_at(S_c, corner)
        r = np.linalg.norm(_patch_at(V_c, corner), axis=-1)
        Wn = np.roll(
            data.values[:2], shift=tuple(-c for c in corner), axis=(1, 2, 3)
        )
        assert np.allclose((S - r) / 2, Wn[0], atol=1e-9)
        assert np.allclose((S + r) / 2, Wn[1], atol=1e-9)
    assert np.all((overlap > 0) & (overlap <= 1 + 1e-12))


def test_frame_does_not_depend_on_eigenvector_phases():
    # Eigenvectors are only defined up to a phase each: arbitrary phases at
    # every node must give the same S and |v| everywhere in every cube.
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    N = 6
    data, E = model_data(model, N)
    rng = np.random.default_rng(5)
    phases = np.exp(2j * np.pi * rng.uniform(size=(N, N, N, 1, 2)))
    E2 = E.copy()
    E2[..., :2] = E[..., :2] * phases
    a = pair_patches(PairGridData.from_band_data(data, E, (0, 1)))
    b = pair_patches(PairGridData.from_band_data(data, E2, (0, 1)))
    for t in [(0.3, 0.7, 0.5), (0.9, 0.1, 0.4)]:
        ra = np.linalg.norm(_patch_at(a[1], t), axis=-1)
        rb = np.linalg.norm(_patch_at(b[1], t), axis=-1)
        assert np.allclose(ra, rb, rtol=1e-8, atol=1e-10)
    assert np.allclose(a[0], b[0]) and np.allclose(a[2], b[2])


def test_non_periodic_eigenvectors_are_detected():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    N = 6
    data, E = model_data(model, N)
    g = np.arange(N) / N + DELTA
    q = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
    # treat the 3 basis components as 3 "atoms" at non-lattice positions and
    # attach position phases: the gauge is no longer periodic
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.1, 0.3]]
    )
    E_bad = remove_position_phases(E, q, positions, dof_per_atom=1)
    with pytest.warns(UserWarning, match="do not look periodic"):
        pair_patches(PairGridData.from_band_data(data, E_bad, (0, 1)))
    assert edge_overlaps(E[..., :2]).min() > 0.0


@pytest.fixture(scope="module")
def two_band_setup():
    model = TouchingPairModel()
    N = 6
    data, E = model_data(model, N)
    W_query = np.linspace(data.values.min() - 0.3, data.values.max() + 0.3, 80)
    result = compute_pair_integral(
        PairGridData.from_band_data(data, E, (0, 1)), W_query
    )
    return model, data, E, W_query, result


def test_pair_sum_rule(two_band_setup):
    *_, result = two_band_setup
    assert abs(result.N[0]) < 1e-12
    assert abs(result.N[-1] - 2.0) < 1e-9


def test_pair_dos_nonnegative_and_im_g(two_band_setup):
    *_, result = two_band_setup
    assert result.dos.min() >= 0.0
    assert np.allclose(result.im_g, -np.pi * result.dos)


def test_pair_cumulative_dos_matches_brute_force(two_band_setup):
    model, _, _, W_query, result = two_band_setup
    N_ref = model.reference_pair_N(W_query)
    assert np.abs(result.N - N_ref).max() < 3e-3


def test_pair_re_g_is_hilbert_transform_consistent(two_band_setup):
    _, data, E, _, _ = two_band_setup
    W_fine = np.linspace(data.values.min() - 0.3, data.values.max() + 0.3, 400)
    r = compute_pair_integral(
        PairGridData.from_band_data(data, E, (0, 1)), W_fine
    )
    re_ht = hilbert_transform_re(W_fine, r.dos)
    assert np.linalg.norm(r.re_g - re_ht) / np.linalg.norm(re_ht) < 0.02


def test_channels_combine_pair_and_single_bands():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    N = 8
    W, gW = model.bands_on_grid(N)
    data = PhononGrid(
        W,
        gW,
        labels=("TA1", "TA2", "opt"),
        eigenvectors=model.eigenvectors_on_grid(N),
    )
    W_query = np.linspace(W.min() - 0.3, W.max() + 0.3, 60)
    r = phonon_both(data, W_query, max_depth=3)
    assert r.channels == ((0,), (0, 1), (1,), (2,))
    assert r.channel_labels == ("TA1", "TA1+TA2", "TA2", "opt")
    assert r.sum_rule_error() < 1e-9
    # the third band is never paired: its channel is the per-band result
    single = per_band(BandGrid(W[2:], gW[2:]), W_query, max_depth=3)
    assert np.allclose(r.re_g.per_channel[3], single.re_g.total)
    assert np.allclose(r.re_g.total, r.re_g.per_channel.sum(axis=0))


def test_eigenvectors_must_match_the_grid():
    model = TouchingPairModel()
    data, _ = model_data(model, 6)
    with pytest.raises(ValueError, match="eigenvectors must have shape"):
        PairGridData.from_band_data(
            data, model.eigenvectors_on_grid(5), (0, 1)
        )


# --- exact gradients from velocity matrices -----------------------------------


def _exact_pair_data(model, N):
    data, E = model_data(model, N)
    return data, PairGridData.from_band_data(
        data, E, (0, 1), model.velocity_matrices_on_grid(N)
    )


def _window_gradient_errors(
    model, N, offsets=((0, 0, 0), (1, 0, 1), (2, 1, 0), (-1, 2, 1))
):
    """Largest error of the pair block's gradient at window nodes (velocity
    block + frame rotation from the neighbouring frames), against central
    differences of the block computed from the model at q +- eps in the same
    frame, relative to the largest gradient."""
    from tres_serols._pairs import _block_window_data, _frames

    data, pgd = _exact_pair_data(model, N)
    nn, n = N**3, pgd.U.shape[-2]
    U = pgd.U.reshape(nn, n, 2)
    lam = np.moveaxis(pgd.W, 0, -1).reshape(nn, 2)
    cubes = np.random.default_rng(0).integers(0, N, (20, 3))
    v_of = lambda H: pauli_components(H)[1]
    _, g = _block_window_data(
        U,
        lam,
        cubes,
        (N,) * 3,
        (-1, 2),
        np.full(3, 1.0 / N),
        v_of,
        pgd.V_pp.reshape(nn, 3, 2, 2),
    )
    T = U[cubes @ np.array([N * N, N, 1])]
    err = scale = 0.0
    for off in offsets:
        q = (cubes + off) / N + DELTA

        def v(qq):
            w, Uq = np.linalg.eigh(model.dynmat(qq))
            return v_of(_frames(Uq[:, :, :2], w[:, :2], T)[1])

        for ax in range(3):
            e = np.eye(3)[ax] * 1e-6
            ref = (v(q + e) - v(q - e)) / 2e-6
            o = [x + 1 for x in off]
            err = max(err, np.abs(g[ax][:, o[0], o[1], o[2]] - ref).max())
            scale = max(scale, np.abs(ref).max())
    return err / scale


def test_block_gradient_is_exact_when_the_subspace_does_not_turn():
    # the pair's subspace is fixed in this model (constant mixing, decoupled
    # third band): the frame does not rotate, and the velocity block alone is
    # the whole gradient
    assert (
        _window_gradient_errors(
            TouchingPairModel(third_band=THIRD, mixing_seed=4), 6
        )
        < 1e-8
    )


def test_block_gradient_reads_only_the_pairs_own_velocity_block():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    data, E = model_data(model, 6)
    Vm = model.velocity_matrices_on_grid(6)
    only_block = np.full_like(Vm, np.nan)
    only_block[..., :2, :2] = Vm[
        ..., :2, :2
    ]  # the pair's block; everything else missing
    for k in range(Vm.shape[-1]):
        only_block[..., k, k] = Vm[..., k, k]  # group velocities of every band
    a = pair_patches(
        PairGridData.from_band_data(data, E, (0, 1), Vm), gradients="exact"
    )
    b = pair_patches(
        PairGridData.from_band_data(data, E, (0, 1), only_block),
        gradients="exact",
    )
    c = pair_patches(
        PairGridData.from_band_data(data, E, (0, 1), Vm[..., :2, :2]),
        gradients="exact",
    )
    for x, y, z in zip(a, b, c):
        assert np.array_equal(
            np.nan_to_num(x), np.nan_to_num(y)
        ) and np.array_equal(np.nan_to_num(x), np.nan_to_num(z))


def test_exact_gradients_are_not_worse_than_finite_differences():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    N = 8
    data, pgd = _exact_pair_data(model, N)
    rng = np.random.default_rng(7)
    pts = rng.uniform(0, 1, (4000, 3))
    exact = np.linalg.eigvalsh(model.dynmat(pts))[:, :2].T
    x = (pts - DELTA) * N
    idx = np.floor(x).astype(int) % N
    loc = x - np.floor(x)
    pw = [np.stack([np.ones(len(pts)), l, l**2, l**3], -1) for l in loc.T]
    errs = {}
    for mode in ("fd", "exact"):
        S_c, V_c, _ = pair_patches(pgd, gradients=mode)
        S = np.einsum("nijk,ni,nj,nk->n", S_c[tuple(idx.T)], *pw)
        r = np.linalg.norm(
            np.einsum("ncijk,ni,nj,nk->nc", V_c[tuple(idx.T)], *pw), axis=-1
        )
        errs[mode] = np.sqrt(
            np.mean((np.stack([(S - r) / 2, (S + r) / 2]) - exact) ** 2)
        )
    assert errs["exact"] <= errs["fd"]


def test_exact_patches_reproduce_the_bands_at_the_cube_corners():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    data, pgd = _exact_pair_data(model, 6)
    S_c, V_c, _ = pair_patches(pgd, gradients="exact")
    for corner in [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]:
        S = _patch_at(S_c, corner)
        r = np.linalg.norm(_patch_at(V_c, corner), axis=-1)
        Wn = np.roll(
            data.values[:2], shift=tuple(-c for c in corner), axis=(1, 2, 3)
        )
        assert np.allclose((S - r) / 2, Wn[0], atol=1e-9)
        assert np.allclose((S + r) / 2, Wn[1], atol=1e-9)


def test_exact_gradients_need_velocity_matrices_and_check_them():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    data, E = model_data(model, 6)
    with pytest.raises(ValueError, match="needs velocity matrices"):
        pair_patches(
            PairGridData.from_band_data(data, E, (0, 1)), gradients="exact"
        )
    Vm = model.velocity_matrices_on_grid(6)
    with pytest.raises(ValueError, match="do not match grad_W"):
        PairGridData.from_band_data(data, E, (0, 1), 2.0 * Vm)  # wrong units


def test_velocity_matrices_to_periodic_gauge():
    # D'(u) = Phi D Phi^H with Phi = diag(exp(2 pi i u.r_a)): the converted
    # velocity matrices of D must equal those computed directly from D'.
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    pos = np.array([[0.1, 0.2, 0.3], [0.25, 0.25, 0.25], [0.5, 0.0, 0.7]])
    phi = lambda q: np.exp(2j * np.pi * q @ pos.T)  # (M, 3)
    Dp = (
        lambda q: phi(q)[:, :, None]
        * model.dynmat(q)
        * np.conj(phi(q))[:, None, :]
    )
    rng = np.random.default_rng(3)
    q = rng.uniform(0, 1, (20, 3))
    eps = 1e-6

    def velocity(fn):
        W, U = np.linalg.eigh(fn(q))
        dH = np.stack(
            [
                (fn(q + eps * e) - fn(q - eps * e)) / (2 * eps)
                for e in np.eye(3)
            ],
            1,
        )
        return W, U, np.conj(U.swapaxes(-1, -2))[:, None] @ dH @ U[:, None]

    W, U, V = velocity(model.dynmat)
    Wp, Up, Vp = velocity(Dp)
    converted = velocity_matrices_to_periodic_gauge(
        V, W, U, pos, dof_per_atom=1
    )
    # compare in a common basis: Up = Phi U (up to per-column phases), so
    # compare the phase-invariant |V_mn| and the diagonal
    assert np.allclose(np.abs(converted), np.abs(Vp), atol=1e-6)
    assert np.allclose(
        np.real(np.einsum("mann->man", converted)),
        np.real(np.einsum("mann->man", Vp)),
        atol=1e-6,
    )
