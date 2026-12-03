"""Bands non-analytic at Gamma, whose limit there depends on the direction
(nonanalytic_at_gamma): integrated through their polar fit around Gamma.

The model crystal: two bands on a simple cubic grid, a smooth one and one
with an anisotropic jump at Gamma, as a non-analytic correction gives,

    W(u) = W0 + c sum_a sin^2(pi u_a)
           + D sum_a w_a sin^2(pi u_a) / sum_a e_a sin^2(pi u_a),

periodic, smooth except at Gamma, where its limit W0 + D (w . d^2) / (e .
d^2) depends on the direction d; D = 0 gives a smooth band. The references
are fine grids, where the cubes around Gamma weigh little.
"""

import os

import numpy as np
import pytest

from tres_serols import (
    InvalidInput,
    PhononGrid,
    TresSerolsWarning,
    _core,
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonon_pdos,
    phonon_velocity_dos,
)

W0, C = 2.0, 1.0
WEIGHTS = np.array([1.0, 0.3, 0.6])
EPS = np.array([1.0, 1.5, 0.8])


def jumping(u, D):
    """The jumping band and its gradient at reduced points u (..., 3);
    at Gamma itself the band's value is W0."""
    s2 = np.sin(np.pi * u) ** 2
    ds2 = np.pi * np.sin(2 * np.pi * u)
    num, den = s2 @ WEIGHTS, s2 @ EPS
    safe = np.where(den == 0, 1.0, den)
    ratio = np.where(den == 0, 0.0, num / safe)
    W = W0 + C * s2.sum(-1) + D * ratio
    dratio = (WEIGHTS * den[..., None] - EPS * num[..., None]) / safe[
        ..., None
    ] ** 2
    grad = C * ds2 + D * np.where(den[..., None] == 0, 0.0, dratio * ds2)
    return W, grad


def model_grid(N, D=1.5):
    u = np.stack(np.meshgrid(*(np.arange(N) / N,) * 3, indexing="ij"), axis=-1)
    W, grad = jumping(u, D)
    s2 = np.sin(np.pi * u) ** 2
    smooth = (W0 - 1.5) + 0.5 * s2.sum(-1)
    dsmooth = 0.5 * np.pi * np.sin(2 * np.pi * u)
    return PhononGrid(np.stack([smooth, W]), np.stack([dsmooth, grad]))


OMEGA = np.sqrt(np.linspace(0.3, W0 + 3 * C + 1.6, 60))


@pytest.fixture(scope="module")
def reference():
    return phonon_dos(model_grid(64), OMEGA, nonanalytic_at_gamma=True)


def test_the_fit_follows_the_band():
    # within two steps of Gamma, to a small fraction of the jump, better
    # on finer grids (the band's direction dependence fixed, the rest
    # flatter in grid steps)
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, (2000, 3))
    errors = []
    for N in (16, 32):
        g = model_grid(N)
        model, residual = _core._testing.polar_model(
            g.values, g.gradients, (0, 0, 0), 1, x
        )
        exact, _ = jumping(x / N, 1.5)
        errors.append(np.abs(model - exact).max() / 1.5)
        assert residual < 1e-3
    assert errors[0] < 1e-2
    assert errors[1] < errors[0] / 2


def test_more_accurate_than_the_plain_patches(reference):
    for N in (12, 16):
        g = model_grid(N)
        plain = phonon_dos(g, OMEGA)
        treated = phonon_dos(g, OMEGA, nonanalytic_at_gamma=True)
        e_plain = np.abs(plain.N.total - reference.N.total).max()
        e_treated = np.abs(treated.N.total - reference.N.total).max()
        assert e_treated < e_plain / 5
        assert treated.N.total[-1] == pytest.approx(2.0, abs=1e-6)


def test_the_paths_agree():
    # the DOS and Green's-function paths take the same crossings (to
    # rounding: near a band's minimum they are near-double roots of the
    # rays' polynomials, isolated by one path and found among all the
    # roots by the other, both to ~ sqrt(eps)); the velocity path's g, from
    # a fixed rule across the rays, to its accuracy
    g = model_grid(12)
    W = OMEGA**2
    d = phonon_dos(g, OMEGA, nonanalytic_at_gamma=True)
    gr = phonon_greens(g, W, nonanalytic_at_gamma=True)
    g_from_greens = -gr.im_g.total / np.pi * 2 * OMEGA
    np.testing.assert_allclose(
        g_from_greens, d.dos.total, rtol=1e-8, atol=1e-12
    )
    assert np.isfinite(gr.re_g.total).all()
    v = phonon_velocity_dos(g, OMEGA, nonanalytic_at_gamma=True)
    np.testing.assert_allclose(
        v.dos.total, d.dos.total, atol=2e-3 * d.dos.total.max()
    )


def test_requirements():
    g = model_grid(12)
    with pytest.raises(InvalidInput, match="Gamma as a node"):
        phonon_dos(
            PhononGrid(g.values, g.gradients, offset=(0.5 / 12, 0, 0)),
            OMEGA,
            nonanalytic_at_gamma=True,
        )
    small = model_grid(6)
    with pytest.raises(InvalidInput, match="at least 7 nodes"):
        phonon_dos(small, OMEGA, nonanalytic_at_gamma=True)


@pytest.mark.skipif(
    not os.path.exists(
        os.path.join(
            os.path.dirname(__file__), "..", "data", "silicon", "FORCE_SETS"
        )
    ),
    reason="no silicon data",
)
def test_smooth_bands_lose_nothing():
    # silicon's optical bands, a triplet at Gamma without a correction: they
    # go through the patches (their fits would follow the kinks no better),
    # with a warning, and N is the patches' own
    phonopy = pytest.importorskip("phonopy")
    from tres_serols import phonopy_grid

    data = os.path.join(os.path.dirname(__file__), "..", "data", "silicon")
    ph = phonopy.load(
        unitcell_filename=os.path.join(data, "POSCAR-unitcell"),
        supercell_matrix=[2, 2, 2],
        primitive_matrix="auto",
        force_sets_filename=os.path.join(data, "FORCE_SETS"),
        is_nac=False,
        log_level=0,
    )
    omega = 2 * np.pi * np.linspace(0.05, 16.0, 200)
    ref = phonon_dos(phonopy_grid(ph, 32), omega, gamma_acoustic_radius=1)
    g = phonopy_grid(ph, 12)
    plain = phonon_dos(g, omega, gamma_acoustic_radius=1)
    with pytest.warns(TresSerolsWarning, match="bands 3, 4, 5 are degenerate"):
        treated = phonon_dos(
            g, omega, gamma_acoustic_radius=1, nonanalytic_at_gamma=True
        )
    np.testing.assert_allclose(
        treated.N.total, plain.N.total, rtol=0, atol=1e-12
    )
    assert np.abs(plain.N.total - ref.N.total).max() < 5e-3


def test_projected_paths_match_the_scalar_ones():
    # with the eigenvectors fixed, each projection is a band: the polar
    # weights of a constant numerator are the band's own g and Re G
    N = 12
    g = model_grid(N)
    U = np.broadcast_to(np.eye(2, dtype=complex), (N, N, N, 2, 2))
    gu = PhononGrid(g.values, g.gradients, eigenvectors=U)
    d = phonon_dos(gu, OMEGA, nonanalytic_at_gamma=True)
    p = phonon_pdos(gu, OMEGA, nonanalytic_at_gamma=True)
    peak = d.dos.total.max()
    for b in range(2):
        np.testing.assert_allclose(
            p.pdos[b], d.dos.per_channel[b], rtol=0, atol=1e-12 * peak
        )
    W = OMEGA**2
    gr = phonon_greens(gu, W, nonanalytic_at_gamma=True)
    gm = phonon_greens_matrix(gu, W, (1, 1, 1), nonanalytic_at_gamma=True)
    trace = np.array([np.trace(gm.pv[w]).real for w in range(len(W))])
    np.testing.assert_allclose(
        trace, gr.re_g.total, rtol=0, atol=1e-12 * np.abs(trace).max()
    )


# --- two dimensions: a cone, as a layer's non-analytic correction gives
# (linear in |q| near Gamma, with a slope that depends on the direction)


def cone_grid(N, A=1.5):
    u = np.stack(np.meshgrid(*(np.arange(N) / N,) * 2, indexing="ij"), -1)
    w2, e2 = WEIGHTS[:2], EPS[:2]
    s2 = np.sin(np.pi * u) ** 2
    ds2 = np.pi * np.sin(2 * np.pi * u)
    q = np.sqrt(s2.sum(-1))
    num, den = s2 @ w2, s2 @ e2
    safe = np.where(den == 0, 1.0, den)
    f = np.where(den == 0, 0.0, num / safe)
    df = np.where(
        den[..., None] == 0,
        0.0,
        (w2 * den[..., None] - e2 * num[..., None])
        / safe[..., None] ** 2
        * ds2,
    )
    dq = np.where(
        q[..., None] == 0, 0.0, ds2 / (2 * np.where(q == 0, 1.0, q))[..., None]
    )
    W = W0 + C * s2.sum(-1) + A * q * f
    grad = C * ds2 + A * (dq * f[..., None] + q[..., None] * df)
    smooth = (W0 - 1.5) + 0.5 * s2.sum(-1)
    dsmooth = 0.5 * ds2
    return PhononGrid(np.stack([smooth, W]), np.stack([dsmooth, grad]))


OMEGA_2D = np.sqrt(np.linspace(0.3, W0 + 2 * C + 1.6, 60))


def test_two_dimensions():
    ref = phonon_dos(cone_grid(256), OMEGA_2D, nonanalytic_at_gamma=True)
    plain = phonon_dos(cone_grid(16), OMEGA_2D)
    treated = phonon_dos(cone_grid(16), OMEGA_2D, nonanalytic_at_gamma=True)
    e_plain = np.abs(plain.N.total - ref.N.total).max()
    e_treated = np.abs(treated.N.total - ref.N.total).max()
    assert e_treated < e_plain / 3
    gr = phonon_greens(cone_grid(16), OMEGA_2D**2, nonanalytic_at_gamma=True)
    np.testing.assert_allclose(
        -gr.im_g.total / np.pi * 2 * OMEGA_2D,
        treated.dos.total,
        rtol=1e-4,
        atol=1e-12,
    )


# --- one dimension: a jump (the band's limit on both sides differs from
# its value at Gamma)


def line_grid(N, D=1.0):
    u = np.arange(N) / N
    W = W0 + D + C * np.sin(np.pi * u) ** 2
    W[0] = W0
    dW = C * np.pi * np.sin(2 * np.pi * u)
    smooth = (W0 - 1.5) + 0.5 * np.sin(np.pi * u) ** 2
    dsmooth = 0.5 * np.pi * np.sin(2 * np.pi * u)
    return PhononGrid(np.stack([smooth, W]), np.stack([dsmooth, dW]))


def test_one_dimension():
    omega = np.sqrt(np.linspace(0.3, W0 + 1.0 + C + 0.5, 50))

    def count(bottom, width):
        # the fraction of the line where bottom + width sin^2(pi u) < W
        x = np.clip((omega**2 - bottom) / width, 0.0, 1.0)
        return np.arccos(1 - 2 * x) / np.pi

    exact_N = count(W0 + 1.0, C) + count(W0 - 1.5, 0.5)
    # the same band without the jump: the error of the segments alone
    exact_smooth = count(W0, C) + count(W0 - 1.5, 0.5)
    for N in (12, 24):
        plain = phonon_dos(line_grid(N), omega)
        treated = phonon_dos(line_grid(N), omega, nonanalytic_at_gamma=True)
        smooth = phonon_dos(line_grid(N, D=0.0), omega)
        e_plain = np.abs(plain.N.total - exact_N).max()
        e_treated = np.abs(treated.N.total - exact_N).max()
        e_smooth = np.abs(smooth.N.total - exact_smooth).max()
        assert e_treated < 10 * e_smooth
        assert e_plain > 100 * e_treated


# --- a pair whose limits cross with the direction: the 2x2 block
#
#     H = [[W1 + c1 S + D s_x^2 / S, D t_x t_y / S],
#          [D t_x t_y / S,           W2 + c2 S + D s_y^2 / S]],
#
# s_a = sin(pi u_a), t_a = sin(2 pi u_a) / 2, S = sum s_a^2: periodic and
# smooth but at Gamma, where its limits (the eigenvalues of W + D q^ q^T in
# the xy plane) touch on a cone of directions. Each band has a kink there,
# which no fit per band follows; the block's components have none.

P_W1, P_W2, P_C1, P_C2, P_D = 2.0, 2.3, 1.0, 0.6, 1.0


def pair_grid(N, W2=P_W2):
    u = np.stack(np.meshgrid(*(np.arange(N) / N,) * 3, indexing="ij"), -1)
    s, t = np.sin(np.pi * u), np.sin(2 * np.pi * u) / 2
    ds, dt = np.pi * np.cos(np.pi * u), np.pi * np.cos(2 * np.pi * u)
    S = (s**2).sum(-1)
    safe = np.where(S == 0, 1.0, S)

    def ratio(num, dnum, a):
        # num / S and its derivative along u_a, 0 at Gamma
        value = np.where(S == 0, 0.0, num / safe)
        dS = 2 * s[..., a] * ds[..., a]
        return value, np.where(S == 0, 0.0, (dnum * safe - num * dS) / safe**2)

    H = np.zeros(u.shape[:3] + (2, 2))
    dH = np.zeros(u.shape[:3] + (3, 2, 2))
    for a in range(3):
        dS = 2 * s[..., a] * ds[..., a]
        on = lambda b: float(a == b)
        fx, dfx = ratio(s[..., 0] ** 2, 2 * s[..., 0] * ds[..., 0] * on(0), a)
        fy, dfy = ratio(s[..., 1] ** 2, 2 * s[..., 1] * ds[..., 1] * on(1), a)
        fxy, dfxy = ratio(
            t[..., 0] * t[..., 1],
            dt[..., 0] * t[..., 1] * on(0) + t[..., 0] * dt[..., 1] * on(1),
            a,
        )
        dH[..., a, 0, 0] = P_C1 * dS + P_D * dfx
        dH[..., a, 1, 1] = P_C2 * dS + P_D * dfy
        dH[..., a, 0, 1] = dH[..., a, 1, 0] = P_D * dfxy
    H[..., 0, 0] = P_W1 + P_C1 * S + P_D * fx
    H[..., 1, 1] = W2 + P_C2 * S + P_D * fy
    H[..., 0, 1] = H[..., 1, 0] = P_D * fxy
    lam, U = np.linalg.eigh(H)
    V = np.einsum("...ji,...ajk,...kl->...ail", U, dH, U)
    gradients = np.moveaxis(np.einsum("...aii->...ia", V), -2, 0)
    return PhononGrid(
        np.moveaxis(lam, -1, 0),
        gradients,
        eigenvectors=U.astype(complex),
        velocity_matrices=V.astype(complex),
    )


OMEGA_PAIR = np.sqrt(np.linspace(1.5, 6.5, 80))


def test_pairs_through_their_block():
    ref = phonon_dos(pair_grid(48), OMEGA_PAIR, nonanalytic_at_gamma=True)
    for N in (12, 16):
        g = pair_grid(N)
        plain = phonon_dos(g, OMEGA_PAIR)
        treated = phonon_dos(g, OMEGA_PAIR, nonanalytic_at_gamma=True)
        assert (0, 1) in treated.channels
        e_plain = np.abs(plain.N.total - ref.N.total).max()
        e_treated = np.abs(treated.N.total - ref.N.total).max()
        assert e_treated < e_plain / 5
        assert treated.N.total[-1] == pytest.approx(2.0, abs=1e-6)
    # the paths agree, as for single bands
    g = pair_grid(12)
    d = phonon_dos(g, OMEGA_PAIR, nonanalytic_at_gamma=True)
    gr = phonon_greens(g, OMEGA_PAIR**2, nonanalytic_at_gamma=True)
    np.testing.assert_allclose(
        -gr.im_g.total / np.pi * 2 * OMEGA_PAIR,
        d.dos.total,
        rtol=1e-9,
        atol=1e-12,
    )
    v = phonon_velocity_dos(g, OMEGA_PAIR, nonanalytic_at_gamma=True)
    np.testing.assert_allclose(
        v.dos.total, d.dos.total, atol=2e-3 * d.dos.total.max()
    )


# --- two dimensions: a pair with a layer's term, linear in |q|,
#
#     H = [[W1 + c1 S + A s_x^2 / sqrt(S), A t_x t_y / sqrt(S)],
#          [A t_x t_y / sqrt(S),           W2 + c2 S + A s_y^2 / sqrt(S)]],
#
# whose bands cross along the first axis close to Gamma (W1 + A |q| = W2
# there): a kink in each band's direction dependence within the box.


def pair_grid_2d(N):
    u = np.stack(np.meshgrid(*(np.arange(N) / N,) * 2, indexing="ij"), -1)
    s, t = np.sin(np.pi * u), np.sin(2 * np.pi * u) / 2
    ds, dt = np.pi * np.cos(np.pi * u), np.pi * np.cos(2 * np.pi * u)
    S = (s**2).sum(-1)
    r = np.sqrt(np.where(S == 0, 1.0, S))

    def ratio(num, dnum, a):
        # num / sqrt(S) and its derivative along u_a, 0 at Gamma
        dS = 2 * s[..., a] * ds[..., a]
        value = np.where(S == 0, 0.0, num / r)
        return value, np.where(S == 0, 0.0, dnum / r - num * dS / (2 * r**3))

    H = np.zeros(u.shape[:2] + (2, 2))
    dH = np.zeros(u.shape[:2] + (2, 2, 2))
    for a in range(2):
        dS = 2 * s[..., a] * ds[..., a]
        on = lambda b: float(a == b)
        fx, dfx = ratio(s[..., 0] ** 2, 2 * s[..., 0] * ds[..., 0] * on(0), a)
        fy, dfy = ratio(s[..., 1] ** 2, 2 * s[..., 1] * ds[..., 1] * on(1), a)
        fxy, dfxy = ratio(
            t[..., 0] * t[..., 1],
            dt[..., 0] * t[..., 1] * on(0) + t[..., 0] * dt[..., 1] * on(1),
            a,
        )
        dH[..., a, 0, 0] = P_C1 * dS + P_D * dfx
        dH[..., a, 1, 1] = P_C2 * dS + P_D * dfy
        dH[..., a, 0, 1] = dH[..., a, 1, 0] = P_D * dfxy
    H[..., 0, 0] = P_W1 + P_C1 * S + P_D * fx
    H[..., 1, 1] = P_W2 + P_C2 * S + P_D * fy
    H[..., 0, 1] = H[..., 1, 0] = P_D * fxy
    lam, U = np.linalg.eigh(H)
    V = np.einsum("...ji,...ajk,...kl->...ail", U, dH, U)
    return PhononGrid(
        np.moveaxis(lam, -1, 0),
        np.moveaxis(np.einsum("...aii->...ia", V), -2, 0),
        eigenvectors=U.astype(complex),
        velocity_matrices=V.astype(complex),
    )


OMEGA_PAIR_2D = np.sqrt(np.linspace(1.5, 5.5, 80))


def test_pairs_through_their_block_in_two_dimensions():
    ref = phonon_dos(
        pair_grid_2d(128), OMEGA_PAIR_2D, nonanalytic_at_gamma=True
    )
    for N in (16, 24):
        g = pair_grid_2d(N)
        plain = phonon_dos(g, OMEGA_PAIR_2D)
        treated = phonon_dos(g, OMEGA_PAIR_2D, nonanalytic_at_gamma=True)
        assert (0, 1) in treated.channels
        e_plain = np.abs(plain.N.total - ref.N.total).max()
        e_treated = np.abs(treated.N.total - ref.N.total).max()
        assert e_treated < e_plain / 5
    # the Green's-function path's g, to the 2D paths' agreement (also
    # without the treatment)
    g = pair_grid_2d(16)
    d = phonon_dos(g, OMEGA_PAIR_2D, nonanalytic_at_gamma=True)
    gr = phonon_greens(g, OMEGA_PAIR_2D**2, nonanalytic_at_gamma=True)
    np.testing.assert_allclose(
        -gr.im_g.total / np.pi * 2 * OMEGA_PAIR_2D,
        d.dos.total,
        atol=1e-4 * d.dos.total.max(),
    )
    v = phonon_velocity_dos(g, OMEGA_PAIR_2D, nonanalytic_at_gamma=True)
    np.testing.assert_allclose(
        v.dos.total, d.dos.total, atol=2e-3 * d.dos.total.max()
    )


def test_projected_polarizations_that_turn_at_gamma():
    # the pair model's bands apart (they never touch): each band's
    # polarization turns with the direction near Gamma
    omega = np.sqrt(np.linspace(1.5, 8.0, 80))
    ref = phonon_pdos(pair_grid(64, W2=4.0), omega, nonanalytic_at_gamma=True)

    def counts(r):
        return np.cumsum(
            0.5 * (r.pdos[:, 1:] + r.pdos[:, :-1]) * np.diff(omega), axis=1
        )

    for N in (12, 16):
        g = pair_grid(N, W2=4.0)
        plain = phonon_pdos(g, omega)
        treated = phonon_pdos(g, omega, nonanalytic_at_gamma=True)
        e_plain = np.abs(counts(plain) - counts(ref)).max()
        e_treated = np.abs(counts(treated) - counts(ref)).max()
        assert e_treated < e_plain / 1.5


def test_projected_pairs():
    # the pair's projections add up to its g, to rounding, and Tr G(0) is
    # its Green's function, to the rays' refinement (each path refines the
    # rays for its own set of energies, converged to 1e-6 of Re G); per
    # projection no less accurate than without the treatment
    g = pair_grid(12)
    d = phonon_dos(g, OMEGA_PAIR, nonanalytic_at_gamma=True)
    p = phonon_pdos(g, OMEGA_PAIR, nonanalytic_at_gamma=True)
    peak = d.dos.total.max()
    np.testing.assert_allclose(
        p.pdos.sum(0), d.dos.total, rtol=0, atol=1e-12 * peak
    )
    W = OMEGA_PAIR**2
    gr = phonon_greens(g, W, nonanalytic_at_gamma=True)
    gm = phonon_greens_matrix(g, W, (1, 1, 1), nonanalytic_at_gamma=True)
    trace = np.array([np.trace(gm.pv[w]).real for w in range(len(W))])
    np.testing.assert_allclose(
        trace, gr.re_g.total, rtol=0, atol=2e-6 * np.abs(trace).max()
    )
    ref = phonon_pdos(pair_grid(48), OMEGA_PAIR, nonanalytic_at_gamma=True)

    def counts(r):
        return np.cumsum(
            0.5 * (r.pdos[:, 1:] + r.pdos[:, :-1]) * np.diff(OMEGA_PAIR),
            axis=1,
        )

    plain = phonon_pdos(g, OMEGA_PAIR)
    assert (
        np.abs(counts(p) - counts(ref)).max()
        < np.abs(counts(plain) - counts(ref)).max()
    )


def test_projected_paths_in_two_dimensions():
    # a cone with the eigenvectors fixed: each projection is a band
    N = 16
    g = cone_grid(N)
    U = np.broadcast_to(np.eye(2, dtype=complex), (N, N, 2, 2))
    gu = PhononGrid(g.values, g.gradients, eigenvectors=U)
    d = phonon_dos(gu, OMEGA_2D, nonanalytic_at_gamma=True)
    p = phonon_pdos(gu, OMEGA_2D, nonanalytic_at_gamma=True)
    peak = d.dos.total.max()
    for b in range(2):
        np.testing.assert_allclose(
            p.pdos[b], d.dos.per_channel[b], rtol=0, atol=1e-12 * peak
        )
    # a pair through its block: its projections add up to its g, and Tr
    # G(0) is its Green's function
    g = pair_grid_2d(16)
    d = phonon_dos(g, OMEGA_PAIR_2D, nonanalytic_at_gamma=True)
    p = phonon_pdos(g, OMEGA_PAIR_2D, nonanalytic_at_gamma=True)
    assert (0, 1) in d.channels
    np.testing.assert_allclose(
        p.pdos.sum(0), d.dos.total, rtol=0, atol=1e-12 * d.dos.total.max()
    )
    W = OMEGA_PAIR_2D**2
    gr = phonon_greens(g, W, nonanalytic_at_gamma=True)
    gm = phonon_greens_matrix(g, W, (1, 1), nonanalytic_at_gamma=True)
    trace = np.array([np.trace(gm.pv[w]).real for w in range(len(W))])
    np.testing.assert_allclose(
        trace, gr.re_g.total, rtol=0, atol=1e-9 * np.abs(trace).max()
    )


def test_projected_paths_in_one_dimension():
    # a jump with the eigenvectors fixed: each projection is a band
    N = 24
    g = line_grid(N)
    U = np.broadcast_to(np.eye(2, dtype=complex), (N, 2, 2))
    gu = PhononGrid(g.values, g.gradients, eigenvectors=U)
    omega = np.sqrt(np.linspace(0.3, W0 + 1.0 + C + 0.5, 50))
    d = phonon_dos(gu, omega, nonanalytic_at_gamma=True)
    p = phonon_pdos(gu, omega, nonanalytic_at_gamma=True)
    peak = d.dos.total.max()
    for b in range(2):
        np.testing.assert_allclose(
            p.pdos[b], d.dos.per_channel[b], rtol=0, atol=1e-12 * peak
        )
    W = omega**2
    gr = phonon_greens(gu, W, nonanalytic_at_gamma=True)
    gm = phonon_greens_matrix(gu, W, 1, nonanalytic_at_gamma=True)
    trace = np.array([np.trace(gm.pv[w]).real for w in range(len(W))])
    np.testing.assert_allclose(
        trace, gr.re_g.total, rtol=0, atol=1e-9 * np.abs(trace).max()
    )


def test_more_than_two_bands_degenerate_at_gamma():
    # CsCl's spring crystal has an optical triplet at Gamma and no
    # correction: its bands, kinked there, go through the patches (the
    # fits would make them worse), with a warning; the acoustic bands
    # stay with their treatment, so the result is the option's off
    from fixtures import cscl_crystal

    W, gW, U, V = cscl_crystal().grid_data(8)
    grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    omega = np.linspace(0.05, np.sqrt(W.max()) * 1.001, 60)
    off = phonon_dos(grid, omega, gamma_acoustic_radius=2)
    with pytest.warns(TresSerolsWarning, match="degenerate at Gamma"):
        on = phonon_dos(
            grid, omega, gamma_acoustic_radius=2, nonanalytic_at_gamma=True
        )
    assert any("bands 3, 4, 5" in w for w in on.warnings)
    np.testing.assert_allclose(on.N.total, off.N.total, rtol=0, atol=1e-12)


def test_every_path_gives_the_same_g():
    # the box's quadrature settles on the same leaves on the DOS, Green's
    # and velocity paths: their g agree to rounding (a layer's optical
    # band, and the touching pair of test_pairs at its energies)
    from fixtures import TouchingPairModel
    from test_pairs import THIRD
    from test_two_dimensional import layer

    lay = layer(16)
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    Wp, gWp = model.bands_on_grid(8)
    pair = PhononGrid(Wp, gWp, eigenvectors=model.eigenvectors_on_grid(8))
    Wq = np.linspace(Wp.min() - 0.3, Wp.max() + 0.3, 60)
    top = np.sqrt(lay.values.max()) * 1.001
    # (in 2D the patches' own paths agree to 1e-6: they refine across the
    # lines on g and on Re G)
    for grid, omega, kw, tol in (
        (
            lay,
            np.linspace(0.02, top, 80),
            dict(gamma_acoustic_radius=2, flexural_bands=[0]),
            1e-6,
        ),
        (pair, np.sqrt(np.abs(Wq)), dict(max_depth=3), 1e-12),
    ):
        d = phonon_dos(grid, omega, nonanalytic_at_gamma=True, **kw)
        g = phonon_greens(grid, omega**2, nonanalytic_at_gamma=True, **kw)
        v = phonon_velocity_dos(grid, omega, nonanalytic_at_gamma=True, **kw)
        peak = d.dos.total.max()
        g_green = -g.im_g.total / np.pi * 2 * omega
        assert np.abs(g_green - d.dos.total).max() < tol * peak
        assert np.abs(v.dos.total - d.dos.total).max() < 1e-12 * peak


def test_one_dimension_with_an_acoustic_band():
    # the diatomic chain: an acoustic band (zero at Gamma, left to the
    # segments and their anchored numerators) and polarizations that turn
    # along the band; the matrix's trace is the scalar Green's function
    from test_one_dimensional import diatomic, diatomic_grid

    grid = diatomic_grid(32)
    W = np.array([-0.5, 1.5, 3.5])
    gm = phonon_greens_matrix(grid, W, 1, nonanalytic_at_gamma=True)
    gr = phonon_greens(grid, W, nonanalytic_at_gamma=True)
    trace = np.trace(gm.pv, axis1=1, axis2=2).real
    np.testing.assert_allclose(
        trace, gr.re_g.total, rtol=0, atol=1e-12 * np.abs(trace).max()
    )
    u = (np.arange(4000) + 0.5) / 4000
    ref = np.array(
        [
            np.mean(
                [np.linalg.inv(w * np.eye(2) - diatomic(x)) for x in u],
                axis=0,
            )
            for w in W
        ]
    )
    assert np.abs(gm.pv - ref).max() < 1e-3 * np.abs(ref).max()


def test_one_dimension_at_node_values():
    # an energy equal to a node's value, inside the box or on its edge,
    # crosses there in exactly one segment: g as at the energies beside it
    g = line_grid(32)
    for b, k in ((0, 1), (0, 2), (1, 1), (1, 2)):
        E0 = g.values[b][k]
        W = E0 + np.array([-1e-7, 0.0, 1e-7])
        d = phonon_greens(g, W, nonanalytic_at_gamma=True)
        im = d.im_g.per_channel[b]
        assert abs(im[1] - 0.5 * (im[0] + im[2])) < 1e-5 * abs(im[1])
        re = d.re_g.total
        assert abs(re[1] - 0.5 * (re[0] + re[2])) < 1e-4 * abs(re[1])


def test_models_that_leave_their_data():
    # MoS2 on 12 x 12 nodes: several optical bands crowd within three steps
    # of Gamma, where their own models overshoot; those bands go through
    # the patches near Gamma, with a warning, and the states add up
    pytest.importorskip("phonopy")
    from test_two_dimensional import LOWDIM_DATA, layer_grid, phonopy_layer

    data = os.path.join(LOWDIM_DATA, "MoS2_monolayer")
    g = layer_grid(
        phonopy_layer(data, "FORCE_CONSTANTS.rotational", 7),
        12,
        eigenvectors=True,
    )
    top = np.sqrt(g.values.max()) * 1.05
    with pytest.warns(TresSerolsWarning) as record:
        d = phonon_dos(
            g,
            np.array([top]),
            gamma_acoustic_radius=2,
            n_flexural=1,
            nonanalytic_at_gamma=True,
        )
    assert any("outside the range" in str(w.message) for w in record)
    assert d.N.total[-1] == pytest.approx(g.n_bands, abs=1e-12)
