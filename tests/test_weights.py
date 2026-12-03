"""
The per-node weights of the per-band engine (the projected quantities'
first stage): for a quantity f interpolated trilinearly from the grid
nodes, sum_node w(node) f(node) is the f-weighted delta and principal-value
integrals over each band's tricubic patches.
"""

import numpy as np
import pytest
from fixtures import make_six_band_model, sample_on_grid

from tres_serols import (
    BandGrid,
    _core,
    band_delta_weights,
    band_dos,
    band_greens,
    band_patches,
)

CUBE = (0, 1, 2, 3)  # (band, i, j, k)


@pytest.fixture(scope="module")
def grid():
    W, gW = sample_on_grid(make_six_band_model(), 6, delta=0.037)
    return BandGrid(W, gW)


def reference(c, f, energies, M=600, n_gauss=48, theta=(0.0, 0.0, 0.0)):
    """Brute force for one cube: int phi delta(E - p) and PV int phi /
    (E - p), with phi the trilinear interpolant of the corner values f[2,2,2]
    and p the power-basis patch c[i,j,k] on [0,1]^3. Lines along x on an
    M x M midpoint grid in (y, z); along each line the roots of p - E (numpy)
    give the delta part, and the PV part subtracts each real root's pole
    analytically and integrates the smooth rest by Gauss-Legendre. With
    theta, the integrands carry the phase e^{i theta.x} (f may be
    complex)."""
    yz = (np.arange(M) + 0.5) / M
    y, z = np.meshgrid(yz, yz, indexing="ij")
    y, z = y.ravel(), z.ravel()
    pw = np.arange(4)
    # a[line, i]: the cubic in x along each line
    a = np.einsum("ijk,lj,lk->li", c, y[:, None] ** pw, z[:, None] ** pw)

    # phi(x) = alpha + beta x along each line
    def corner(b, t):
        return t if b else 1.0 - t

    alpha = np.zeros(y.shape, complex)
    beta = np.zeros(y.shape, complex)
    tp = np.exp(1j * (theta[1] * y + theta[2] * z))  # transverse phase
    kx = theta[0]
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                t = f[b0, b1, b2] * corner(b1, y) * corner(b2, z)
                alpha += t * (1.0 - b0)
                beta += t * (1.0 if b0 else -1.0)
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    dA = 1.0 / M**2
    out_delta, out_pv = [], []
    for E in energies:
        coef = a.copy()
        coef[:, 0] -= E
        comp = np.zeros((len(y), 3, 3))
        comp[:, 0, :] = -coef[:, [2, 1, 0]] / coef[:, 3:4]
        comp[:, 1, 0] = comp[:, 2, 1] = 1.0
        roots = np.linalg.eigvals(comp)
        real = (
            (np.abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < 1)
        )
        r = np.where(real, roots.real, 0.5)
        dp = coef[:, 1:2] + 2 * coef[:, 2:3] * r + 3 * coef[:, 3:4] * r**2
        num = (alpha[:, None] + beta[:, None] * r) * np.exp(1j * kx * r)
        delta = tp * np.where(real, num / np.abs(dp), 0.0).sum(axis=1)
        # PV: poles R/(x - r) with R = num / (-p'(r)) subtracted
        R = np.where(real, num / (-dp), 0.0)
        xs = xg[None, :]
        pvals = (
            coef[:, 0:1]
            + coef[:, 1:2] * xs
            + coef[:, 2:3] * xs**2
            + coef[:, 3:4] * xs**3
        )
        smooth = (
            (alpha[:, None] + beta[:, None] * xs)
            * np.exp(1j * kx * xs)
            / (-pvals)
        )
        for m in range(3):
            smooth = smooth - R[:, m : m + 1] / (xs - r[:, m : m + 1])
        rest = smooth @ wg
        logs = np.where(real, R * np.log((1.0 - r) / r), 0.0).sum(axis=1)
        out_delta.append(delta.sum() * dA)
        out_pv.append((tp * (rest + logs)).sum() * dA)
    out_delta, out_pv = np.array(out_delta), np.array(out_pv)
    if not any(theta):
        out_delta, out_pv = out_delta.real, out_pv.real
    return out_delta, out_pv


def test_one_cube_against_brute_force(grid):
    band, i, j, k = CUBE
    c = band_patches(grid, np.array([CUBE]))[0]
    lo, hi = c.min(), c.max()  # roughly; pick energies inside the patch
    x = np.linspace(0, 1, 9)
    vals = np.einsum(
        "ijk,ai,bj,ck->abc", c, *([x[:, None] ** np.arange(4)] * 3)
    )
    energies = np.quantile(vals, [0.2, 0.45, 0.7])
    mask = np.zeros(grid.values.shape, np.uint8)
    mask[CUBE] = 1
    delta, pv = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies, mask
    )
    rng = np.random.default_rng(3)
    f = rng.uniform(-1, 1, (2, 2, 2))
    shape = grid.shape
    got_d = np.zeros(len(energies))
    got_p = np.zeros(len(energies))
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                node = (
                    band,
                    (i + b0) % shape[0],
                    (j + b1) % shape[1],
                    (k + b2) % shape[2],
                )
                got_d += f[b0, b1, b2] * delta[node]
                got_p += f[b0, b1, b2] * pv[node]
    # weights carry the cube volume (the zone has volume 1)
    ref_d, ref_p = reference(c, f, energies)
    h3 = 1.0 / np.prod(shape)
    assert np.allclose(got_d, h3 * ref_d, rtol=3e-3, atol=0)
    # The per-band Re G itself is accurate to ~2% on a single cube here
    # (the transverse rule's segments end on log singularities of the
    # integrand; across cubes the errors largely cancel): f = 1 measures
    # that, and the weighted PV must agree to the same level.
    one = np.ones((2, 2, 2))
    got_one = sum(
        pv[
            (
                band,
                (i + b0) % shape[0],
                (j + b1) % shape[1],
                (k + b2) % shape[2],
            )
        ]
        for b0, b1, b2 in np.ndindex(2, 2, 2)
    )
    _, ref_one = reference(c, one, energies)
    level = np.abs(got_one - h3 * ref_one).max()
    assert np.abs(got_p - h3 * ref_p).max() < 2.0 * level + 1e-9
    # only the cube's 8 corners carry weight
    assert np.count_nonzero(np.abs(delta).sum(axis=-1)) <= 8


def test_corner_weights_exact_for_a_band_along_one_axis():
    # E(u) = cos(2 pi u_a): each patch is a cubic in u_a alone, so the
    # transverse integrals are exact and the corner weights must equal the
    # 1-D integrals int {1 - x, x} {delta, PV} dx times the transverse
    # factors' integrals (1/2 each), to rounding
    shape = (8, 5, 4)
    u = np.arange(shape[0]) / shape[0]
    W = np.broadcast_to(np.cos(2 * np.pi * u)[:, None, None], shape)[None]
    gW = np.zeros(W.shape + (3,))
    gW[..., 0] = np.broadcast_to(
        (-2 * np.pi * np.sin(2 * np.pi * u))[:, None, None], shape
    )
    grid = BandGrid(np.ascontiguousarray(W), gW)
    cube = (0, 1, 2, 1)
    c = band_patches(grid, np.array([cube]))[0]
    p = c[:, 0, 0]  # the cubic in x
    assert (
        np.abs(c[:, 1:, :]).max() < 1e-12 and np.abs(c[:, :, 1:]).max() < 1e-12
    )
    energies = np.polyval(p[::-1], [0.17, 0.5, 0.83])  # crossings inside
    energies = np.append(energies, [p.sum() + 0.3, 1.7])  # and outside
    mask = np.zeros(grid.values.shape, np.uint8)
    mask[cube] = 1
    delta, pv = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies, mask, max_depth=0
    )
    # 1-D reference: roots of p - E, poles subtracted, smooth rest by Gauss
    xg, wg = np.polynomial.legendre.leggauss(400)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    h3 = 1.0 / np.prod(shape)
    for e_idx, E in enumerate(energies):
        q = p.copy()
        q[0] -= E
        roots = np.roots(q[::-1])
        real = roots[(np.abs(roots.imag) < 1e-12)].real
        inside = real[(real > 0) & (real < 1)]
        dq = np.polyval(np.polyder(q[::-1]), inside)
        for b0 in (0, 1):
            num = (lambda x: x) if b0 else (lambda x: 1.0 - x)
            d_ref = np.sum(num(inside) / np.abs(dq))
            R = num(inside) / (-dq)
            smooth = num(xg) / (-np.polyval(q[::-1], xg))
            for r, Rr in zip(inside, R):
                smooth -= Rr / (xg - r)
            p_ref = smooth @ wg + np.sum(R * np.log((1 - inside) / inside))
            for b1, b2 in np.ndindex(2, 2):
                node = (
                    0,
                    (cube[1] + b0) % shape[0],
                    (cube[2] + b1) % shape[1],
                    (cube[3] + b2) % shape[2],
                )
                # transverse factors integrate to 1/2 each
                assert delta[node + (e_idx,)] == pytest.approx(
                    h3 * d_ref / 4, rel=1e-10, abs=1e-14
                )
                assert pv[node + (e_idx,)] == pytest.approx(
                    h3 * p_ref / 4, rel=1e-9, abs=1e-14
                )


def test_sum_over_nodes_is_g_and_re_g(grid):
    energies = np.linspace(
        grid.values.min() - 0.2, grid.values.max() + 0.2, 40
    )
    d = band_dos(grid, energies)
    g = band_greens(grid, energies)
    delta, pv = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies
    )
    assert np.allclose(
        delta.sum(axis=(1, 2, 3)),
        d.dos.per_band,
        rtol=0,
        atol=1e-12 * np.abs(d.dos.per_band).max(),
    )
    assert np.allclose(
        pv.sum(axis=(1, 2, 3)),
        g.re_g.per_band,
        rtol=0,
        atol=1e-12 * np.abs(g.re_g.per_band).max(),
    )
    # the DOS path gives the same delta weights, and no pv
    delta2, pv2 = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies, want_re_g=False
    )
    assert pv2 is None
    assert np.allclose(delta2, delta, rtol=0, atol=1e-13 * np.abs(delta).max())


def test_parallel_accumulation_equals_cube_by_cube(grid):
    # the colored parallel accumulation (cubes of a color share no
    # node) gives the same node weights as adding the cubes one at a time
    energies = np.linspace(grid.values.min(), grid.values.max(), 25)
    delta, _ = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies, want_re_g=False
    )
    one_by_one = np.zeros_like(delta)
    for cube in np.ndindex(grid.shape):
        mask = np.zeros(grid.values.shape, np.uint8)
        mask[(slice(None),) + cube] = 1
        d, _ = _core._testing.band_node_weights(
            grid.values, grid.gradients, energies, mask, want_re_g=False
        )
        one_by_one += d
    assert np.allclose(
        one_by_one, delta, rtol=0, atol=1e-13 * np.abs(delta).max()
    )


# --- the supercell phase e^{2 pi i q.R} -----------------------------------


def one_axis_grid(shape=(8, 5, 4)):
    """E(u) = cos(2 pi u_a) along the first axis only: each patch is a
    cubic in x alone."""
    u = np.arange(shape[0]) / shape[0]
    W = np.broadcast_to(np.cos(2 * np.pi * u)[:, None, None], shape)[None]
    gW = np.zeros(W.shape + (3,))
    gW[..., 0] = np.broadcast_to(
        (-2 * np.pi * np.sin(2 * np.pi * u))[:, None, None], shape
    )
    return BandGrid(np.ascontiguousarray(W), gW)


def line_integrals(p, E, kappa, num):
    """int_0^1 num(x) e^{i kappa x} {delta(E - p(x)), PV 1/(E - p(x))} dx
    for the cubic p (ascending coefficients): roots, poles subtracted,
    smooth rest by 400-point Gauss-Legendre."""
    xg, wg = np.polynomial.legendre.leggauss(400)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    q = p.copy()
    q[0] -= E
    roots = np.roots(q[::-1])
    real = roots[np.abs(roots.imag) < 1e-12].real
    inside = real[(real > 0) & (real < 1)]
    dq = np.polyval(np.polyder(q[::-1]), inside)
    g = num(inside) * np.exp(1j * kappa * inside)
    d = np.sum(g / np.abs(dq))
    R = g / (-dq)
    smooth = num(xg) * np.exp(1j * kappa * xg) / (-np.polyval(q[::-1], xg))
    for r, Rr in zip(inside, R):
        smooth = smooth - Rr / (xg - r)
    pv = smooth @ wg + np.sum(R * np.log((1 - inside) / inside))
    return d, pv


def transverse(b, theta):
    """int_0^1 (b ? v : 1 - v) e^{i theta v} dv."""
    if theta == 0:
        return 0.5
    t = theta
    e = np.exp(1j * t)
    one = (e - 1) / (1j * t)  # int e^{i t v}
    v = e / (1j * t) + (e - 1) / t**2  # int v e^{i t v}
    return v if b else one - v


def test_phase_weights_at_R0_are_the_plain_weights(grid):
    energies = np.linspace(grid.values.min(), grid.values.max(), 15)
    delta, pv = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies
    )
    pd, pp = _core._testing.band_node_phase_weights(
        grid.values, grid.gradients, energies, [(0, 0, 0)]
    )
    assert np.abs(pd[0] - delta).max() < 1e-14 * np.abs(delta).max()
    assert np.abs(pp[0] - pv).max() < 1e-14 * np.abs(pv).max()


def test_phase_corner_weights_exact_for_a_band_along_one_axis():
    grid = one_axis_grid()
    shape = grid.shape
    cube = (0, 1, 2, 1)
    c = band_patches(grid, np.array([cube]))[0]
    p = c[:, 0, 0]
    energies = np.polyval(p[::-1], [0.17, 0.5, 0.83])
    energies = np.append(energies, [p.sum() + 0.3, 1.7])
    Rs = [(1, 0, 0), (-2, 1, 0), (0, -1, 1), (3, 2, -1)]
    mask = np.zeros(grid.values.shape, np.uint8)
    mask[cube] = 1
    delta, pv = _core._testing.band_node_phase_weights(
        grid.values, grid.gradients, energies, Rs, mask, max_depth=0
    )
    h3 = 1.0 / np.prod(shape)
    for r_idx, R in enumerate(Rs):
        theta = 2 * np.pi * np.array(R) / np.array(shape)
        for e_idx, E in enumerate(energies):
            for b in np.ndindex(2, 2, 2):
                num = (lambda x: x) if b[0] else (lambda x: 1.0 - x)
                d_ref, p_ref = line_integrals(p, E, theta[0], num)
                tr = transverse(b[1], theta[1]) * transverse(b[2], theta[2])
                back = np.exp(-1j * theta @ np.array(b))
                node = (
                    (r_idx, 0)
                    + tuple((cube[1 + a] + b[a]) % shape[a] for a in range(3))
                    + (e_idx,)
                )
                assert delta[node] == pytest.approx(
                    h3 * back * tr * d_ref, rel=1e-9, abs=1e-14
                )
                assert pv[node] == pytest.approx(
                    h3 * back * tr * p_ref, rel=1e-8, abs=1e-13
                )


def test_phase_weights_over_the_grid_for_a_band_along_one_axis():
    # f = 1: sum_node w e^{2 pi i q_node.R} = int e^{2 pi i q.R} (...),
    # which for this band is the 1-D integral along u for R = (R_u, 0, 0)
    # and exactly 0 for any transverse component (the phase is exact). Only
    # the cubes where the band is monotone (i = 1, 2, 5, 6; the extrema sit
    # on nodes 0 and 4, where no leaf can be certified and the fallback's
    # sampling is crude) are integrated; every (j, k), so the accumulation
    # with its wrap-around is exercised.
    grid = one_axis_grid()
    shape = grid.shape
    cubes_u = [1, 2, 5, 6]
    mask = np.zeros(grid.values.shape, np.uint8)
    mask[0, cubes_u] = 1
    energies = np.array([-0.6, 0.1, 0.55])
    Rs = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 0, 1)]
    delta, pv = _core._testing.band_node_phase_weights(
        grid.values, grid.gradients, energies, Rs, mask, max_depth=0
    )
    q = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), -1
    )
    for r_idx, R in enumerate(Rs):
        node_phase = np.exp(2j * np.pi * q @ np.array(R))
        got_d = np.einsum("ijkw,ijk->w", delta[r_idx, 0], node_phase)
        got_p = np.einsum("ijkw,ijk->w", pv[r_idx, 0], node_phase)
        if R[1] or R[2]:
            assert np.abs(got_d).max() < 1e-13
            assert np.abs(got_p).max() < 1e-12
            continue
        ref_d = np.zeros(len(energies), complex)
        ref_p = np.zeros(len(energies), complex)
        for i in cubes_u:
            c = band_patches(grid, np.array([(0, i, 0, 0)]))[0]
            kappa = 2 * np.pi * R[0] / shape[0]
            for e_idx, E in enumerate(energies):
                d, pp = line_integrals(
                    c[:, 0, 0], E, kappa, lambda x: 1.0 + 0 * x
                )
                ph = np.exp(2j * np.pi * R[0] * i / shape[0])
                ref_d[e_idx] += ph * d / shape[0]
                ref_p[e_idx] += ph * pp / shape[0]
        assert np.allclose(got_d, ref_d, rtol=1e-9, atol=1e-14)
        assert np.allclose(got_p, ref_p, rtol=1e-8, atol=1e-13)


def test_phase_weights_one_cube_against_brute_force(grid):
    # a general cube (the transverse rule integrates the phase too):
    # with corner values f_c, sum_c w_c(R) f_c is the integral of the
    # trilinear interpolant of f_c e^{-i theta.b_c} times e^{i theta.x}
    band, i, j, k = CUBE
    shape = grid.shape
    c = band_patches(grid, np.array([CUBE]))[0]
    x = np.linspace(0, 1, 9)
    vals = np.einsum(
        "ijk,ai,bj,ck->abc", c, *([x[:, None] ** np.arange(4)] * 3)
    )
    energies = np.quantile(vals, [0.2, 0.45, 0.7])
    mask = np.zeros(grid.values.shape, np.uint8)
    mask[CUBE] = 1
    R = (1, -1, 2)
    theta = 2 * np.pi * np.array(R) / np.array(shape)
    delta, pv = _core._testing.band_node_phase_weights(
        grid.values, grid.gradients, energies, [R], mask
    )
    rng = np.random.default_rng(5)
    f = rng.uniform(-1, 1, (2, 2, 2))
    fb = np.array(
        [
            [
                [
                    f[b] * np.exp(-1j * theta @ np.array(b))
                    for b in [(b0, b1, 0), (b0, b1, 1)]
                ]
                for b1 in (0, 1)
            ]
            for b0 in (0, 1)
        ]
    )
    got_d = np.zeros(len(energies), complex)
    got_p = np.zeros(len(energies), complex)
    for b in np.ndindex(2, 2, 2):
        node = (0, band) + tuple(
            (CUBE[1 + a] + b[a]) % shape[a] for a in range(3)
        )
        got_d += f[b] * delta[node]
        got_p += f[b] * pv[node]
    h3 = 1.0 / np.prod(shape)
    ref_d, ref_p = reference(c, fb, energies, theta=theta)
    assert np.allclose(got_d, h3 * ref_d, rtol=3e-3, atol=0)
    # the PV part to the per-band Re G's own single-cube accuracy (f = 1,
    # as in test_one_cube_against_brute_force)
    _, pv0 = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies, mask
    )
    got_one = sum(
        pv0[(band,) + tuple((CUBE[1 + a] + b[a]) % shape[a] for a in range(3))]
        for b in np.ndindex(2, 2, 2)
    )
    _, ref_one = reference(c, np.ones((2, 2, 2)), energies)
    level = np.abs(got_one - h3 * ref_one).max()
    assert np.abs(got_p - h3 * ref_p).max() < 2.0 * level + 1e-9


# --- the 2x2 pairs ----------------------------------------------------------


def one_axis_pair():
    """A pair patch varying along x only: S = 2 + 1.5 x, v = (0.8 (x - 0.4),
    0.2 x^2, 0.1 - 0.3 x^3): both sheets (S -/+ |v|)/2 monotone along x
    (|d S| > |d v|), touching nowhere but coming close at x = 0.4 (v_x = 0,
    small v_y, v_z)."""
    S = np.zeros((4, 4, 4))
    S[0, 0, 0], S[1, 0, 0] = 2.0, 1.5
    V = np.zeros((3, 4, 4, 4))
    V[0, 0, 0, 0], V[0, 1, 0, 0] = -0.32, 0.8
    V[1, 2, 0, 0] = 0.2
    V[2, 0, 0, 0], V[2, 3, 0, 0] = 0.1, -0.3
    return S, V


def pair_line_reference(S, V, E, kappa, p):
    """For the one-axis pair: int_0^1 x^p e^{i kappa x} n_k {delta(P)
    sgn(2W - S), PV 1/P} dx, k = 0..3 (n_0 = W - S/2, n_j = v_j)."""
    s = S[:, 0, 0]
    v = V[:, :, 0, 0]
    sv = np.polynomial.polynomial
    d = [0.0]
    for vj in v:
        d = sv.polyadd(d, sv.polymul(vj, vj))
    P = sv.polyadd(
        sv.polyadd([E * E], -E * s),
        0.25 * sv.polysub(sv.polymul(s, s), d),
    )
    num = [sv.polyadd([E], -0.5 * s)] + [vj for vj in v]
    num = [sv.polymul(nk, [0.0, 1.0] if p else [1.0]) for nk in num]
    roots = sv.polyroots(P)
    real = roots[np.abs(roots.imag) < 1e-10].real
    inside = real[(real > 0) & (real < 1)]
    dP = sv.polyval(inside, sv.polyder(P))
    sgn = np.sign(2 * E - sv.polyval(inside, s))
    xg, wg = np.polynomial.legendre.leggauss(400)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    d_out, p_out = [], []
    for nk in num:
        g = sv.polyval(inside, nk) * np.exp(1j * kappa * inside)
        d_out.append(np.sum(g * sgn / np.abs(dP)))
        R = g / dP
        smooth = (
            sv.polyval(xg, nk) * np.exp(1j * kappa * xg) / sv.polyval(xg, P)
        )
        for r, Rr in zip(inside, R):
            smooth = smooth - Rr / (xg - r)
        p_out.append(smooth @ wg + np.sum(R * np.log((1 - inside) / inside)))
    return np.array(d_out), np.array(p_out)


def test_pair_corner_weights_trace_is_the_pairs_g_and_re_g():
    # A~ = 1: Tr C_c = 2 m_c[0], whose sum over the corners is the pair
    # quadrature's own g and Re G for the same patch
    rng = np.random.default_rng(11)
    S = rng.normal(size=(4, 4, 4)) * 0.3
    S[0, 0, 0] += 3.0
    V = rng.normal(size=(3, 4, 4, 4)) * 0.3
    energies = np.linspace(0.5, 2.5, 25)
    delta, pv = _core._testing.pair_corner_weights(
        S, V, energies, [(0.0, 0.0, 0.0)]
    )
    _, re_g, dos, _ = _core.scan_pair_cubes(
        S[None, None, None], V[None, None, None], energies, 1, 1
    )
    got_d = 2.0 * delta[0, :, 0].sum(axis=0)
    got_p = 2.0 * pv[0, :, 0].sum(axis=0)
    assert np.allclose(got_d.real, dos, rtol=0, atol=1e-11 * np.abs(dos).max())
    assert np.abs(got_d.imag).max() < 1e-14
    assert np.allclose(
        got_p.real, re_g, rtol=0, atol=1e-11 * np.abs(re_g).max()
    )
    assert np.abs(got_p.imag).max() < 1e-12 * np.abs(re_g).max()


def test_pair_corner_weights_exact_along_one_axis():
    S, V = one_axis_pair()
    xs = np.array([0.15, 0.4, 0.75])
    s = S[0, 0, 0] + S[1, 0, 0] * xs
    energies = np.concatenate([0.5 * s, [0.2, 4.0]])  # crossings, and outside
    thetas = [
        (0.0, 0.0, 0.0),
        (0.7, 0.0, 0.0),
        (-1.1, 0.5, 0.0),
        (0.3, -0.8, 1.2),
    ]
    delta, pv = _core._testing.pair_corner_weights(
        S, V, energies, thetas, max_depth=0
    )
    for r, th in enumerate(thetas):
        th = np.array(th)
        for e_idx, E in enumerate(energies):
            ref = [pair_line_reference(S, V, E, th[0], p) for p in (0, 1)]
            for c, b in enumerate(np.ndindex(2, 2, 2)):
                # axis factor: x (b0 = 1) or 1 - x
                d_ax = ref[1][0] if b[0] else ref[0][0] - ref[1][0]
                p_ax = ref[1][1] if b[0] else ref[0][1] - ref[1][1]
                tr = transverse(b[1], th[1]) * transverse(b[2], th[2])
                back = np.exp(-1j * th @ np.array(b))
                assert np.allclose(
                    delta[r, c, :, e_idx],
                    back * tr * d_ax,
                    rtol=1e-9,
                    atol=1e-13,
                )
                assert np.allclose(
                    pv[r, c, :, e_idx], back * tr * p_ax, rtol=1e-8, atol=1e-12
                )


# --- the 3x3 block ----------------------------------------------------------


def one_axis_block3():
    """A 3x3 block varying along x only, d_x H positive definite (all three
    sheets increasing along x): H = diag(1 + x, 2 + 1.5 x, 3.2 + 2 x) plus
    small complex off-diagonals. Components in the core's order (H11, H22,
    H33, Re H12, Im H12, Re H13, Im H13, Re H23, Im H23), (9, 4, 4, 4)."""
    H = np.zeros((9, 4, 4, 4))
    cubics = [
        [1.0, 1.0, 0, 0],
        [2.0, 1.5, 0, 0],
        [3.2, 2.0, 0, 0],
        [0.0, 0.2, 0, 0],  # Re H12
        [0.0, 0.0, 0.1, 0],  # Im H12
        [0.15, -0.15, 0, 0],  # Re H13
        [0.0, 0.0, 0, 0],  # Im H13
        [0.1, 0.0, 0, 0],  # Re H23
        [0.0, 0.0, 0, 0.05],  # Im H23
    ]
    for c, q in enumerate(cubics):
        H[c, :, 0, 0] = q
    return H


def block3_line_reference(H, E, kappa, p):
    """For the one-axis block: int_0^1 x^p e^{i kappa x} adj(E - H)_ij
    {delta(P) sgn(P_W), PV 1/P} dx, entries 3i+j."""
    sv = np.polynomial.polynomial
    q = [H[c, :, 0, 0] for c in range(9)]
    Hp = [
        [q[0], q[3] + 1j * q[4], q[5] + 1j * q[6]],
        [q[3] - 1j * q[4], q[1], q[7] + 1j * q[8]],
        [q[5] - 1j * q[6], q[7] - 1j * q[8], q[2]],
    ]
    M = [
        [sv.polysub([E if i == j else 0.0], Hp[i][j]) for j in range(3)]
        for i in range(3)
    ]

    def minor(r, c):
        rows = [i for i in range(3) if i != r]
        cols = [j for j in range(3) if j != c]
        a, b = rows
        u, v = cols
        return sv.polysub(
            sv.polymul(M[a][u], M[b][v]), sv.polymul(M[a][v], M[b][u])
        )

    # adj_ij = (-1)^{i+j} minor(j, i)
    adj = [[(-1) ** (i + j) * minor(j, i) for j in range(3)] for i in range(3)]
    P = sv.polyadd(
        sv.polyadd(
            sv.polymul(M[0][0], minor(0, 0)), -sv.polymul(M[0][1], minor(0, 1))
        ),
        sv.polymul(M[0][2], minor(0, 2)),
    ).real
    PW = sv.polyadd(sv.polyadd(adj[0][0], adj[1][1]), adj[2][2]).real
    roots = sv.polyroots(P)
    real = roots[np.abs(roots.imag) < 1e-10].real
    inside = real[(real > 0) & (real < 1)]
    dP = sv.polyval(inside, sv.polyder(P))
    sgn = np.sign(sv.polyval(inside, PW))
    xg, wg = np.polynomial.legendre.leggauss(400)
    xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
    d_out, p_out = [], []
    for i in range(3):
        for j in range(3):
            nk = sv.polymul(adj[i][j], [0.0, 1.0] if p else [1.0])
            g = sv.polyval(inside, nk) * np.exp(1j * kappa * inside)
            d_out.append(np.sum(g * sgn / np.abs(dP)))
            R = g / dP
            smooth = (
                sv.polyval(xg, nk)
                * np.exp(1j * kappa * xg)
                / sv.polyval(xg, P)
            )
            for r, Rr in zip(inside, R):
                smooth = smooth - Rr / (xg - r)
            p_out.append(
                smooth @ wg + np.sum(R * np.log((1 - inside) / inside))
            )
    return np.array(d_out), np.array(p_out)


def test_block3_corner_weights_trace_is_the_blocks_g_and_re_g():
    rng = np.random.default_rng(13)
    H = rng.normal(size=(9, 4, 4, 4)) * 0.2
    H[0, 0, 0, 0] += 1.0
    H[1, 0, 0, 0] += 2.0
    H[2, 0, 0, 0] += 3.0
    energies = np.linspace(0.5, 3.5, 21)
    delta, pv = _core._testing.block3_corner_weights(
        H, energies, [(0.0, 0.0, 0.0)]
    )
    _, re_g, dos, _ = _core.scan_block3_cubes(H[None], energies, 2, 1)
    trace = [0, 4, 8]
    got_d = delta[0][:, trace].sum(axis=(0, 1))
    got_p = pv[0][:, trace].sum(axis=(0, 1))
    assert np.allclose(got_d.real, dos, rtol=0, atol=1e-11 * np.abs(dos).max())
    assert np.abs(got_d.imag).max() < 1e-13 * np.abs(dos).max()
    assert np.allclose(
        got_p.real, re_g, rtol=0, atol=1e-11 * np.abs(re_g).max()
    )
    assert np.abs(got_p.imag).max() < 1e-12 * np.abs(re_g).max()


def test_block3_corner_weights_exact_along_one_axis():
    H = one_axis_block3()
    energies = np.array([1.6, 2.6, 3.9, 0.2, 7.0])  # crossings, and outside
    thetas = [(0.0, 0.0, 0.0), (0.9, 0.0, 0.0), (-0.6, 0.4, -1.0)]
    delta, pv = _core._testing.block3_corner_weights(
        H, energies, thetas, max_depth=0
    )
    for r, th in enumerate(thetas):
        th = np.array(th)
        for e_idx, E in enumerate(energies):
            ref = [block3_line_reference(H, E, th[0], p) for p in (0, 1)]
            for c, b in enumerate(np.ndindex(2, 2, 2)):
                d_ax = ref[1][0] if b[0] else ref[0][0] - ref[1][0]
                p_ax = ref[1][1] if b[0] else ref[0][1] - ref[1][1]
                tr = transverse(b[1], th[1]) * transverse(b[2], th[2])
                back = np.exp(-1j * th @ np.array(b))
                assert np.allclose(
                    delta[r, c, :, e_idx],
                    back * tr * d_ax,
                    rtol=1e-9,
                    atol=1e-13,
                )
                assert np.allclose(
                    pv[r, c, :, e_idx], back * tr * p_ax, rtol=1e-8, atol=1e-12
                )


# --- the Gamma model's projected moments --------------------------------

_OCTANTS = np.array(list(np.ndindex(2, 2, 2)), dtype=np.int32) * 2 - 1


def gamma_psd_model(seed=3, degree=4):
    """H(u) = B(u) B(u)^H with B(u) = sum_a u_a B_a (complex 3x9; B_a
    mostly in its own 3 columns): a positive definite block away from 0,
    quadratic in u, every entry coupled but mildly anisotropic; as (9, D+1,
    D+1, D+1) model coefficients and as a callable."""
    rng = np.random.default_rng(seed)
    Bs = 0.3 * (rng.normal(size=(3, 3, 9)) + 1j * rng.normal(size=(3, 3, 9)))
    for a in range(3):
        Bs[a, :, 3 * a : 3 * a + 3] += (1.0 + 0.5 * a) * np.eye(3)
    c = np.zeros((9, degree + 1, degree + 1, degree + 1))
    for a in range(3):
        for b in range(3):
            e = [0, 0, 0]
            e[a] += 1
            e[b] += 1
            M = Bs[a] @ Bs[b].conj().T
            comps = [
                M[0, 0].real, M[1, 1].real, M[2, 2].real,
                M[0, 1].real, M[0, 1].imag, M[0, 2].real,
                M[0, 2].imag, M[1, 2].real, M[1, 2].imag,
            ]  # fmt: skip
            for k, v in enumerate(comps):
                c[(k,) + tuple(e)] += v

    def H(u):  # u (..., 3) -> (..., 3, 3)
        B = np.einsum("...a,aij->...ij", u, Bs)
        return B @ np.conj(np.swapaxes(B, -1, -2))

    return c, H


def gamma_brute_force(H, W, theta, mons, n=24):
    """int over [-1, 1]^3 of u^beta e^{i theta.u} (W - H)^-1 by tensor
    Gauss-Legendre per octant (smooth for W below the spectrum)."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1), 0.5 * w
    out = np.zeros((len(theta), len(mons), 3, 3), complex)
    for s in _OCTANTS:
        u = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
        u = u * s
        wt = np.einsum("i,j,k->ijk", w, w, w).ravel()
        G = np.linalg.inv(W * np.eye(3) - H(u))
        for r, th in enumerate(theta):
            ph = wt * np.exp(1j * u @ np.asarray(th))
            for b, e in enumerate(mons):
                f = ph * np.prod(u ** np.asarray(e), axis=1)
                out[r, b] += np.einsum("p,pij->ij", f, G)
    return out


def test_gamma_moments_trace_is_g_and_re_g():
    c, _ = gamma_psd_model()
    W = np.array([-0.5, 0.0, 0.3, 2.0, 9.0])
    delta, pv = _core._testing.scan_gamma_moments(
        c, _OCTANTS, W, [(0.0, 0.0, 0.0)]
    )
    _, re_g, dos, _ = _core._testing.scan_gamma_cubes(c, _OCTANTS, W)
    d = np.einsum("iiw->w", delta[0, 0])
    p = np.einsum("iiw->w", pv[0, 0])
    assert np.allclose(d.real, dos, rtol=1e-9, atol=1e-12)
    assert np.allclose(p.real, re_g, rtol=1e-9)
    assert np.abs(d.imag).max() < 1e-12 and np.abs(p.imag).max() < 1e-9
    # Hermitian entries without a phase
    for m in (delta, pv):
        assert np.allclose(m, np.conj(np.swapaxes(m, 2, 3)), atol=1e-11)


@pytest.mark.parametrize("far_rule", [True, False])
def test_gamma_moments_below_the_spectrum_against_cubature(far_rule):
    c, H = gamma_psd_model()
    theta = [(0.0, 0.0, 0.0), (0.7, -0.4, 1.1), (-2.0, 1.3, 0.2)]
    mons = _core._testing.gamma_moment_monomials(2)
    W = -0.8
    delta, pv = _core._testing.scan_gamma_moments(
        c, _OCTANTS, np.array([W]), theta, degree=2, far_rule=far_rule
    )
    ref = gamma_brute_force(H, W, theta, mons)
    assert np.abs(delta).max() == 0.0
    scale = np.abs(ref).max()
    # (the 6 x 6 Gauss-Legendre rule over each pyramid's base face limits
    # the scan to about 1e-7 here, as for scan_gamma_cubes)
    assert np.abs(pv[..., 0] - ref).max() < 1e-6 * scale


def test_gamma_moments_delta_on_spheres():
    # H = diag(mu_b |u|^2): sheet b is the sphere |u| = r_b = sqrt(W / mu_b)
    # inside the box, and delta(P) sgn(P_W) adj_bb = delta(W - mu_b |u|^2):
    # the moment is (1 / (2 mu_b r_b)) times the sphere's integral of u^beta
    # e^{i theta.u} (product Gauss in cos(polar angle) x trapezoid in phi)
    mu = (2.0, 3.0, 5.0)
    R2 = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0}
    c = np.zeros((9, 5, 5, 5))
    for b in range(3):
        for m, v in R2.items():
            c[(b,) + m] = mu[b] * v
    theta = [(0.0, 0.0, 0.0), (0.7, -0.4, 1.1), (-2.5, 1.3, 0.2)]
    mons = _core._testing.gamma_moment_monomials(4)
    W = np.array([0.4, 1.5])
    delta, pv = _core._testing.scan_gamma_moments(
        c, _OCTANTS, W, theta, degree=4
    )
    x, wx = np.polynomial.legendre.leggauss(60)
    phi = np.arange(120) * 2 * np.pi / 120
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1 - ct**2)
    n = np.stack([st * np.cos(ph), st * np.sin(ph), ct], -1).reshape(-1, 3)
    dA = (wx[:, None] * np.full(phi.shape, 2 * np.pi / 120)).ravel()
    for w_idx, E in enumerate(W):
        for b in range(3):
            r = np.sqrt(E / mu[b])
            assert r < 1.0
            u = r * n
            scale = 2 * np.pi * r / mu[b]  # the beta = 0, theta = 0 moment
            for t, th in enumerate(theta):
                f = (
                    dA
                    * r
                    * r
                    * np.exp(1j * u @ np.asarray(th))
                    / (2 * mu[b] * r)
                )
                for k, e in enumerate(mons):
                    ref = np.sum(f * np.prod(u ** np.asarray(e), axis=1))
                    got = delta[t, k, b, b, w_idx]
                    assert abs(got - ref) < 1e-6 * scale, (
                        E,
                        b,
                        th,
                        e,
                        got,
                        ref,
                    )
    off = np.ones((3, 3), bool)
    np.fill_diagonal(off, False)
    assert np.abs(delta[:, :, off]).max() < 1e-12
    # the DOS path gives the same delta part and no PV
    d2, p2 = _core._testing.scan_gamma_moments(
        c, _OCTANTS, W, theta, degree=4, want_re_g=False
    )
    assert p2 is None and np.allclose(d2, delta, rtol=0, atol=1e-13)


def test_gamma_moments_far_rule_matches_roots():
    c, _ = gamma_psd_model()
    theta = [(0.0, 0.0, 0.0), (0.7, -0.4, 1.1), (-2.0, 1.3, 0.2)]
    W = np.array([0.3, 2.0, 9.0, 40.0])
    res = []
    for far_rule in (True, False):
        res.append(
            _core._testing.scan_gamma_moments(
                c, _OCTANTS, W, theta, degree=3, far_rule=far_rule
            )
        )
    for a, b in zip(res[0], res[1]):
        scale = np.abs(b).max(axis=(1, 2, 3), keepdims=True)
        assert np.all(np.abs(a - b) <= 1e-10 * scale)


def test_gamma_node_weights_trace_is_the_models_g_and_re_g():
    c, _ = gamma_psd_model()  # in grid-index units: the 64-cube box
    shape = (10, 10, 10)
    W = np.array([-0.5, 0.3, 2.0, 9.0, 30.0])
    nodes, delta, pv = _core._testing.gamma_model_node_weights(
        c, shape, W, [(0.0, 0.0, 0.0)]
    )
    assert nodes.shape == (125, 3)
    _, dos, re_g = _core.integrate_gamma_model(c, shape, W)[:3]
    d = np.einsum("miiw->w", delta[0])
    p = np.einsum("miiw->w", pv[0])
    assert np.allclose(d, dos, rtol=1e-11, atol=1e-14)
    assert np.allclose(p, re_g, rtol=1e-11)


def test_gamma_node_weights_reproduce_a_polynomial_projection():
    # A~(x) a polynomial of degree <= 4 (complex 3x3): the fit reproduces it
    # from its node values, so sum_m Tr[A~_m Wt_m] is the moments'
    # sum_beta Tr[a_beta M_beta] (moments in u = x / 2, x^beta = 2^|beta|
    # u^beta, volume 2^3 / n_nodes)
    c, _ = gamma_psd_model()
    shape = (10, 10, 10)
    W = np.array([-0.5, 0.3, 9.0])
    theta = [(0.0, 0.0, 0.0), (0.3, -0.2, 0.45)]
    rng = np.random.default_rng(5)
    mons = _core._testing.gamma_moment_monomials(4)
    a = {}
    for e in [(0, 0, 0), (1, 0, 0), (0, 1, 1), (2, 0, 2), (0, 0, 3)]:
        a[e] = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    nodes, delta, pv = _core._testing.gamma_model_node_weights(
        c, shape, W, theta
    )
    A_nodes = sum(
        np.prod(nodes.astype(float) ** np.array(e), axis=1)[:, None, None] * v
        for e, v in a.items()
    )
    got = [np.einsum("mij,rmjiw->rw", A_nodes, x) for x in (delta, pv)]
    cu = c * 2.0 ** np.add.outer(
        np.add.outer(np.arange(5), np.arange(5)), np.arange(5)
    )
    mom = _core._testing.scan_gamma_moments(
        cu, _OCTANTS, W, [tuple(2 * np.array(t)) for t in theta], degree=4
    )
    for g, M in zip(got, mom):
        ref = 0.0
        for e, v in a.items():
            b = mons.index(list(e))
            ref = ref + 2.0 ** sum(e) * np.einsum("ij,rjiw->rw", v, M[:, b])
        ref = ref * 8 / 1000
        assert np.allclose(g, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())


def test_gamma_node_weights_trace_with_a_phase_on_spheres():
    # H = diag(mu_b |x|^2), spheres of radius r_b < 2 steps inside the box:
    # sum_m Tr Wt_m = sum_b (2 pi r_b / mu_b) sin(|theta| r_b)/(|theta| r_b),
    # per cube volume 1 / n_nodes
    mu = (2.0, 3.0, 5.0)
    c = np.zeros((9, 5, 5, 5))
    for b in range(3):
        for e in [(2, 0, 0), (0, 2, 0), (0, 0, 2)]:
            c[(b,) + e] = mu[b]
    shape = (10, 10, 10)
    theta = [(0.0, 0.0, 0.0), (2 * np.pi * 1 / 10, 0.0, -2 * np.pi * 2 / 10)]
    W = np.array([0.5, 4.0])
    _, delta, _ = _core._testing.gamma_model_node_weights(c, shape, W, theta)
    got = np.einsum("rmiiw->rw", delta)
    for r, th in enumerate(theta):
        k = np.linalg.norm(th)
        for w, E in enumerate(W):
            radii = [np.sqrt(E / m) for m in mu]
            assert max(radii) < 2.0
            ref = sum(
                2 * np.pi * rb / m * np.sinc(k * rb / np.pi)
                for rb, m in zip(radii, mu)
            )
            assert abs(got[r, w] / (ref / 1000) - 1) < 1e-6


def test_band_delta_weights_are_the_sparse_node_weights(grid):
    # the public, sparse delta weights are the dense per-node weights, and
    # summed over the nodes they are g
    energies = np.linspace(
        grid.values.min() - 0.2, grid.values.max() + 0.2, 17
    )
    w = band_delta_weights(grid, energies, degeneracy=2.0)
    dense, _ = _core._testing.band_node_weights(
        grid.values, grid.gradients, energies, want_re_g=False
    )
    assert w.start[0] == 0 and w.start[-1] == len(w.value)
    assert np.all(w.value > 0)
    assert np.allclose(
        w.dense(grid.n_bands, grid.shape),
        2.0 * np.moveaxis(dense, -1, 0),
        rtol=0,
        atol=1e-13 * np.abs(dense).max(),
    )
    d = band_dos(grid, energies, degeneracy=2.0)
    assert np.allclose(
        w.dense(grid.n_bands, grid.shape).sum(axis=(2, 3, 4)).T,
        d.dos.per_band,
        rtol=0,
        atol=1e-12 * np.abs(d.dos.per_band).max(),
    )
