"""
Two dimensions through Python: BandGrid infers the dimension from the
arrays, band_dos and band_greens (and the phonon paths) dispatch on it.
Checked on the nearest-neighbor square lattice E = -2 (cos 2 pi u + cos 2
pi v), whose g and Re G are complete elliptic integrals; the phonon paths'
acoustic model at Gamma on a layer with a flexural branch (W ~ q^4) and,
when the data are there, on graphene against an exact ray-wise reference and
on MoS2 before and after the rotational sum rules.
"""

import os

import numpy as np
import pytest
from scipy.special import ellipk

from tres_serols import (
    BandGrid,
    BlockOptions,
    InvalidInput,
    PhononGrid,
    ThreePhononIntegrator,
    TresSerolsWarning,
    band_delta_weights,
    band_dos,
    band_greens,
    layer_mirror,
    phonon_delta_weights,
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonon_pdos,
    three_phonon_weights,
)

#: the force constants of the low-dimensional examples, in the repository
LOWDIM_DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def square(n, n_bands=1):
    u = np.arange(n) / n
    x, y = np.meshgrid(2 * np.pi * u, 2 * np.pi * u, indexing="ij")
    E = np.stack([-2 * (np.cos(x) + np.cos(y)) + b for b in range(n_bands)])
    dE = np.stack(
        [np.stack([4 * np.pi * np.sin(x), 4 * np.pi * np.sin(y)], axis=-1)]
        * n_bands
    )
    return E, dE


def exact(e):
    """g and Re G (scipy's ellipk takes the parameter m = k^2)."""
    inside = np.abs(e) < 4
    g = np.zeros_like(e)
    g[inside] = ellipk(1 - e[inside] ** 2 / 16) / (2 * np.pi**2)
    re = np.empty_like(e)
    re[inside] = np.sign(e[inside]) * ellipk(e[inside] ** 2 / 16) / (2 * np.pi)
    out = e[~inside]
    re[~inside] = 2 / (np.pi * out) * ellipk(16 / out**2)
    return g, re


def test_grid_dimension():
    E, dE = square(12)
    grid = BandGrid(E, dE)
    assert grid.dim == 2 and grid.shape == (12, 12)
    assert grid.cube_volume == 1 / 144
    np.testing.assert_allclose(grid.spacings, [1 / 12, 1 / 12])
    with pytest.raises(InvalidInput, match="gradients"):
        BandGrid(E, dE[..., :1])


def test_square_lattice():
    E, dE = square(24, n_bands=2)
    grid = BandGrid(E, dE)
    e = np.array([-4.5, -3.2, -1.0, 0.5, 2.5, 4.5])
    dos = band_dos(grid, e)
    greens = band_greens(grid, e)
    g, re = exact(e)
    np.testing.assert_allclose(dos.dos.per_band[0], g, atol=2e-5)
    np.testing.assert_allclose(greens.re_g.per_band[0], re, atol=5e-5)
    np.testing.assert_allclose(greens.im_g.per_band[0], -np.pi * g, atol=1e-4)
    # the second band is the first shifted by 1
    g1, re1 = exact(e - 1)
    np.testing.assert_allclose(dos.dos.per_band[1], g1, atol=2e-5)
    np.testing.assert_allclose(greens.re_g.per_band[1], re1, atol=5e-5)
    assert dos.N.per_band[0, 0] == 0 and dos.N.per_band[
        0, -1
    ] == pytest.approx(1, abs=1e-12)
    # a Fortran-order copy gives the same results
    gf = BandGrid(np.asfortranarray(E), np.asfortranarray(dE))
    np.testing.assert_allclose(
        band_dos(gf, e).N.per_band, dos.N.per_band, atol=1e-13
    )


def kinked(n):
    """2 + |s|^2 + 1.5 |s| (s_x^2 + 0.3 s_y^2) / (s_x^2 + 1.5 s_y^2), with
    s = sin(pi u): a cone at Gamma and, at u = (1/2, 0), a saddle of value
    4.5 whose isolines turn sharply across x just above it."""
    u = np.stack(np.meshgrid(*(np.arange(n) / n,) * 2, indexing="ij"), -1)
    w, eps = np.array([1.0, 0.3]), np.array([1.0, 1.5])
    s2 = np.sin(np.pi * u) ** 2
    ds2 = np.pi * np.sin(2 * np.pi * u)
    q = np.sqrt(s2.sum(-1))
    num, den = s2 @ w, s2 @ eps
    safe = np.where(den == 0, 1.0, den)
    f = np.where(den == 0, 0.0, num / safe)
    df = np.where(
        den[..., None] == 0,
        0.0,
        (w * den[..., None] - eps * num[..., None])
        / safe[..., None] ** 2
        * ds2,
    )
    dq = np.where(
        q[..., None] == 0,
        0.0,
        ds2 / (2 * np.where(q == 0, 1.0, q))[..., None],
    )
    E = 2.0 + s2.sum(-1) + 1.5 * q * f
    dE = ds2 + 1.5 * (dq * f[..., None] + q[..., None] * df)
    return BandGrid(E[None], dE[None])


def test_dos_path_near_a_saddle_inside_a_square():
    # on an odd grid the saddle falls inside a square; just above it g
    # changes steeply across the lines, and the DOS path refines them
    # until g converges, as the Green's path does for Re G
    e = np.linspace(4.502, 4.51, 5)
    ref = band_dos(kinked(192), e).dos.per_band[0]
    grid = kinked(15)
    g = band_dos(grid, e).dos.per_band[0]
    g_green = -band_greens(grid, e).im_g.per_band[0] / np.pi
    np.testing.assert_allclose(g, g_green, rtol=1e-6)
    np.testing.assert_allclose(g, ref, rtol=1e-2)


def test_mask():
    E, dE = square(8)
    grid = BandGrid(E, dE)
    e = np.array([-1.0, 1.0])
    mask = np.zeros((1, 8, 8), bool)
    mask[:, :3] = True
    a = band_dos(grid, e, mask=mask)
    b = band_dos(grid, e, mask=~mask)
    np.testing.assert_allclose(
        a.N.per_band + b.N.per_band, band_dos(grid, e).N.per_band, atol=1e-13
    )
    with pytest.raises(InvalidInput, match="mask"):
        band_dos(grid, e, mask=np.ones((1, 8), bool))


def test_band_delta_weights():
    # (i, j) nodes; summed over them, g; with the nodes' cos 2 pi u, -E / 4 g
    # (on the isocontour cos 2 pi u + cos 2 pi v = -E / 2) to the error of the
    # bilinear interpolation; the mask
    n = 32
    E, dE = square(n, n_bands=2)
    grid = BandGrid(E, dE)
    e = np.array([-3.1, -1.3, 0.7, 2.9])
    w = band_delta_weights(grid, e)
    assert w.node.shape == (len(w.value), 2)
    dense = w.dense(2, grid.shape)
    d = band_dos(grid, e)
    np.testing.assert_allclose(
        dense.sum(axis=(2, 3)).T, d.dos.per_band, rtol=1e-12
    )
    cos_u = np.cos(2 * np.pi * np.arange(n) / n)[:, None]
    np.testing.assert_allclose(
        (dense[:, 0] * cos_u).sum(axis=(1, 2)),
        -e / 4 * d.dos.per_band[0],
        rtol=5e-3,
    )
    mask = np.zeros((2, n, n), bool)
    mask[1] = True
    assert np.all(band_delta_weights(grid, e, mask=mask).band == 1)
    with pytest.raises(ValueError, match="dimensional"):
        band_delta_weights(BandGrid(E[:, :, 0], dE[:, :, 0, 0]), e)


def layer(n, eps=0.0):
    """A flexural branch W = 0.3 s^2 - eps s (~ q^4 at Gamma for eps = 0),
    an in-plane one W = 3 s and an optical one, s = 4 - 2 cos(2 pi u1) - 2
    cos(2 pi u2)."""
    u = np.arange(n) / n
    x, y = np.meshgrid(2 * np.pi * u, 2 * np.pi * u, indexing="ij")
    s = 4 - 2 * np.cos(x) - 2 * np.cos(y)
    ds = np.stack([4 * np.pi * np.sin(x), 4 * np.pi * np.sin(y)], axis=-1)
    W = np.stack([0.3 * s * s - eps * s, 3 * s, 30 + np.cos(x)])
    dW = np.stack(
        [
            (0.6 * s - eps)[..., None] * ds,
            3 * ds,
            np.stack([-2 * np.pi * np.sin(x), 0 * x], axis=-1),
        ]
    )
    return PhononGrid(W, dW)


def square_N(s0):
    """The fraction of the zone where s < s0 (midpoints in u1, exact in
    u2)."""
    u = (np.arange(100000) + 0.5) / 100000
    c = np.clip((4 - s0 - 2 * np.cos(2 * np.pi * u)) / 2, -1, 1)
    return np.mean(np.arccos(c) / np.pi)


def test_phonons_acoustic_model():
    grid = layer(16)
    W = np.array([1e-4, 1e-2, 1.0])
    with pytest.warns(UserWarning, match="go negative"):
        plain = phonon_dos(grid, np.sqrt(W))
    d = phonon_dos(grid, np.sqrt(W), gamma_acoustic_radius=2)
    g = phonon_greens(grid, W, gamma_acoustic_radius=2)
    # the flexural band (growing like q^4) and the single in-plane one,
    # modeled one by one: a channel each
    assert d.report is None and d.channels == ((0,), (1,), (2,))
    assert d.lowdim.acoustic_joint is None
    assert [m.band for m in d.lowdim.acoustic_models] == [0, 1]
    assert d.lowdim.acoustic_models[0].degree == 8
    exact = np.array([square_N(np.sqrt(w / 0.3)) for w in W])
    np.testing.assert_allclose(d.N.per_channel[0], exact, rtol=1e-3)
    assert abs(plain.N.per_channel[0][0] - exact[0]) > 0.2 * exact[0]
    np.testing.assert_allclose(
        -g.im_g.per_channel / np.pi * 2 * np.sqrt(W),
        d.dos.per_channel,
        rtol=1e-4,
    )
    # the broken model also leaves the window's model non-monotonic
    with pytest.warns(TresSerolsWarning, match="not monotonic"):
        with pytest.warns(TresSerolsWarning, match="rotational invariance"):
            phonon_dos(
                layer(16, eps=0.05), np.sqrt(W), gamma_acoustic_radius=2
            )
    with pytest.raises(InvalidInput, match="eigenvectors"):
        phonon_pdos(grid, np.sqrt(W))


def around(E0):
    """Energies +-1e-6 from E0, then some within rounding of it."""
    d = np.array([1e-12, 1e-13, 1e-15])
    return E0 + np.concatenate([[-1e-6, 1e-6], -d, [0.0], d])


def assert_no_spike(values, E0):
    values = np.abs(values)
    assert np.all(np.isfinite(values)), E0
    # (up to the logarithm of a saddle)
    assert values[2:].max() < 5 * values[:2].max(), E0


def test_band_extrema_at_nodes():
    # the lines tangent to the isocontour at a node have no weight: g is 1 /
    # (4 pi) just inside the band, 0 outside
    grid = BandGrid(*square(8))
    for E0 in (-4.0, 4.0):
        e = around(E0)
        for g in (
            band_dos(grid, e).dos.total,
            -band_greens(grid, e).im_g.total / np.pi,
            band_delta_weights(grid, e).dense(1, (8, 8)).sum(axis=(1, 2, 3)),
        ):
            assert np.all(g < 1.1 / (4 * np.pi)), E0


@pytest.mark.parametrize(
    "dyn, E0, re_g",
    [
        ("springs", 6.0, False),  # (Re G crosses zero nearby)
        ("dirac", 5.0, True),
        ("diatomic_layer", 2.8, True),  # a maximum and a minimum
        ("diatomic_layer", None, True),  # two maxima, at (1/2, 1/2)
    ],
)
def test_pair_and_projected_extrema_at_nodes(dyn, E0, re_g):
    # as above for the pair blocks and the projected paths
    grid = layer_grid(globals()[dyn], 8, eigenvectors=True)
    if E0 is None:
        E0 = grid.values[3, 4, 4]
    W = around(E0)
    g = phonon_greens(grid, W)
    m = phonon_greens_matrix(grid, W, (1, 1))
    assert_no_spike(phonon_dos(grid, np.sqrt(W)).dos.total, E0)
    assert_no_spike(np.abs(m.delta).max(axis=(1, 2)), E0)
    if re_g:
        assert_no_spike(np.abs(m.pv).max(axis=(1, 2)), E0)
        if dyn != "dirac":
            assert_no_spike(g.re_g.total, E0)


def test_flexural_bands():
    # on 8 x 8 the fit leaves the flexural branch a small q^2 term
    grid = layer(8)
    W = np.array([1e-6, 1e-4])
    exact = np.array([square_N(np.sqrt(w / 0.3)) for w in W])
    free = phonon_dos(grid, np.sqrt(W), gamma_acoustic_radius=2)
    d = phonon_dos(
        grid, np.sqrt(W), gamma_acoustic_radius=2, flexural_bands=[0]
    )
    assert not d.warnings
    assert [m.flexural for m in d.lowdim.acoustic_models] == [True, False]
    assert d.lowdim.acoustic_models[0].coefficients[:3] == (0.0, 0.0, 0.0)
    np.testing.assert_allclose(d.N.per_channel[0], exact, rtol=3e-3)
    assert abs(free.N.per_channel[0][0] / exact[0] - 1) > 0.1
    # chosen rather than named: the band growing like q^4
    chosen = phonon_dos(
        grid, np.sqrt(W), gamma_acoustic_radius=2, n_flexural=1
    )
    assert [m.flexural for m in chosen.lowdim.acoustic_models] == [True, False]
    np.testing.assert_array_equal(chosen.N.per_channel, d.N.per_channel)
    g = phonon_greens(grid, W, gamma_acoustic_radius=2, flexural_bands=[0])
    np.testing.assert_allclose(
        -g.im_g.per_channel[0] / np.pi * 2 * np.sqrt(W),
        d.dos.per_channel[0],
        rtol=1e-4,
    )
    with pytest.raises(InvalidInput, match="gamma_acoustic_radius"):
        phonon_dos(grid, np.sqrt(W), flexural_bands=[0])
    with pytest.raises(InvalidInput, match="not acoustic"):
        phonon_dos(
            grid, np.sqrt(W), gamma_acoustic_radius=2, flexural_bands=[2]
        )


def phonopy_layer(data, fc, supercell):
    """The dynamical matrix (THz^2) of a layer at reduced (u1, u2)."""
    from phonopy import Phonopy
    from phonopy.file_IO import parse_FORCE_CONSTANTS
    from phonopy.interface.vasp import read_vasp

    ph = Phonopy(
        read_vasp(os.path.join(data, "POSCAR")),
        supercell_matrix=np.diag([supercell, supercell, 1]),
        primitive_matrix=np.eye(3),
    )
    ph.force_constants = parse_FORCE_CONSTANTS(os.path.join(data, fc))
    f2 = ph.unit_conversion_factor**2

    def dyn(q):
        ph.dynamical_matrix.run([q[0], q[1], 0.0])
        return ph.dynamical_matrix.dynamical_matrix * f2

    return dyn


def layer_grid(dyn, n, step=1e-5, eigenvectors=False):
    rows = []
    for i in range(n):
        for j in range(n):
            q = np.array([i / n, j / n])
            w, U = np.linalg.eigh(dyn(q))
            g = []
            for e in np.eye(2) * step:
                dD = (dyn(q + e) - dyn(q - e)) / (2 * step)
                g.append(np.real(np.einsum("an,ab,bn->n", U.conj(), dD, U)))
            rows.append((w, np.stack(g, axis=-1), U))
    W = np.stack([r[0] for r in rows], axis=-1).reshape(-1, n, n)
    dW = np.stack([r[1] for r in rows], axis=1).reshape(-1, n, n, 2)
    U = np.array([r[2] for r in rows]).reshape(n, n, *rows[0][2].shape)
    return PhononGrid(W, dW, eigenvectors=U if eigenvectors else None)


def springs(q):
    """The in-plane modes of a square lattice with nearest (1) and diagonal
    (1/2) springs, elastically isotropic at long wavelengths."""
    x, y = 2 * np.pi * np.asarray(q)
    c = 1 - np.cos(x) * np.cos(y)
    xy = np.sin(x) * np.sin(y)
    return np.array(
        [[2 * (1 - np.cos(x)) + c, xy], [xy, 2 * (1 - np.cos(y)) + c]]
    )


def test_projected_paths():
    grid = layer_grid(springs, 16, eigenvectors=True)
    omega = np.array([0.2, 1.5, 2.2])
    p = phonon_pdos(grid, omega, gamma_acoustic_radius=2)
    d = phonon_dos(grid, omega, gamma_acoustic_radius=2)
    np.testing.assert_allclose(p.pdos.sum(axis=0), d.dos.total, rtol=1e-9)
    W = np.array([-1.0, 20.0])  # off the bands, [0, 6]
    gm = phonon_greens_matrix(grid, W, (2, 1), gamma_acoustic_radius=2)
    assert gm.supercell == (2, 1) and gm.pv.shape == (2, 4, 4)
    u = (np.arange(200) + 0.5) / 200
    for w, G in zip(W, gm.pv):
        for R in (0, 1):
            ref = np.mean(
                [
                    np.exp(2j * np.pi * a * R)
                    * np.linalg.inv(w * np.eye(2) - springs((a, b)))
                    for a in u
                    for b in u
                ],
                axis=0,
            )
            np.testing.assert_allclose(
                G[2 * R : 2 * R + 2, :2], ref, atol=5e-3 * np.abs(G).max()
            )
    dw = phonon_delta_weights(grid, np.array([0.04, 2.25]))
    g = phonon_greens(grid, np.array([0.04, 2.25]))
    np.testing.assert_allclose(
        -np.pi * np.trace(dw.delta, axis1=1, axis2=2).real,
        g.im_g.total,
        rtol=1e-9,
    )
    assert dw.node.shape[1] == 2


def diatomic_layer(q, masses=(1.0, 2.5)):
    """The in-plane modes of a square lattice with atoms at (0, 0) and
    (1/2, 1/2): central springs between unlike nearest neighbors (1) and
    like neighbors along the axes (1/2); the periodic gauge."""
    D = np.zeros((4, 4), complex)
    bonds = []
    for L in [(0, 0), (-1, 0), (0, -1), (-1, -1)]:
        r = np.array(L) + 0.5
        bonds += [(0, 1, L, r, 1.0), (1, 0, tuple(-np.array(L)), -r, 1.0)]
    for a in (0, 1):
        for L in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            bonds.append((a, a, L, np.array(L, float), 0.5))
    for a, b, L, r, k in bonds:
        K = k * np.outer(r, r) / (r @ r)
        phase = np.exp(2j * np.pi * np.asarray(q) @ np.array(L))
        D[2 * a : 2 * a + 2, 2 * b : 2 * b + 2] -= (
            K * phase / np.sqrt(masses[a] * masses[b])
        )
        D[2 * a : 2 * a + 2, 2 * a : 2 * a + 2] += K / masses[a]
    return D


def diatomic_layer_3d(q, masses=(1.0, 2.5)):
    """diatomic_layer with the out-of-plane modes: z springs between
    unlike nearest neighbors (0.4) and like neighbors along the axes
    (0.2). Both atoms are in the plane: the mirror z -> -z separates the
    out-of-plane modes (ZA, ZO) from the in-plane ones."""
    D = np.zeros((6, 6), complex)
    inplane = diatomic_layer(q, masses)
    for a in (0, 1):
        for b in (0, 1):
            D[3 * a : 3 * a + 2, 3 * b : 3 * b + 2] = inplane[
                2 * a : 2 * a + 2, 2 * b : 2 * b + 2
            ]
    x, y = 2 * np.pi * np.asarray(q)
    s = 1 + np.exp(-1j * x) + np.exp(-1j * y) + np.exp(-1j * (x + y))
    axes = 2 * (np.cos(x) + np.cos(y))
    zz = np.array([[1.6 + 0.8 - 0.2 * axes, -0.4 * s], [0, 0]], complex)
    zz[1] = [-0.4 * np.conj(s), 1.6 + 0.8 - 0.2 * axes]
    D[2::3, 2::3] = zz / np.sqrt(np.outer(masses, masses))
    return D


def test_operators_without_translations_vanish_as_they_should():
    # as in three dimensions (test_projected.py): for the atoms'
    # displacement against each other, orthogonal to the rigid translations,
    # b^H Gamma^delta(W) b goes as W at low W. In plane, through the
    # acoustic block's window, whose numerators are anchored at Gamma's
    # node; out of plane, with the mirror, through ZA's own model, alone in
    # the odd sector and so anchored at Gamma's node too
    grid = layer_grid(diatomic_layer_3d, 16, eigenvectors=True)
    mirror = np.diag([1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
    grid = PhononGrid(
        grid.values,
        grid.gradients,
        eigenvectors=grid.eigenvectors,
        mirror=mirror,
    )
    W = 0.02 * 4.0 ** -np.arange(4)
    # no velocity matrices: finite differences where the sectors' bands
    # are degenerate
    with pytest.warns(TresSerolsWarning, match="finite differences"):
        m = phonon_greens_matrix(grid, W, (1, 1), gamma_acoustic_radius=2)
    assert (
        m.lowdim.acoustic_joint is not None and m.lowdim.acoustic_joint.block
    )
    assert len(m.lowdim.acoustic_models) == 1
    assert not any("anchored" in w for w in m.warnings)
    for axis in range(3):
        b = np.zeros(6)
        b[axis], b[3 + axis] = np.sqrt(2.5), -1.0
        b /= np.linalg.norm(b)
        f = np.array([np.vdot(b, d @ b).real for d in m.delta])
        assert np.all(f > 0)
        np.testing.assert_allclose(f / W, f[-1] / W[-1], rtol=0.02)


def test_mirror_sectors():
    """Two modes, D = O diag(A, B) O^T with an even A and an odd B that
    cross exactly along x + y = pi: with the mirror, the bands sorted by
    sector are A and B themselves (as in cpp/tests/test_sectors_2d.cpp)."""
    t = 0.3
    O = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    M = O @ np.diag([1.0, -1.0]) @ O.T

    def dyn(q):
        c = np.cos(2 * np.pi * q[0]) + np.cos(2 * np.pi * q[1])
        return O @ np.diag([2.5 - c, 2.5 + 0.6 * c]) @ O.T

    grid = layer_grid(dyn, 16, eigenvectors=True)
    W = np.array([1.0, 2.2, 3.4])
    plain = phonon_greens(grid, W)
    # the sectors' bands cross: finite differences there
    with pytest.warns(TresSerolsWarning, match="finite differences"):
        sorted_ = phonon_greens(
            PhononGrid(
                grid.values,
                grid.gradients,
                eigenvectors=grid.eigenvectors,
                velocity_matrices=grid.velocity_matrices,
                mirror=M,
            ),
            W,
        )
    assert sorted_.lowdim.sectors == (1,) and plain.lowdim.sectors == ()
    assert sorted_.channel_labels == ("even-0", "odd-0")
    np.testing.assert_allclose(sorted_.im_g.total, plain.im_g.total, rtol=1e-3)
    with pytest.raises(InvalidInput):
        phonon_greens(
            PhononGrid(
                grid.values,
                grid.gradients,
                eigenvectors=grid.eigenvectors,
                mirror=np.eye(2),
            ),
            W,
        )


def test_layer_mirror():
    cell = np.diag([2.0, 2.0, 10.0])
    cell[1, 0] = 1.0
    # graphene-like: both atoms in the plane z = 0.5
    M = layer_mirror(cell, [[0.0, 0.0, 0.5], [1 / 3, 1 / 3, 0.5]], [6, 6])
    np.testing.assert_array_equal(np.diag(M), [1, 1, -1, 1, 1, -1])
    # MoS2-like: the two S atoms are each other's images
    M = layer_mirror(
        cell,
        [[0.0, 0.0, 0.5], [1 / 3, 1 / 3, 0.4], [1 / 3, 1 / 3, 0.6]],
        [42, 16, 16],
    )
    assert M[3:6, 6:9].tolist() == np.diag([1.0, 1.0, -1.0]).tolist()
    np.testing.assert_allclose(M @ M, np.eye(9))
    with pytest.raises(InvalidInput):  # buckled: no horizontal mirror
        layer_mirror(cell, [[0.0, 0.0, 0.5], [1 / 3, 1 / 3, 0.55]], [14, 14])


def dirac(q):
    """Two bands 4 -+ |v| with v = (sin 2 pi u1, sin 2 pi u2): Dirac cones
    at (0, 0), (0, 1/2), (1/2, 0) and (1/2, 1/2)."""
    s1, s2 = np.sin(2 * np.pi * np.asarray(q))
    return np.array([[4.0 + s1, s2], [s2, 4.0 - s1]])


def dirac_N(W):
    """The pair's count below W (up to 2): the area where |v| > t = |W -
    4|, from the fraction of u2 with sin^2 > a."""
    s = np.sin(2 * np.pi * (np.arange(200000) + 0.5) / 200000) ** 2
    a = np.clip(abs(W - 4.0) ** 2 - s, 0.0, 1.0)
    outside = np.mean(1 - 2 / np.pi * np.arcsin(np.sqrt(a)))
    return outside if W < 4.0 else 2.0 - outside


def test_touching_pair():
    grid = layer_grid(dirac, 24, eigenvectors=True)
    W = np.array([3.0, 3.9, 4.05, 4.6])
    d = phonon_dos(grid, np.sqrt(W))
    assert d.channels == ((0,), (0, 1), (1,))
    assert d.lowdim.pair_squares[(0, 1)] > 0 and d.n_bands == 2
    plain = phonon_dos(grid, np.sqrt(W), blocks=BlockOptions(alpha=0.0))
    assert plain.channels == ((0,), (1,)) and not plain.lowdim.pair_squares
    exact = np.array([dirac_N(w) for w in W])
    err = np.abs(d.N.total - exact).max()
    assert err < 1e-4
    assert err < 0.2 * np.abs(plain.N.total - exact).max()
    # without the eigenvectors: one by one, noted
    bands = phonon_dos(PhononGrid(grid.values, grid.gradients), np.sqrt(W))
    assert any("touch" in n for n in bands.notes)
    assert "squares through their block" in d.summary()


def test_graphene_projected():
    pytest.importorskip("phonopy")
    data = os.path.join(LOWDIM_DATA, "graphene")
    if not os.path.exists(os.path.join(data, "FORCE_CONSTANTS")):
        pytest.skip("no graphene data")
    dyn = phonopy_layer(data, "FORCE_CONSTANTS", 9)
    grid = layer_grid(dyn, 24, eigenvectors=True)
    f = np.array([0.5, 2.0, 10.0, 40.0])  # THz
    p = phonon_pdos(grid, f, gamma_acoustic_radius=2, flexural_bands=[0])
    d = phonon_dos(grid, f, gamma_acoustic_radius=2, flexural_bands=[0])
    np.testing.assert_allclose(p.pdos.sum(axis=0), d.dos.total, rtol=1e-9)
    # the two atoms are equivalent (up to the arbitrary eigenvectors of
    # bands degenerate at nodes, e.g. at K), and x and y by the hexagonal
    # symmetry, also at low frequency, where the in-plane polarizations'
    # direction-dependent limit at Gamma decides the shares
    np.testing.assert_allclose(
        p.pdos[:3], p.pdos[3:], rtol=1e-3, atol=1e-12 * p.pdos.max()
    )
    np.testing.assert_allclose(p.pdos[0, :3], p.pdos[1, :3], rtol=1e-2)
    # without the model at Gamma (and warned so)
    with pytest.warns(TresSerolsWarning, match="go negative"):
        plain = phonon_pdos(grid, f[:2])
    assert np.abs(plain.pdos[0] / plain.pdos[1] - 1).max() > 0.05


def ray_N(dyn, x, n_theta=64, r_max=0.2, bands=(0,)):
    """The bands' N(x) near Gamma: along each ray the radius (reduced
    coordinates) where each reaches x, by bisection; N = int r^2/2
    dtheta."""

    def band(q, b):
        w = np.linalg.eigvalsh(dyn(q))[b]
        return np.sign(w) * np.sqrt(abs(w))

    total = 0.0
    for t in 2 * np.pi * np.arange(n_theta) / n_theta:
        d = np.array([np.cos(t), np.sin(t)])
        for b in bands:
            lo, hi = 0.0, r_max
            for _ in range(40):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if band(m * d, b) < x else (lo, m)
            total += 0.5 * lo * lo
    return total * 2 * np.pi / n_theta


def test_graphene_flexural_branch():
    pytest.importorskip("phonopy")
    data = os.path.join(LOWDIM_DATA, "graphene")
    if not os.path.exists(os.path.join(data, "FORCE_CONSTANTS")):
        pytest.skip("no graphene data")
    dyn = phonopy_layer(data, "FORCE_CONSTANTS", 9)
    grid = layer_grid(dyn, 24)
    f = np.array([0.05, 0.2])  # THz
    d = phonon_dos(grid, f, gamma_acoustic_radius=2)
    assert not d.warnings
    # ZA (like q^4) alone; TA and LA one by one too, their per-band models
    # fitting the window better than their characteristic polynomial (the
    # hexagonal warping makes each slightly non-polynomial, but their
    # product compounds the higher orders)
    assert d.channels[:3] == ((0,), (1,), (2,))
    assert d.lowdim.acoustic_joint is None
    ref = np.array([ray_N(dyn, x) for x in f])
    np.testing.assert_allclose(d.N.per_channel[0], ref, rtol=2e-3)
    ref_inplane = np.array([ray_N(dyn, x, bands=(1, 2)) for x in f])
    np.testing.assert_allclose(
        d.N.per_channel[1] + d.N.per_channel[2], ref_inplane, rtol=1e-2
    )
    with pytest.warns(UserWarning, match="go negative"):
        plain = phonon_dos(grid, f)
    assert abs(plain.N.per_channel[0][0] / ref[0] - 1) > 0.1


def test_mos2_rotational_invariance():
    pytest.importorskip("phonopy")
    data = os.path.join(LOWDIM_DATA, "MoS2_monolayer")
    if not os.path.exists(os.path.join(data, "FORCE_CONSTANTS.rotational")):
        pytest.skip("no MoS2 data")
    omega = np.array([0.1])
    raw = layer_grid(phonopy_layer(data, "FORCE_CONSTANTS.fixed", 7), 12)
    # the broken model also leaves the window's model non-monotonic
    with pytest.warns(TresSerolsWarning, match="not monotonic"):
        with pytest.warns(TresSerolsWarning, match="rotational invariance"):
            phonon_dos(raw, omega, gamma_acoustic_radius=2)
    fixed = layer_grid(
        phonopy_layer(data, "FORCE_CONSTANTS.rotational", 7), 12
    )
    d = phonon_dos(fixed, omega, gamma_acoustic_radius=2)
    assert not any("rotational" in w for w in d.warnings)


def graphene_grid(dyn, n, step=1e-6):
    """W, its gradients, the eigenvectors, the velocity matrices and the
    horizontal mirror of graphene on the n x n grid."""
    W = np.empty((6, n, n))
    dW = np.empty((6, n, n, 2))
    U = np.empty((n, n, 6, 6), complex)
    V = np.empty((n, n, 2, 6, 6), complex)
    for i in range(n):
        for j in range(n):
            q = np.array([i / n, j / n])
            w, u = np.linalg.eigh(dyn(q))
            W[:, i, j], U[i, j] = w, u
            for a, e in enumerate(np.eye(2) * step):
                dD = (dyn(q + e) - dyn(q - e)) / (2 * step)
                V[i, j, a] = u.conj().T @ dD @ u
                dW[:, i, j, a] = np.real(np.diag(V[i, j, a]))
    mirror = np.diag(np.tile([1.0, 1.0, -1.0], 2))  # both atoms in-plane
    return PhononGrid(
        W, dW, eigenvectors=U, velocity_matrices=V, mirror=mirror
    )


def test_graphene_three_phonon_phase_space():
    # the three-phonon phase space of the modes at q = (1/4, 1/6) converges
    # fast with the grid (at most 0.9% and 0.01% off at 24 and 96 nodes
    # per axis, against 192), with the bands sorted within the
    # mirror's sectors; the integrator answers as the one-shot function
    pytest.importorskip("phonopy")
    data = os.path.join(LOWDIM_DATA, "graphene")
    if not os.path.exists(os.path.join(data, "FORCE_CONSTANTS")):
        pytest.skip("no graphene data")
    dyn = phonopy_layer(data, "FORCE_CONSTANTS", 9)
    p3, p3_plain = {}, {}
    for n in (24, 96):
        grid = graphene_grid(dyn, n)
        q = (n // 4, n // 6)
        omega = np.sqrt(grid.values[:, q[0], q[1]])
        integrator = ThreePhononIntegrator(grid, n_flexural=1)
        assert not [w for w in integrator.warnings if "model" in w]
        for sign in (1, -1):
            r = integrator.weights(q, sign, omega)
            assert r.node.shape[1] == 2
            p3[n, sign] = np.add.reduceat(r.value, r.start[:-1])
            if n == 24:
                one = three_phonon_weights(grid, q, sign, omega, n_flexural=1)
                np.testing.assert_array_equal(one.value, r.value)
                plain = three_phonon_weights(
                    PhononGrid(
                        grid.values,
                        grid.gradients,
                        eigenvectors=grid.eigenvectors,
                        velocity_matrices=grid.velocity_matrices,
                    ),
                    q,
                    sign,
                    omega,
                    n_flexural=1,
                )
                p3_plain[sign] = np.add.reduceat(plain.value, plain.start[:-1])
    worst = max(np.abs(p3[24, s] / p3[96, s] - 1).max() for s in (1, -1))
    worst_plain = max(
        np.abs(p3_plain[s] / p3[96, s] - 1).max() for s in (1, -1)
    )
    assert worst < 1e-2
    assert worst_plain > 3 * worst


def test_progress():
    # one energy per chunk: setup, then weights and contraction per chunk,
    # then done; the results unchanged
    grid = layer_grid(springs, 16, eigenvectors=True)
    W = np.array([0.5, 1.5, 2.5])
    want = phonon_greens_matrix(
        grid, W, (2, 1), projected_memory_mb=1e-3, gamma_acoustic_radius=2
    )
    seen = []
    got = phonon_greens_matrix(
        grid,
        W,
        (2, 1),
        projected_memory_mb=1e-3,
        progress=seen.append,
        progress_interval=0.0,
        gamma_acoustic_radius=2,
    )
    np.testing.assert_allclose(
        got.pv,
        want.pv,
        rtol=0,
        atol=1e-12 * np.abs(want.pv).max(),
    )
    stages = []
    for p in seen:
        key = (p.stage, p.chunk, p.energies_done)
        if not stages or stages[-1] != key:
            stages.append(key)
    assert stages == [("setup", 0, 0)] + [
        (s, c, c) for c in range(3) for s in ("weights", "contraction")
    ] + [("done", 3, 3)]
    assert seen[-1].fraction == 1.0
