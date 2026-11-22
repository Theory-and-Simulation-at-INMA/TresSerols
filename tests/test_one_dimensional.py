"""
One dimension through Python: BandGrid infers the dimension from the
arrays, band_dos and band_greens (and the phonon paths) dispatch on it.
Checked on the nearest-neighbour chain E(u) = 2 - 2 cos(2 pi u), whose N,
g and Re G are known in closed form; the phonon paths' acoustic model at
Gamma on a model with a flexural branch (W ~ u^4) and, when the data are
there, on a WS2 (6,6) nanotube against dense sampling.
"""

import os

import numpy as np
import pytest

from tres_serols import (
    BandGrid,
    InvalidInput,
    PhononGrid,
    TresSerolsWarning,
    band_dos,
    band_greens,
    phonon_delta_weights,
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonon_pdos,
)
from tres_serols.spectra import band_patches

#: the force constants of the low-dimensional examples, in the repository
LOWDIM_DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def chain(n, n_bands=1):
    u = np.arange(n) / n
    E = np.stack([2 - 2 * np.cos(2 * np.pi * u) + b for b in range(n_bands)])
    dE = np.stack([4 * np.pi * np.sin(2 * np.pi * u)] * n_bands)
    return E, dE


def exact(e):
    inside = (e > 0) & (e < 4)
    N = np.where(e <= 0, 0.0, np.where(e >= 4, 1.0, 0.0))
    N[inside] = np.arccos(1 - e[inside] / 2) / np.pi
    g = np.zeros_like(e)
    g[inside] = 1 / (np.pi * np.sqrt(e[inside] * (4 - e[inside])))
    re = np.zeros_like(e)
    s = e[~inside] - 2
    re[~inside] = np.sign(s) / np.sqrt(s * s - 4)
    return N, g, re


def test_grid_dimension():
    E, dE = chain(16)
    g1 = BandGrid(E, dE)
    g2 = BandGrid(E, dE[..., None])
    assert g1.dim == 1 and g1.shape == (16,)
    assert g1.gradients.shape == (1, 16, 1)
    np.testing.assert_array_equal(g1.gradients, g2.gradients)
    assert g1.cube_volume == 1 / 16
    with pytest.raises(InvalidInput, match="gradients"):
        BandGrid(E, dE[:, :8])
    with pytest.raises(InvalidInput, match="values"):
        BandGrid(E[0], dE[0])
    with pytest.raises(InvalidInput, match="three-dimensional"):
        band_patches(g1)


def test_chain_against_exact():
    E, dE = chain(128)
    e = np.concatenate([np.linspace(0.5, 3.5, 40), [-1.0, -0.5, 4.5, 5.0]])
    d = band_dos(BandGrid(E, dE), e)
    g = band_greens(BandGrid(E, dE), e)
    N, dos, re = exact(e)
    assert np.abs(d.N.total - N).max() < 1e-8
    assert np.abs(d.dos.total - dos).max() < 1e-6
    assert np.abs(g.re_g.total - re).max() < 2e-6
    np.testing.assert_allclose(g.im_g.total, -np.pi * d.dos.total, atol=1e-12)


def test_chain_at_node_values():
    # an energy equal to a node's value (here the values at u and 1 - u
    # differ by rounding) crosses there in exactly one segment: g and Re G
    # as at the energies beside it
    E, dE = chain(32)
    grid = BandGrid(E, dE)
    for k in range(1, 8):
        e = E[0, k] + np.array([-1e-9, 0.0, 1e-9])
        g = band_greens(grid, e)
        im, re = g.im_g.total, g.re_g.total
        assert abs(im[1] - 0.5 * (im[0] + im[2])) < 1e-6 * abs(im[1])
        assert abs(re[1] - 0.5 * (re[0] + re[2])) < 1e-6 * abs(im[1])
        d = band_dos(grid, e)
        dos = d.dos.total
        assert abs(dos[1] - 0.5 * (dos[0] + dos[2])) < 1e-6 * dos[1]


def test_layouts_options_and_mask():
    E, dE = chain(32, n_bands=2)
    e = np.array([1.0, 3.5, 6.5])
    ref = band_dos(BandGrid(E, dE), e, degeneracy=2.0)
    # Fortran-order copies and strided views: the same numbers
    fortran = band_dos(
        BandGrid(np.asfortranarray(E), np.asfortranarray(dE)),
        e,
        degeneracy=2.0,
    )
    np.testing.assert_array_equal(fortran.N.per_band, ref.N.per_band)
    wide_E = np.repeat(E, 2, axis=1)[:, ::2]
    strided = band_dos(BandGrid(wide_E, dE), e, degeneracy=2.0)
    np.testing.assert_array_equal(strided.N.per_band, ref.N.per_band)
    assert ref.N.total[-1] == pytest.approx(4.0, abs=1e-13)
    # a mask: half the segments of band 0 (symmetric), none of band 1
    mask = np.zeros((2, 32), dtype=bool)
    mask[0, :16] = True
    m = band_dos(BandGrid(E, dE), e, mask=mask)
    assert m.N.per_band[0, -1] == pytest.approx(0.5, abs=1e-13)
    assert np.all(m.N.per_band[1] == 0)
    with pytest.raises(InvalidInput, match="mask"):
        band_dos(BandGrid(E, dE), e, mask=np.ones((2, 31), dtype=bool))


def wire(n, eps=0.0):
    """A flexural branch W = x^2/2 - eps x (~ u^4 at Gamma for eps = 0), a
    linear one W = 3 x and an optical one, x = 1 - cos(2 pi u)."""
    t = 2 * np.pi * np.arange(n) / n
    x, dx = 1 - np.cos(t), 2 * np.pi * np.sin(t)
    W = np.stack([0.5 * x * x - eps * x, 3 * x, 10 + np.cos(t)])
    dW = np.stack([(x - eps) * dx, 3 * dx, -2 * np.pi * np.sin(t)])
    return PhononGrid(W, dW)


def test_phonons_acoustic_model():
    grid = wire(48)
    W = np.array([1e-6, 1e-4, 1e-2, 1.0])
    with pytest.warns(UserWarning, match="go negative"):
        plain = phonon_dos(grid, np.sqrt(W))
    d = phonon_dos(grid, np.sqrt(W), gamma_acoustic_radius=2)
    g = phonon_greens(grid, W, gamma_acoustic_radius=2)
    assert d.report is None and d.channels == ((0,), (1,), (2,))
    bands = [m.band for m in d.lowdim.acoustic_models]
    assert bands == [0, 1]
    assert abs(d.lowdim.acoustic_models[0].coefficients[0]) < 1e-3
    exact = np.arccos(1 - np.sqrt(2 * W)) / np.pi
    np.testing.assert_allclose(d.N.per_channel[0], exact, rtol=1e-3)
    assert abs(plain.N.per_channel[0][0] - exact[0]) > 0.2 * exact[0]
    np.testing.assert_allclose(
        -g.im_g.per_channel / np.pi * 2 * np.sqrt(W),
        d.dos.per_channel,
        rtol=1e-10,
    )
    # the broken model also leaves the window's model non-monotonic
    with pytest.warns(TresSerolsWarning, match="not monotonic"):
        with pytest.warns(TresSerolsWarning, match="rotational invariance"):
            phonon_dos(wire(48, eps=0.05), np.sqrt(W), gamma_acoustic_radius=2)
    with pytest.raises(InvalidInput, match="eigenvectors"):
        phonon_pdos(grid, np.sqrt(W))


def test_flexural_bands():
    # on 12 nodes the fit leaves the flexural branch a small u^2 term
    grid = wire(12)
    W = np.array([1e-8, 1e-6])
    exact = np.arccos(1 - np.sqrt(2 * W)) / np.pi
    free = phonon_dos(grid, np.sqrt(W), gamma_acoustic_radius=3)
    d = phonon_dos(
        grid, np.sqrt(W), gamma_acoustic_radius=3, flexural_bands=[0]
    )
    assert not d.warnings
    assert [m.flexural for m in d.lowdim.acoustic_models] == [True, False]
    assert d.lowdim.acoustic_models[0].coefficients[0] == 0.0
    np.testing.assert_allclose(d.N.per_channel[0], exact, rtol=2e-3)
    assert abs(free.N.per_channel[0][0] / exact[0] - 1) > 0.1
    with pytest.raises(InvalidInput, match="out of range"):
        phonon_greens(grid, W, gamma_acoustic_radius=3, flexural_bands=[3])
    # chosen rather than named: the band growing like u^4
    chosen = phonon_dos(
        grid, np.sqrt(W), gamma_acoustic_radius=3, n_flexural=1
    )
    assert [m.flexural for m in chosen.lowdim.acoustic_models] == [True, False]
    np.testing.assert_array_equal(chosen.N.per_channel, d.N.per_channel)
    # no flexural branches in a bulk crystal
    bulk = PhononGrid(np.zeros((1, 4, 4, 4)), np.zeros((1, 4, 4, 4, 3)))
    with pytest.raises(InvalidInput, match="one and two dimensions"):
        phonon_dos(bulk, np.sqrt(W), flexural_bands=[0])
    with pytest.raises(InvalidInput, match="one and two dimensions"):
        phonon_dos(bulk, np.sqrt(W), n_flexural=1)


def test_ws2_nanotube_against_dense_sampling():
    pytest.importorskip("phonopy")
    data = os.path.join(LOWDIM_DATA, "WS2_nanotube_6_6")
    if not os.path.exists(
        os.path.join(data, "FORCE_CONSTANTS_pure.continuum")
    ):
        pytest.skip("no WS2 nanotube data")
    from phonopy import Phonopy
    from phonopy.file_IO import parse_FORCE_CONSTANTS
    from phonopy.interface.vasp import read_vasp

    ph = Phonopy(
        read_vasp(os.path.join(data, "POSCAR")),
        supercell_matrix=np.diag([1, 1, 4]),
        primitive_matrix=np.eye(3),
    )
    ph.force_constants = parse_FORCE_CONSTANTS(
        os.path.join(data, "FORCE_CONSTANTS_pure.continuum")
    )
    f2 = ph.unit_conversion_factor**2

    def dyn(u):
        ph.dynamical_matrix.run([0.0, 0.0, u])
        return ph.dynamical_matrix.dynamical_matrix * f2

    n = 64
    W, dW = [], []
    for i in range(n):
        w, U = np.linalg.eigh(dyn(i / n))
        dD = (dyn(i / n + 1e-5) - dyn(i / n - 1e-5)) / 2e-5
        W.append(w)
        dW.append(np.real(np.einsum("an,ab,bn->n", U.conj(), dD, U)))
    grid = PhononGrid(np.array(W).T, np.array(dW).T)
    omega = np.linspace(0.005, 0.2, 12)  # THz: the four acoustic branches
    d = phonon_dos(grid, omega, gamma_acoustic_radius=2)
    assert [m.band for m in d.lowdim.acoustic_models] == [0, 1, 2, 3]
    # dense reference: the four lowest branches on u in [0, 1/2], doubled
    u = (np.arange(4000) + 0.5) / 8000
    low = np.array([np.linalg.eigvalsh(dyn(x))[:4] for x in u])
    ref = np.array([2 * (low < w * w).sum() / 8000 for w in omega])
    assert np.abs(d.N.total - ref).max() < 3e-4
    # the two flexural branches (like u^4) found among the four acoustic ones
    f = phonon_dos(grid, omega, gamma_acoustic_radius=2, n_flexural=2)
    flexural = [m.band for m in f.lowdim.acoustic_models if m.flexural]
    assert flexural == [0, 1]
    assert np.abs(f.N.total - ref).max() < 3e-4


def diatomic(u):
    """A diatomic chain (masses 1 and 2, spring 1): D(u)."""
    c = -(1 + np.exp(-2j * np.pi * u)) / np.sqrt(2)
    return np.array([[2, c], [np.conj(c), 1]])


def diatomic_grid(n):
    u = np.arange(n) / n
    W, dW, U = [], [], []
    for x in u:
        w, v = np.linalg.eigh(diatomic(x))
        dD = (diatomic(x + 1e-6) - diatomic(x - 1e-6)) / 2e-6
        W.append(w)
        dW.append(np.real(np.einsum("an,ab,bn->n", v.conj(), dD, v)))
        U.append(v)
    return PhononGrid(np.array(W).T, np.array(dW).T, eigenvectors=np.array(U))


def test_projected_paths():
    grid = diatomic_grid(32)
    omega = np.array([0.3, 0.9, 1.5, 1.6])
    p = phonon_pdos(grid, omega)
    d = phonon_dos(grid, omega)
    assert p.pdos.shape == (2, 4)
    np.testing.assert_allclose(p.pdos.sum(axis=0), d.dos.total, rtol=1e-10)
    W = np.array([-0.5, 1.5, 3.5])  # off the bands: [0, 1] and [2, 3]
    gm = phonon_greens_matrix(grid, W, 3)
    assert gm.supercell == (3,) and gm.pv.shape == (3, 6, 6)
    u = (np.arange(4000) + 0.5) / 4000
    for w, G in zip(W, gm.pv):
        for c in range(3):
            # block (c, 0): R = c
            ref = np.mean(
                [
                    np.exp(2j * np.pi * x * c)
                    * np.linalg.inv(w * np.eye(2) - diatomic(x))
                    for x in u
                ],
                axis=0,
            )
            np.testing.assert_allclose(
                G[2 * c : 2 * c + 2, :2], ref, atol=1e-2 * np.abs(G).max()
            )
    dw = phonon_delta_weights(grid, np.array([0.5, 2.5]))
    g = phonon_greens(grid, np.array([0.5, 2.5]))
    np.testing.assert_allclose(
        -np.pi * np.trace(dw.delta, axis1=1, axis2=2).real,
        g.im_g.total,
        rtol=1e-9,
    )
    assert dw.node.shape[1] == 1 and np.all(dw.row == dw.col)
    with pytest.raises(InvalidInput, match="1 size"):
        phonon_greens_matrix(grid, W, (2, 2))


def acoustic_weight(b, w):
    """b^H Gamma^delta(w) b of the diatomic chain's acoustic band, exactly:
    |e^H b|^2 / |W'| at its crossings u0 and -u0."""
    lo, hi = 0.0, 0.25
    for _ in range(80):
        m = 0.5 * (lo + hi)
        below = np.linalg.eigvalsh(diatomic(m))[0] < w
        lo, hi = (m, hi) if below else (lo, m)
    u0 = 0.5 * (lo + hi)
    _, vecs = np.linalg.eigh(diatomic(u0))
    dD = (diatomic(u0 + 1e-7) - diatomic(u0 - 1e-7)) / 2e-7
    slope = np.real(vecs[:, 0].conj() @ dD @ vecs[:, 0])
    return 2 * abs(np.vdot(vecs[:, 0], b)) ** 2 / abs(slope)


@pytest.mark.parametrize("radius", [None, 2])
def test_operators_without_translations_vanish_as_they_should(radius):
    # the two atoms' displacement against each other (orthogonal to the
    # rigid translation, masses 1 and 2) projects the acoustic band to
    # O(u): b^H Gamma^delta(W) b goes as W^{1/2} at low W. Next to Gamma the
    # acoustic band's numerator is anchored at Gamma's node; interpolated
    # linearly, its error grows like h / u as W -> 0
    b = np.array([np.sqrt(2.0), -1.0]) / np.sqrt(3.0)
    W = 0.02 * 4.0 ** -np.arange(4)
    exact = np.array([acoustic_weight(b, w) for w in W])
    for n, tol in ((16, 0.05), (32, 0.01)):
        m = phonon_greens_matrix(
            diatomic_grid(n), W, 1, gamma_acoustic_radius=radius
        )
        f = np.array([np.vdot(b, d @ b).real for d in m.delta])
        np.testing.assert_allclose(f, exact, rtol=tol)


def test_progress():
    # one energy per chunk: setup, then weights and contraction per chunk,
    # then done; the results unchanged
    grid = diatomic_grid(32)
    W = np.array([0.5, 1.5, 2.5])
    want = phonon_greens_matrix(grid, W, 2, projected_memory_mb=1e-3)
    seen = []
    got = phonon_greens_matrix(
        grid,
        W,
        2,
        projected_memory_mb=1e-3,
        progress=seen.append,
        progress_interval=0.0,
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
