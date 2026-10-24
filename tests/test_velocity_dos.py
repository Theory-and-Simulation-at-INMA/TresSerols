"""The velocity-weighted density of states, band_velocity_dos: the
simple-cubic cosine band against its exact tensor, the conversion to
Cartesian coordinates, g against band_dos, and two crossing bands (sorted)
against the sum over their smooth branches."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipkm1

from tres_serols import (
    BandGrid,
    InvalidInput,
    band_delta_weights,
    band_dos,
    band_velocity_dos,
)


def cosine_band(n, dim=3, shift=None):
    """E(u) = -sum_a cos(2 pi u_a) on an n^dim grid, and its gradient; with
    shift, the band at u + shift (shift in nodes)."""
    u = np.arange(n) / n
    U = np.meshgrid(*([u] * dim), indexing="ij")
    E = -sum(np.cos(2 * np.pi * x) for x in U)
    G = np.stack([2 * np.pi * np.sin(2 * np.pi * x) for x in U], axis=-1)
    if shift is not None:
        E = np.roll(E, [-s for s in shift], axis=tuple(range(dim)))
        G = np.roll(G, [-s for s in shift], axis=tuple(range(dim)))
    return E, G


def exact_m00(E, dim=3):
    r"""int (dE/du_0)^2 delta(E - E(u)) d^dim u of the cosine band: in one
    dimension 2 |dE/du| = 4 pi sqrt(1 - E^2) at the two crossings; in
    three, that of the chain along u_0 averaged over the square lattice's
    energies e = -cos 2 pi u_1 - cos 2 pi u_2, whose DOS is K(1 - e^2/4) /
    pi^2."""
    if dim == 1:
        return 4 * np.pi * np.sqrt(max(0.0, 1 - E * E))
    lo, hi = max(-2.0, E - 1), min(2.0, E + 1)
    if lo >= hi:
        return 0.0

    def f(e):
        return (
            ellipkm1(e * e / 4)
            / np.pi**2
            * 4
            * np.pi
            * np.sqrt(max(0.0, 1 - (E - e) ** 2))
        )

    return quad(
        f,
        lo,
        hi,
        points=[0.0] if lo < 0 < hi else None,
        limit=400,
        epsabs=1e-13,
        epsrel=1e-13,
    )[0]


def test_g_is_band_dos_in_every_dimension():
    # the delta function's points are band_dos': with a constant numerator
    # the path is the DOS
    for dim, n in ((3, 6), (2, 10), (1, 24)):
        E, G = cosine_band(n, dim)
        grid = BandGrid(np.stack([E, 0.5 * E + 1]), np.stack([G, 0.5 * G]))
        energies = np.linspace(-3.5, 3.5, 23)
        v = band_velocity_dos(grid, energies, degeneracy=2.0)
        d = band_dos(grid, energies, degeneracy=2.0)
        assert v.tensor.shape == (2, dim, dim, len(energies))
        assert np.allclose(
            v.dos.per_band,
            d.dos.per_band,
            rtol=0,
            atol=1e-13 * d.dos.total.max(),
        )
        assert np.array_equal(v.tensor, np.swapaxes(v.tensor, 1, 2))
        assert np.all(np.einsum("naaw->naw", v.tensor) >= 0)
        assert np.allclose(v.trace.total, np.einsum("aaw->w", v.total))
        assert not v.cartesian


def test_cosine_band_converges_to_exact():
    # in a smooth band the error is the patch gradient's; observed O(h^4),
    # as for g (the leading O(h^3) error of the gradient averages out over
    # the isosurface)
    energies = np.array([-2.0, -0.5, 1.7])
    exact = np.array([exact_m00(E) for E in energies])
    errors = []
    for n in (8, 16):
        v = band_velocity_dos(
            BandGrid(*(x[None] for x in cosine_band(n))), energies
        )
        diag = np.einsum("aaw->aw", v.total)
        errors.append(np.abs(diag / exact - 1).max())
        off = v.total[[0, 0, 1], [1, 2, 2]]
        assert np.abs(off).max() < 1e-5 * diag.max()
    assert errors[1] < 2e-4
    assert errors[0] / errors[1] > 10


def test_cartesian_tensor():
    # k = 2 pi q, dE/du_a = 2 pi a_a . grad_k E: for a cubic lattice of
    # constant a the Cartesian tensor is (a / 2 pi)^2 M; for any lattice,
    # A^T M A / (2 pi)^2
    E, G = cosine_band(8)
    grid = BandGrid(E[None], G[None])
    energies = np.linspace(-2.5, 2.5, 7)
    m = band_velocity_dos(grid, energies)
    t = band_velocity_dos(grid, energies, lattice=3.0 * np.eye(3))
    assert t.cartesian
    assert np.allclose(t.tensor, (3.0 / (2 * np.pi)) ** 2 * m.tensor)
    A = np.array([[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]])
    t = band_velocity_dos(grid, energies, lattice=A)
    for w in range(len(energies)):
        expected = A.T @ m.tensor[0, :, :, w] @ A / (2 * np.pi) ** 2
        assert np.allclose(t.tensor[0, :, :, w], expected)
    assert np.allclose(t.dos.total, m.dos.total)
    with pytest.raises(InvalidInput):
        band_velocity_dos(grid, energies, lattice=np.eye(2))


def two_crossing_bands(n):
    """a = the cosine band, b = 0.1 + a(u + e_0 / 2) / 2, sorted into
    (min, max) node by node, as a band structure's eigenvalues are: the
    sorted bands have kinks where a and b cross, on a surface that is not an
    isosurface. sum_n int |grad E_n|^2 delta(E - E_n) does not depend on
    the labelling: it is a's plus b's, the latter's trace being
    3 m00(2 (E - 0.1)) / 2."""
    a, ga = cosine_band(n)
    b, gb = cosine_band(n, shift=(n // 2, 0, 0))
    b, gb = 0.1 + b / 2, gb / 2
    low = a <= b
    values = np.stack([np.where(low, a, b), np.where(low, b, a)])
    gradients = np.stack(
        [np.where(low[..., None], ga, gb), np.where(low[..., None], gb, ga)]
    )
    return BandGrid(values, gradients)


def trilinear_trace(grid, energies):
    # the earlier recipe: |grad E|^2 at the nodes contracted with the
    # delta-function weights
    w = band_delta_weights(grid, energies)
    num = (grid.gradients**2).sum(axis=-1)
    out = np.zeros(len(energies))
    for k in range(len(energies)):
        s = slice(w.start[k], w.start[k + 1])
        i, j, l = w.node[s].T
        out[k] = np.sum(w.value[s] * num[w.band[s], i, j, l])
    return out


def test_crossing_bands():
    # Away from the energies where the bands cross, the patch gradient's
    # O(h^4) holds and beats the trilinear numerator's O(h^2) by far; where
    # they cross, the patch smooths the kink, its gradient is O(1) wrong in
    # O(h) of the cubes, and the error is a bias of order h, the same
    # order as the trilinear numerator's (whose sign oscillates).
    energies = np.array([-1.7, -0.3, 0.9, 1.6])
    exact = np.array(
        [3 * exact_m00(E) + 1.5 * exact_m00(2 * (E - 0.1)) for E in energies]
    )
    grid = two_crossing_bands(16)
    new = band_velocity_dos(grid, energies).trace.total / exact - 1
    old = trilinear_trace(grid, energies) / exact - 1
    smooth = [0, 3]
    assert np.all(np.abs(new[smooth]) < 1e-3)
    assert np.all(np.abs(new[smooth]) < np.abs(old[smooth]) / 5)
    crossing = [1, 2]
    assert np.all(np.abs(new[crossing]) < 0.05)
    assert np.all(new[crossing] < 0)
