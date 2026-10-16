"""
End-to-end test of the per-band engine on a synthetic multi-band model:
BandGrid -> band_dos / band_greens -> sum rules, agreement of the two paths,
Hilbert-transform consistency, the degeneracy factor and memory layouts.

Kept to a small grid for runtime; examples/synthetic_phonon_demo.py has the
fuller comparison against phonopy's tetrahedron method.
"""

import numpy as np
import pytest
from fixtures import make_six_band_model, sample_on_grid

from tres_serols import BandGrid, InvalidInput, band_dos, band_greens
from tres_serols.validation import hilbert_transform_re


@pytest.fixture(scope="module")
def model():
    W, gW = sample_on_grid(make_six_band_model(), 6, delta=0.037)
    energies = np.linspace(W.min() - 0.5, W.max() + 0.5, 150)
    return BandGrid(W, gW), energies


def test_sum_rule_holds_per_band_and_total(model):
    grid, energies = model
    s = band_dos(grid, energies)
    assert np.abs(s.N.per_band[:, -1] - 1.0).max() < 1e-6
    assert abs(s.N.total[-1] - grid.n_bands) < 1e-6


def test_dos_is_nonnegative(model):
    grid, energies = model
    # small excursions right at band edges on this deliberately coarse grid
    assert band_dos(grid, energies).dos.total.min() > -0.01


def test_the_two_paths_agree(model):
    # the DOS path skips every energy a region's bands do not reach; its g
    # is still -Im G / pi from the Green's-function path
    grid, energies = model
    d = band_dos(grid, energies)
    g = band_greens(grid, energies)
    assert np.allclose(
        d.dos.per_band,
        -g.im_g.per_band / np.pi,
        rtol=0,
        atol=1e-11 * np.abs(d.dos.per_band).max(),
    )


def test_hilbert_transform_cross_check(model):
    grid, energies = model
    g = band_greens(grid, energies)
    re_ht = hilbert_transform_re(energies, -g.im_g.total / np.pi)
    rel_l2 = np.sqrt(
        np.trapezoid((g.re_g.total - re_ht) ** 2, energies)
    ) / np.sqrt(np.trapezoid(re_ht**2, energies))
    assert rel_l2 < 0.05  # loose: small, coarse test grid


def test_per_band_and_total_are_consistent(model):
    grid, energies = model
    d = band_dos(grid, energies)
    g = band_greens(grid, energies)
    for q in (d.N, d.dos, g.re_g, g.im_g):
        assert np.allclose(q.per_band.sum(axis=0), q.total)


def test_degeneracy_and_prefactor_scale_everything(model):
    grid, energies = model
    e = np.append(energies[::10], energies[-1])  # the last one above all bands
    s, g = band_dos(grid, e), band_greens(grid, e)
    opts = dict(degeneracy=2.0, volume_prefactor=1.5)
    s2, g2 = band_dos(grid, e, **opts), band_greens(grid, e, **opts)
    for a, b in (
        (s.N, s2.N),
        (s.dos, s2.dos),
        (g.re_g, g2.re_g),
        (g.im_g, g2.im_g),
    ):
        assert np.allclose(b.per_band, 3.0 * a.per_band, rtol=1e-13)
    assert abs(s2.N.total[-1] - 3.0 * grid.n_bands) < 1e-5


def test_any_memory_layout_is_read_in_place(model):
    grid, energies = model
    e = energies[::15]
    ref = band_dos(grid, e)
    ref_g = band_greens(grid, e)
    fortran = BandGrid(
        np.asfortranarray(grid.values), np.asfortranarray(grid.gradients)
    )
    assert not fortran.values.flags.c_contiguous
    got = band_dos(fortran, e)
    assert np.allclose(got.N.per_band, ref.N.per_band, rtol=0, atol=1e-14)
    # a strided view: every other band
    sub = BandGrid(grid.values[::2], grid.gradients[::2])
    got = band_greens(sub, e)
    assert np.allclose(got.re_g.per_band, ref_g.re_g.per_band[::2], atol=1e-13)


def test_invalid_input_is_reported(model):
    grid, energies = model
    bad = grid.values.copy()
    bad[0, 1, 2, 3] = np.nan
    for path in (band_dos, band_greens):
        with pytest.raises(InvalidInput, match="non-finite"):
            path(BandGrid(bad, grid.gradients), energies)
    with pytest.raises(ValueError):  # InvalidInput is a ValueError
        BandGrid(grid.values, grid.gradients[..., :2])
