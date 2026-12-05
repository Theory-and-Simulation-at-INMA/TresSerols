"""Energies equal to, or rounding away from, the value of a node where two
bands touch with zero slope: the touching pair's Re G and the acoustic
3x3 block's g and delta weights there, against their values 1e-6
(relative) away, where nothing is special. The crystal is a reporter's
toy: simple cubic, one Si atom (a = 3 A), central springs of 5 eV/A^2 to
the 6 first neighbors and 1.5 eV/A^2 to the 12 second ones, force
constants on a 4 x 4 x 4 supercell."""

import numpy as np
import pytest

from tres_serols import (
    phonon_delta_weights,
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonopy_grid,
)

A = 3.0  # Angstrom
K1, K2 = 5.0, 1.5  # eV / Angstrom^2


@pytest.fixture(scope="module")
def toy():
    phonopy = pytest.importorskip("phonopy")
    from phonopy.structure.atoms import PhonopyAtoms

    cell = PhonopyAtoms(
        symbols=["Si"], cell=np.eye(3) * A, scaled_positions=[[0, 0, 0]]
    )
    ph = phonopy.Phonopy(
        cell,
        supercell_matrix=np.diag([4, 4, 4]),
        primitive_matrix="P",
        log_level=0,
    )
    lattice = ph.supercell.cell
    positions = ph.supercell.positions
    inverse = np.linalg.inv(lattice)
    n = len(positions)
    fc = np.zeros((n, n, 3, 3))
    for i in range(n):
        for j in range(n):
            d = (positions[j] - positions[i]) @ inverse
            r = (d - np.rint(d)) @ lattice
            length = np.linalg.norm(r)
            for k, shell in ((K1, A), (K2, A * np.sqrt(2.0))):
                if i != j and abs(length - shell) < 1e-6:
                    e = r / length
                    fc[i, j] = -k * np.outer(e, e)
        fc[i, i] = -fc[i].sum(axis=0)
    ph.force_constants = fc
    return ph


def test_pair_re_g_at_the_node_energy(toy):
    # 8^3: bands 0 and 1 touch, flat, at nodes with this W
    grid = phonopy_grid(toy, (8, 8, 8))
    band0 = grid.values[0].ravel()
    W_node = float(band0[np.argmin(np.abs(band0 - 2067.5))])
    offsets = np.array([0.0, 4.6e-13, 2e-9, 2e-7, 2e-6])
    W = W_node + offsets
    g = phonon_greens(grid, W, max_depth=3, num_threads=2)
    pair = np.asarray(g.re_g.per_channel)[
        list(g.channel_labels).index("band-0+band-1")
    ]
    np.testing.assert_allclose(pair[:-1], pair[-1], rtol=1e-3)
    m = phonon_greens_matrix(grid, W, (1, 1, 1), max_depth=3, num_threads=2)
    tr = np.array([np.trace(p).real for p in m.pv])
    np.testing.assert_allclose(tr[:-1], tr[-1], rtol=1e-3)


def test_acoustic_block_at_a_zone_boundary_node_energy(toy):
    # 6^3 with radius 2: the 3x3 block over the whole grid, bands 1 and 2
    # touching with zero slope at (0, 1/2, 1/2)
    grid = phonopy_grid(toy, (6, 6, 6))
    W_node = float(grid.values[1, 0, 3, 3])
    W = W_node * (1.0 + np.array([0.0, 1e-9, 1e-6]))
    dw = phonon_delta_weights(
        grid, W, max_depth=3, num_threads=2, gamma_acoustic_radius=2
    )
    tr = np.array([np.trace(d).real for d in dw.delta])
    np.testing.assert_allclose(tr[:-1], tr[-1], rtol=1e-2)
    assert any("reaches the zone boundary" in n for n in dw.notes)
    d = phonon_dos(
        grid,
        np.sqrt(W),
        max_depth=3,
        num_threads=2,
        gamma_acoustic_radius=2,
    )
    g = np.asarray(d.dos.total)
    np.testing.assert_allclose(g[:-1], g[-1], rtol=1e-2)


def test_no_note_for_a_window_around_gamma(toy):
    grid = phonopy_grid(toy, (6, 6, 6))
    dw = phonon_delta_weights(
        grid,
        [float(grid.values[1, 0, 3, 3])],
        max_depth=3,
        num_threads=2,
        gamma_acoustic_radius=1,
    )
    assert not any("reaches the zone boundary" in n for n in dw.notes)
