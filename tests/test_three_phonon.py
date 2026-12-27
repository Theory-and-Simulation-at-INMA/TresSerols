"""
The delta-function weights of three-phonon processes
(tres_serols.three_phonon_weights) on a two-atom crystal with optical
bands: normalization (cones included), the dense form, and errors.
"""

import numpy as np
import pytest
from fixtures import cscl_crystal

from tres_serols import (
    InvalidInput,
    PhononGrid,
    ThreePhononIntegrator,
    acoustic_velocity_box,
    three_phonon_weights,
)


@pytest.fixture(scope="module")
def grid():
    W, gW, U, V = cscl_crystal().grid_data(6)
    return PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)


def test_each_composite_band_holds_one_state(grid):
    # emission: E_jk = omega_j(q') + omega_k(q - q') >= 0; integrated over
    # omega, the weights of each (j, k) add up to the zone's volume
    n = grid.n_bands
    top = 2.0 * np.sqrt(grid.values.max()) * 1.01
    omega = np.linspace(0.0, top, 500)
    r = three_phonon_weights(grid, (2, 1, 0), -1, omega)
    assert r.n_cone_cells_integrated > 0
    assert np.all(r.value > 0)
    g = np.zeros((n, n, len(omega)))
    w = np.repeat(np.arange(len(omega)), np.diff(r.start))
    np.add.at(g, (r.second, r.third, w), r.value)
    states = np.trapezoid(g, omega, axis=-1)
    assert np.allclose(states, 1.0, atol=0.01), states


def test_dense_form(grid):
    omega = np.sqrt(grid.values[:, 2, 2, 1])
    omega = omega[omega > 0]
    r = three_phonon_weights(grid, (2, 2, 1), 1, omega, volume_prefactor=2.0)
    d = r.dense(grid.n_bands, grid.shape)
    assert d.shape == (len(omega), grid.n_bands, grid.n_bands) + grid.shape
    assert np.isclose(d.sum(), r.value.sum())
    e = len(r.value) // 2
    w = np.searchsorted(r.start, e, side="right") - 1
    assert d[(w, r.second[e], r.third[e]) + tuple(r.node[e])] == r.value[e]
    # the prefactor multiplies every weight
    r1 = three_phonon_weights(grid, (2, 2, 1), 1, omega)
    assert np.allclose(r.value, 2.0 * r1.value, rtol=1e-14, atol=0)


def test_integrator(grid):
    # built once from the acoustic blocks around Gamma alone, the
    # integrator answers queries as the one-shot function does
    box = acoustic_velocity_box(grid)
    assert box.shape == (5, 5, 5, 3, 3, 3)
    bare = PhononGrid(
        grid.values, grid.gradients, eigenvectors=grid.eigenvectors
    )
    integrator = ThreePhononIntegrator(bare, box)
    assert integrator.model_residual > 0
    # what the input held at Gamma, where the acoustic bands are set to 0
    assert len(integrator.notes) == 1 and not integrator.warnings
    for q, sign in [((2, 1, 0), -1), ((3, 3, 1), 1)]:
        omega = np.sqrt(grid.values[(slice(None),) + q])
        omega = omega[omega > 0]
        a = integrator.weights(q, sign, omega)
        b = three_phonon_weights(grid, q, sign, omega)
        assert np.array_equal(a.start, b.start)
        assert np.array_equal(a.node, b.node)
        assert np.array_equal(a.value, b.value)


def test_errors(grid):
    with pytest.raises(InvalidInput, match="eigenvectors"):
        three_phonon_weights(
            PhononGrid(grid.values, grid.gradients), (1, 0, 0), 1, [1.0]
        )
    with pytest.raises(InvalidInput, match="sign"):
        three_phonon_weights(grid, (1, 0, 0), 2, [1.0])
    line = PhononGrid(grid.values[:, :, 0, 0], grid.gradients[:, :, 0, 0, :1])
    with pytest.raises(InvalidInput, match="two-dimensional"):
        three_phonon_weights(line, (1,), 1, [1.0])


def test_nonanalytic_at_gamma():
    # the composite bands through their polar fits near the nodes where an
    # optical band's argument is Gamma: still one state each
    W, gW, U, V = cscl_crystal().grid_data(8)
    g8 = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    n = g8.n_bands
    top = 2.0 * np.sqrt(g8.values.max()) * 1.01
    omega = np.linspace(0.0, top, 300)
    r = three_phonon_weights(
        g8, (2, 1, 0), -1, omega, nonanalytic_at_gamma=True
    )
    g = np.zeros((n, n, len(omega)))
    w = np.repeat(np.arange(len(omega)), np.diff(r.start))
    np.add.at(g, (r.second, r.third, w), r.value)
    states = np.trapezoid(g, omega, axis=-1)
    assert np.allclose(states, 1.0, atol=0.01), states
    W, gW, U, V = cscl_crystal().grid_data(6)
    g6 = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    with pytest.raises(InvalidInput, match="at least 7 nodes"):
        three_phonon_weights(
            g6, (2, 1, 0), -1, omega[:3], nonanalytic_at_gamma=True
        )


def test_without_the_acoustic_block(grid):
    # every cube through the patches: no cone cells, one state per composite
    # band, the same from the integrator
    n = grid.n_bands
    top = 2.0 * np.sqrt(grid.values.max()) * 1.01
    omega = np.linspace(0.0, top, 500)
    q = (2, 1, 0)
    r = three_phonon_weights(grid, q, -1, omega, acoustic_block=False)
    assert r.n_cone_cells == 0 and r.model_residual == 0
    g = np.zeros((n, n, len(omega)))
    w = np.repeat(np.arange(len(omega)), np.diff(r.start))
    np.add.at(g, (r.second, r.third, w), r.value)
    states = np.trapezoid(g, omega, axis=-1)
    assert np.allclose(states, 1.0, atol=0.01), states
    integrator = ThreePhononIntegrator(grid, acoustic_block=False)
    assert np.array_equal(integrator.weights(q, -1, omega).value, r.value)
    layer = PhononGrid(
        grid.values[:, :, :, 0],
        grid.gradients[:, :, :, 0, :2],
        eigenvectors=grid.eigenvectors[:, :, 0],
        velocity_matrices=grid.velocity_matrices[:, :, 0, :2],
    )
    with pytest.raises(InvalidInput, match="three-dimensional"):
        three_phonon_weights(layer, (2, 1), -1, omega, acoustic_block=False)
