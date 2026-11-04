"""
The projected paths of the phonon driver: phonon_pdos (the DOS per mode),
phonon_greens_matrix (the Green's function between the modes of a
supercell) and phonon_delta_weights (the delta function's weights at the
nodes). Their traces are the scalar paths' results exactly (every
channel: single bands, touching pairs, the acoustic block at Gamma); the
lattice-vector blocks converge to a dense brute-force sum where the
integrand is smooth (energies outside the spectrum), at second order in the
grid spacing (the eigenvector products are interpolated trilinearly).
"""

import numpy as np
import pytest
from fixtures import DELTA, CosineBranch, TouchingPairModel, cscl_crystal

from tres_serols import (
    InvalidInput,
    PhononGrid,
    PhononProgress,
    phonon_delta_weights,
    phonon_dos,
    phonon_greens,
    phonon_greens_matrix,
    phonon_pdos,
)


@pytest.fixture(scope="module")
def cscl():
    crystal = cscl_crystal()
    W, gW, U, V = crystal.grid_data(8)
    return crystal, PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)


def pair_grid(N):
    """Three bands, the lower two touching along lines (the pair
    treatment), on a grid offset from Gamma."""
    model = TouchingPairModel(
        third_band=CosineBranch(0.8, 0.1, 0.05, 6.0), mixing_seed=4
    )
    W, gW = model.bands_on_grid(N)
    grid = PhononGrid(
        W,
        gW,
        eigenvectors=model.eigenvectors_on_grid(N),
        velocity_matrices=model.velocity_matrices_on_grid(N),
        offset=(DELTA, DELTA, DELTA),
    )
    return model, grid


def brute_force(dynmat, W, R, M=40):
    """int e^{2 pi i q.R} (W - D(q))^-1 d^3q by the periodic trapezoid rule
    (exponentially accurate for W outside the spectrum)."""
    x = np.arange(M) / M
    q = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    D = dynmat(q)
    ph = np.exp(2j * np.pi * q @ np.asarray(R))
    n = D.shape[-1]
    return np.array(
        [
            np.einsum("q,qab->ab", ph, np.linalg.inv(w * np.eye(n) - D))
            / len(q)
            for w in W
        ]
    )


@pytest.mark.parametrize("gamma", [None, 2])
def test_pdos_adds_up_to_the_dos(cscl, gamma):
    _, grid = cscl
    omega = np.linspace(-0.2, 3.1, 12)
    d = phonon_dos(grid, omega, gamma_acoustic_radius=gamma)
    p = phonon_pdos(grid, omega, gamma_acoustic_radius=gamma)
    assert p.pdos.shape == (6, len(omega))
    assert p.channels == d.channels
    scale = np.abs(d.dos.total).max()
    assert np.abs(p.total - d.dos.total).max() < 1e-12 * scale
    assert p.pdos.min() > -1e-3 * scale  # trilinear weights: ~nonnegative


@pytest.mark.parametrize("gamma", [None, 2])
def test_greens_matrix_trace_is_the_greens_function(cscl, gamma):
    _, grid = cscl
    W = np.array([-0.3, 0.05, 1.0, 3.7, 8.0, 11.0])
    g = phonon_greens(grid, W, gamma_acoustic_radius=gamma)
    m = phonon_greens_matrix(grid, W, gamma_acoustic_radius=gamma)
    assert m.gamma_pv.shape == (len(W), 6, 6)
    tr_d = np.einsum("wii->w", m.gamma_delta)
    tr_p = np.einsum("wii->w", m.gamma_pv)
    g_W = -g.im_g.total / np.pi
    assert np.abs(tr_d - g_W).max() < 1e-12 * np.abs(g_W).max()
    # the Gamma model's moments and its scalar scan agree to ~1e-9
    tol = 1e-12 if gamma is None else 1e-7
    assert np.abs(tr_p - g.re_g.total).max() < tol * np.abs(g.re_g.total).max()
    G = m.greens
    assert np.allclose(G, m.gamma_pv - 1j * np.pi * m.gamma_delta)


def test_greens_matrix_structure(cscl):
    # Hermitian, and block (c, c') a function of R_c - R_c' only
    _, grid = cscl
    W = np.array([0.4, 11.0])
    m = phonon_greens_matrix(grid, W, (2, 2, 1))
    n = 6
    cells = [(a, b, 0) for a in range(2) for b in range(2)]
    for G in (m.gamma_pv, m.gamma_delta):
        assert G.shape == (2, 4 * n, 4 * n)
        assert np.array_equal(G, np.conj(np.swapaxes(G, 1, 2)))
        blocks = {}
        for c, rc in enumerate(cells):
            for c2, rc2 in enumerate(cells):
                d = tuple(np.subtract(rc, rc2))
                blk = G[:, c * n : (c + 1) * n, c2 * n : (c2 + 1) * n]
                if d in blocks:
                    assert np.array_equal(blk, blocks[d])
                blocks[d] = blk


def test_greens_matrix_converges_to_brute_force(cscl):
    crystal, _ = cscl
    W = np.array([-0.3, 11.0])  # below and above the spectrum
    errors = []
    for N in (8, 12):
        Wg, gW, U, V = crystal.grid_data(N)
        grid = PhononGrid(Wg, gW, eigenvectors=U, velocity_matrices=V)
        m = phonon_greens_matrix(grid, W, (2, 2, 1))
        n = 6
        err = 0.0
        for c, R in [(2, (1, 0, 0)), (3, (1, 1, 0))]:
            ref = brute_force(crystal.dynmat, W, R)
            got = m.gamma_pv[:, c * n : (c + 1) * n, :n]
            err = max(err, np.abs(got - ref).max() / np.abs(ref).max())
            # the test tells R from -R (the phase's sign convention)
            other = brute_force(crystal.dynmat, W, tuple(-np.array(R)), 24)
            assert np.abs(other - ref).max() > 0.3 * np.abs(ref).max()
            assert np.abs(m.gamma_delta[:, c * n : (c + 1) * n, :n]).max() < (
                1e-12
            )
        errors.append(err)
    assert errors[0] < 0.1 and errors[1] < 0.6 * errors[0]


def test_greens_matrix_with_pairs_and_an_offset_grid():
    # the pair treatment's weights (rotated into the nodes' eigenvectors)
    # and the node phase of a grid offset from Gamma
    errors = []
    for N in (8, 12):
        model, grid = pair_grid(N)
        W = np.array([-1.0, 12.5])  # below and above the spectrum
        g = phonon_greens(grid, W)
        assert any(len(c) == 2 for c in g.channels)
        m = phonon_greens_matrix(grid, W, (1, 2, 1))
        tr = np.einsum("wii->w", m.gamma_pv[:, :3, :3])
        assert np.abs(tr - g.re_g.total).max() < 1e-12 * np.abs(tr).max()
        ref = brute_force(model.dynmat, W, (0, 1, 0))
        got = m.gamma_pv[:, 3:, :3]
        errors.append(np.abs(got - ref).max() / np.abs(ref).max())
    assert errors[0] < 0.1 and errors[1] < 0.6 * errors[0]


def test_greens_matrix_warns_about_large_supercells(cscl):
    _, grid = cscl
    with pytest.warns(UserWarning, match="supercell spans"):
        phonon_greens_matrix(grid, np.array([11.0]), (4, 1, 1))


def relative_displacement(masses, axis, dim=3):
    """The two atoms' displacement against each other along `axis`, in the
    mass-weighted coordinates: orthogonal to the rigid translations."""
    b = np.zeros(2 * dim, complex)
    b[axis] = np.sqrt(masses[1])
    b[dim + axis] = -np.sqrt(masses[0])
    return b / np.linalg.norm(b)


def test_operators_without_translations_vanish_as_they_should(cscl):
    # an operator that annihilates the rigid translations (as a defect's
    # bond perturbation does) projects the acoustic modes to O(q): its
    # spectral weight b^H Gamma^delta(W) b goes as W^{3/2} at low W, and is
    # never negative. The model box's numerators are anchored at Gamma's
    # own node; fitted freely, their constant term (the non-polynomial
    # remainder over the box) does not vanish with W and dominates, with
    # either sign
    crystal, grid = cscl
    W = 0.02 * 4.0 ** -np.arange(4)
    m = phonon_greens_matrix(grid, W, gamma_acoustic_radius=2)
    for axis in range(3):
        b = relative_displacement(crystal.masses, axis)
        f = np.array([np.vdot(b, d @ b).real for d in m.gamma_delta])
        assert np.all(f > 0)
        np.testing.assert_allclose(f / W**1.5, f[-1] / W[-1] ** 1.5, rtol=0.01)


def test_projected_paths_need_the_eigenvectors(cscl):
    _, grid = cscl
    plain = PhononGrid(grid.values, grid.gradients)
    with pytest.raises(InvalidInput, match="eigenvectors"):
        phonon_pdos(plain, np.array([1.0]))
    with pytest.raises(InvalidInput, match="eigenvectors"):
        phonon_greens_matrix(plain, np.array([1.0]))


@pytest.mark.parametrize("which", ["cscl", "pairs"])
def test_delta_weights_contract_to_gamma_delta(cscl, which):
    # the node weights add up to the one-cell Gamma^delta, which (with
    # Gamma^PV) is phonon_greens_matrix's: single bands and the acoustic
    # block (CsCl), touching pairs on an offset grid
    grid = cscl[1] if which == "cscl" else pair_grid(8)[1]
    gamma = 2 if which == "cscl" else None
    W = np.array([0.05, 1.0, 3.7, 8.0])
    d = phonon_delta_weights(grid, W, gamma_acoustic_radius=gamma)
    m = phonon_greens_matrix(grid, W, gamma_acoustic_radius=gamma)
    scale = np.abs(m.gamma_delta).max()
    assert np.abs(d.gamma_delta - m.gamma_delta).max() < 1e-12 * scale
    assert (
        np.abs(d.gamma_pv - m.gamma_pv).max()
        < 1e-12 * np.abs(m.gamma_pv).max()
    )
    assert d.start.shape == (len(W) + 1,) and d.start[-1] == len(d.value)
    U = grid.eigenvectors
    for w in range(len(W)):
        s = slice(d.start[w], d.start[w + 1])
        i, j, k = d.node[s].T
        rows = U[i, j, k, :, d.row[s]]  # (nnz, n): the row bands' vectors
        cols = U[i, j, k, :, d.col[s]]
        G = np.einsum("e,ea,eb->ab", d.value[s], rows, cols.conj())
        assert np.abs(G - d.gamma_delta[w]).max() < 1e-12 * scale
    plain = PhononGrid(grid.values, grid.gradients)
    with pytest.raises(InvalidInput, match="eigenvectors"):
        phonon_delta_weights(plain, W)


def test_progress(cscl, capsys):
    # every stage of every chunk is reported, in order; the results do not
    # change (up to rounding: the threads' order of summation); an exception
    # from the callable stops the computation and propagates
    _, grid = cscl
    W = np.array([0.4, 11.0, 20.0])
    kw = dict(gamma_acoustic_radius=2, projected_memory_mb=0.05)
    want = phonon_greens_matrix(grid, W, **kw)
    seen = []
    got = phonon_greens_matrix(
        grid, W, progress=seen.append, progress_interval=0.0, **kw
    )
    for a, b in (
        (got.gamma_pv, want.gamma_pv),
        (got.gamma_delta, want.gamma_delta),
    ):
        assert np.abs(a - b).max() <= 1e-12 * np.abs(b).max()
    assert all(isinstance(p, PhononProgress) for p in seen)
    stages = []
    for p in seen:
        key = (p.stage, p.chunk, p.n_chunks, p.energies_done)
        if not stages or stages[-1] != key:
            stages.append(key)
    per_chunk = (
        "single bands",
        "pairs",
        "acoustic patches",
        "Gamma model",
        "contraction",
    )
    n = seen[-1].n_chunks
    assert n == 3
    assert stages == [("setup", 0, 0, 0)] + [
        (s, c, n, c) for c in range(n) for s in per_chunk
    ] + [("done", n, n, 3)]
    fractions = [p.fraction for p in seen]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert seen[-1].remaining == 0.0 and seen[0].remaining is None

    class Stop(Exception):
        pass

    def stop(p):
        if p.stage == "single bands" and p.fraction > 0.0:
            raise Stop

    with pytest.raises(Stop):
        phonon_greens_matrix(
            grid, W, progress=stop, progress_interval=0.0, **kw
        )

    phonon_pdos(grid, np.sqrt(W[:1]), progress=True, progress_interval=1e9)
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "tres_serols: setup, 0.0 %, 0 s elapsed"
    assert err[-1].startswith(
        "tres_serols: done, chunk 1/1 (energies 1/1), 100.0 %"
    )
    assert str(PhononProgress("pairs", 1, 4, 2, 5, 0.25, 3725.0)) == (
        "tres_serols: pairs, chunk 2/4 (energies 2/5), 25.0 %, "
        "1 h 02 min elapsed, about 3 h 06 min left"
    )
    with pytest.raises(InvalidInput, match="progress"):
        phonon_pdos(grid, np.sqrt(W[:1]), progress="yes")
