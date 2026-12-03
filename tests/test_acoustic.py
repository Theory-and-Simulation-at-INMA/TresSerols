"""
Tests for the joint integration of the three acoustic bands around Gamma
through their effective 3x3 block (tres_serols._acoustic,
block3_quadrature.cpp), from grid data only.
"""

import numpy as np
import pytest
from fixtures import (
    cscl_crystal,
    make_six_band_model,
    phonon_both,
    sample_on_grid,
    simple_cubic_crystal,
)

from tres_serols import (
    BandGrid,
    PhononGrid,
    _core,
    band_dos,
    band_patches,
    phonon_dos,
)
from tres_serols._acoustic import (
    acoustic_block_patches,
    gamma_region,
    hermitian3_components,
    hermitian3_from_components,
    integrate_block3_patches,
)
from tres_serols._pairs import _block_window_data, _frames


def _patch_at(coeffs, t):
    pw = [np.array([1.0, ti, ti * ti, ti**3]) for ti in t]
    return np.einsum("...ijk,i,j,k->...", coeffs, *pw)


def test_hermitian3_components_round_trip():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(20, 3, 3)) + 1j * rng.normal(size=(20, 3, 3))
    H = A + A.conj().swapaxes(-1, -2)
    assert np.allclose(hermitian3_from_components(hermitian3_components(H)), H)


@pytest.mark.parametrize(
    "offset, radius, expected",
    [
        (0.0, 0, 8),
        (0.0, 1, 64),
        (0.0, 2, 216),  # Gamma on a node
        (0.037, 0, 1),
        (0.037, 1, 27),  # Gamma inside a cube
    ],
)
def test_gamma_region_size(offset, radius, expected):
    assert gamma_region(10, offset, radius).sum() == expected


def test_gamma_region_contains_gamma():
    N, offset = 10, 0.037
    cube = np.argwhere(gamma_region(N, offset, 0))[0]
    lo = (
        cube / N + offset
    ) % 1.0  # the cube's first corner, reduced coordinates
    assert np.all(
        (1.0 - lo) % 1.0 <= 1.0 / N
    )  # Gamma (= 1 mod 1) within one spacing above it


# --- the 3x3 quadrature on its own ------------------------------------------------


def _diagonal_block(N=5, delta=0.037):
    """Tricubic patches of three smooth bands and the block diag(W0, W1, W2)
    built from them, for every cube."""
    branches = make_six_band_model()[:3]
    W, gW = sample_on_grid(branches, N, delta)
    c = band_patches(BandGrid(W, gW))  # (3, N, N, N, 4, 4, 4)
    D = np.zeros((N**3, 3, 3, 4, 4, 4), dtype=complex)
    for n in range(3):
        D[:, n, n] = c[n].reshape(N**3, 4, 4, 4)
    return c, D


def _components(D):
    """(m, 3, 3, 4, 4, 4) complex coefficient blocks -> (m, 9, 4, 4, 4)."""
    return np.moveaxis(
        hermitian3_components(np.moveaxis(D, (1, 2), (-2, -1))), -1, 1
    )


def test_diagonal_block_matches_the_per_band_path():
    # Same patches, two different quadratures: N agrees closely; g (and so
    # Re G) differ by the transverse-quadrature error of the block path at
    # this coarse grid, ~5e-3 (the per-band path is within ~3e-4 of dN/dW,
    # the block path ~5e-3).
    c, D = _diagonal_block()
    N = c.shape[1]
    Wq = np.linspace(0.3, 5.5, 9)
    r = integrate_block3_patches(_components(D), Wq, N, max_depth=3)
    ref_N, ref_re_g, ref_dos = _core._testing.integrate_patches(
        c.reshape(-1, 4, 4, 4), Wq, 3
    )
    h3 = 1.0 / N**3
    assert np.allclose(r.N, h3 * ref_N, atol=2e-5)
    assert np.allclose(r.dos, h3 * ref_dos, rtol=8e-3)
    assert np.abs(r.re_g - h3 * ref_re_g).max() < 4e-3 * np.ptp(r.re_g)


def test_block_results_do_not_depend_on_the_frame():
    # H -> R^H H R with a constant unitary R leaves det(W - H) unchanged
    c, D = _diagonal_block()
    N = c.shape[1]
    rng = np.random.default_rng(3)
    R, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    rotated = np.einsum("ai,majxyz,jb->mibxyz", R.conj(), D, R)  # (R^H D R)_ib
    Wq = np.linspace(0.3, 5.5, 9)
    a = integrate_block3_patches(_components(D), Wq, N, max_depth=2)
    b = integrate_block3_patches(_components(rotated), Wq, N, max_depth=2)
    # exact up to nearly double roots where the (unsorted) test bands cross,
    # whose real/complex classification depends on rounding
    assert np.allclose(a.N, b.N, atol=1e-6)
    assert np.allclose(a.dos, b.dos, rtol=1e-3)
    assert np.abs(a.re_g - b.re_g).max() < 1e-3 * np.ptp(a.re_g)


def test_coupled_block_cumulative_dos_matches_brute_force():
    # one cube with a strongly coupled block: N(W) against a dense sampling
    # of the eigenvalues of the interpolated block
    rng = np.random.default_rng(5)
    coeffs = rng.normal(size=(1, 9, 4, 4, 4)) * 0.1
    coeffs[0, :3, 0, 0, 0] += [0.0, 1.0, 2.0]
    coeffs[0, :3, 1, 0, 0] += [1.0, 1.5, 2.0]  # all three sheets rise along x
    M = 40
    t = (np.arange(M) + 0.5) / M
    pw = np.stack([np.ones(M), t, t**2, t**3], -1)
    comp = np.einsum("cijk,xi,yj,zk->xyzc", coeffs[0], pw, pw, pw)
    ev = np.sort(np.linalg.eigvalsh(hermitian3_from_components(comp)).ravel())
    Wq = np.quantile(ev, [0.1, 0.3, 0.5, 0.7, 0.9])
    r = integrate_block3_patches(coeffs, Wq, 1, max_depth=3)
    assert r.stats["uncertified_fraction"] < 0.5
    brute = np.searchsorted(ev, Wq) / M**3
    assert np.allclose(r.N, brute, atol=4e-3)
    # g = dN/dW, to ~1 %: this random block leaves ~30 % of the cube
    # uncertified (no axis along which all three sheets are monotone), where
    # the transverse quadrature of g loses accuracy
    dW = 1e-3 * (ev[-1] - ev[0])
    rp = integrate_block3_patches(coeffs, Wq + dW, 1, max_depth=3)
    rm = integrate_block3_patches(coeffs, Wq - dW, 1, max_depth=3)
    assert np.allclose(r.dos, (rp.N - rm.N) / (2 * dW), rtol=2e-2)


# --- patches from grid data ----------------------------------------------------------


def test_block_gradient_on_a_turning_subspace():
    # CsCl: the acoustic subspace turns with k, so the frame rotation (from
    # the frames at neighboring nodes) matters; velocity block + rotation
    # must beat pure finite differences of the block
    crystal = cscl_crystal()
    N = 12
    W, gW, E, Vm = crystal.grid_data(N)
    nn, shape = N**3, (N,) * 3
    U = E[..., :3].reshape(nn, 6, 3)
    lam = np.moveaxis(W[:3], 0, -1).reshape(nn, 3)
    cubes = np.random.default_rng(0).integers(1, N - 3, (20, 3))
    _, g_ex = _block_window_data(
        U,
        lam,
        cubes,
        shape,
        (-1, 2),
        Vm[..., :3, :][..., :3].reshape(nn, 3, 3, 3),
    )
    _, g_fd = _block_window_data(U, lam, cubes, shape, (-3, 4))
    T = U[cubes @ np.array([N * N, N, 1])]
    err_ex = err_fd = scale = 0.0
    for off in ((0, 0, 0), (1, 0, 1), (2, 1, 0)):
        q = (cubes + off) / N

        def comp(qq):
            w, Uq = np.linalg.eigh(crystal.dynmat(qq))
            return hermitian3_components(_frames(Uq[:, :, :3], w[:, :3], T)[1])

        for ax in range(3):
            e = np.eye(3)[ax] * 1e-6
            ref = (comp(q + e) - comp(q - e)) / 2e-6
            o, of = [x + 1 for x in off], [x + 3 for x in off]
            err_ex = max(
                err_ex, np.abs(g_ex[ax][:, o[0], o[1], o[2]] - ref).max()
            )
            err_fd = max(
                err_fd, np.abs(g_fd[ax][:, of[0], of[1], of[2]] - ref).max()
            )
            scale = max(scale, np.abs(ref).max())
    assert err_ex / scale < 1e-2 and err_ex < err_fd / 3


@pytest.mark.parametrize("exact", [False, True])
def test_patches_reproduce_the_acoustic_bands_at_the_cube_corners(exact):
    crystal = cscl_crystal()
    N = 6
    W, gW, U, V = crystal.grid_data(N)
    data = BandGrid(W, gW)
    region = gamma_region(N, 0.0, 1)
    p = acoustic_block_patches(
        data, U, region, velocity_matrices=V if exact else None
    )
    assert len(p.cubes) == region.sum() and np.all(p.overlap > 0.5)
    for corner in [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]:
        H = hermitian3_from_components(_patch_at(p.coeffs, corner))
        nodes = (p.cubes + corner) % N
        expected = W[:3, nodes[:, 0], nodes[:, 1], nodes[:, 2]].T
        assert np.allclose(
            np.linalg.eigvalsh(H), expected, atol=1e-9 * W.max()
        )


# --- end to end ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def cscl_run():
    crystal = cscl_crystal()
    N = 6
    W, gW, U, V = crystal.grid_data(N)
    data = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    Wq = np.linspace(-0.05, W.max() * 1.05, 40)
    return phonon_both(data, Wq, max_depth=3, gamma_acoustic_radius=1)


def test_the_two_paths_in_their_own_variables():
    # the DOS path in omega (imaginary modes at negative omega), the
    # Green's-function path in W; the same run information
    from tres_serols import PhononDos, PhononGreens, phonon_greens

    W, gW, U, V = cscl_crystal().grid_data(6)
    data = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    omega = np.linspace(-0.2, np.sqrt(W.max()) * 1.05, 30)
    d = phonon_dos(data, omega, max_depth=3, gamma_acoustic_radius=1)
    g = phonon_greens(
        data, omega * np.abs(omega), max_depth=3, gamma_acoustic_radius=1
    )
    assert isinstance(d, PhononDos) and isinstance(g, PhononGreens)
    assert not hasattr(d, "re_g") and not hasattr(g, "N")
    assert d.omega is not None and g.W is not None
    assert d.sum_rule_error() < 1e-9 and d.n_bands == 6
    assert d.channels == g.channels and d.summary() == g.summary()
    assert np.allclose(
        d.dos.total,
        -2 * np.abs(omega) * g.im_g.total / np.pi,
        rtol=0,
        atol=1e-10 * d.dos.total.max(),
    )
    # the DOS vanishes below the bands, where N is 0
    assert (d.N.total[omega < 0] == 0).all() and (
        d.dos.total[omega < 0] == 0
    ).all()


def test_the_acoustic_bands_at_gamma_are_noted():
    # set to 0 at Gamma whatever the input holds there: the summary says
    # what it held, and more than rounding is a warning
    from tres_serols import TresSerolsWarning

    W, gW, U, V = cscl_crystal().grid_data(6)
    omega = np.linspace(0.1, np.sqrt(W.max()), 5)
    clean = phonon_dos(
        PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V),
        omega,
        max_depth=2,
        gamma_acoustic_radius=1,
    )
    assert "note: the acoustic bands [0, 1, 2] at Gamma" in clean.summary()
    assert len(clean.notes) == 1 and not clean.warnings
    W = W.copy()
    W[:3, 0, 0, 0] = np.array([-1.0, 1.0, 1.0]) * 1e-8 * W.max()
    with pytest.warns(TresSerolsWarning, match="not ~0"):
        r = phonon_dos(
            PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V),
            omega,
            max_depth=2,
            gamma_acoustic_radius=1,
        )
    assert f"{-np.sqrt(1e-8 * W.max()):.3g}" in r.summary()


def test_auto_with_acoustic_block_bookkeeping(cscl_run):
    r = cscl_run
    plan = r.plan
    assert r.sum_rule_error() < 1e-9
    assert (0, 1, 2) in r.channels and (0, 1, 2) in r.stats
    assert np.allclose(r.N.total, r.N.per_channel.sum(axis=0))
    assert (
        plan.acoustic_cubes.sum() == 64
        and not plan.acoustic_rejected_cubes.any()
    )
    # every (band, cube) is covered exactly once
    covered = plan.single_cubes.astype(int)
    for p, m in plan.pair_cubes.items():
        for b in p:
            covered[b] += m
    covered[:3] += plan.acoustic_cubes
    assert np.all(covered == 1)
    assert "3x3 block in 64 cubes" in plan.summary()


def _interpolation_error_at_gamma(crystal, N, pts):
    """Relative RMS error of the acoustic bands in the cubes containing Gamma,
    from the 3x3 block patches and from per-band patches."""
    W, gW, U, V = crystal.grid_data(N)
    data = BandGrid(W, gW)
    per_band = band_patches(BandGrid(W, gW))
    p = acoustic_block_patches(
        data, U, gamma_region(N, 0.0, 0), velocity_matrices=V
    )
    eb, es, ref = [], [], []
    for ci, cube in enumerate(p.cubes):
        for x in pts:
            k = (cube + x) / N
            Wt = np.linalg.eigvalsh(
                crystal.dynmat(np.where(k > 0.5, k - 1, k)[None])
            )[0, :3]
            eb.append(
                np.linalg.eigvalsh(
                    hermitian3_from_components(_patch_at(p.coeffs[ci], x))
                )
                - Wt
            )
            es.append(
                np.sort(
                    [_patch_at(per_band[n][tuple(cube)], x) for n in range(3)]
                )
                - Wt
            )
            ref.append(Wt)
    rms = lambda e: np.sqrt(np.mean(np.square(e)))
    return rms(eb) / rms(ref), rms(es) / rms(ref)


def test_block_converges_at_gamma_where_the_bands_do_not():
    # The acoustic bands are not smooth at Gamma (W = c(k_hat)^2 k^2), so
    # their per-band patches stall there; the block is smooth and converges.
    crystal = cscl_crystal()
    pts = np.random.default_rng(1).uniform(size=(20, 3))
    block12, band12 = _interpolation_error_at_gamma(crystal, 12, pts)
    block24, band24 = _interpolation_error_at_gamma(crystal, 24, pts)
    assert block12 / block24 > 3.0 and band12 / band24 < 1.5
    assert block24 < band24 / 5


def test_one_atom_crystal_has_no_optical_bands():
    # the acoustic block is the whole dynamical matrix
    crystal = simple_cubic_crystal()
    N = 6
    W, gW, U, V = crystal.grid_data(N)
    data = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    Wq = np.linspace(-0.05, W.max() * 1.05, 30)
    r = phonon_both(data, Wq, max_depth=3, gamma_acoustic_radius=1)
    assert r.sum_rule_error() < 1e-9
    assert r.plan.acoustic_cubes.sum() == 64


def test_gamma_treatment_needs_its_input_and_a_node_at_gamma():
    crystal = cscl_crystal()
    W, gW, U, V = crystal.grid_data(6)
    with pytest.raises(ValueError, match="eigenvectors"):
        phonon_dos(BandGrid(W, gW), [0.1], gamma_acoustic_radius=1)
    with pytest.raises(
        ValueError, match="grid offset"
    ):  # Gamma is not at node (3, 3, 3)
        phonon_dos(
            PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V, offset=0.5),
            [0.1],
            gamma_acoustic_radius=0,
        )
    with pytest.raises(ValueError, match="not on a grid node"):
        phonon_dos(
            PhononGrid(
                W, gW, eigenvectors=U, velocity_matrices=V, offset=0.037
            ),
            [0.1],
            gamma_acoustic_radius=0,
        )


# --- the cubes touching Gamma: polynomial model + radial quadrature ------------------


def _gamma_model_coeffs(terms, degree=4):
    """(9, D+1, D+1, D+1) from {component: {(i, j, k): coefficient}}."""
    c = np.zeros((9, degree + 1, degree + 1, degree + 1))
    for comp, mons in terms.items():
        for m, v in mons.items():
            c[(comp,) + m] += v
    return c


_R2 = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0}  # |x|^2
_R4 = {
    (4, 0, 0): 1.0,
    (0, 4, 0): 1.0,
    (0, 0, 4): 1.0,
    (2, 2, 0): 2.0,
    (0, 2, 2): 2.0,
    (2, 0, 2): 2.0,
}  # |x|^4
_OCTANTS = np.array(list(np.ndindex(2, 2, 2)), dtype=np.int32) * 2 - 1


def test_radial_quadrature_on_linear_and_quadratic_branches():
    # H = diag(mu1 |x|^2, mu2 |x|^2, q |x|^4) over the 8 cubes around Gamma:
    # N and g in closed form while the isosurfaces lie inside the cubes
    mu1, mu2, q = 2.0, 3.0, 5.0
    c = _gamma_model_coeffs(
        {
            0: {m: mu1 * v for m, v in _R2.items()},
            1: {m: mu2 * v for m, v in _R2.items()},
            2: {m: q * v for m, v in _R4.items()},
        }
    )
    W = np.array([1e-8, 1e-4, 1e-2, 0.3, 1.2])
    N, _, g, _ = _core._testing.scan_gamma_cubes(c, _OCTANTS, W, 24, 0)
    N_exact = (
        4 * np.pi / 3 * (W**1.5 * (mu1**-1.5 + mu2**-1.5) + (W / q) ** 0.75)
    )
    g_exact = (
        2 * np.pi * W**0.5 * (mu1**-1.5 + mu2**-1.5)
        + np.pi * W**-0.25 / q**0.75
    )
    assert np.allclose(N, N_exact, rtol=1e-6) and np.allclose(
        g, g_exact, rtol=1e-6
    )


def test_radial_quadrature_re_g_without_poles():
    # W < 0: Re G is an ordinary integral over the cube [-1, 1]^3
    from scipy import integrate

    mu1, mu2, q = 2.0, 3.0, 5.0
    c = _gamma_model_coeffs(
        {
            0: {m: mu1 * v for m, v in _R2.items()},
            1: {m: mu2 * v for m, v in _R2.items()},
            2: {m: q * v for m, v in _R4.items()},
        }
    )
    for W in (-1e-3, -0.5):
        _, ReG, _, _ = _core._testing.scan_gamma_cubes(
            c, _OCTANTS, np.array([W]), 24, 0
        )
        f = lambda z, y, x: (
            1 / (W - mu1 * (x * x + y * y + z * z))
            + 1 / (W - mu2 * (x * x + y * y + z * z))
            + 1 / (W - q * (x * x + y * y + z * z) ** 2)
        )
        ref = (
            8
            * integrate.tplquad(
                f, 0, 1, 0, 1, 0, 1, epsabs=1e-10, epsrel=1e-9
            )[0]
        )
        assert abs(ReG[0] / ref - 1) < 1e-6


def test_radial_quadrature_re_g_at_zero():
    # W = 0 exactly: every band has a pole at the apex. Linear branches:
    # Re G(0) is finite and continuous; a branch quadratic in every
    # direction: Re G(0) diverges. (Re G(W) - Re G(0) ~ sqrt(|W|) here.)
    mu = (2.0, 3.0, 5.0)
    c = _gamma_model_coeffs(
        {b: {m: mu[b] * v for m, v in _R2.items()} for b in range(3)}
    )
    _, ReG, _, _ = _core._testing.scan_gamma_cubes(
        c, _OCTANTS, np.array([0.0, -1e-16]), 24, 0
    )
    assert np.isfinite(ReG[0]) and abs(ReG[0] / ReG[1] - 1) < 1e-6
    c = _gamma_model_coeffs(
        {
            0: {m: mu[0] * v for m, v in _R2.items()},
            1: {m: mu[1] * v for m, v in _R2.items()},
            2: {m: mu[2] * v for m, v in _R4.items()},
        }
    )
    _, ReG, _, _ = _core._testing.scan_gamma_cubes(
        c, _OCTANTS, np.array([0.0]), 24, 0
    )
    assert ReG[0] == -np.inf


def test_radial_quadrature_over_the_whole_box():
    # the model integrated over the 64 cubes within 2 steps of Gamma (the
    # octants scaled by 2): isotropic linear branches, isosurfaces spheres of
    # radius 1.5 steps -- beyond the 8 cubes touching Gamma, inside the box
    from tres_serols._acoustic import GammaModel, integrate_gamma_cubes

    mu = (2.0, 3.0, 5.0)
    c = _gamma_model_coeffs(
        {b: {m: mu[b] * v for m, v in _R2.items()} for b in range(3)}
    )
    model = GammaModel(coeffs=c, degree=4, node=(0, 0, 0), residual=0.0)
    shape = (10, 10, 10)
    W = np.array([2.0 * 1.5**2])  # sphere radii 1.5, 1.22 and 0.95 steps
    r = integrate_gamma_cubes(model, shape, W, extent=2)
    volume = sum(4.0 / 3.0 * np.pi * (W[0] / m) ** 1.5 for m in mu)
    assert np.isclose(r.N[0], volume / 1000.0, rtol=1e-6)
    g = sum(2.0 * np.pi * np.sqrt(W[0]) / m**1.5 for m in mu)
    assert np.isclose(r.dos[0], g / 1000.0, rtol=1e-5)
    assert r.stats["n_cubes"] == 64


def test_quadratic_branch_end_to_end():
    # a genuinely quadratic acoustic branch (zero velocity at Gamma), not
    # declared anywhere: the fitted model reproduces the low-W count; per-band
    # patches cannot (their error diverges as W -> 0)
    from fixtures import FlexuralModel

    model = FlexuralModel()
    W, gW, U, V = model.grid_data(12)
    data = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    Wq = np.array([1e-6, 1e-5, 1e-4])
    exact = model.low_W_count(Wq)
    r = phonon_both(data, Wq, max_depth=3, gamma_acoustic_radius=0)
    assert np.abs(r.N.total / exact - 1).max() < 2e-2
    per_band = band_dos(BandGrid(W, gW), Wq, max_depth=3)
    assert np.abs(per_band.N.total / exact - 1).min() > 1.0


def test_gamma_treatment_rejects_a_crossing_within_reach():
    # rule: the acoustic bands must be isolated from the others at every node
    # the Gamma treatment reads (here radius 2, whose grid block patches read
    # 4 steps from Gamma, reaches the zone boundary along c, where an
    # acoustic band meets an optical one)
    from fixtures import tetragonal_crystal

    from tres_serols import GammaIsolationError

    crystal = tetragonal_crystal()
    W, gW, U, V = crystal.grid_data((8, 8, 6))
    with pytest.raises(GammaIsolationError):
        phonon_dos(
            PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V),
            [0.1],
            gamma_acoustic_radius=2,
        )


def _tilted_gamma_model(mu, rotated=False):
    q = dict(_R2)
    q.update({(1, 1, 0): -0.5, (1, 0, 1): -0.5, (0, 1, 1): -0.5})
    c = _gamma_model_coeffs(
        {b: {m: mu[b] * v for m, v in q.items()} for b in range(3)},
        degree=2,
    )
    U = np.eye(3, dtype=complex)
    if rotated:
        rng = np.random.default_rng(971)
        U, _ = np.linalg.qr(
            rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        )
        H = hermitian3_from_components(np.moveaxis(c, 0, -1))
        H = np.einsum("ai,...ij,bj->...ab", U, H, U.conj())
        c = np.moveaxis(hermitian3_components(H), -1, 0)
    return c, U


@pytest.mark.parametrize("rotated", [False, True])
def test_closed_face_contours_in_projected_gamma_moments(rotated):
    # Tilted ellipsoids clip six disjoint caps before reaching any edge.
    # The analytic cap DOS also tests the matrix elements after a complex
    # frame rotation, not just the trace of the unweighted result.
    mu = np.array([1.0, 2.0, 4.0])
    c, U = _tilted_gamma_model(mu, rotated)
    W = np.array([5 / 6 + 1e-5, 0.85, 0.9, 0.93])
    w = W[None, :] / mu[:, None]
    g = (
        2 * np.pi * np.sqrt(w) / np.sqrt(25 / 32)
        - 6
        * np.pi
        / np.sqrt(15 / 16)
        * np.maximum(np.sqrt(w / (5 / 6)) - 1, 0)
    ) / mu[:, None]
    exact = np.einsum("ib,bw,jb->ijw", U, g, U.conj())
    delta, pv = _core._testing.scan_gamma_moments(
        c, _OCTANTS, W, [(0.0, 0.0, 0.0)], degree=0, num_threads=1
    )
    assert np.allclose(delta[0, 0], exact, rtol=3e-6, atol=1e-8)
    _, reg, dos, _ = _core._testing.scan_gamma_cubes(
        c, _OCTANTS, W, num_threads=1
    )
    assert np.allclose(np.trace(delta[0, 0]), dos, rtol=1e-10)
    # The just-born contour puts radial poles nearly on panel endpoints;
    # the two numerator evaluations lose a few digits there.
    assert np.allclose(np.trace(pv[0, 0]), reg, rtol=1e-7)
    only_delta, no_pv = _core._testing.scan_gamma_moments(
        c,
        _OCTANTS,
        W,
        [(0.0, 0.0, 0.0)],
        degree=0,
        num_threads=1,
        want_re_g=False,
    )
    assert no_pv is None
    assert np.allclose(only_delta, delta, rtol=1e-11, atol=1e-12)


def _tilted_positive_face_pv(w):
    # Independent reference: integrate rho analytically for a homogeneous
    # quadratic band, then adaptive scipy quadrature over a positive face.
    from scipy.integrate import quad

    def roots(a, b, c):
        return [
            r.real
            for r in np.roots([a, b, c])
            if abs(r.imag) < 1e-10 and 0 < r.real < 1
        ]

    outer_breaks = roots(15 / 16, -5 / 8, 15 / 16 - w)

    def outer(s):
        def inner(t):
            q = 1 + s * s + t * t - (s + t + s * t) / 2
            r = np.sqrt(w / q)
            return (-1 + r / 2 * np.log(abs((r + 1) / (r - 1)))) / q

        return quad(
            inner,
            0,
            1,
            points=roots(1, -(1 + s) / 2, 1 + s * s - s / 2 - w),
            epsabs=2e-9,
            epsrel=2e-9,
        )[0]

    return quad(outer, 0, 1, points=outer_breaks, epsabs=5e-8, epsrel=5e-8)[0]


def test_closed_face_contours_pv_against_adaptive_integration():
    mu = np.array([1.0, 2.0, 4.0])
    c, U = _tilted_gamma_model(mu, rotated=True)
    W = np.array([5 / 6 + 1e-5, 0.85, 0.9])
    # The three positive faces are equivalent by permutation symmetry.
    diagonal = np.array(
        [[3 * _tilted_positive_face_pv(w / m) / m for w in W] for m in mu]
    )
    exact = np.einsum("ib,bw,jb->ijw", U, diagonal, U.conj())
    _, pv = _core._testing.scan_gamma_moments(
        c,
        np.array([[1, 1, 1]], dtype=np.int32),
        W,
        [(0.0, 0.0, 0.0)],
        degree=0,
        num_threads=1,
    )
    assert np.max(np.abs(pv[0, 0] - exact)) < 1e-4 * np.max(np.abs(exact))


def test_radial_folds_g_is_the_derivative_of_n():
    # A sheet with a maximum along every ray from Gamma inside the box,
    # |x|^2 - 0.6 |x|^4 - 0.4 x^4, whose maximum value depends on the
    # direction (0.25 along x, 0.42 along y and z): at energies between,
    # rays tangent to the isosurface draw fold curves across the pyramids'
    # faces, where the face integrand diverges. The other two sheets are
    # monotonic. g must be the derivative of N, which (an integral of a
    # step) is insensitive to the folds.
    sheet = {m: v for m, v in _R2.items()}
    for m, v in _R4.items():
        sheet[m] = sheet.get(m, 0.0) - 0.6 * v
    sheet[(4, 0, 0)] -= 0.4
    c = _gamma_model_coeffs(
        {
            0: sheet,
            1: {m: 2.0 * v for m, v in _R2.items()},
            2: {m: 3.0 * v for m, v in _R2.items()},
        }
    )
    W = np.array([0.1, 0.3, 0.36, 0.39])
    h = 1e-5
    N_plus = _core._testing.scan_gamma_cubes(
        c, _OCTANTS, W + h, num_threads=1
    )[0]
    N_minus = _core._testing.scan_gamma_cubes(
        c, _OCTANTS, W - h, num_threads=1
    )[0]
    g = _core._testing.scan_gamma_cubes(c, _OCTANTS, W, num_threads=1)[2]
    dN = (N_plus - N_minus) / (2 * h)
    assert np.all(g > 0)
    assert np.max(np.abs(g - dN)) < 1e-4 * np.max(g)
