"""
Synthetic multi-band "phonon-like" test dispersion, for validating
tres_serols end-to-end. NOT part of the package -- tres_serols never computes
W itself, it only integrates given (W, grad W) data.

A periodic cosine-embedding construction (each branch individually is
smooth, periodic, and has genuine 3D warping), giving 6 branches loosely
in the spirit of a
2-atom-per-cell system: 3 "acoustic-like" branches with W=0 exactly at
Gamma (by construction, mimicking the acoustic sum rule) and 3
"optical-like" branches offset away from zero at Gamma.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tres_serols import band_dos, band_greens, phonon_dos, phonon_greens
from tres_serols.phonons import ChannelResolved


def band_both(data, energies, **options):
    """Both per-band paths at ``energies``, checked against each other
    (g from the DOS path is -Im G / pi from the Green's-function path), as
    one result with N, dos, re_g and im_g."""
    d = band_dos(data, energies, **options)
    g = band_greens(data, energies, **options)
    scale = max(np.abs(d.dos.per_band).max(), np.finfo(float).tiny)
    assert np.abs(d.dos.per_band + g.im_g.per_band / np.pi).max() < (
        1e-11 * scale
    )
    return SimpleNamespace(
        energies=g.energies,
        N=d.N,
        dos=d.dos,
        re_g=g.re_g,
        im_g=g.im_g,
        labels=g.labels,
    )


def per_band(data, energies, **options):
    """The per-band engine on a BandGrid (every band on its own)."""
    return band_both(data, energies, **options)


def phonon_both(grid, W, **options):
    """Both phonon paths, the DOS path at omega = sign(W) sqrt|W| and the
    Green's-function path at omega |omega| (W to the last bit or so: exactly
    the values the DOS path integrates at, since g can move by far more than
    rounding under a 1-ulp change of W next to a van Hove point), checked
    against each other (g(omega) = 2 |omega| g_W, g_W = -Im G / pi; the
    same channels), as one result in W: the Green's-function run's fields
    plus N, dos = g_W, re_g, im_g and sum_rule_error()."""
    W = np.asarray(W, dtype=np.float64)
    omega = np.sign(W) * np.sqrt(np.abs(W))
    W = omega * np.abs(omega)
    g = phonon_greens(grid, W, **options)
    d = phonon_dos(grid, omega, **options)
    assert d.channels == g.channels
    g_W = -g.im_g.per_channel / np.pi
    scale = max(np.abs(d.dos.per_channel).max(), np.finfo(float).tiny)
    assert np.abs(d.dos.per_channel - 2 * np.abs(omega) * g_W).max() < (
        1e-10 * scale
    )
    fields = {f: getattr(g, f) for f in g.__dataclass_fields__}
    r = SimpleNamespace(**fields, energies=W, N=d.N, dos=ChannelResolved(g_W))
    r.summary = g.summary
    r.sum_rule_error = lambda: float(abs(d.N.total[-1] - g.n_bands))
    r.n_bands = g.n_bands
    return r


TWO_PI = 2 * np.pi


class CosineBranch:
    """A single periodic branch W(u,v,w) = t1*(3-cu-cv-cw)
    + t2*(cu*cv+cv*cw+cw*cu-3) + t3*(cu*cv*cw-1) + w0, with exact
    analytic value and gradient (sympy-verified formulas)."""

    def __init__(self, t1: float, t2: float, t3: float, w0: float = 0.0):
        self.t1, self.t2, self.t3, self.w0 = t1, t2, t3, w0

    def value(self, u, v, w):
        cu, cv, cw = np.cos(TWO_PI * u), np.cos(TWO_PI * v), np.cos(TWO_PI * w)
        return (
            self.t1 * (3 - cu - cv - cw)
            + self.t2 * (cu * cv + cv * cw + cw * cu - 3)
            + self.t3 * (cu * cv * cw - 1)
            + self.w0
        )

    def grad(self, u, v, w):
        cu, cv, cw = np.cos(TWO_PI * u), np.cos(TWO_PI * v), np.cos(TWO_PI * w)
        su, sv, sw = np.sin(TWO_PI * u), np.sin(TWO_PI * v), np.sin(TWO_PI * w)
        t1, t2, t3 = self.t1, self.t2, self.t3
        du = TWO_PI * (t1 - t2 * (cv + cw) - t3 * cv * cw) * su
        dv = TWO_PI * (t1 - t2 * (cu + cw) - t3 * cu * cw) * sv
        dw = TWO_PI * (t1 - t2 * (cu + cv) - t3 * cu * cv) * sw
        return du, dv, dw


def make_six_band_model() -> list[CosineBranch]:
    """3 acoustic-like (W(Gamma)=0) + 3 optical-like (W(Gamma)>0)
    branches, each with distinct parameters so they aren't degenerate."""
    acoustic = [
        CosineBranch(t1=1.0, t2=0.15, t3=0.08, w0=0.0),
        CosineBranch(t1=1.2, t2=0.10, t3=0.05, w0=0.0),
        CosineBranch(t1=0.8, t2=0.20, t3=0.10, w0=0.0),
    ]
    optical = [
        CosineBranch(t1=0.9, t2=0.12, t3=0.06, w0=4.0),
        CosineBranch(t1=1.1, t2=0.08, t3=0.04, w0=5.5),
        CosineBranch(t1=0.7, t2=0.18, t3=0.09, w0=7.0),
    ]
    return acoustic + optical


def sample_on_grid(branches: list[CosineBranch], N, delta: float = 0.0):
    """Sample W and grad(W) on the fundamental-domain grid (N,N,N) -- or
    (Na,Nb,Nc) when N is a triple -- matching TresSerols' input contract
    exactly. delta is an optional grid-origin offset, used so that a
    model's critical points don't sit exactly on grid nodes (which would be
    an artificially easy case for the safe-axis certification near Gamma)."""
    shape = (N,) * 3 if np.isscalar(N) else tuple(N)
    U, V, W_ = np.meshgrid(
        *(np.arange(n) / n + delta for n in shape), indexing="ij"
    )
    W_list, grad_list = [], []
    for br in branches:
        W_list.append(br.value(U, V, W_))
        du, dv, dw = br.grad(U, V, W_)
        grad_list.append(np.stack([du, dv, dw], axis=-1))
    W = np.stack(W_list)
    gradW = np.stack(grad_list)
    return W, gradW


# --- Touching band pair (tres_serols._pairs / tres_serols._degeneracy tests) ---

DELTA = 0.037


class TouchingPairModel:
    """2x2 Hermitian "dynamical matrix" whose two bands touch along lines.

    H = m 1 + [[d, c], [c, -d]] with m the mean of two smooth cosine
    branches, d = beta sin(2 pi w) and c = gamma sin(2 pi u) sin(2 pi v):
    the gap 2 sqrt(d**2 + c**2) vanishes wherever sin(2 pi w) = 0 and
    sin(2 pi u) sin(2 pi v) = 0, i.e. along whole lines (w in {0, 1/2} and
    u or v in {0, 1/2}), with a conical profile across them -- like the TA
    pair of a cubic crystal. Optionally a well-separated third band, and a
    fixed unitary mixing of the basis (so the bands' eigenvectors are not
    aligned with the basis vectors).
    """

    def __init__(
        self, gamma=0.3, beta=0.25, third_band=None, mixing_seed=None
    ):
        self.a = CosineBranch(1.0, 0.15, 0.08, 0.0)
        self.b = CosineBranch(1.3, -0.1, 0.05, 0.2)
        self.gamma, self.beta = gamma, beta
        self.third = third_band
        self.mix = None
        if mixing_seed is not None:
            rng = np.random.default_rng(mixing_seed)
            q, _ = np.linalg.qr(
                rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            )
            self.mix = q

    def dynmat(self, q):
        u, v, w = q[:, 0], q[:, 1], q[:, 2]
        m = 0.5 * (self.a.value(u, v, w) + self.b.value(u, v, w))
        d = self.beta * np.sin(TWO_PI * w)
        c = self.gamma * np.sin(TWO_PI * u) * np.sin(TWO_PI * v)
        if self.third is None:
            H = np.zeros((len(q), 2, 2), dtype=complex)
        else:
            H = np.zeros((len(q), 3, 3), dtype=complex)
            H[:, 2, 2] = self.third.value(u, v, w)
        H[:, 0, 0], H[:, 1, 1], H[:, 0, 1], H[:, 1, 0] = m + d, m - d, c, c
        if self.mix is not None:
            H = self.mix @ H @ self.mix.conj().T
        return H

    def eigenvectors_on_grid(self, N):
        """(N, N, N, n, n) eigenvectors (columns, ascending W) at the grid
        nodes; periodic in reduced coordinates, since H is."""
        g = np.arange(N) / N + DELTA
        U, V, Wc = np.meshgrid(g, g, g, indexing="ij")
        q = np.stack([U, V, Wc], -1).reshape(-1, 3)
        _, vecs = np.linalg.eigh(self.dynmat(q))
        n = vecs.shape[-1]
        return vecs.reshape(N, N, N, n, n)

    def velocity_matrices_on_grid(self, N, eps=1e-6):
        """(N, N, N, 3, n, n): U^H (dH/du_a) U at the grid nodes, in the
        eigenbasis of eigenvectors_on_grid (dH/du_a by central differences
        of the analytic matrix -- test data, not something the package does).
        """
        g = np.arange(N) / N + DELTA
        U, V, Wc = np.meshgrid(g, g, g, indexing="ij")
        q = np.stack([U, V, Wc], -1).reshape(-1, 3)
        _, vecs = np.linalg.eigh(self.dynmat(q))
        dH = np.stack(
            [
                (self.dynmat(q + eps * e) - self.dynmat(q - eps * e))
                / (2 * eps)
                for e in np.eye(3)
            ],
            axis=1,
        )  # (M, 3, n, n)
        Vm = np.conj(vecs.swapaxes(-1, -2))[:, None] @ dH @ vecs[:, None]
        n = vecs.shape[-1]
        return Vm.reshape(N, N, N, 3, n, n)

    def bands_on_grid(self, N, eps=1e-5):
        """Sorted eigenvalues and their finite-difference gradients."""
        g = np.arange(N) / N + DELTA
        U, V, Wc = np.meshgrid(g, g, g, indexing="ij")
        q = np.stack([U, V, Wc], -1).reshape(-1, 3)
        ev = lambda qq: np.linalg.eigvalsh(self.dynmat(qq))
        W = ev(q)
        grad = np.stack(
            [
                (ev(q + eps * e) - ev(q - eps * e)) / (2 * eps)
                for e in np.eye(3)
            ],
            -1,
        )
        n = W.shape[-1]
        return (
            np.moveaxis(W.reshape(N, N, N, n), -1, 0),
            np.moveaxis(grad.reshape(N, N, N, n, 3), -2, 0),
        )

    def reference_pair_N(self, W_query, M=120):
        """Brute-force N(W) of the lowest two bands by dense midpoint sampling."""
        g = (np.arange(M) + 0.5) / M
        U, V = np.meshgrid(g, g, indexing="ij")
        vals = []
        for w in g:
            q = np.stack([U.ravel(), V.ravel(), np.full(U.size, w)], -1)
            vals.append(np.linalg.eigvalsh(self.dynmat(q))[:, :2].ravel())
        s = np.sort(np.concatenate(vals))
        return np.searchsorted(s, W_query) / s.size * 2.0


# --- Spring crystal ------------------------------------------------------------


def degenerate_groups(W, tol):
    """Runs of sorted eigenvalues W (n) closer than tol, as lists of band
    indices."""
    groups, start = [], 0
    for i in range(1, len(W) + 1):
        if i == len(W) or W[i] - W[i - 1] >= tol:
            groups.append(list(range(start, i)))
            start = i
    return groups


def node_gradients(W, V):
    """The bands' gradients (m, n, d) from the eigenvalues W (m, n) and the
    velocity matrices V (m, d, n, n) at m nodes: within a set of degenerate
    bands, in the basis fixed by tres_serols' rule, not the eigensolver's
    (which differs between LAPACK builds, and with it the test data)."""
    from tres_serols._degeneracy import band_gradients

    tol = 1e-9 * np.abs(W).max()
    grad = np.real(np.einsum("maii->mia", V)).copy()  # a view of V otherwise
    for k in np.flatnonzero((np.diff(W, axis=-1) < tol).any(axis=-1)):
        grad[k] = band_gradients(V[k], degenerate_groups(W[k], tol))
    return grad


class SpringCrystal:
    """Harmonic crystal with central springs between atoms closer than a
    cutoff; spring constant k(d) depends only on the distance, so the model
    has the full symmetry of the structure. The dynamical matrix is built in
    the periodic gauge: D_ab(q) = sum_L Phi(0a, Lb) exp(2 pi i q.L) / sqrt(m_a m_b),
    q in reduced coordinates (3 Cartesian components per atom, atom-major)."""

    def __init__(
        self,
        lattice,
        positions,
        numbers,
        cutoff,
        k_of_d=lambda d: 1.0 / d**2,
        masses=None,
    ):
        self.lattice = np.asarray(lattice, float)
        self.positions = np.asarray(positions, float)
        self.numbers = np.asarray(numbers, int)
        na = len(self.positions)
        self.masses = (
            np.ones(na) if masses is None else np.asarray(masses, float)
        )
        self.bonds = []  # (a, b, L, K 3x3)
        rng = range(-2, 3)
        for a in range(na):
            for b in range(na):
                for L in (
                    np.array(np.meshgrid(rng, rng, rng, indexing="ij"))
                    .reshape(3, -1)
                    .T
                ):
                    r = (
                        self.positions[b] + L - self.positions[a]
                    ) @ self.lattice
                    d = np.linalg.norm(r)
                    if d < 1e-9 or d > cutoff:
                        continue
                    rh = r / d
                    self.bonds.append((a, b, L, k_of_d(d) * np.outer(rh, rh)))

    def dynmat(self, q):
        q = np.atleast_2d(q)
        na = len(self.positions)
        D = np.zeros((len(q), 3 * na, 3 * na), dtype=complex)
        for a, b, L, K in self.bonds:
            phase = np.exp(2j * np.pi * q @ L)[:, None, None]
            s = 1.0 / np.sqrt(self.masses[a] * self.masses[b])
            D[:, 3 * a : 3 * a + 3, 3 * b : 3 * b + 3] -= s * phase * K
            D[:, 3 * a : 3 * a + 3, 3 * a : 3 * a + 3] += (K / self.masses[a])[
                None
            ]
        return D

    def grid_data(self, N, delta=0.0, eps=1e-6):
        """W (n, Na,Nb,Nc), grad_W (n, Na,Nb,Nc,3), eigenvectors
        (Na,Nb,Nc,n,n) and velocity matrices (Na,Nb,Nc,3,n,n) on the grid
        (N: an int for N^3, or (Na, Nb, Nc)), derivatives by central
        differences of the analytic D (test data)."""
        shape = (N,) * 3 if np.isscalar(N) else tuple(N)
        q = np.stack(
            np.meshgrid(
                *(np.arange(n) / n + delta for n in shape), indexing="ij"
            ),
            -1,
        ).reshape(-1, 3)
        W, U = np.linalg.eigh(self.dynmat(q))
        dD = np.stack(
            [
                (self.dynmat(q + eps * e) - self.dynmat(q - eps * e))
                / (2 * eps)
                for e in np.eye(3)
            ],
            1,
        )
        V = np.conj(U.swapaxes(-1, -2))[:, None] @ dD @ U[:, None]
        grad = node_gradients(W, V)
        n = W.shape[-1]
        return (
            np.moveaxis(W.reshape(shape + (n,)), -1, 0),
            np.moveaxis(grad.reshape(shape + (n, 3)), -2, 0),
            U.reshape(shape + (n, n)),
            V.reshape(shape + (3, n, n)),
        )


def simple_cubic_crystal():
    return SpringCrystal(
        np.eye(3), [[0, 0, 0]], [1], cutoff=1.5
    )  # 1st and 2nd neighbours


def tetragonal_crystal():
    """Two-atom tetragonal (c/a = 1.6) crystal: a natural case for a
    non-cubic grid (fewer points along the short reciprocal vector c*)."""
    return SpringCrystal(
        np.diag([1.0, 1.0, 1.6]),
        [[0, 0, 0], [0.5, 0.5, 0.5]],
        [1, 2],
        cutoff=1.35,
        masses=[1.0, 2.5],
    )


def cscl_crystal():
    return SpringCrystal(
        np.eye(3),
        [[0, 0, 0], [0.5, 0.5, 0.5]],
        [1, 2],
        cutoff=1.05,
        masses=[1.0, 2.5],
    )


# --- Acoustic bands with a quadratic branch (tres_serols._acoustic tests) ------------


class FlexuralModel:
    """Six-band model whose three acoustic bands vanish at Gamma, two of them
    linearly (coupled) and one quadratically (W ~ k^4, zero group velocity at
    Gamma, like a flexural branch), with three flat optical bands above. With
    s_i = sin(pi u_i) (s_i^2 is periodic) and t_i = sin(2 pi u_i) / 2:

        H_ac = [[sum w1_i s_i^2, kappa t_1 t_2, 0],
                [kappa t_1 t_2, sum w2_i s_i^2, 0],
                [0, 0, gamma (sum s_i^2)^2]],

    optical diag(5, 6, 7), and the whole 6x6 matrix mixed by a fixed unitary.
    Near Gamma s_i ~ pi u_i: the linear branches are the eigenvalues of
    pi^2 [[w1.u^2, kappa u1 u2], [kappa u1 u2, w2.u^2]] (u^2 componentwise),
    the quadratic one gamma pi^4 |u|^4."""

    w1 = np.array([1.0, 0.7, 0.5])
    w2 = np.array([0.6, 1.2, 0.8])
    kappa = 0.3
    gamma = 0.4

    def __init__(self, mixing_seed=2):
        rng = np.random.default_rng(mixing_seed)
        self.mix, _ = np.linalg.qr(
            rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        )

    def dynmat(self, q):
        q = np.atleast_2d(q)
        s = np.sin(np.pi * q)
        H = np.zeros((len(q), 6, 6), dtype=complex)
        H[:, 0, 0] = (self.w1 * s**2).sum(1)
        H[:, 1, 1] = (self.w2 * s**2).sum(1)
        t = np.sin(2 * np.pi * q) / 2
        H[:, 0, 1] = H[:, 1, 0] = self.kappa * t[:, 0] * t[:, 1]
        H[:, 2, 2] = self.gamma * (s**2).sum(1) ** 2
        H[:, 3, 3], H[:, 4, 4], H[:, 5, 5] = 5.0, 6.0, 7.0
        return self.mix @ H @ self.mix.conj().T

    grid_data = SpringCrystal.grid_data

    def low_W_count(self, W, order=59):
        """N(W) of the three acoustic bands to leading order at small W
        (volume of the reduced zone = 1)."""
        from scipy.integrate import lebedev_rule

        x, w = lebedev_rule(order)
        u2 = x.T**2
        a = np.pi**2 * (self.w1 * u2).sum(1)
        b = np.pi**2 * (self.w2 * u2).sum(1)
        c = np.pi**2 * self.kappa * x[0] * x[1]
        mus = [
            (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c**2),
            (a + b) / 2 + np.sqrt(((a - b) / 2) ** 2 + c**2),
        ]
        W = np.asarray(W, dtype=float)[..., None]
        lin = sum((w * (W / mu) ** 1.5).sum(-1) / 3 for mu in mus)
        quad = 4 * np.pi / 3 * (W[..., 0] / (self.gamma * np.pi**4)) ** 0.75
        return lin + quad
