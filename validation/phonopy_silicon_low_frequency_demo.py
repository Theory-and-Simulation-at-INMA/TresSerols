"""
Example: the lattice Green's function of silicon at very low frequency,
omega = 0.01 ... 5 rad/ps (W = omega**2 = 1e-4 ... 25 (rad/ps)**2), from
TresSerols on a Gamma-centred 12^3 grid (the same settings as
phonopy_silicon_demo.py) against a reference accurate to better than 1e-6
relative.

The reference (the article's supplement, on the low-frequency reference) integrates the trace of the
resolvent of phonopy's exact dynamical matrix,
    G(W) = int Tr (W + i0 - D(u))^-1 d^3u,
split with a smooth partition of unity into
- an outer part (everything except a ball around Gamma), where the
  integrand is smooth, real and periodic: trapezoid rule on a uniform grid;
- an inner part (the ball), in spherical coordinates: a Lebedev rule over
  directions (scipy.integrate.lebedev_rule) and, along each ray, a radial
  contour deformed into the lower complex half-plane around the acoustic
  poles of each W, which gives the retarded limit exactly. D is evaluated
  at complex wavevector through phonopy's own Fourier sum over the force
  constants.
The reference checks itself each run: every numerical parameter is varied
once (on a subset of W values) and the W -> 0 limit of g(W)/sqrt(W) is
compared with A from the Christoffel matrix. With
``--eta-check`` it is also compared, at W = 1, with an extrapolation
eta -> 0 of G(W + i eta) computed on the real axis (a few minutes more).

Plots (tres_serols_phonopy_silicon_low_frequency_demo.png / .pdf), against
omega on a logarithmic axis: Re G and -Im G, and the relative deviation of
each from the reference. Use ``--grid 24`` to exercise the point where
an acoustic isosurface first cuts the interior of a model-box face: the
face quadrature splits at interior turning points as well as edge crossings.
The model remains active inside its box; this is not a frequency fallback
to the regular interpolants outside it.

Runtime: about 10 minutes on a 20-core machine (plus ~1 with --eta-check).

Run from the repository root:  python3 validation/phonopy_silicon_low_frequency_demo.py [--eta-check]
(needs the optional "phonopy" dependency: pip install -e ".[phonopy-example]")
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace

import matplotlib
import numpy as np
from scipy.integrate import lebedev_rule

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phonopy_silicon_demo import (
    GAMMA_RADIUS,
    N,
    grid_eigenvectors_and_velocity_matrices,
    load_silicon_calculator,
    mesh_label,
    sample_bands_on_grid,
)

from tres_serols import PhononGrid, phonon_greens

OMEGA_RANGE = (0.01, 5.0)  # rad/ps
N_OMEGA = 61

_OUTPUT_STEM = "tres_serols_phonopy_silicon_low_frequency"


# --------------------------------------------------------------------------
# The dynamical matrix as an explicit Fourier sum (valid at complex q)
# --------------------------------------------------------------------------


class FourierDynamicalMatrix:
    """phonopy's dynamical matrix as D_ij(q) = sum_t B_t exp(2 pi i q.r_t),
    built from its force constants, smallest vectors and multiplicities, and
    hermitianized analytically, (D(q) + D(conj q)^H) / 2, so that it can be
    evaluated at complex q. Scaled so that its eigenvalues are W in (rad/ps)^2;
    q in reduced coordinates."""

    def __init__(self, ph):
        p = ph.primitive
        svecs, multi = p.get_smallest_vectors()
        if not p.store_dense_svecs:
            from phonopy.structure.cells import sparse_to_dense_svecs

            svecs, multi = sparse_to_dense_svecs(svecs, multi)
        fc = ph.force_constants
        compact = fc.shape[0] != fc.shape[1]
        masses = p.masses
        p2s = list(p.p2s_map)
        self.n = 3 * len(p2s)
        self.cell = np.array(p.cell)
        scale = (2.0 * np.pi * ph.unit_conversion_factor) ** 2
        groups = {}
        for i, s_i in enumerate(p2s):
            fc_row = fc[i] if compact else fc[s_i]
            for k, s_k in enumerate(p.s2p_map):
                j = p2s.index(s_k)
                m, adrs = multi[k][i]
                block = fc_row[k] * scale / np.sqrt(masses[i] * masses[j]) / m
                for vec in svecs[adrs : adrs + m]:
                    groups.setdefault((i, j), []).append((vec, block))
        self._groups = [
            (i, j, np.array([v for v, _ in t]), np.array([b for _, b in t]))
            for (i, j), t in groups.items()
        ]

    def _raw(self, q):
        out = np.zeros((len(q), self.n, self.n), dtype=complex)
        for i, j, R, B in self._groups:
            out[:, 3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += np.einsum(
                "mt,tab->mab", np.exp(2j * np.pi * (q @ R.T)), B
            )
        return out

    def __call__(self, q):
        q = np.asarray(q, dtype=complex)
        return 0.5 * (
            self._raw(q) + np.conj(self._raw(np.conj(q))).swapaxes(-1, -2)
        )

    def max_distance(self):
        """Largest |r_t| (Angstrom) in the Fourier sum."""
        return max(
            np.linalg.norm(R @ self.cell, axis=1).max()
            for *_, R, _ in self._groups
        )

    def ray_coefficients(self, directions, order):
        """Taylor coefficients C_m(k_hat), m < order, of D along rays
        k = s k_hat (Cartesian, 2 pi-free, k_hat unit vectors (d, 3)):
        D(s k_hat) = sum_m s^m C_m, with C_m = sum_t B_t (2 pi i k_hat.r_t)^m / m!.
        Hermitianizing the coefficients, (C_m + C_m^H)/2, gives exactly the
        analytic continuation (D(q) + D(conj q)^H)/2 for complex s."""
        C = np.zeros((len(directions), order, self.n, self.n), dtype=complex)
        for i, j, R, B in self._groups:
            x = 2j * np.pi * (directions @ (R @ self.cell).T)  # (d, T)
            powers = np.empty(
                (len(directions), order, x.shape[1]), dtype=complex
            )
            powers[:, 0] = 1.0
            for m in range(1, order):
                powers[:, m] = powers[:, m - 1] * x / m
            C[:, :, 3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += np.einsum(
                "dmt,tab->dmab", powers, B
            )
        return 0.5 * (C + np.conj(C).swapaxes(-1, -2))


def evaluate_on_rays(C, s):
    """D at the radii s (K,) (real or complex) along each ray, from its Taylor
    coefficients C (d, M, n, n) (Horner): returns (d, K, n, n)."""
    D = np.broadcast_to(
        C[:, -1, None], (C.shape[0], len(s)) + C.shape[2:]
    ).copy()
    for m in range(C.shape[1] - 2, -1, -1):
        D *= s[None, :, None, None]
        D += C[:, m, None]
    return D


# --------------------------------------------------------------------------
# Smooth step and geometry
# --------------------------------------------------------------------------


def _phi(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, np.exp(-1.0 / np.where(x > 0, x, 1.0)), 0.0)


def smoothstep(x):
    """C-infinity step: 0 for x <= 0, 1 for x >= 1."""
    a, b = _phi(x), _phi(1.0 - np.asarray(x, dtype=float))
    return a / (a + b)


def smoothstep_prime(x):
    x = np.asarray(x, dtype=float)
    a, b = _phi(x), _phi(1.0 - x)
    da = np.where(x > 0, a / np.where(x > 0, x, 1.0) ** 2, 0.0)
    db = np.where(x < 1, b / np.where(x < 1, 1.0 - x, 1.0) ** 2, 0.0)
    return (da * b + a * db) / (a + b) ** 2


def distance_to_gamma(u, B):
    """Cartesian distance of reduced points u (M, 3) to the nearest Gamma image."""
    shifts = (
        np.array(
            np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")
        )
        .reshape(3, -1)
        .T
    )
    u = u - np.round(u)
    return np.min(
        [np.linalg.norm((u - sh) @ B, axis=1) for sh in shifts], axis=0
    )


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceSettings:
    S1: float = 0.10  # chi = 1 inside (1/Angstrom, 2 pi-free)
    S2: float = 0.15  # chi = 0 outside
    alpha: float = 0.4  # contour depth relative to s
    ramp: float = (
        1.0  # width (in ln s) of the contour's return to the real axis
    )
    panel: float = 0.25  # radial Gauss-Legendre panel width in ln s
    nodes: int = 24  # nodes per radial panel
    window_split: int = 1  # each panel in a W's window is split into this many
    s_min: float = 1e-9  # innermost radius (the rest is added analytically)
    chi_nodes: int = 48  # Gauss-Legendre nodes on [S1, S2]
    lebedev_order: int = 47
    outer_grid: int = (
        64  # outer-grid points along the longest reciprocal vector
    )
    # angular rule: "lebedev" (any crystal), or "product" -- Gauss-Legendre panels
    # in the polar angle theta about ``polar_axis`` (Cartesian), graded by
    # ``theta_edges`` (in [0, pi/2], mirrored to [pi/2, pi]), times the
    # trapezoid rule in phi -- for strongly anisotropic crystals whose sound
    # velocities change fast near an axis (e.g. c in layered crystals)
    angular: str = "lebedev"
    polar_axis: tuple = (0.0, 0.0, 1.0)
    theta_edges: tuple = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, np.pi / 2)
    theta_nodes: int = 12
    phi_points: int = 24


def angular_rule(st: ReferenceSettings):
    """Unit directions (n, 3) and weights (sum 4 pi) of the angular rule."""
    if st.angular == "lebedev":
        x, w = lebedev_rule(st.lebedev_order)
        return x.T, w
    if st.angular != "product":
        raise ValueError(f"unknown angular rule {st.angular!r}")
    e3 = np.asarray(st.polar_axis, float) / np.linalg.norm(st.polar_axis)
    e1 = np.cross(e3, [1.0, 0.0, 0.0] if abs(e3[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    gx, gw = np.polynomial.legendre.leggauss(st.theta_nodes)
    edges = np.asarray(st.theta_edges, float)
    th = np.concatenate(
        [(a + b) / 2 + (b - a) / 2 * gx for a, b in zip(edges[:-1], edges[1:])]
    )
    wth = np.concatenate(
        [(b - a) / 2 * gw for a, b in zip(edges[:-1], edges[1:])]
    )
    th, wth = np.concatenate([th, np.pi - th[::-1]]), np.concatenate(
        [wth, wth[::-1]]
    )
    phi = 2.0 * np.pi * np.arange(st.phi_points) / st.phi_points
    T, P = np.meshgrid(th, phi, indexing="ij")
    dirs = (
        np.sin(T)[..., None]
        * (np.cos(P)[..., None] * e1 + np.sin(P)[..., None] * e2)
        + np.cos(T)[..., None] * e3
    ).reshape(-1, 3)
    w = (np.sin(th) * wth)[:, None] * np.full(
        st.phi_points, 2.0 * np.pi / st.phi_points
    )[None, :]
    return dirs, w.ravel()


class LowFrequencyReference:
    """G(W) = G_in(W) + G_out(W) for 0 < W <= W_max, see
    the article's supplement, on the low-frequency reference."""

    def __init__(self, ph, W_max, settings=ReferenceSettings()):
        self.ph = ph
        self.D = FourierDynamicalMatrix(ph)
        self.B = np.linalg.inv(
            ph.primitive.cell
        ).T  # rows: reciprocal vectors (2 pi-free)
        self.B_inv = np.linalg.inv(self.B)
        self.V_BZ = abs(np.linalg.det(self.B))
        self.W_max = W_max
        self.settings = settings

        # Taylor orders for D along rays: |2 pi k_hat.r| |s| <= x on the nodes
        # (up to S2 on the real axis, up to |S1 (1 - i alpha)| in the windows)
        def taylor_order(x):
            order, term = 1, 1.0
            while term > 1e-17 or order < x:
                term *= x / order
                order += 1
            return order

        r_max = self.D.max_distance()
        self.taylor_order = taylor_order(
            2.0
            * np.pi
            * r_max
            * max(settings.S2, settings.S1 * np.hypot(1.0, settings.alpha))
        )
        self.window_taylor_order = taylor_order(
            2.0 * np.pi * r_max * settings.S1 * np.hypot(1.0, settings.alpha)
        )
        self._christoffel()
        self._check_geometry()

    def _christoffel(self):
        """Sound velocities c_n(k_hat) and A = lim g/sqrt(W) from the long-wavelength
        limit mu_n(k_hat) = lim W_n(s k_hat)/s^2 (Richardson in s)."""
        dirs, w = angular_rule(self.settings)
        s0 = 1e-3
        mu = [
            np.linalg.eigvalsh(self.D((s * dirs) @ self.B_inv))[:, :3] / s**2
            for s in (s0, 2 * s0)
        ]
        mu = (4.0 * mu[0] - mu[1]) / 3.0
        if mu.min() <= 0:
            raise ValueError(
                "the Christoffel matrix is not positive definite: unstable acoustic branch"
            )
        self.c_min, self.c_max = np.sqrt(mu.min()), np.sqrt(mu.max())
        self.A = (w[:, None] * mu**-1.5).sum() / (2.0 * self.V_BZ)
        self.asr_residual = np.abs(
            np.linalg.eigvalsh(self.D(np.zeros((1, 3))))[0, :3]
        ).max()

    def _check_geometry(self):
        st = self.settings
        n = (
            np.array(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"))
            .reshape(3, -1)
            .T
        )
        G = np.linalg.norm(n[np.any(n != 0, axis=1)] @ self.B, axis=1)
        self.inradius = G.min() / 2.0
        if st.S2 >= self.inradius:
            raise ValueError(
                f"S2 = {st.S2} must be below the zone's inradius {self.inradius:.4f}"
            )
        if st.S1 * np.exp(-st.ramp) <= 1.3 * np.sqrt(self.W_max) / self.c_min:
            raise ValueError(
                "the acoustic poles for W_max do not fit inside S1 e^-ramp: lower W_max"
            )
        x, _ = lebedev_rule(59)
        W_at_S1 = np.linalg.eigvalsh(self.D((st.S1 * x.T) @ self.B_inv))[
            :, 0
        ].min()
        if W_at_S1 <= 2.0 * self.W_max:
            raise ValueError(
                f"bands reach W = {W_at_S1:.3g} at |k| = S1, too close to W_max"
            )
        self.W_at_S1 = W_at_S1

    # --- outer part -------------------------------------------------------

    def outer_grid_shape(self, grid=None):
        """Points per reciprocal vector: ``grid`` along the longest one, the
        others in proportion to their lengths (same spacing)."""
        lengths = np.linalg.norm(self.B, axis=1)
        return tuple(
            int(
                max(
                    8,
                    round(
                        (grid or self.settings.outer_grid) * L / lengths.max()
                    ),
                )
            )
            for L in lengths
        )

    def outer(self, W, grid=None):
        st = self.settings
        shape = self.outer_grid_shape(grid)
        axes = [np.arange(n) / n for n in shape]
        u = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        s = distance_to_gamma(u, self.B)
        weight = smoothstep((s - st.S1) / (st.S2 - st.S1))  # 1 - chi
        keep = weight > 0
        u, weight = u[keep], weight[keep]
        G = np.zeros(len(W))
        lam_min = np.inf
        for c in range(0, len(u), 50000):
            # phonopy's own (C) dynamical matrix: identical to D at real q
            self.ph.run_qpoints(u[c : c + 50000])
            f = self.ph.qpoints.frequencies
            lam = np.sign(f) * (2.0 * np.pi * f) ** 2
            lam_min = min(lam_min, lam.min())
            G += np.einsum(
                "m,mw->w",
                weight[c : c + 50000],
                (1.0 / (W[None, None, :] - lam[:, :, None])).sum(axis=1),
            )
        if lam_min <= W.max():
            raise ValueError("a band reaches W inside the outer region")
        return G / np.prod(shape)

    # --- inner part -------------------------------------------------------

    def _radial_grid(self):
        st = self.settings
        t_lo, t_1 = np.log(st.s_min), np.log(st.S1)
        n_pan = int(np.ceil((t_1 - t_lo) / st.panel))
        edges = np.linspace(t_lo, t_1, n_pan + 1)
        gx, gw = np.polynomial.legendre.leggauss(st.nodes)
        tau = (edges[:-1, None] + edges[1:, None]) / 2 + (
            edges[1:, None] - edges[:-1, None]
        ) / 2 * gx
        wt = (edges[1:, None] - edges[:-1, None]) / 2 * gw
        cx, cw = np.polynomial.legendre.leggauss(st.chi_nodes)
        s_chi = (st.S1 + st.S2) / 2 + (st.S2 - st.S1) / 2 * cx
        w_chi = (
            (st.S2 - st.S1)
            / 2
            * cw
            * s_chi**2
            * (1.0 - smoothstep((s_chi - st.S1) / (st.S2 - st.S1)))
        )
        return tau, wt, s_chi, w_chi

    def _window(self, W, tau):
        """beta(tau) and beta'(tau) of the contour for this W (eq. 4.8)."""
        st = self.settings
        lo = np.log(0.5 * np.sqrt(W) / self.c_max)
        hi = min(
            np.log(2.0 * np.sqrt(W) / self.c_min), np.log(st.S1) - st.ramp
        )
        x1, x2 = (tau - lo + st.ramp) / st.ramp, (tau - hi) / st.ramp
        beta = smoothstep(x1) * (1.0 - smoothstep(x2))
        dbeta = (
            smoothstep_prime(x1) * (1.0 - smoothstep(x2))
            - smoothstep(x1) * smoothstep_prime(x2)
        ) / st.ramp
        return beta, dbeta

    def inner(self, W, chunk=20):
        st = self.settings
        dirs, w_ang = angular_rule(st)
        tau, wt, s_chi, w_chi = self._radial_grid()
        # the panels of each window, split into st.window_split sub-panels
        gx, gw = np.polynomial.legendre.leggauss(st.nodes)
        lo_edges = tau.mean(axis=1) - wt.sum(axis=1) / 2
        hi_edges = tau.mean(axis=1) + wt.sum(axis=1) / 2
        sub = np.linspace(0.0, 1.0, st.window_split + 1)
        sub_lo = (
            lo_edges[:, None] + (hi_edges - lo_edges)[:, None] * sub[None, :-1]
        )  # (n_panels, split)
        sub_w = (hi_edges - lo_edges)[:, None] / st.window_split
        tau_w = (
            sub_lo[..., None] + sub_w[..., None] * (gx + 1.0) / 2.0
        ).reshape(len(tau), -1)
        wt_w = np.broadcast_to(
            (sub_w[..., None] * gw / 2.0), sub_lo.shape + (st.nodes,)
        ).reshape(len(tau), -1)
        s_real = np.exp(tau).ravel()
        rw_real = (
            wt * np.exp(tau) ** 3
        ).ravel()  # w * s^2 * ds/dtau on the real axis
        windows = [self._window(Wv, tau_w) for Wv in W]
        in_window = np.array(
            [b.max(axis=1) > 0 for b, _ in windows]
        )  # (nW, n_panels)
        node_in_window = np.repeat(
            in_window, st.nodes, axis=1
        )  # (nW, n_nodes)
        eye = np.eye(self.D.n)
        G = np.zeros(len(W), dtype=complex)
        for c in range(0, len(dirs), chunk):
            d = dirs[c : c + chunk]
            wa = w_ang[c : c + chunk]
            C = self.D.ray_coefficients(d, self.taylor_order)
            # real axis: all panels and the chi segment, shared by every W
            lam = np.linalg.eigvalsh(
                evaluate_on_rays(
                    C, np.concatenate([s_real, s_chi]).astype(complex)
                )
            )
            f = (1.0 / (W[None, None, None, :] - lam[..., None])).sum(
                axis=2
            )  # (dirs, nodes, nW)
            n_r = len(s_real)
            G += np.einsum(
                "d,dnw,n,wn->w",
                wa,
                f[:, :n_r],
                rw_real,
                (~node_in_window).astype(float),
            )
            G += np.einsum("d,dnw,n->w", wa, f[:, n_r:], w_chi)
            # the window of each W: the same panels, on the deformed contour
            for iw, Wv in enumerate(W):
                beta, dbeta = windows[iw]
                pm = in_window[iw]
                t, b, db, w_ = (
                    tau_w[pm].ravel(),
                    beta[pm].ravel(),
                    dbeta[pm].ravel(),
                    wt_w[pm].ravel(),
                )
                s = np.exp(t) * (1.0 - 1j * st.alpha * b)
                rw = w_ * s**2 * (s - 1j * st.alpha * np.exp(t) * db)
                D_w = evaluate_on_rays(C[:, : self.window_taylor_order], s)
                F = np.trace(np.linalg.inv(Wv * eye - D_w), axis1=-2, axis2=-1)
                G[iw] += np.einsum("d,dn,n->", wa, F, rw)
        G += (
            4.0 * np.pi * (3.0 / W) * st.s_min**3 / 3.0
        )  # 0 <= s < s_min: F = 3/W
        return G / self.V_BZ

    def __call__(self, W):
        W = np.asarray(W, dtype=float)
        return self.inner(W) + self.outer(W)

    # --- an independent route: G(W + i eta) on the real axis, eta -> 0 ----

    def eta_extrapolated(
        self, W, eta_fractions=(0.04, 0.06, 0.08, 0.1), panel=0.004
    ):
        """Re G and Im G at a single W from G(W + i eta) (real radial axis,
        fine panels around the poles) for several eta = f W, extrapolated to
        eta -> 0 with a cubic in eta."""
        st = self.settings
        dirs, w_ang = angular_rule(st)
        lo = np.log(0.5 * np.sqrt(W) / self.c_max) - 0.5
        hi = np.log(2.0 * np.sqrt(W) / self.c_min) + 0.5
        t_lo, t_1 = np.log(st.s_min), np.log(st.S1)
        edges = np.unique(
            np.concatenate(
                [
                    np.arange(t_lo, lo, st.panel),
                    np.arange(lo, hi, panel),
                    np.arange(hi, t_1, st.panel),
                    [t_1],
                ]
            )
        )
        gx, gw = np.polynomial.legendre.leggauss(8)
        tau = (
            (edges[:-1, None] + edges[1:, None]) / 2
            + (edges[1:, None] - edges[:-1, None]) / 2 * gx
        ).ravel()
        wt = ((edges[1:, None] - edges[:-1, None]) / 2 * gw).ravel()
        s = np.exp(tau)
        _, _, s_chi, w_chi = self._radial_grid()
        s_all = np.concatenate([s, s_chi])
        rw = np.concatenate([wt * s**3, w_chi])
        z = W + 1j * W * np.array(eta_fractions)
        G = np.zeros(len(z), dtype=complex)
        for c in range(0, len(dirs), 10):
            d = dirs[c : c + 10]
            q = (s_all[None, :, None] * d[:, None, :]).reshape(
                -1, 3
            ) @ self.B_inv
            lam = np.linalg.eigvalsh(self.D(q)).reshape(len(d), -1, self.D.n)
            f = (1.0 / (z[None, None, None, :] - lam[..., None])).sum(axis=2)
            G += np.einsum("d,dnz,n->z", w_ang[c : c + 10], f, rw)
        G = (
            G / self.V_BZ
            + 4.0 * np.pi * (3.0 / z) * st.s_min**3 / 3.0 / self.V_BZ
        )
        G_out = self.outer(np.array([W]))[0]
        eta = W * np.array(eta_fractions)
        fit = lambda y: np.polyval(np.polyfit(eta, y, len(eta) - 1), 0.0)
        return fit(G.real) + G_out, fit(G.imag)


# --------------------------------------------------------------------------


def low_frequency_comparison(
    ph,
    omega,
    title,
    output_stem,
    settings=ReferenceSettings(),
    eta_check=False,
    check_every=10,
    grid=N,
    gamma_radius: int = GAMMA_RADIUS,
):
    """The reference on omega (rad/ps), with its self-checks, against
    TresSerols on the Gamma-centred ``grid`` (an int N for N^3, or three
    ints; as in phonopy_silicon_demo.py). Saves {output_stem}_demo.png /
    .pdf."""
    W = omega**2
    t0 = time.perf_counter()
    ref = LowFrequencyReference(ph, W.max(), settings)
    print(
        f"reference setup: c_min {ref.c_min:.1f}, c_max {ref.c_max:.1f} (rad/ps)*Angstrom, "
        f"A = {ref.A:.8e}, zone inradius {ref.inradius:.4f} 1/Angstrom, "
        f"min W at |k| = S1: {ref.W_at_S1:.1f}, acoustic-sum-rule residual {ref.asr_residual:.1e}"
    )
    G_ref = ref(W)
    print(f"reference, {len(W)} W values: {time.perf_counter() - t0:.0f} s")

    # Self-checks: vary each numerical parameter once, on a subset of W.
    t0 = time.perf_counter()
    sub = np.arange(0, len(W), check_every)
    st = ref.settings
    if st.angular == "lebedev":
        angular_change = {
            f"Lebedev order {st.lebedev_order} -> {st.lebedev_order + 12}": dict(
                lebedev_order=st.lebedev_order + 12
            )
        }
    else:
        angular_change = {
            f"theta nodes {st.theta_nodes} -> {st.theta_nodes + 4}": dict(
                theta_nodes=st.theta_nodes + 4
            ),
            f"phi points {st.phi_points} -> {int(1.5 * st.phi_points)}": dict(
                phi_points=int(1.5 * st.phi_points)
            ),
        }
    variations = {
        **angular_change,
        f"contour depth alpha {st.alpha} -> {0.75 * st.alpha:g}": dict(
            alpha=0.75 * st.alpha
        ),
        f"radial panels {st.panel} -> {st.panel / 2}": dict(
            panel=st.panel / 2
        ),
        f"radial nodes {st.nodes} -> {st.nodes + 8}": dict(nodes=st.nodes + 8),
        f"window panels split {st.window_split} -> {st.window_split + 1}": dict(
            window_split=st.window_split + 1
        ),
        f"outer grid {ref.outer_grid_shape()} -> x1.5": dict(
            outer_grid=int(1.5 * st.outer_grid)
        ),
    }
    worst_re = worst_im = 0.0
    print(
        "\nreference self-check (max over W of the change; target < 1e-7 relative):"
    )
    for name, change in variations.items():
        alt = LowFrequencyReference(
            ph, W.max(), replace(ref.settings, **change)
        )(W[sub])
        d_re = (
            np.abs(alt.real - G_ref.real[sub]).max() / np.abs(G_ref.real).max()
        )
        d_im = np.abs((alt.imag - G_ref.imag[sub]) / G_ref.imag[sub]).max()
        worst_re, worst_im = max(worst_re, d_re), max(worst_im, d_im)
        print(f"  {name:40s} Re G {d_re:.1e}   Im G {d_im:.1e}")
    g = -G_ref.imag / np.pi
    sqrt_law = g / (ref.A * np.sqrt(W)) - 1.0
    # g/(A sqrt W) - 1 = a0 + a1 W + ...: the physical dispersion gives a1; the limit a0 must vanish
    a1, a0 = np.polyfit(W[:6], sqrt_law[:6], 1)
    print(
        f"  g / (A sqrt W) - 1 at omega = {omega[0]:g}, {omega[5]:.3g}, {omega[10]:.3g} rad/ps: "
        f"{sqrt_law[0]:.1e}, {sqrt_law[5]:.1e}, {sqrt_law[10]:.1e}; its W -> 0 limit {a0:.1e} "
        f"(slope {a1:.2e} per (rad/ps)^2)"
    )
    print(f"  ({time.perf_counter() - t0:.0f} s)")
    if eta_check:
        t0 = time.perf_counter()
        i1 = np.argmin(np.abs(W - 1.0))
        re_eta, im_eta = ref.eta_extrapolated(W[i1])
        print(
            f"  eta -> 0 at W = {W[i1]:.3g}: Re G differs by {abs(re_eta - G_ref.real[i1]) / abs(G_ref.real[i1]):.1e}, "
            f"Im G by {abs(im_eta / G_ref.imag[i1] - 1):.1e} (relative; {time.perf_counter() - t0:.0f} s)"
        )
    if worst_re > 1e-7 or worst_im > 1e-7 or abs(a0) > 1e-6:
        raise RuntimeError(
            "the reference is not converged to the target accuracy"
        )

    # TresSerols on the grid (as in phonopy_silicon_demo.py).
    grid_label = mesh_label(grid)
    t0 = time.perf_counter()
    Wg, grad_W = sample_bands_on_grid(ph, grid)
    U, V = grid_eigenvectors_and_velocity_matrices(ph, grid)
    res = phonon_greens(
        PhononGrid(Wg, grad_W, eigenvectors=U, velocity_matrices=V),
        W,
        max_depth=3,
        gamma_acoustic_radius=gamma_radius,
    )
    del U, V
    print(f"\ntres_serols, {grid_label}: {time.perf_counter() - t0:.0f} s")
    rel_re = res.re_g.total / G_ref.real - 1.0
    rel_im = res.im_g.total / G_ref.imag - 1.0
    print(
        "  omega [rad/ps]   Re G ref            Re G rel. dev.   Im G ref           Im G rel. dev."
    )
    for i in range(0, len(W), 6):
        print(
            f"  {omega[i]:12.4g}   {G_ref.real[i]: .10e}  {rel_re[i]: .2e}      "
            f"{G_ref.imag[i]: .8e}  {rel_im[i]: .2e}"
        )

    ref_style = dict(
        color="#3d3d3a",
        lw=2.6,
        alpha=0.5,
        label="reference (contour integral, exact D)",
    )
    tri_style = dict(
        color="#eb6834", lw=1.3, label=f"TresSerols, {grid_label} grid"
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    ax = axes[0, 0]
    ax.plot(omega, G_ref.real, **ref_style)
    ax.plot(omega, res.re_g.total, **tri_style)
    ax.set_ylabel("Re G(W)")
    ax.set_title("Re G", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    ax.loglog(omega, -G_ref.imag, **ref_style)
    ax.loglog(omega, -res.im_g.total, **tri_style)
    ax.set_ylabel("−Im G(W)")
    ax.set_title("−Im G", loc="left")
    ax = axes[1, 0]
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.plot(omega, rel_re, **tri_style)
    ax.set_ylabel("Re G / Re G_ref − 1")
    ax.set_title("Re G, relative deviation", loc="left")
    ax = axes[1, 1]
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.plot(omega, rel_im, **tri_style)
    ax.set_ylabel("Im G / Im G_ref − 1")
    ax.set_title("Im G, relative deviation", loc="left")
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.grid(True, color="0.9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("ω  [rad/ps]")
    fig.suptitle(
        f"{title} at low frequency, W = ω² from {W[0]:g} to {W[-1]:.3g} (rad/ps)²",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fname = f"{output_stem}_demo.{ext}"
        fig.savefig(fname, dpi=150 if ext == "png" else None)
        print(f"Saved {fname}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--eta-check",
        action="store_true",
        help="also compare with an eta -> 0 extrapolation at W = 1 (slower)",
    )
    parser.add_argument(
        "--grid",
        type=int,
        default=N,
        help="Gamma-centred grid size per direction (default: %(default)s)",
    )
    parser.add_argument(
        "--omega-points",
        type=int,
        default=N_OMEGA,
        help="number of logarithmically spaced frequencies (default: %(default)s)",
    )
    parser.add_argument(
        "--output-stem",
        default=_OUTPUT_STEM,
        help="output filename stem (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.grid < 9 or args.omega_points < 11:
        parser.error(
            "--grid must be at least 9 and --omega-points at least 11"
        )
    low_frequency_comparison(
        load_silicon_calculator(),
        np.geomspace(*OMEGA_RANGE, args.omega_points),
        "Silicon",
        args.output_stem,
        eta_check=args.eta_check,
        grid=args.grid,
    )


if __name__ == "__main__":
    main()
