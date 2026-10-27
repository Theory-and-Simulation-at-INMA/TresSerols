"""Data for Part VI (chapters 16-18): node weights, projected Green's
matrices and three-phonon weights.

Writes to math/data/:
  bey_deltaw.dat    n; errors of int cos(2 pi u) delta(W - W_sc) from the
                    library's delta weights on n^3 grids (simple-cubic band)
  bey_greens.dat    n; relative errors of off-diagonal blocks of the
                    supercell Green's matrix of a CsCl spring crystal
  bey_3ph.dat       omega; Si, the two-phonon density of states of the node
                    u = (1/4, 1/4, 0) (emission and absorption) from the
                    library's weights on several grids and from adaptive
                    Gaussian smearing
Takes several minutes.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, load_silicon, write_table  # noqa: E402
from model_bands import g1, g2  # noqa: E402
from scipy import integrate  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
sys.path.insert(0, os.path.join(REPO, "tests"))
from fixtures import cscl_crystal  # noqa: E402
from phonopy_silicon_demo import (  # noqa: E402
    grid_eigenvectors_and_velocity_matrices,
    sample_bands_on_grid,
)

from tres_serols import (  # noqa: E402
    BandGrid,
    PhononGrid,
    ThreePhononIntegrator,
    band_delta_weights,
    phonon_greens_matrix,
)


def cos_projected_exact(W):
    """int cos(2 pi u) delta(W - W_sc) d^3u: cos(2 pi u) = 1 - W1(u)/2, so
    g3(W) - (1/2) int x g1(x) g2(W - x) dx, both by x = 2 - 2 cos(theta)."""

    def f(theta, weight):
        x = 2 - 2 * np.cos(theta)
        return weight(x) * g2(np.array([W - x]))[0] / np.pi

    breaks = []
    for target in (0.0, 4.0, 8.0):
        c = (target - W + 2.0) / 2.0
        if -1.0 < c < 1.0:
            breaks.append(np.arccos(c))
    pts = sorted([0.0, *breaks, np.pi])
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        total += integrate.quad(
            lambda t: f(t, lambda x: 1 - 0.5 * x), a, b, limit=200
        )[0]
    return total


def delta_weights():
    Ws = np.array([1.0, 3.0, 5.0, 7.0])
    exact = np.array([cos_projected_exact(w) for w in Ws])
    ns = [4, 6, 8, 12, 16, 24, 32]
    errs = []
    for n in ns:
        u = np.arange(n) / n
        s = 4 * np.sin(np.pi * u) ** 2
        ds = 4 * np.pi * np.sin(2 * np.pi * u)
        W = s[:, None, None] + s[None, :, None] + s[None, None, :]
        z = np.zeros_like(W)
        grad = np.stack(
            [
                ds[:, None, None] + z,
                ds[None, :, None] + z,
                ds[None, None, :] + z,
            ],
            -1,
        )
        d = band_delta_weights(BandGrid(W[None], grad[None]), Ws)
        f_nodes = np.cos(2 * np.pi * d.node[:, 0] / n)
        got = np.array(
            [
                np.sum(
                    d.value[d.start[w] : d.start[w + 1]]
                    * f_nodes[d.start[w] : d.start[w + 1]]
                )
                for w in range(len(Ws))
            ]
        )
        errs.append(np.abs(got - exact).max())
        print(f"delta weights n = {n}: {errs[-1]:.3e}", file=sys.stderr)
    write_table(
        "bey_deltaw",
        {"n": ns, "err": errs},
        "simple-cubic band: max error over W = 1, 3, 5, 7 of int cos(2 pi u)\n"
        "delta(W - W_sc) d^3u from the library's node weights",
    )


def brute_force(dynmat, W, R, M=40):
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


def greens_matrix():
    crystal = cscl_crystal()
    W = np.array([-0.3, 11.0])  # below and above the spectrum
    refs = {
        R: brute_force(crystal.dynmat, W, R) for R in ((1, 0, 0), (1, 1, 0))
    }
    ref0 = brute_force(crystal.dynmat, W, (0, 0, 0))
    ns = [6, 8, 12, 16, 24]
    cols = {"n": ns, "R100": [], "R110": [], "R000": []}
    for N in ns:
        Wg, gW, U, V = crystal.grid_data(N)
        grid = PhononGrid(Wg, gW, eigenvectors=U, velocity_matrices=V)
        m = phonon_greens_matrix(grid, W, (2, 2, 1))
        n = 6
        for key, c, R in (("R100", 2, (1, 0, 0)), ("R110", 3, (1, 1, 0))):
            got = m.gamma_pv[:, c * n : (c + 1) * n, :n]
            cols[key].append(
                np.abs(got - refs[R]).max() / np.abs(refs[R]).max()
            )
        got = m.gamma_pv[:, :n, :n]
        cols["R000"].append(np.abs(got - ref0).max() / np.abs(ref0).max())
        print(
            f"greens matrix N = {N}: {[cols[k][-1] for k in ('R000', 'R100', 'R110')]}",
            file=sys.stderr,
        )
    write_table(
        "bey_greens",
        cols,
        "CsCl spring crystal: relative errors of blocks of the supercell\n"
        "Green's matrix (W = -0.3 and 11, outside the spectrum) against the\n"
        "periodic trapezoid rule on 40^3",
    )


def two_phonon(ph):
    omega = np.linspace(0.0, 200.0, 801)
    cols = {"omega": omega}
    for n in (12, 16, 24, 32):
        W, gW = sample_bands_on_grid(ph, n)
        U, V = grid_eigenvectors_and_velocity_matrices(ph, n)
        grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
        t0 = time.perf_counter()
        integ = ThreePhononIntegrator(grid)
        q = (n // 4, n // 4, 0)
        for sign, name in ((-1, "em"), (1, "ab")):
            r = integ.weights(q, sign, omega)
            cols[f"{name}{n}"] = np.add.reduceat(
                np.append(r.value, 0.0), r.start[:-1]
            ) * (np.diff(r.start) > 0)
        print(
            f"three-phonon {n}: {time.perf_counter() - t0:.0f} s, residual "
            f"{integ.model_residual:.1e}",
            file=sys.stderr,
        )
        if n in (12, 24):
            # adaptive Gaussian: width = the standard deviation of a linear
            # E across one grid cube, sqrt(sum_a (h_a dE/du_a)^2 / 12)
            omega_n = np.sqrt(np.clip(W, 0, None))
            with np.errstate(divide="ignore", invalid="ignore"):
                go = np.where(
                    omega_n[..., None] > 0, gW / (2 * omega_n[..., None]), 0
                )
            for sign, name in ((-1, "em"), (1, "ab")):
                idx = np.indices((n, n, n))
                tgt = tuple((idx[a] + sign * q[a]) % n for a in range(3))
                acc = np.zeros_like(omega)
                for j in range(6):
                    for k in range(6):
                        E = omega_n[k][tgt] - sign * omega_n[j]
                        dE = sign * go[k][tgt] - sign * go[j]
                        sig = np.sqrt(np.sum((dE / n) ** 2, -1) / 12)
                        sig = np.maximum(sig, 1e-3).ravel()
                        E = E.ravel()
                        for chunk in np.array_split(np.arange(E.size), 8):
                            d = omega[:, None] - E[None, chunk]
                            acc += (
                                np.exp(-0.5 * (d / sig[chunk]) ** 2)
                                / (np.sqrt(2 * np.pi) * sig[chunk])
                            ).sum(1)
                cols[f"{name}{n}_gauss"] = acc / n**3
    write_table(
        "bey_3ph",
        cols,
        "Si, node u = (1/4, 1/4, 0): two-phonon density of states (per rad/ps,\n"
        "zone volume 1, summed over j, k) for emission (em) and absorption\n"
        "(ab), from the library's weights on n^3 grids and from adaptive\n"
        "Gaussian smearing (_gauss)",
    )


def main():
    delta_weights()
    greens_matrix()
    two_phonon(load_silicon())


if __name__ == "__main__":
    main()
