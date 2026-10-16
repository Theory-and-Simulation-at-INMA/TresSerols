"""Data for the chapter on where smoothness fails (chapter 7).

Writes to math/data/:
  smooth_path.dat      s; along the Si path of si_dispersion.dat, the error
                       in omega (rad/ps) of each band's tricubic model on a
                       Gamma-centred 12^3 grid, built from W = omega^2
                       (errW1..6, as the library does) and from omega itself
                       (erro1..6)
  smooth_gamma.dat     theta; W_lambda / |q|^2 of the three acoustic bands of
                       Si on a small sphere around Gamma, along the great
                       circle [001] -> [110] -> [00-1] (theta in degrees), and
                       their sum
  smooth_crossing.dat  n; max and mean errors of cubic Hermite interpolation
                       of a smooth band and of the lower of two crossing
                       bands (sorted by value), on n nodes
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "problem"),
)
from common import REPO, load_silicon, write_table  # noqa: E402
from si_dispersion import PATH, PER_SEGMENT, POINTS  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "examples"))
from phonopy_silicon_demo import sample_bands_on_grid  # noqa: E402

from tres_serols import BandGrid, band_patches  # noqa: E402

N = 12


def eval_patch(c, x):
    p = [x[..., a, None] ** np.arange(4) for a in range(3)]
    return np.einsum("...ijk,...i,...j,...k->...", c, p[0], p[1], p[2])


def evaluate_model(P, u):
    """Values of the patches P (n_bands, N, N, N, 4, 4, 4) at reduced points
    u (m, 3)."""
    y = np.mod(u, 1.0) * N
    cube = np.minimum(np.floor(y).astype(int), N - 1)
    x = y - cube
    out = []
    for b in range(P.shape[0]):
        c = P[b][cube[:, 0], cube[:, 1], cube[:, 2]]
        out.append(eval_patch(c, x))
    return np.array(out).T


def path_errors(ph):
    W, gW = sample_bands_on_grid(ph, N)
    omega = np.sqrt(np.clip(W, 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        go = np.where(omega[..., None] > 0, gW / (2 * omega[..., None]), 0.0)
    PW = band_patches(BandGrid(W, gW))
    Po = band_patches(BandGrid(omega, go))
    b = np.linalg.inv(ph.primitive.cell).T
    q, s, s0 = [], [], 0.0
    for a, c in zip(PATH[:-1], PATH[1:]):
        qa, qc = np.array(POINTS[a]), np.array(POINTS[c])
        t = np.linspace(0.0, 1.0, PER_SEGMENT + 1)
        q.append(qa + t[:, None] * (qc - qa))
        s.append(s0 + t * np.linalg.norm((qc - qa) @ b))
        s0 = s[-1][-1]
    q, s = np.concatenate(q), np.concatenate(s)
    ph.run_qpoints(q)
    exact = 2 * np.pi * ph.qpoints.frequencies
    from_W = np.sqrt(np.clip(evaluate_model(PW, q), 0.0, None))
    from_o = evaluate_model(Po, q)
    cols = {"s": s}
    for n in range(6):
        cols[f"errW{n + 1}"] = np.abs(from_W[:, n] - exact[:, n])
    for n in range(6):
        cols[f"erro{n + 1}"] = np.abs(from_o[:, n] - exact[:, n])
    print(
        "max path errors (rad/ps): from W",
        np.abs(from_W - exact).max(0).round(3),
        "from omega",
        np.abs(from_o - exact).max(0).round(3),
        file=sys.stderr,
    )
    write_table(
        "smooth_path",
        cols,
        "Si along G-X-W-K-G-L: |omega_model - omega| (rad/ps) of the tricubic\n"
        "model on 12^3 built from W (errW) and from omega (erro)",
    )


def gamma_anisotropy(ph):
    b = np.linalg.inv(ph.primitive.cell).T
    theta = np.linspace(0.0, 180.0, 181)
    t = np.radians(theta)
    # great circle from [001] through [110]/sqrt2 to [00-1] (Cartesian)
    dirs = np.column_stack(
        [np.sin(t) / np.sqrt(2), np.sin(t) / np.sqrt(2), np.cos(t)]
    )
    qmag = 0.002  # 1/Angstrom, 2pi-free
    qcart = qmag * dirs
    qred = qcart @ np.linalg.inv(b)  # q = u . b  =>  u = q b^-1
    ph.run_qpoints(qred)
    W = (2 * np.pi * ph.qpoints.frequencies[:, :3]) ** 2 / qmag**2
    write_table(
        "smooth_gamma",
        {
            "theta": theta,
            "a1": W[:, 0],
            "a2": W[:, 1],
            "a3": W[:, 2],
            "sum": W.sum(1),
        },
        "Si acoustic bands at |q| = 0.002 1/Angstrom: W / |q|^2 in\n"
        "(rad/ps)^2 Angstrom^2 along the great circle [001] -> [110] -> [00-1]",
    )


def crossing():
    # two bands that cross: a = 1 - cos 2 pi u, b = 1.3 + 0.5 cos 2 pi u;
    # the lower sorted band min(a, b) has kinks where they cross
    ns = [8, 12, 16, 24, 32, 48, 64, 96, 128]
    x = np.linspace(0.0, 1.0, 40001)[:-1]

    def bands(u):
        a = 1 - np.cos(2 * np.pi * u)
        b = 1.3 + 0.5 * np.cos(2 * np.pi * u)
        da = 2 * np.pi * np.sin(2 * np.pi * u)
        db = -np.pi * np.sin(2 * np.pi * u)
        lower = np.where(a <= b, a, b)
        dlower = np.where(a <= b, da, db)
        return a, da, lower, dlower

    cols = {
        k: []
        for k in ("n", "smooth_max", "smooth_mean", "kink_max", "kink_mean")
    }
    for n in ns:
        h = 1.0 / n
        j = np.minimum((x / h).astype(int), n - 1)
        t = x / h - j
        u0, u1 = j * h, (j + 1) * h
        a0, da0, l0, dl0 = bands(u0)
        a1, da1, l1, dl1 = bands(u1)
        h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
        h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
        a_int = h00 * a0 + h10 * da0 * h + h01 * a1 + h11 * da1 * h
        l_int = h00 * l0 + h10 * dl0 * h + h01 * l1 + h11 * dl1 * h
        a_ex, _, l_ex, _ = bands(x)
        ea, el = np.abs(a_int - a_ex), np.abs(l_int - l_ex)
        for k, v in zip(cols, (n, ea.max(), ea.mean(), el.max(), el.mean())):
            cols[k].append(v)
    write_table(
        "smooth_crossing",
        cols,
        "cubic Hermite interpolation on n nodes: max and mean errors of a\n"
        "smooth band and of the lower of two crossing bands",
    )


def main():
    ph = load_silicon()
    path_errors(ph)
    gamma_anisotropy(ph)
    crossing()


if __name__ == "__main__":
    main()
