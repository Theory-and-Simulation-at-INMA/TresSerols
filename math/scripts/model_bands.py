"""Exact densities of states of the separable model bands used throughout
the book:

  chain:   W1(u)      = 4 sin²(π u)                  range [0, 4]
  square:  W2(u, v)   = W1(u) + W1(v)                 range [0, 8]
  cubic:   W3(u, v, w) = W1(u) + W1(v) + W1(w)        range [0, 12]

(nearest-neighbour springs, unit stiffness over mass; zone volume 1).

  g1(W) = 1 / (π sqrt(W (4 - W)))
  g2(W) = K(m) / (2 π²),  m = 1 - (W - 4)² / 16  (K: complete elliptic
          integral of the first kind, parameter m)
  g3(W) = ∫ g1(x) g2(W - x) dx, done as (1/π) ∫_0^π g2(W - 2 + 2 cos θ) dθ
          (x = 2 - 2 cos θ removes the edge singularities of g1)

Writes math/data/model_dos.dat (W, g2, g3, N3) and
math/data/square_contours.dat (isolines of W2, separated by blank lines).
"""

import os

import numpy as np
from common import DATA, write_table
from scipy import integrate, special


def g1(W):
    W = np.asarray(W, float)
    out = np.zeros_like(W)
    inside = (W > 0) & (W < 4)
    out[inside] = 1.0 / (np.pi * np.sqrt(W[inside] * (4.0 - W[inside])))
    return out


def g2(W):
    W = np.asarray(W, float)
    out = np.zeros_like(W)
    inside = (W > 0) & (W < 8)
    # K(m) with 1 - m = (W - 4)² / 16, through ellipkm1, which is accurate
    # near the logarithmic singularity at W = 4 (m -> 1)
    p = np.maximum((W[inside] - 4.0) ** 2 / 16.0, 1e-300)
    out[inside] = special.ellipkm1(p) / (2.0 * np.pi**2)
    return out


def g3_scalar(W):
    if W <= 0 or W >= 12:
        return 0.0

    def f(theta):
        return g2(np.array([W - 2.0 + 2.0 * np.cos(theta)]))[0]

    # g2 has a logarithmic singularity where its argument is 4; split there
    # and at the band edges of g2, so that quad sees each piece separately.
    breaks = []
    for target in (0.0, 4.0, 8.0):
        c = (target - W + 2.0) / 2.0
        if -1.0 < c < 1.0:
            breaks.append(np.arccos(c))
    pts = sorted([0.0, *breaks, np.pi])
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a > 1e-14:
            v, _ = integrate.quad(
                f, a, b, limit=200, epsabs=1e-13, epsrel=1e-11
            )
            total += v
    return total / np.pi


def main():
    W = np.linspace(-0.5, 12.5, 2601)
    g3 = np.array([g3_scalar(x) for x in W])
    N3 = integrate.cumulative_trapezoid(g3, W, initial=0.0)
    write_table(
        "model_dos",
        {"W": W, "g1": g1(W), "g2": g2(W), "g3": g3, "N3": N3},
        "exact DOS of the chain (g1), square (g2) and simple-cubic (g3)\n"
        "nearest-neighbour bands; N3 by the trapezoidal rule",
    )

    # isolines of the square band over [0, 1]^2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    u = np.linspace(0.0, 1.0, 401)
    U, V = np.meshgrid(u, u, indexing="xy")
    Z = 4 * np.sin(np.pi * U) ** 2 + 4 * np.sin(np.pi * V) ** 2
    levels = [0.5, 1.5, 3.0, 4.0, 5.0, 6.5, 7.5]
    cs = plt.contour(U, V, Z, levels=levels)
    path = os.path.join(DATA, "square_contours.dat")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# isolines of W = 4 sin^2(pi u) + 4 sin^2(pi v)\n")
        f.write("u v W\n")
        for level, segs in zip(cs.levels, cs.allsegs):
            for seg in segs:
                for x, y in seg:
                    f.write(f"{x:.6f} {y:.6f} {level:g}\n")
                f.write("\n")
    print(f"wrote {path}")
    print("check: int g3 =", np.trapezoid(g3, W))


if __name__ == "__main__":
    main()
