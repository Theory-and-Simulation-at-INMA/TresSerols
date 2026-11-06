"""The prototype (g_hilbert) and the library against closed forms on
single-leaf cubes certified along y: errors of g and Re G relative to
their largest magnitude over the energies."""

import numpy as np
from g_hilbert import Leaf
from scipy import integrate

from tres_serols import _core


def G(a, v):
    """An antiderivative in v of ln|a - v^2|."""
    if a < 0:
        s = np.sqrt(-a)
        return v * np.log(v * v - a) - 2 * v + 2 * s * np.arctan(v / s)
    if a == 0:
        return v * np.log(v * v) - 2 * v if v != 0 else 0.0
    s = np.sqrt(a)
    return (
        v * np.log(abs(a - v * v)) - 2 * v + s * np.log(abs((v + s) / (v - s)))
    )


def face_cube(x0, sign):
    """E = sign (x - x0)^2 + (z - 1/2)^2 + 0.3 y."""
    c = np.zeros((4, 4, 4))
    c[0, 0, 0] = sign * x0 * x0 + 0.25
    c[1, 0, 0], c[2, 0, 0] = -2 * sign * x0, sign
    c[0, 0, 1], c[0, 0, 2] = -1.0, 1.0
    c[0, 1, 0] = 0.3

    def pts(W):
        p = {x0} if 0 < x0 < 1 else set()
        for k in (0.0, 0.3):
            for t in (W - k, W - k - 0.25):
                if sign * t > 0:
                    for sg in (-1, 1):
                        x = x0 + sg * np.sqrt(sign * t)
                        if 0 < x < 1:
                            p.add(x)
        return sorted(p) or None

    def reg(W):
        def f(x):
            a = W - sign * (x - x0) ** 2
            return (
                (G(a, 0.5) - G(a, -0.5)) - (G(a - 0.3, 0.5) - G(a - 0.3, -0.5))
            ) / 0.3

        return integrate.quad(
            f, 0, 1, points=pts(W), limit=1000, epsabs=1e-13, epsrel=1e-13
        )[0]

    def g(W):
        # the area where W - 0.3 < q < W, over 0.3
        def width(t, x):
            r = t - sign * (x - x0) ** 2
            return 2 * min(0.5, np.sqrt(r)) if r > 0 else 0.0

        def f(x):
            return (width(W, x) - width(W - 0.3, x)) / 0.3

        return integrate.quad(
            f, 0, 1, points=pts(W), limit=1000, epsabs=1e-14, epsrel=1e-13
        )[0]

    return c, reg, g


def edge_cube():
    """E = (x - 1/2)^2 + 0.3 y + 0.1 z."""
    c = np.zeros((4, 4, 4))
    c[0, 0, 0], c[1, 0, 0], c[2, 0, 0] = 0.25, -1.0, 1.0
    c[0, 1, 0], c[0, 0, 1] = 0.3, 0.1

    def F(v):
        return 0.0 if v == 0 else v * np.log(abs(v)) - v

    def pts(W, ks):
        return (
            sorted(
                {
                    0.5 + s * np.sqrt(W - k)
                    for k in ks
                    for s in (-1, 1)
                    if 0 < W - k < 0.25
                }
            )
            or None
        )

    def reg(W):
        f = (
            lambda x: (
                (F(W - (x - 0.5) ** 2) - F(W - (x - 0.5) ** 2 - 0.1))  # noqa
                - (F(W - (x - 0.5) ** 2 - 0.3) - F(W - (x - 0.5) ** 2 - 0.4))
            )
            / 0.03
        )
        return integrate.quad(
            f,
            0,
            1,
            points=pts(W, (0, 0.1, 0.3, 0.4)),
            limit=1000,
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]

    def g(W):
        def f(x):
            A = (W - (x - 0.5) ** 2) / 0.3
            return (np.clip(3 * A, 0, 1) - np.clip(3 * (A - 1), 0, 1)) / 0.3

        return integrate.quad(
            f,
            0,
            1,
            points=pts(W, (0, 0.1, 0.3, 0.4)),
            limit=1000,
            epsabs=1e-14,
            epsrel=1e-13,
        )[0]

    return c, reg, g


CASES = {
    "edge minimum": (
        edge_cube(),
        np.r_[np.linspace(-0.02, 0.656, 14), 0.25, 0.3, 0.4],
    ),
    "face minimum": (
        face_cube(0.5, 1.0),
        np.array(
            [
                -0.05,
                -0.02,
                -0.005,
                -0.001,
                0.001,
                0.01,
                0.1,
                0.3,
                0.6,
                0.79,
                0.801,
                0.81,
                0.84,
            ]
        ),
    ),
    "saddle face": (
        face_cube(0.6, -1.0),
        np.array(
            [0.1, 0.24, 0.249, 0.2501, 0.251, 0.26, 0.3, 0.4, 0.54, 0.551, 0.6]
        ),
    ),
    "minimum outside": (
        face_cube(-0.1, 1.0),
        np.array([0.0, 0.005, 0.0099, 0.0101, 0.0105, 0.02, 0.1, 0.4, 0.8]),
    ),
}

if __name__ == "__main__":
    for name, ((c, reg_x, g_x), W) in CASES.items():
        leaves = _core.build_leaf_decomposition(c, 6)
        assert len(leaves) == 1, leaves
        lo, hi, axis, inner = leaves[0]
        leaf = Leaf(c, lo, hi, axis, inner)
        reg, g, (X, _, _) = leaf.transform(W)
        _, lib_reg, lib_g = (
            np.asarray(v) for v in _core.integrate_patches(c[None], W, 6)
        )
        ex_r = np.array([reg_x(w) for w in W])
        ex_g = np.array([g_x(w) for w in W])
        sr, sg = np.abs(ex_r).max(), np.abs(ex_g).max()
        print(f"{name}: {len(leaf.strata())} strata, {len(X)} W nodes")
        print(
            "  prototype Re G max err "
            f"{np.abs(reg - ex_r).max() / sr:.1e}, g {np.abs(g - ex_g).max() / sg:.1e}"
        )
        print(
            "  library   Re G max err "
            f"{np.abs(lib_reg - ex_r).max() / sr:.1e}, g {np.abs(lib_g - ex_g).max() / sg:.1e}"
        )
        print(
            "  prototype Re G per W: "
            + " ".join(f"{e:+.0e}" for e in (reg - ex_r) / sr)
        )
