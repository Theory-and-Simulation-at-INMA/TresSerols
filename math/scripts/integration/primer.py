"""Data for the numerical-integration primer (chapter 4). Pure numpy/scipy:
these are demonstrations of the rules themselves, not of the library.

Writes to math/data/:
  primer_trapezoid.dat  n; errors of the n-point periodic trapezoid rule for
                        a smooth periodic integrand and for a smooth
                        non-periodic one
  primer_smearing.dat   W; the exact DOS of the simple-cubic band and
                        Gaussian-smeared DOS from regular grids (two widths,
                        two grids)
  primer_gauss.dat      n; errors of n-point Gauss-Legendre on [0, 1] for
                        e^x, 1/(1 + 25 x^2), sqrt(x) and -ln(x), plain and
                        after the smoothstep substitution x = t^2 (3 - 2t)
  primer_smoothstep.dat t; the integrand sqrt(x) dx/dt after the
                        substitution, and the map x(t) itself
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import write_table  # noqa: E402
from model_bands import g3_scalar  # noqa: E402


def trapezoid_errors():
    # smooth periodic: f(u) = 1 / (2 - cos 2 pi u), integral 1/sqrt(3)
    # smooth non-periodic: f(u) = e^u, integral e - 1
    ns = np.arange(2, 41)
    e_per, e_exp = [], []
    for n in ns:
        u = np.arange(n) / n
        e_per.append(
            abs(
                np.mean(1.0 / (2.0 - np.cos(2 * np.pi * u)))
                - 1.0 / np.sqrt(3.0)
            )
        )
        x = np.linspace(0.0, 1.0, n + 1)
        fx = np.exp(x)
        trap = (fx.sum() - 0.5 * (fx[0] + fx[-1])) / n
        e_exp.append(abs(trap - (np.e - 1.0)))
    # below rounding level the error is meaningless: floor it for the log plot
    e_per = np.maximum(e_per, 1e-17)
    write_table(
        "primer_trapezoid",
        {"n": ns, "periodic": e_per, "nonperiodic": e_exp},
        "absolute errors of the n-point trapezoid rule on [0, 1]\n"
        "periodic: 1/(2 - cos 2 pi u); nonperiodic: e^u",
    )


def sc_band(n):
    u = np.arange(n) / n
    s = 4.0 * np.sin(np.pi * u) ** 2
    return (s[:, None, None] + s[None, :, None] + s[None, None, :]).ravel()


def smeared_dos(W, bands, eta):
    out = np.zeros_like(W)
    for chunk in np.array_split(bands, max(1, bands.size // 4096)):
        d = W[:, None] - chunk[None, :]
        out += np.exp(-0.5 * (d / eta) ** 2).sum(axis=1)
    return out / (bands.size * np.sqrt(2.0 * np.pi) * eta)


def smearing():
    W = np.linspace(-1.0, 13.0, 1401)
    exact = np.array([g3_scalar(w) for w in W])
    b16 = sc_band(16)
    b64 = sc_band(64)
    write_table(
        "primer_smearing",
        {
            "W": W,
            "exact": exact,
            "n16_eta05": smeared_dos(W, b16, 0.5),
            "n16_eta01": smeared_dos(W, b16, 0.1),
            "n64_eta01": smeared_dos(W, b64, 0.1),
        },
        "simple-cubic band: exact DOS and Gaussian smearing on n^3 grids,\n"
        "width eta (n16_eta05: 16^3, eta = 0.5, and so on)",
    )


def gauss_rule(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def smoothstep_rule(n):
    t, wt = gauss_rule(n)
    return t * t * (3.0 - 2.0 * t), wt * 6.0 * t * (1.0 - t)


def gauss_errors():
    cases = {
        "exp": (np.exp, np.e - 1.0),
        "runge": (lambda x: 1.0 / (1.0 + 25.0 * x * x), np.arctan(5.0) / 5.0),
        "sqrt": (np.sqrt, 2.0 / 3.0),
        "log": (lambda x: -np.log(x), 1.0),
    }
    ns = np.arange(1, 41)
    cols = {"n": ns}
    for key, (f, exact) in cases.items():
        plain, sub = [], []
        for n in ns:
            x, w = gauss_rule(n)
            plain.append(abs(w @ f(x) - exact))
            x, w = smoothstep_rule(n)
            sub.append(abs(w @ f(x) - exact))
        cols[key] = np.maximum(plain, 1e-17)
        cols[key + "_ss"] = np.maximum(sub, 1e-17)
    write_table(
        "primer_gauss",
        cols,
        "absolute errors of n-point Gauss-Legendre on [0, 1]; _ss: after\n"
        "the smoothstep substitution x = t^2 (3 - 2 t)",
    )


def smoothstep_shape():
    t = np.linspace(0.0, 1.0, 201)
    x = t * t * (3.0 - 2.0 * t)
    write_table(
        "primer_smoothstep",
        {"t": t, "x": x, "sqrt_dxdt": np.sqrt(x) * 6.0 * t * (1.0 - t)},
        "the smoothstep map x(t) and sqrt(x) dx/dt",
    )


def main():
    trapezoid_errors()
    smearing()
    gauss_errors()
    smoothstep_shape()


if __name__ == "__main__":
    main()
