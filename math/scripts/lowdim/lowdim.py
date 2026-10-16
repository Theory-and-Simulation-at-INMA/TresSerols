"""Data for the one- and two-dimensional chapters (20 and 21), on the model
systems of the library's tests (tests/test_one_dimensional.py,
tests/test_two_dimensional.py), whose exact answers are known.

Writes to math/data/:
  ld_chain.dat        n; largest errors of N, g and Re G for the chain
                      E = 2 - 2 cos(2 pi u) (inside and outside the band)
  ld_chain_curve.dat  E; g and Re G on 8 nodes, and exact
  ld_wire.dat         W; relative error of the flexural branch's N on a wire
                      model, plain segments, the model at Gamma, and the
                      model without u^2 term, on 12 nodes
  ld_diatomic.dat     R; relative errors of Gamma^delta(R) of a diatomic chain
                      with exact phases and with node phases, 16 and 32 nodes
  ld_square.dat       n; RMS errors of N, g and Re G for the square lattice
  ld_square_curve.dat E; g and Re G of the square lattice on 8 x 8, and exact
  ld_layer.dat        W; relative error of the flexural branch's N on a layer
                      model (16 x 16), plain, model, model without q^2 terms
  ld_dirac.dat        W; error of the pair's N on a model with Dirac cones
                      (24 x 24), per band and through the pair's block
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
from common import REPO, write_table  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tests"))
import test_one_dimensional as t1  # noqa: E402
import test_two_dimensional as t2  # noqa: E402

from tres_serols import (  # noqa: E402
    BandGrid,
    band_dos,
    band_greens,
    phonon_delta_weights,
    phonon_dos,
    phonon_greens_matrix,
)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def chain():
    e_in = np.linspace(0.05, 3.95, 300)
    e_out = np.concatenate(
        [np.linspace(-2, -0.2, 50), np.linspace(4.2, 6, 50)]
    )
    ns = [8, 12, 16, 24, 32, 48, 64]
    cols = {k: [] for k in ("n", "N", "g", "reg_in", "reg_out")}
    for n in ns:
        E, dE = t1.chain(n)
        grid = BandGrid(E, dE)
        d = band_dos(grid, e_in)
        gi = band_greens(grid, e_in)
        go = band_greens(grid, e_out)
        N, g, re = t1.exact(e_in.copy())
        _, _, re_o = t1.exact(e_out.copy())
        cols["n"].append(n)
        cols["N"].append(np.abs(d.N.total - N).max())
        cols["g"].append(np.abs(d.dos.total - g).max())
        cols["reg_in"].append(np.abs(gi.re_g.total - re).max())
        cols["reg_out"].append(np.abs(go.re_g.total - re_o).max())
    write_table(
        "ld_chain",
        cols,
        "chain E = 2 - 2 cos(2 pi u) on n nodes: largest errors of N and g for\n"
        "0.05 <= E <= 3.95, of Re G inside (reg_in) and outside (reg_out)",
    )
    e = np.linspace(-1.5, 5.5, 1400)  # no point exactly at an edge
    E, dE = t1.chain(8)
    gr = band_greens(BandGrid(E, dE), e)
    N, g, re = t1.exact(e.copy())
    write_table(
        "ld_chain_curve",
        {
            "E": e,
            "g": -gr.im_g.total / np.pi,
            "reg": gr.re_g.total,
            "g_ex": g,
            "reg_ex": re,
        },
        "chain on 8 nodes: g and Re G, and exact",
    )


def wire():
    W = np.logspace(-8, 0, 41)
    exact = np.arccos(1 - np.sqrt(2 * W)) / np.pi
    grid = t1.wire(12)
    om = np.sqrt(W)
    plain = quiet(phonon_dos, grid, om).N.per_channel[0]
    model = quiet(phonon_dos, grid, om, gamma_acoustic_radius=3).N.per_channel[
        0
    ]
    flex = quiet(
        phonon_dos, grid, om, gamma_acoustic_radius=3, flexural_bands=[0]
    ).N.per_channel[0]
    write_table(
        "ld_wire",
        {
            "W": W,
            "plain": np.abs(plain / exact - 1),
            "model": np.abs(model / exact - 1),
            "flexural": np.abs(flex / exact - 1),
        },
        "wire model on 12 nodes, flexural branch W = x^2/2, x = 1 - cos 2 pi u:\n"
        "relative error of N (plain segments; even model at Gamma, radius 3;\n"
        "the same without the u^2 term)",
    )


def diatomic_delta(W, R):
    """Exact Gamma^delta(R) of the diatomic chain at W: the crossings of
    the bands W = (3 -+ sqrt(5 + 4 cos theta))/2, theta = 2 pi u."""
    c = ((2 * W - 3) ** 2 - 5) / 4
    theta = np.arccos(np.clip(c, -1, 1))
    out = np.zeros((2, 2), complex)
    for th in (theta, 2 * np.pi - theta):
        u = th / (2 * np.pi)
        w, v = np.linalg.eigh(t1.diatomic(u))
        lam = 0 if W < 1.5 else 1
        s = np.sqrt(5 + 4 * np.cos(th))
        dWdu = 2 * np.pi * abs(np.sin(th)) / s
        out += (
            np.exp(2j * np.pi * u * R)
            * np.outer(v[:, lam], v[:, lam].conj())
            / dWdu
        )
    return out


def diatomic():
    W = np.array([0.5, 2.5])
    cols = {"R": np.arange(8)}
    for n in (16, 32):
        grid = t1.diatomic_grid(n)
        gm = phonon_greens_matrix(grid, W, 8)
        dw = phonon_delta_weights(grid, W)
        U = grid.eigenvectors
        for wi, w in enumerate(W):
            refs = [diatomic_delta(w, R) for R in range(8)]
            scale = np.abs(refs[0]).max()
            ex, nd = [], []
            # node weights at R = 0 (diagonal in band space in 1D)
            s = slice(dw.start[wi], dw.start[wi + 1])
            m, b, val = dw.node[s, 0], dw.row[s], dw.value[s]
            for R in range(8):
                got = gm.gamma_delta[wi, 2 * R : 2 * R + 2, :2]
                ex.append(np.abs(got - refs[R]).max() / scale)
                node = np.zeros((2, 2), complex)
                for mm, bb, vv in zip(m, b, val):
                    e = U[mm][:, bb]
                    node += (
                        np.exp(2j * np.pi * mm / n * R)
                        * vv
                        * np.outer(e, e.conj())
                    )
                nd.append(np.abs(node - refs[R]).max() / scale)
            tag = "ac" if w < 1.5 else "op"
            cols[f"exact_{tag}{n}"] = ex
            cols[f"node_{tag}{n}"] = nd
    write_table(
        "ld_diatomic",
        cols,
        "diatomic chain: relative errors of Gamma^delta(R) (block between\n"
        "cells R and 0) with the library's exact phases and with node phases\n"
        "e^{2 pi i u_m R}, at W = 0.5 (ac) and 2.5 (op), on 16 and 32 nodes",
    )


def square_N_exact(e):
    """Fraction of the zone where -2(cos x + cos y) < e."""
    u = (np.arange(200000) + 0.5) / 200000
    c = np.clip(-e / 2 - np.cos(2 * np.pi * u), -1, 1)
    return np.mean(np.arccos(c) / np.pi)


def square():
    e = np.linspace(-3.95, 3.95, 159)
    e = e[np.abs(e) > 0.05]
    N_ex = np.array([square_N_exact(x) for x in e])
    g_ex, re_ex = t2.exact(e.copy())
    cols = {k: [] for k in ("n", "N", "g", "reg")}
    for n in (8, 12, 16, 24, 32):
        E, dE = t2.square(n)
        grid = BandGrid(E, dE)
        d = band_dos(grid, e)
        gr = band_greens(grid, e)
        rms = lambda a, b: np.sqrt(np.mean((a - b) ** 2))  # noqa: E731
        cols["n"].append(n)
        cols["N"].append(rms(d.N.total, N_ex))
        cols["g"].append(rms(d.dos.total, g_ex))
        cols["reg"].append(rms(gr.re_g.total, re_ex))
    write_table(
        "ld_square",
        cols,
        "square lattice E = -2 (cos 2 pi u + cos 2 pi v): RMS errors of N, g\n"
        "and Re G over |E| in [0.05, 3.95]",
    )
    e = np.linspace(-5, 5, 2000)  # no point exactly at an edge or the saddle
    E, dE = t2.square(8)
    gr = band_greens(BandGrid(E, dE), e)
    g_ex, re_ex = t2.exact(e.copy())
    write_table(
        "ld_square_curve",
        {
            "E": e,
            "g": -gr.im_g.total / np.pi,
            "reg": gr.re_g.total,
            "g_ex": g_ex,
            "reg_ex": re_ex,
        },
        "square lattice on 8 x 8: g and Re G, and exact",
    )


def layer():
    W = np.logspace(-8, 0, 33)
    exact = np.array([t2.square_N(np.sqrt(w / 0.3)) for w in W])
    grid = t2.layer(16)
    om = np.sqrt(W)
    plain = quiet(phonon_dos, grid, om).N.per_channel[0]
    model = quiet(phonon_dos, grid, om, gamma_acoustic_radius=2).N.per_channel[
        0
    ]
    flex = quiet(
        phonon_dos, grid, om, gamma_acoustic_radius=2, flexural_bands=[0]
    ).N.per_channel[0]
    write_table(
        "ld_layer",
        {
            "W": W,
            "plain": np.abs(plain / exact - 1),
            "model": np.abs(model / exact - 1),
            "flexural": np.abs(flex / exact - 1),
        },
        "layer model on 16 x 16, flexural branch W = 0.3 s^2: relative error\n"
        "of N (plain patches; model at Gamma, radius 2; without q^2 terms)",
    )


def dirac():
    W = np.linspace(2.8, 5.2, 121)
    exact = np.array([t2.dirac_N(w) for w in W])
    grid = t2.layer_grid(t2.dirac, 24, eigenvectors=True)
    om = np.sqrt(W)
    pair = quiet(phonon_dos, grid, om).N.total
    plain = quiet(phonon_dos, grid, om, alpha=0.0).N.total
    write_table(
        "ld_dirac",
        {
            "W": W,
            "perband": np.abs(plain - exact),
            "pair": np.abs(pair - exact),
        },
        "two bands 4 -+ |v|, v = (sin 2 pi u1, sin 2 pi u2), on 24 x 24: error\n"
        "of N per band and through the pair's block",
    )


def main():
    chain()
    wire()
    diatomic()
    square()
    layer()
    dirac()


if __name__ == "__main__":
    main()
