"""
Example: isotopic scattering rates of InAs phonons, three ways.

1. ShengBTE's own (``BTE.w_isotopic``): Tamura's formula,

       1/tau_l = (pi/2) omega_l^2 / N_q sum_l' G(omega_l - omega_l')
                 sum_b g_b |e_l(b)^H e_l'(b)|^2,

   the delta function broadened into ShengBTE's adaptive Gaussians G on its
   12x12x12 grid, with g_b = sum_i f_bi (1 - m_bi / mbar_b)^2 the mass
   variance of atom b's isotopes (abundances f_bi, average mass mbar_b).

2. The same formula with TresSerols' quadrature on the same 12^3 grid:
   sum_l' delta(omega - omega_l') e_l'(b) e_l'(b)^H / N_q is, per atom, the
   3x3 diagonal block of 2 omega Gamma^delta(omega^2), the delta part of the
   one-cell Green's function G(W) = Gamma^PV - i pi Gamma^delta of the
   mass-weighted dynamical matrix D (``tres_serols.phonon_greens_matrix``):

       1/tau_l = pi omega^3 sum_b g_b e_l(b)^H Gamma^delta_bb(omega^2) e_l(b).

3. Exactly, to all orders in the mass perturbation, from the t matrix of a
   single substituted atom and the optical theorem:

       1/tau_l = -(1/omega_l) sum_b sum_i f_bi Im[e_l(b)^H t_bi e_l(b)],
       t_bi = (1 - V_bi g_bb)^-1 V_bi,  V_bi = -omega^2 (m_bi - mbar_b)/mbar_b,

   g_bb the 3x3 block of g = G(omega^2 + i0) on atom b (V acts on one atom
   only, so the one-cell g suffices). To second order, t = V + V g V gives
   back formula 2 (Im g = -pi Gamma^delta): the two differ by the multiple
   scattering of a phonon by the same isotope.

Every rate is averaged over the degenerate modes of each q point (the
individual modes of a degenerate set depend on the choice of basis).

The phonons are exactly ShengBTE's: the dynamical matrix of its phonopy
(VASP) format, including its non-analytic (LO-TO) correction, is ported
below from ShengBTE's ``phonon_phonopy``, with the masses and isotope
abundances read from ShengBTE's own table (``Src/shengbte_data.f90``). It is
evaluated on the Gamma-centred 12^3 grid (W = omega^2, its gradients, the
eigenvectors, and the velocity matrices U^H dD/du U by central differences)
for TresSerols, and at ShengBTE's irreducible q points for the eigenvectors
e_l and the frequencies (checked against ``BTE.omega``).

Units: omega in rad/ps (W in (rad/ps)^2), rates in 1/ps, as ShengBTE.

Data: a ShengBTE source checkout and its Test-VASP case run on a 12x12x12
grid; ``examples/run_shengbte_inas.sh`` downloads, builds and runs it
(outside this repository). Then, from the repository root:

    python3 examples/shengbte_inas_isotopes.py SHENGBTE_DIR RUN_DIR

Output: tres_serols_shengbte_inas_isotopes.png / .pdf in the working
directory: the three rates against omega, and their ratios to TresSerols'
Tamura rates; the rates also go to tres_serols_shengbte_inas_isotopes.npz,
from which ``--replot`` redraws the figure. Needs matplotlib and scipy.
Runtime: about 12 minutes on a 20-core machine (the one-cell Green's
function at ~200 energies).
"""

from __future__ import annotations

import argparse
import os
import re
import time

import matplotlib
import numpy as np
from scipy import constants

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tres_serols import PhononGrid, phonon_greens_matrix

GAMMA_RADIUS = 2  # cubes around Gamma where the acoustic 3x3 block is used
FD_STEP = 1e-5  # central differences of D in reduced coordinates
_OUTPUT_STEM = "tres_serols_shengbte_inas_isotopes"

# ShengBTE's unit conversions, from the constants: force constants in
# eV/Angstrom^2 over masses in amu to (rad/ps)^2, and the non-analytic term
# e^2 / epsilon_0 over amu nm^3 to (rad/ps)^2
_PS = constants.pico
FC_FACTOR = (
    constants.electron_volt / (constants.angstrom**2 * constants.atomic_mass)
) * _PS**2
NAC_FACTOR = (
    constants.elementary_charge**2
    / constants.epsilon_0
    / (constants.atomic_mass * constants.nano**3)
) * _PS**2


# --- ShengBTE's input --------------------------------------------------------


def read_control(path: str) -> dict:
    """The entries of a ShengBTE CONTROL file (a Fortran namelist): a dict
    from name (with its index part, e.g. "lattvec(:,1)") to the list of
    its values (floats, or strings for quoted values, or booleans)."""
    text = open(path).read()
    text = re.sub(r"!.*", "", text)
    text = re.sub(r"&\w+|/\s*$|&end", " ", text, flags=re.M)
    out = {}
    entries = re.split(r"(?:^|[\s,])([A-Za-z_]\w*(?:\([^)]*\))?)\s*=", text)
    for name, value in zip(entries[1::2], entries[2::2]):
        tokens = re.findall(r'"[^"]*"|\'[^\']*\'|[^\s,]+', value)
        vals = []
        for t in tokens:
            if t[0] in "\"'":
                vals.append(t[1:-1].strip())
            elif t.lower() in (".true.", "t"):
                vals.append(True)
            elif t.lower() in (".false.", "f"):
                vals.append(False)
            else:
                vals.append(float(t))
        out[name.replace(" ", "").lower()] = vals
    return out


def isotope_table(shengbte_dir: str) -> dict:
    """ShengBTE's isotope table (``Src/shengbte_data.f90``, entries
    ``isotope_t("In", mass, abundance)``): per element the isotopes'
    masses (amu) and abundances (fractions)."""
    text = open(os.path.join(shengbte_dir, "Src", "shengbte_data.f90")).read()
    table: dict = {}
    for el, mass, abundance in re.findall(
        r'isotope_t\("(\w+)\s*",\s*([\d.eE+-]+)_dp,\s*([\d.eE+-]+)_dp\)', text
    ):
        m, f = table.setdefault(el, ([], []))
        m.append(float(mass))
        f.append(float(abundance) / 100.0)
    if not table:
        raise ValueError(
            f"no isotope table in {shengbte_dir}/Src/shengbte_data.f90"
        )
    return {el: (np.array(m), np.array(f)) for el, (m, f) in table.items()}


class Crystal:
    """The unit cell, masses, isotopes, dielectric data and force constants
    of a ShengBTE (phonopy-format) run, and its dynamical matrix."""

    def __init__(self, shengbte_dir: str, run_dir: str):
        c = read_control(os.path.join(run_dir, "CONTROL"))
        self.natoms = int(c["natoms"][0])
        self.ngrid = tuple(int(x) for x in c["ngrid(:)"])
        self.scell = tuple(int(x) for x in c["scell(:)"])
        lfactor = c.get("lfactor", [1.0])[0]
        self.lattvec = (
            lfactor * np.array([c[f"lattvec(:,{i})"] for i in (1, 2, 3)]).T
        )  # columns, nm
        self.positions = np.array(
            [c[f"positions(:,{i + 1})"] for i in range(self.natoms)]
        ).T  # reduced, (3, natoms)
        self.cartesian = self.lattvec @ self.positions
        self.elements = c["elements"]
        self.types = [int(t) - 1 for t in c["types"]]
        self.volume = abs(np.linalg.det(self.lattvec))
        self.rlattvec = 2.0 * np.pi * np.linalg.inv(self.lattvec).T
        self.nonanalytic = bool(c.get("nonanalytic", [False])[0])
        self.epsilon = np.array([c[f"epsilon(:,{i})"] for i in (1, 2, 3)]).T
        self.born = np.zeros((3, 3, self.natoms))
        for a in range(self.natoms):
            for i in range(3):
                self.born[:, i, a] = c[f"born(:,{i + 1},{a + 1})"]

        # average masses and the isotopes of each atom (ShengBTE's table)
        table = isotope_table(shengbte_dir)
        self.isotopes = []  # per atom: (masses, abundances)
        self.mbar = np.zeros(self.natoms)
        self.g = np.zeros(self.natoms)
        for a in range(self.natoms):
            m, f = table[self.elements[self.types[a]]]
            self.isotopes.append((m, f))
            self.mbar[a] = np.sum(m * f)
            self.g[a] = np.sum(f * (1.0 - m / self.mbar[a]) ** 2)
        self._read_force_constants(
            os.path.join(run_dir, "FORCE_CONSTANTS_2ND")
        )

    def _read_force_constants(self, path: str):
        """FORCE_CONSTANTS_2ND as ShengBTE reads it, reduced by the masses
        and converted to (rad/ps)^2, and the minimum-image lattice vectors
        of each (atom, atom, cell) term (ShengBTE's ``phonon_phonopy``)."""
        with open(path) as f:
            int(f.readline().split()[0])
            tokens = np.array(f.read().split(), dtype=float).reshape(-1, 11)
        s1, s2, s3 = self.scell
        n = self.natoms
        atom1 = tokens[:, 0].astype(int) - 1
        atom2 = tokens[:, 1].astype(int) - 1

        def split(index):  # supercell index -> (ix, iy, iz, atom), x fastest
            ix = index % s1
            iy = (index // s1) % s2
            iz = (index // (s1 * s2)) % s3
            return ix, iy, iz, index // (s1 * s2 * s3)

        ix1, iy1, iz1, a1 = split(atom1)
        ix2, iy2, iz2, a2 = split(atom2)
        keep = (ix1 == 0) & (iy1 == 0) & (iz1 == 0)
        fc = np.zeros((n, 3, s1, s2, s3, n, 3))
        blocks = tokens[keep, 2:].reshape(-1, 3, 3)
        fc[a1[keep], :, ix2[keep], iy2[keep], iz2[keep], a2[keep], :] = blocks
        mm = np.sqrt(np.outer(self.mbar, self.mbar))
        fc *= FC_FACTOR / mm[:, None, None, None, None, :, None]
        self.fc = fc

        # terms (a1, a2, lattice vector n, weight 1/neq, block (i, j))
        images = np.array(
            np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")
        ).reshape(3, -1)
        sc = np.array(self.scell)[:, None]
        self.terms = []
        for p in range(n):
            for q in range(n):
                ns, ws, bl, cell_of = [], [], [], []
                for ix in range(s1):
                    for iy in range(s2):
                        for iz in range(s3):
                            cell = np.array([ix, iy, iz])
                            r = (
                                self.cartesian[:, p]
                                - self.cartesian[:, q]
                                + self.lattvec @ cell
                            )
                            nvec = images * sc + cell[:, None]
                            d = np.linalg.norm(
                                self.lattvec @ (images * sc) + r[:, None],
                                axis=0,
                            )
                            close = np.abs(d - d.min()) <= 1e-5
                            for col in np.flatnonzero(close):
                                ns.append(nvec[:, col])
                                ws.append(1.0 / close.sum())
                                # element (i, j): fc(a2=q, j, cell, a1=p, i)
                                bl.append(fc[q, :, ix, iy, iz, p, :].T)
                self.terms.append(
                    (p, q, np.array(ns), np.array(ws), np.array(bl))
                )

    def dynamical_matrix(self, u: np.ndarray) -> np.ndarray:
        """D at the reduced points u (M, 3), (M, 3n, 3n) in (rad/ps)^2:
        ShengBTE's sum over the minimum images, e^{-i q.R} with its sign,
        plus its non-analytic correction (none exactly at Gamma)."""
        u = np.atleast_2d(u)
        n = self.natoms
        D = np.zeros((len(u), 3 * n, 3 * n), dtype=complex)
        star = np.zeros((len(u), n, n), dtype=complex)
        ncells = np.prod(self.scell)
        for p, q, ns, ws, bl in self.terms:
            ph = np.exp(-2j * np.pi * u @ ns.T) * ws  # (M, T)
            D[:, 3 * p : 3 * p + 3, 3 * q : 3 * q + 3] += np.einsum(
                "mt,tij->mij", ph, bl
            )
            star[:, p, q] = ph.sum(axis=1) / ncells
        if self.nonanalytic:
            D += self._nac(u, star)
        return D

    def _nac(self, u, star):
        n = self.natoms
        k = u @ self.rlattvec.T  # Cartesian, nm^-1
        # the first-BZ image of each point
        images = np.array(
            np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij")
        ).reshape(3, -1)
        cand = k[:, :, None] + (self.rlattvec @ images)[None]
        best = np.argmin(np.linalg.norm(cand, axis=1), axis=1)
        k = cand[np.arange(len(u)), :, best]
        out = np.zeros((len(u), 3 * n, 3 * n), dtype=complex)
        nonzero = np.any(u != 0.0, axis=1) & np.any(k != 0.0, axis=1)
        kz = np.einsum("mc,cia->mia", k, self.born)  # (M, 3, natoms)
        keps = np.einsum("mc,cd,md->m", k, self.epsilon, k)
        mm = np.sqrt(np.outer(self.mbar, self.mbar))
        for p in range(n):
            for q in range(n):
                blk = (
                    NAC_FACTOR
                    * np.einsum("mi,mj->mij", kz[:, :, p], kz[:, :, q])
                    / (mm[p, q] * self.volume)
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    blk = blk / keps[:, None, None]
                blk[~nonzero] = 0.0
                out[:, 3 * p : 3 * p + 3, 3 * q : 3 * q + 3] = (
                    blk * star[:, p, q][:, None, None]
                )
        return out


# --- the grid and the irreducible points --------------------------------


def grid_data(crystal: Crystal):
    """W (n, N1, N2, N3), dW/du (n, N1, N2, N3, 3), U (N1, N2, N3, n, n)
    and U^H dD/du U (N1, N2, N3, 3, n, n) on the Gamma-centred grid."""
    shape = crystal.ngrid
    u = np.stack(
        np.meshgrid(*[np.arange(s) / s for s in shape], indexing="ij"), -1
    ).reshape(-1, 3)
    W, U = np.linalg.eigh(crystal.dynamical_matrix(u))
    dD = np.stack(
        [
            (
                crystal.dynamical_matrix(u + FD_STEP * e)
                - crystal.dynamical_matrix(u - FD_STEP * e)
            )
            / (2 * FD_STEP)
            for e in np.eye(3)
        ],
        1,
    )
    V = np.conj(U.swapaxes(-1, -2))[:, None] @ dD @ U[:, None]
    grad = np.real(np.einsum("maii->mia", V))
    n = W.shape[-1]
    return (
        np.moveaxis(W.reshape(shape + (n,)), -1, 0),
        np.moveaxis(grad.reshape(shape + (n, 3)), -2, 0),
        U.reshape(shape + (n, n)),
        V.reshape(shape + (3, n, n)),
    )


def read_irreducible(run_dir: str, nbands: int):
    """ShengBTE's irreducible q points (reduced), frequencies and isotopic
    rates, (n_q, 3), (n_q, n), (n_q, n)."""
    qp = np.loadtxt(os.path.join(run_dir, "BTE.qpoints"))
    omega = np.loadtxt(os.path.join(run_dir, "BTE.omega"))
    w = np.loadtxt(os.path.join(run_dir, "BTE.w_isotopic"))
    nq = len(qp)
    rates = w[:, 1].reshape(nbands, nq).T  # band-major in the file
    return qp[:, 3:6], omega, rates


def degenerate_average(omega: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Each rate replaced by its mean over the modes of the same q point
    with the same frequency."""
    out = rates.copy()
    tol = 1e-6 * np.abs(omega).max()
    for k in range(len(omega)):
        for b in range(omega.shape[1]):
            same = np.abs(omega[k] - omega[k, b]) < tol
            out[k, b] = rates[k, same].mean()
    return out


# --- the rates ------------------------------------------------------------


def rates_from_greens(crystal: Crystal, omega, e, G_pv, G_delta):
    """Tamura's rates and the exact t-matrix rates of the modes (omega,
    eigenvectors e (3n,)) from the one-cell Green's function at omega^2."""
    tamura, exact = 0.0, 0.0
    for b in range(crystal.natoms):
        s = slice(3 * b, 3 * b + 3)
        eb = e[s]
        tamura += crystal.g[b] * np.real(np.conj(eb) @ G_delta[s, s] @ eb)
        g_bb = G_pv[s, s] - 1j * np.pi * G_delta[s, s]
        masses, abundances = crystal.isotopes[b]
        for m, f in zip(masses, abundances):
            V = -(omega**2) * (m - crystal.mbar[b]) / crystal.mbar[b]
            t = np.linalg.solve(np.eye(3) - V * g_bb, V * np.eye(3))
            exact += f * np.imag(np.conj(eb) @ t @ eb)
    return np.pi * omega**3 * tamura, -exact / omega


LABELS = (
    "ShengBTE (Tamura, Gaussian smearing)",
    "TresSerols, Tamura",
    "TresSerols, exact t matrix",
)


def compute(shengbte_dir: str, run_dir: str):
    """omega (n_q, n) at ShengBTE's irreducible points and the three rates,
    {label: (n_q, n)}, averaged over degenerate modes."""
    t0 = time.perf_counter()
    crystal = Crystal(shengbte_dir, run_dir)
    n = 3 * crystal.natoms
    print(
        f"{' '.join(crystal.elements)}: average masses {crystal.mbar} amu, "
        f"g = {crystal.g}"
    )

    # ShengBTE's irreducible points: the port reproduces its frequencies
    q_irr, omega_sheng, rate_sheng = read_irreducible(run_dir, n)
    W_irr, e_irr = np.linalg.eigh(crystal.dynamical_matrix(q_irr))
    omega_irr = np.sign(W_irr) * np.sqrt(np.abs(W_irr))
    omega_irr[0, :3] = 0.0  # as ShengBTE: acoustic frequencies 0 at Gamma
    dev = np.abs(omega_irr - omega_sheng).max()
    print(f"max |omega - ShengBTE's omega| = {dev:.2e} rad/ps")
    assert dev < 1e-6 * np.abs(omega_sheng).max(), "the port does not match"

    # the one-cell Green's function at every irreducible mode's omega^2
    W, gW, U, V = grid_data(crystal)
    grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    modes = np.argwhere(omega_irr > 0.0)
    energies, inverse = np.unique(
        omega_irr[modes[:, 0], modes[:, 1]] ** 2, return_inverse=True
    )
    m = phonon_greens_matrix(
        grid, energies, (1, 1, 1), gamma_acoustic_radius=GAMMA_RADIUS
    )
    print(m.summary())

    rate_tamura = np.zeros_like(omega_irr)
    rate_exact = np.zeros_like(omega_irr)
    for (k, b), w in zip(modes, inverse):
        rate_tamura[k, b], rate_exact[k, b] = rates_from_greens(
            crystal,
            omega_irr[k, b],
            e_irr[k][:, b],
            m.gamma_pv[w],
            m.gamma_delta[w],
        )
    rates = dict(zip(LABELS, (rate_sheng, rate_tamura, rate_exact)))
    rates = {k: degenerate_average(omega_irr, r) for k, r in rates.items()}
    print(f"total time {time.perf_counter() - t0:.1f} s")
    return omega_irr, rates


def plot(omega_irr, rates):
    keep = omega_irr > 0.0
    x = omega_irr[keep]
    fig, (ax, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(7.0, 7.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    styles = [
        dict(marker="o", s=26, facecolors="none", edgecolors="0.35"),
        dict(marker="x", s=22, color="C0"),
        dict(marker="+", s=34, color="C3"),
    ]
    # rates below 1e-12 of the largest (modes that hardly move the In atoms:
    # As has a single natural isotope) sit on the lower edge
    hi = 3.0 * max(r[keep].max() for r in rates.values())
    lo = 1e-12 * hi
    below_labelled = False
    for (label, r), style in zip(rates.items(), styles):
        y = r[keep]
        ax.scatter(x[y >= lo], y[y >= lo], label=label, **style)
        if (y < lo).any():
            ax.scatter(
                x[y < lo],
                np.full((y < lo).sum(), lo),
                marker="v",
                s=30,
                color="0.35",
                clip_on=False,
                label=None if below_labelled else "below the axis",
            )
            below_labelled = True
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_ylabel(r"isotopic scattering rate $1/\tau$ (ps$^{-1}$)")
    ax.set_title(
        "InAs, ShengBTE Test-VASP force constants, 12×12×12 grid",
        fontsize=10,
    )
    ax.legend(fontsize=9, loc="lower right")
    ref = rates[LABELS[1]][keep]
    r_lo, r_hi = 0.05, 30.0
    ax_ratio.axhline(1.0, color="0.6", lw=0.8)
    for label, style in ((LABELS[0], styles[0]), (LABELS[2], styles[2])):
        y = rates[label][keep] / ref
        inside = (y >= r_lo) & (y <= r_hi)
        ax_ratio.scatter(x[inside], y[inside], **style)
        ax_ratio.scatter(
            x[~inside],
            np.clip(y[~inside], r_lo, r_hi),
            marker="v",
            s=30,
            color="0.35",
            clip_on=False,
        )
    ax_ratio.set_yscale("log")
    ax_ratio.set_ylim(r_lo, r_hi)
    ax_ratio.set_ylabel("ratio to TresSerols, Tamura")
    ax_ratio.set_xlabel(r"$\omega$ (rad/ps)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{_OUTPUT_STEM}.{ext}", dpi=150 if ext == "png" else None)
    print(f"wrote {_OUTPUT_STEM}.png and .pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("shengbte_dir", help="ShengBTE source checkout")
    parser.add_argument(
        "run_dir", help="the Test-VASP case run on a 12x12x12 grid"
    )
    parser.add_argument(
        "--replot",
        action="store_true",
        help=f"redraw from {_OUTPUT_STEM}.npz instead of recomputing",
    )
    args = parser.parse_args()
    cache = f"{_OUTPUT_STEM}.npz"
    if args.replot:
        data = np.load(cache)
        omega = data["omega"]
        rates = {label: data[f"rate{k}"] for k, label in enumerate(LABELS)}
    else:
        omega, rates = compute(args.shengbte_dir, args.run_dir)
        np.savez(
            cache,
            omega=omega,
            **{f"rate{k}": rates[label] for k, label in enumerate(LABELS)},
        )
        print(f"wrote {cache}")
    plot(omega, rates)


if __name__ == "__main__":
    main()
