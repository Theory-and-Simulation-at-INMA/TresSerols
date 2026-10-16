"""
Shared by the low-dimensional examples: phonopy force constants sampled on a
section of the zone (a layer's plane, a tube's or a crystal's line) as a
TresSerols PhononGrid, with the eigenvectors and velocity matrices.

The dynamical matrix is taken in the gauge periodic in reduced coordinates,
D'(q) = Phi D(q) Phi^H with Phi = diag(exp(2 pi i q . r_alpha)) (phonopy's
D carries the atoms' positions in its phases), so that D'(q + G) = D'(q) and
the eigenvectors at the nodes match across the zone's edges. Along the
section's reduced coordinate u_a (q = q0 + sum_a u_a G_a),

    dD'/du_a = Phi (grad_q D . G_a) Phi^H + 2 pi i [diag(r_alpha . G_a), D'],

with phonopy's Cartesian derivative of D (with respect to q in 1/Angstrom
without 2 pi) and G_a in Cartesian coordinates from section_vectors.
"""

from __future__ import annotations

import os

import numpy as np
from phonopy import Phonopy
from phonopy.file_IO import parse_FORCE_CONSTANTS
from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix
from phonopy.interface.vasp import read_vasp

from tres_serols import PhononGrid, section_vectors, zone_section

#: the force constants of the low-dimensional examples, in the repository
LOWDIM_DATA = os.path.join(os.path.dirname(__file__), "..", "lowdim_data")

#: THz to rad/ps
RAD_PER_PS = 2 * np.pi


def load(poscar: str, force_constants: str, supercell) -> Phonopy:
    """Phonopy on the POSCAR's cell, with FORCE_CONSTANTS for a diagonal
    supercell."""
    ph = Phonopy(
        read_vasp(poscar),
        supercell_matrix=np.diag(supercell),
        primitive_matrix=np.eye(3),
    )
    ph.force_constants = parse_FORCE_CONSTANTS(force_constants)
    return ph


def layer_dos(ph: Phonopy, n: int, f, projected=False):
    """phonopy's tetrahedron DOS of a layer on n x n x 1 (see mesh_dos)."""
    return mesh_dos(ph, [n, n, 1], f, projected)


def mesh_dos(ph: Phonopy, mesh, f, projected=False, chunk=50):
    """phonopy's tetrahedron DOS (states/THz, 3 per atom in all) on a
    Gamma-centred mesh (n x n x 1 for a layer, 1 x 1 x n for a wire), at
    the evenly spaced f (THz); with ``projected``, per atom and
    Cartesian direction (3 n_atoms, n).

    phonopy's tetrahedron weights take about 90 bytes per q-point and
    frequency (32 GB for 600 x 600 and 1000 frequencies), so the
    frequencies go in chunks of ``chunk``."""
    ph.run_mesh(
        list(mesh),
        is_gamma_center=True,
        with_eigenvectors=projected,
        is_mesh_symmetry=not projected,
    )
    f = np.asarray(f, dtype=float)
    pitch = f[1] - f[0]
    parts = []
    for start in range(0, f.size, chunk):
        w = f[start : start + chunk]
        kw = dict(
            freq_min=w[0], freq_max=w[-1] + 0.5 * pitch, freq_pitch=pitch
        )
        if projected:
            ph.run_projected_dos(xyz_projection=True, **kw)
            parts.append(ph.projected_dos.projected_dos[:, : w.size])
        else:
            ph.run_total_dos(**kw)
            parts.append(ph.total_dos.dos[: w.size])
    return np.concatenate(parts, axis=-1)


def channels_N(result, bands):
    """The count N of a run's ``bands`` (all of them, whichever channels
    hold them: a band alone, the acoustic bands' joint model at Gamma)."""
    return sum(
        result.N.per_channel[c]
        for c, ch in enumerate(result.channels)
        if set(ch) <= set(bands)
    )


def layer_ray_N(ph: Phonopy, f, band=0, n_theta=256, r_max=0.4):
    """A layer's band N(f) near Gamma, exactly: along each direction (in
    reduced coordinates, where the zone has area 1) the radius where the
    band reaches f (THz), by bisection; N = int r^2 / 2 dtheta. For a
    band that grows monotonically away from Gamma within r_max."""
    dm = ph.dynamical_matrix
    factor = ph.unit_conversion_factor

    def freq(u):
        dm.run([u[0], u[1], 0.0])
        w = np.linalg.eigvalsh(dm.dynamical_matrix)[band]
        return np.sign(w) * np.sqrt(abs(w)) * factor

    out = np.zeros(len(f))
    for t in 2 * np.pi * (np.arange(n_theta) + 0.5) / n_theta:
        d = np.array([np.cos(t), np.sin(t)])
        for i, w in enumerate(f):
            lo, hi = 0.0, r_max
            for _ in range(48):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if freq(m * d) < w else (lo, m)
            out[i] += 0.5 * lo**2
    return out * 2 * np.pi / n_theta


class Section:
    """A section of the zone of ``ph``: nodes q0 + sum_a (i_a / n_a) G_a
    (reduced, integer G (d, 3)). W in ``unit`` squared: "THz" or "rad/ps"."""

    def __init__(self, ph: Phonopy, q0, G, unit: str = "THz"):
        self.ph = ph
        self.q0 = np.asarray(q0, dtype=float)
        self.G = np.atleast_2d(np.asarray(G, dtype=int))
        scale = ph.unit_conversion_factor**2
        if unit == "rad/ps":
            scale *= RAD_PER_PS**2
        self.scale = scale
        cell = ph.primitive.cell
        self.b = section_vectors(self.G, np.linalg.inv(cell).T)  # (d, 3)
        self.r = ph.primitive.scaled_positions  # (n_atoms, 3)
        self.ddm = DerivativeOfDynamicalMatrix(ph.dynamical_matrix)

    def at(self, q):
        """W (n,), U (n, n) and U^H (dD'/du_a) U (d, n, n) at reduced q."""
        dm = self.ph.dynamical_matrix
        dm.run(q)
        D = dm.dynamical_matrix * self.scale
        phase = np.repeat(np.exp(2j * np.pi * self.r @ q), 3)
        Dp = phase[:, None] * D * phase.conj()[None, :]
        Dp = 0.5 * (Dp + Dp.conj().T)
        W, U = np.linalg.eigh(Dp)
        self.ddm.run(q)
        dD = self.ddm.d_dynamical_matrix * self.scale  # (3, n, n)
        V = []
        for a in range(len(self.G)):
            d = np.einsum("c,cij->ij", self.b[a], dD)
            d = phase[:, None] * d * phase.conj()[None, :]
            rg = np.repeat(self.r @ self.G[a], 3)
            d = d + 2j * np.pi * (rg[:, None] * Dp - Dp * rg[None, :])
            V.append(U.conj().T @ d @ U)
        return W, U, np.array(V)

    def grid(self, shape, offset=0.0) -> PhononGrid:
        """The PhononGrid on the section's nodes (shape: d sizes)."""
        shape = tuple(int(s) for s in np.atleast_1d(shape))
        nodes = zone_section(self.q0, self.G, shape).reshape(-1, 3)
        out = [self.at(q) for q in nodes]
        n = out[0][0].size
        W = np.array([o[0] for o in out]).T.reshape((n,) + shape)
        U = np.array([o[1] for o in out]).reshape(shape + (n, n))
        V = np.array([o[2] for o in out])  # (nodes, d, n, n)
        dW = np.real(np.einsum("kaii->ika", V)).reshape((n,) + shape + (-1,))
        if len(shape) == 1:
            return PhononGrid(
                W,
                dW[..., 0],
                eigenvectors=U,
                velocity_matrices=V[:, 0].reshape(shape + (n, n)),
                offset=offset,
            )
        return PhononGrid(
            W,
            dW,
            eigenvectors=U,
            velocity_matrices=V.reshape(shape + (len(shape), n, n)),
            offset=offset,
        )
