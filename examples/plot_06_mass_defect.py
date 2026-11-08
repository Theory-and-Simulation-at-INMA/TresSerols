"""
A mass defect: resonance from the Green's matrix
================================================

:func:`~tres_serols.phonon_greens_matrix` gives the Green's matrix
:math:`G = (W - D)^{-1} = \\Gamma^{PV} - i\\pi\\Gamma^\\delta` between the
modes of a supercell (here a single cell: the 3x3 blocks of the two atoms),
from which defects follow without a supercell calculation. A substitutional
atom of mass :math:`m'` on site 0 of a crystal of mass :math:`m` perturbs
the mass-weighted dynamical matrix by :math:`V = \\varepsilon W\\,\\mathbb
1_3` on that site, :math:`\\varepsilon = 1 - m'/m`; the local density of
states on the defect is

.. math::

    g_0(W) = -\\frac{1}{\\pi} \\mathrm{Im}\\,\\mathrm{Tr}
    \\left[(1 - G_{00} V)^{-1} G_{00}\\right].

With mass-weighted displacements its weight is :math:`3m/m'`, not 3. A
heavy impurity (germanium in silicon, :math:`\\varepsilon \\approx -1.59`)
pulls weight down to a resonance in the acoustic range.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import phonopy

from tres_serols import phonon_greens_matrix, phonopy_grid

# phonopy's silicon example, in data/ (run from examples/ or the root)
data = os.path.join("..", "data", "silicon")
if not os.path.isdir(data):
    data = os.path.join("data", "silicon")
ph = phonopy.load(
    unitcell_filename=os.path.join(data, "POSCAR-unitcell"),
    supercell_matrix=[2, 2, 2],
    primitive_matrix="auto",
    force_sets_filename=os.path.join(data, "FORCE_SETS"),
    log_level=0,
)
grid = phonopy_grid(ph, 12)

W = np.linspace(1.0, 1.05 * grid.values.max(), 90)
gm = phonon_greens_matrix(
    grid, W, (1, 1, 1), gamma_acoustic_radius=2, max_depth=3
)
G00 = (gm.pv - 1j * np.pi * gm.delta)[:, :3, :3]  # site 0, (n_W, 3, 3)

host = -np.trace(G00, axis1=1, axis2=2).imag / np.pi
eps = 1.0 - 72.63 / 28.086  # Ge on a Si site
V = eps * W[:, None, None] * np.eye(3)
G_imp = np.linalg.solve(np.eye(3) - G00 @ V, G00)
defect = -np.trace(G_imp, axis1=1, axis2=2).imag / np.pi

print(f"weight of the host site:   {np.trapezoid(host, W):.4f} (3)")
print(
    f"weight of the defect site: {np.trapezoid(defect, W):.4f} "
    f"(3 m / m' = {3 * 28.086 / 72.63:.4f})"
)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(W, host, label="Si site")
ax.plot(W, defect, label="Ge on a Si site")
ax.set_xlabel("W = ω² ((rad/ps)²)")
ax.set_ylabel("local DOS ((ps/rad)²)")
ax.legend()
fig.tight_layout()
plt.show()
