"""
Projected density of states
===========================

:func:`~tres_serols.phonon_pdos` resolves the DOS by the rows of the
eigenvectors, the Cartesian components of each atom's displacement:
:math:`g_a(\\omega) = 2|\\omega| \\int \\sum_n |U_{an}|^2
\\delta(\\omega^2 - W_n)\\,d^3q`. The rows add up to the total DOS. In
silicon the two atoms are equivalent and the crystal cubic, so all six
rows coincide, to the accuracy of the weights' interpolation between the
nodes; in a compound they show which atoms carry which modes.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import phonopy

from tres_serols import phonon_pdos, phonopy_grid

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

omega = np.linspace(0.0, 1.03 * np.sqrt(grid.values.max()), 120)
pdos = phonon_pdos(grid, omega, gamma_acoustic_radius=2, max_depth=3)

per_atom = pdos.pdos.reshape(2, 3, -1).sum(axis=1)  # (atom, omega)
total = pdos.pdos.sum(axis=0)  # the total DOS
print(
    f"atom 0 vs atom 1: "
    f"{np.abs(per_atom[0] - per_atom[1]).max() / per_atom.max():.2e}"
)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(omega, total, label="total")
ax.plot(omega, per_atom[0], label="atom 0")
ax.plot(omega, per_atom[1], "--", label="atom 1")
ax.set_xlabel("ω (rad/ps)")
ax.set_ylabel("g(ω) (states ps/rad)")
ax.legend()
fig.tight_layout()
plt.show()
