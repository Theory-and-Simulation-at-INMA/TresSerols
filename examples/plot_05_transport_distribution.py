"""
Phonon transport distribution
=============================

The velocity-weighted DOS, :math:`M_{ab}(\\omega) = \\sum_\\lambda \\int
v_{\\lambda a} v_{\\lambda b}\\,\\delta(\\omega - \\omega_\\lambda)\\,d^3u`
(:math:`\\mathbf u` the reduced coordinates, in which the zone has volume
1), is what transport needs: with a mode's heat capacity
:math:`C(\\omega)` and lifetime :math:`\\tau(\\omega)`, the thermal
conductivity in the relaxation-time approximation is
:math:`\\kappa_{ab} = \\frac{1}{V}\\int C\\,\\tau\\,M_{ab}\\,d\\omega`,
:math:`V` the volume of the cell. With :math:`\\omega` in rad/ps and
:math:`\\mathbf k = 2\\pi\\mathbf q` in rad/Å, the group velocity
:math:`\\mathbf v = \\nabla_{\\mathbf k}\\omega` is in Å/ps and :math:`M`
in Å²/(ps·rad). :func:`~tres_serols.phonon_velocity_dos`
takes each velocity from the local model of the band (or block) at the
delta function's own quadrature points; with ``lattice`` it converts the
tensor to Cartesian :math:`\\nabla_{\\mathbf k}\\omega`.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import phonopy

from tres_serols import phonon_velocity_dos, phonopy_grid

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

omega = np.linspace(0.2, 1.03 * np.sqrt(grid.values.max()), 160)
lattice = ph.primitive.cell  # direct lattice vectors as rows (Å)
v = phonon_velocity_dos(
    grid, omega, lattice=lattice, gamma_acoustic_radius=2, max_depth=3
)
M = v.total  # (3, 3, n_omega), Cartesian, Å²/(ps·rad)

# %%
# Silicon is cubic: :math:`M` is a multiple of the identity, which the
# result reproduces to the accuracy of the grid.

xi = np.trace(M) / 3.0
off = max(abs(M[a, b]).max() for a in range(3) for b in range(3) if a != b)
diag = max(abs(M[a, a] - xi).max() for a in range(3))
print(f"off-diagonal / max: {off / xi.max():.1e}")
print(f"diagonal spread / max: {diag / xi.max():.1e}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(omega, xi)
ax.set_xlabel("ω (rad/ps)")
ax.set_ylabel("Tr M / 3 (Å²/(ps·rad))")
fig.tight_layout()
plt.show()
