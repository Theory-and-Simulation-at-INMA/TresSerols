"""
Phonon density of states of silicon from phonopy
================================================

Phonons from phonopy's silicon example (force constants of a 2 x 2 x 2
supercell), sampled on a 12 x 12 x 12 grid by
:func:`~tres_serols.phonopy_grid`, which returns a
:class:`~tres_serols.PhononGrid`: :math:`W = \\omega^2` in
(rad/ps)\\ :sup:`2`, its gradients, and the eigenvectors and velocity
matrices that the joint treatments need. :func:`~tres_serols.phonon_dos`
integrates the bands with the touching pairs (the TA bands along
:math:`\\Delta`, for instance) detected and treated jointly, and, with
``gamma_acoustic_radius``, the acoustic bands around :math:`\\Gamma`
through a model of their 3x3 block, which gets the Debye law right.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import phonopy

from tres_serols import phonon_dos, phonopy_grid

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
print(f"bands, nodes: {grid.values.shape}")

# %%
# The DOS path
# ------------
# In :math:`\omega` (rad/ps): :math:`g(\omega)` and :math:`N(\omega)`, per
# channel (a band, or a jointly treated block) and in total. The result's
# summary says which treatments were applied where.

omega = np.linspace(0.0, 1.03 * np.sqrt(grid.values.max()), 240)
dos = phonon_dos(grid, omega, gamma_acoustic_radius=2, max_depth=3)
print(dos.summary())
print(f"modes below the top of the spectrum: {dos.N.total[-1]:.6f} (6)")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(omega, dos.dos.total)
ax.set_xlabel("ω (rad/ps)")
ax.set_ylabel("g(ω) (states ps/rad)")
fig.tight_layout()

# %%
# The Debye law at low frequency
# ------------------------------
# Below the first van Hove point :math:`g \propto \omega^2`; the acoustic
# model at :math:`\Gamma` reproduces it down to the lowest frequencies,
# where a tricubic patch per band cannot.

low = np.geomspace(0.05, 5.0, 20)
g_low = phonon_dos(grid, low, gamma_acoustic_radius=2, max_depth=3).dos.total
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.loglog(low, g_low, "o", ms=3, label="TresSerols")
ax.loglog(low, g_low[0] * (low / low[0]) ** 2, "--", label="∝ ω²")
ax.set_xlabel("ω (rad/ps)")
ax.set_ylabel("g(ω)")
ax.legend()
fig.tight_layout()
plt.show()
