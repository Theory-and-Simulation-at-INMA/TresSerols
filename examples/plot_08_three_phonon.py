"""
Three-phonon phase space
========================

The rate of a three-phonon process involves, for an incoming phonon
:math:`\\lambda = (\\mathbf q, j)`, an integral over :math:`\\mathbf q'` of
:math:`\\delta(\\omega_\\lambda \\pm \\omega_{\\mathbf q' k} -
\\omega_{\\mathbf q'' l})`, :math:`\\mathbf q'' = \\mathbf q \\pm \\mathbf q'`.
:func:`~tres_serols.three_phonon_weights` gives its weights at the grid's
nodes for every pair of bands :math:`(k, l)`, as
:func:`~tres_serols.band_delta_weights` does for one band: contracted with
the squared anharmonic matrix elements they give the rates, and summed
they give the phase space available to the phonon. With
:class:`~tres_serols.ThreePhononIntegrator` the grid is prepared once for
many incoming phonons.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import phonopy

from tres_serols import ThreePhononIntegrator, phonopy_grid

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
n = 12
grid = phonopy_grid(ph, n)
integrator = ThreePhononIntegrator(grid, max_depth=3)

# %%
# The phase space of each phonon at the node q = (3, 0, 0) (a point along
# Γ-X), absorption (+1) and emission (-1), as a function of the frequency
# the incoming phonon is given; the bands' own frequencies at that node are
# marked.

q = (3, 0, 0)
omega = np.linspace(0.5, 1.02 * np.sqrt(grid.values.max()), 120)
P = {}
for sign in (1, -1):
    w = integrator.weights(q, sign, omega)
    # entries start[i]:start[i + 1] belong to frequency i
    P[sign] = np.array(
        [w.value[a:b].sum() for a, b in zip(w.start[:-1], w.start[1:])]
    )
omega_q = np.sqrt(np.maximum(grid.values[:, 3, 0, 0], 0.0))
print("frequencies at q (rad/ps):", np.round(omega_q, 2))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(omega, P[1], label="absorption")
ax.plot(omega, P[-1], label="emission")
for w_q in omega_q:
    ax.axvline(w_q, color="0.75", lw=0.6)
ax.set_xlabel("ω of the incoming phonon (rad/ps)")
ax.set_ylabel("phase space (ps/rad)")
ax.legend()
fig.tight_layout()
plt.show()
