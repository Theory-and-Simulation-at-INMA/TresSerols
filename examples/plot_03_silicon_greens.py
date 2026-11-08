"""
The phonon Green's function of silicon
======================================

:func:`~tres_serols.phonon_greens` gives :math:`G(W) = \\mathrm{Re}\\,G +
i\\,\\mathrm{Im}\\,G` of the phonon bands in :math:`W = \\omega^2`, with
:math:`\\mathrm{Im}\\,G = -\\pi g_W` and :math:`\\mathrm{Re}\\,G` computed
directly, not as the Hilbert transform of :math:`g`. The Hilbert transform
(:func:`~tres_serols.hilbert_transform_re`) is still a useful check of a
calculation, here on the same grid.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import phonopy

from tres_serols import hilbert_transform_re, phonon_greens, phonopy_grid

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

W = np.linspace(0.0, 1.05 * grid.values.max(), 300)
greens = phonon_greens(grid, W, gamma_acoustic_radius=2, max_depth=3)
g_W = -greens.im_g.total / np.pi

# %%
# The check: the Hilbert transform of :math:`g_W`, by the trapezoidal rule
# on the same energies. It follows the direct :math:`\mathrm{Re}\,G`
# wherever :math:`g_W` is smooth on the scale of that grid, and smears the
# van Hove points, whose kinks the discrete transform cannot resolve.

re_ht = hilbert_transform_re(W, g_W)

fig, axes = plt.subplots(2, 1, figsize=(6, 5.5), sharex=True)
axes[0].plot(W, g_W)
axes[0].set_ylabel("g(W) ((ps/rad)²)")
axes[1].plot(W, greens.re_g.total, label="Re G, TresSerols")
axes[1].plot(W, re_ht, "--", label="Hilbert transform of g")
axes[1].axhline(0.0, color="0.7", lw=0.6)
axes[1].set_ylabel("Re G(W) ((ps/rad)²)")
axes[1].set_xlabel("W = ω² ((rad/ps)²)")
axes[1].legend()
fig.tight_layout()
plt.show()
