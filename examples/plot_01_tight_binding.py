"""
Density of states and Fermi level of a tight-binding model
==========================================================

The simplest use of the library: one band given on a grid, its density of
states :math:`g(E)`, the number of states below :math:`E`, :math:`N(E)`,
the Fermi level for a given filling, and the Green's function, with no
external code. The band is the nearest-neighbour tight-binding band of a
simple cubic lattice,

.. math::

    E(\\mathbf u) = -2t \\sum_{i=1}^{3} \\cos(2\\pi u_i),

in reduced coordinates :math:`\\mathbf u` (:math:`\\mathbf k = \\sum_i u_i
\\mathbf b_i`). TresSerols needs the band's values and its gradient with
respect to the reduced coordinates at the nodes of the grid.
"""

import matplotlib.pyplot as plt
import numpy as np

from tres_serols import BandGrid, band_dos, band_greens

t = 1.0  # hopping (energy unit)
n = 16  # nodes per axis

u = np.arange(n) / n
U = np.stack(np.meshgrid(u, u, u, indexing="ij"))  # (3, n, n, n)
E = -2.0 * t * np.cos(2.0 * np.pi * U).sum(axis=0)
dE = 4.0 * np.pi * t * np.sin(2.0 * np.pi * U)  # dE/du_i
grid = BandGrid(E[None], np.moveaxis(dE, 0, -1)[None])

# %%
# The two paths
# -------------
# :func:`~tres_serols.band_dos` gives :math:`N` and :math:`g`;
# :func:`~tres_serols.band_greens` gives :math:`\mathrm{Re}\,G` and
# :math:`\mathrm{Im}\,G = -\pi g`. With the default normalization the band
# holds one state; ``degeneracy=2`` counts both spins.

energies = np.linspace(-6.5 * t, 6.5 * t, 801)
dos = band_dos(grid, energies, degeneracy=2.0)
greens = band_greens(grid, energies, degeneracy=2.0)
print(f"N above the band: {dos.N.total[-1]:.12f} (2 states)")

# %%
# The Fermi level
# ---------------
# For a filling of 0.6 electrons per site, :math:`E_F` solves
# :math:`N(E_F) = 0.6`; :math:`N` is monotonic, so interpolating its
# inverse is enough.

filling = 0.6
E_F = np.interp(filling, dos.N.total, energies)
print(
    f"E_F = {E_F:.4f} t, g(E_F) = {np.interp(E_F, energies, dos.dos.total):.4f}"
)

fig, axes = plt.subplots(3, 1, figsize=(6, 7), sharex=True)
axes[0].plot(energies, dos.dos.total)
axes[0].set_ylabel("g(E) (states / t)")
axes[1].plot(energies, dos.N.total)
axes[1].axhline(filling, color="0.6", lw=0.8)
axes[1].axvline(E_F, color="0.6", lw=0.8)
axes[1].set_ylabel("N(E)")
axes[2].plot(energies, greens.re_g.total)
axes[2].set_ylabel("Re G(E) (1 / t)")
axes[2].set_xlabel("E / t")
fig.tight_layout()
plt.show()
