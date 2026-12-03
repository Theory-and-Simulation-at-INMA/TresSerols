"""
Delta-function weights for your own quantities
==============================================

Many quantities are integrals of something known at the nodes over the
surface :math:`E_n(\\mathbf u) = E`: a velocity squared, a matrix element,
an occupation. :func:`~tres_serols.band_delta_weights` returns, per energy,
the nonnegative weights :math:`w_{nm}(E)` of the grid's nodes such that

.. math::

    \\int f_n(\\mathbf u)\\,\\delta(E - E_n(\\mathbf u))\\,d^3u =
    \\sum_m w_{nm}(E)\\,f_n(\\mathbf u_m)

for any :math:`f_n` interpolated trilinearly from its node values: a delta
function's quadrature with no smearing, to contract with your own data
(:math:`\\mathbf u` the reduced coordinates, in which the zone has volume
1).
Here, on the tight-binding band of the first example, :math:`f = 1` gives
the DOS and :math:`f = |\\partial E/\\partial u_1|^2` a velocity-weighted
DOS, which :func:`~tres_serols.band_velocity_dos` also gives, with the
velocity from each band's patch instead of interpolated between nodes.
"""

import matplotlib.pyplot as plt
import numpy as np

from tres_serols import (
    BandGrid,
    band_delta_weights,
    band_dos,
    band_velocity_dos,
)

t, n = 1.0, 16
u = np.arange(n) / n
U = np.stack(np.meshgrid(u, u, u, indexing="ij"))
E = -2.0 * t * np.cos(2.0 * np.pi * U).sum(axis=0)
dE = 4.0 * np.pi * t * np.sin(2.0 * np.pi * U)
grid = BandGrid(E[None], np.moveaxis(dE, 0, -1)[None])

energies = np.linspace(-5.9, 5.9, 200)
weights = band_delta_weights(grid, energies).dense(
    1, grid.shape
)  # (n_E, 1, n, n, n)

# f = 1: the DOS
g_weights = weights.sum(axis=(1, 2, 3, 4))
g = band_dos(grid, energies).dos.total
print(f"sum of the weights vs band_dos: {np.abs(g_weights - g).max():.1e}")

# f = (dE/du_1)^2 at the nodes, contracted
xx_weights = (weights[:, 0] * dE[0] ** 2).sum(axis=(1, 2, 3))
xx_patch = band_velocity_dos(grid, energies).tensor[0, 0, 0]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(energies, xx_patch, label="band_velocity_dos (patch gradient)")
ax.plot(energies, xx_weights, "--", label="weights · (∂E/∂u₁)² at the nodes")
ax.set_xlabel("E / t")
ax.set_ylabel("∫ (∂E/∂u₁)² δ(E − Eₖ) d³u")
ax.legend()
fig.tight_layout()
plt.show()
