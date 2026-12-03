"""
A two-dimensional band
======================

The same functions take two-dimensional grids: values of shape
(n_bands, Na, Nb) and gradients (n_bands, Na, Nb, 2). The tight-binding
band of the square lattice, :math:`E = -2t(\\cos 2\\pi u_1 + \\cos 2\\pi
u_2)`, has a logarithmic van Hove singularity at the band center, and its
density of states and Green's function are known in closed form,

.. math::

    g(E) = \\frac{K(1 - E^2 / 16t^2)}{2\\pi^2 t}, \\qquad
    \\mathrm{Re}\\,G(E) = \\frac{\\mathrm{sgn}(E)\\,K(E^2/16t^2)}{2\\pi t}
    \\quad (|E| < 4t),

with :math:`K(m)` the complete elliptic integral of parameter :math:`m`.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipk

from tres_serols import BandGrid, band_greens

t, n = 1.0, 24
u = np.arange(n) / n
x, y = np.meshgrid(2 * np.pi * u, 2 * np.pi * u, indexing="ij")
E = -2.0 * t * (np.cos(x) + np.cos(y))
dE = np.stack([4 * np.pi * t * np.sin(x), 4 * np.pi * t * np.sin(y)], axis=-1)
grid = BandGrid(E[None], dE[None])

energies = np.linspace(-3.95 * t, 3.95 * t, 400)
greens = band_greens(grid, energies)
g = -greens.im_g.total / np.pi
g_exact = ellipk(1 - energies**2 / 16) / (2 * np.pi**2 * t)
re_exact = np.sign(energies) * ellipk(energies**2 / 16) / (2 * np.pi * t)

away = np.abs(energies) > 0.2 * t  # off the singularity
print(
    f"g, largest relative error off the singularity: "
    f"{np.abs(g - g_exact)[away].max() / g_exact.max():.1e}"
)
print(
    f"Re G, largest relative error: "
    f"{np.abs(greens.re_g.total - re_exact)[away].max() / np.abs(re_exact).max():.1e}"
)

fig, axes = plt.subplots(2, 1, figsize=(6, 5.5), sharex=True)
axes[0].plot(energies, g, label=f"TresSerols, {n}×{n}")
axes[0].plot(energies, g_exact, "--", label="exact")
axes[0].set_ylabel("g(E) (1 / t)")
axes[0].legend()
axes[1].plot(energies, greens.re_g.total)
axes[1].plot(energies, re_exact, "--")
axes[1].set_ylabel("Re G(E) (1 / t)")
axes[1].set_xlabel("E / t")
fig.tight_layout()
plt.show()
