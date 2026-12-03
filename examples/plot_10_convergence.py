"""
Checking convergence
====================

A result is only as good as the grid it comes from. Three checks, on the
tight-binding band of the first example: the sum rule (:math:`N` above the
band is exact with any grid), the agreement of :math:`g` with a finer grid,
which shows how fast it converges, and ``max_depth``, the subdivision depth
of the cubes next to critical points, which matters only there.
"""

import matplotlib.pyplot as plt
import numpy as np

from tres_serols import BandGrid, band_dos


def tight_binding(n, t=1.0):
    u = np.arange(n) / n
    U = np.stack(np.meshgrid(u, u, u, indexing="ij"))
    E = -2.0 * t * np.cos(2.0 * np.pi * U).sum(axis=0)
    dE = 4.0 * np.pi * t * np.sin(2.0 * np.pi * U)
    return BandGrid(E[None], np.moveaxis(dE, 0, -1)[None])


energies = np.linspace(-6.2, 6.2, 300)  # beyond the band, |E| <= 6t
reference = band_dos(tight_binding(48), energies).dos.total

fig, ax = plt.subplots(figsize=(6, 3.5))
for n in (6, 8, 12, 16, 24):
    d = band_dos(tight_binding(n), energies)
    err = np.abs(d.dos.total - reference).max() / reference.max()
    print(
        f"n = {n:2d}: N above the band {d.N.total[-1]:.12f}, "
        f"g within {err:.1e} of n = 48"
    )
    ax.plot(energies, d.dos.total - reference, lw=1, label=f"{n}³")
ax.set_xlabel("E / t")
ax.set_ylabel("g − g(48³)")
ax.legend(ncol=2)
fig.tight_layout()

# %%
# ``max_depth`` (default 6): deeper subdivision only changes the cubes
# where no axis can be certified monotonic, next to the band's critical
# points.

for depth in (2, 4, 6):
    g = band_dos(tight_binding(16), energies, max_depth=depth).dos.total
    print(
        f"max_depth = {depth}: "
        f"g within {np.abs(g - reference).max() / reference.max():.1e}"
    )
plt.show()
