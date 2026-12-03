r"""
Self-consistency checks: :math:`\re G(W)`, computed directly by
:func:`~tres_serols.band_greens` or :func:`~tres_serols.phonon_greens`,
against the Hilbert-transform relation that any retarded Green's function
satisfies:

.. math::

    \re G(W) = \PV \int dW' \, \frac{g(W')}{W - W'},

which follows from causality alone and involves none of the per-cube
quadrature, so agreement between the two is an independent check of
:math:`\re G(W)`.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def hilbert_transform_re(W_query: np.ndarray, dos: np.ndarray) -> np.ndarray:
    r""":math:`\re G(W)` via the Hilbert transform of a tabulated DOS, the
    principal value by singularity subtraction:

    .. math::

        \PV \int_a^b \frac{g(W')}{W - W'} \, dW'
        = \int_a^b \frac{g(W') - g(W)}{W - W'} \, dW'
        + g(W) \ln \left\lvert \frac{W - a}{b - W} \right\rvert,

    where :math:`a`, :math:`b` are the endpoints of ``W_query``. The first
    term is a regular integral: its removable singularity at :math:`W' = W`
    is handled through :math:`g'(W)`, from a cubic-spline fit to the
    tabulated DOS.

    Parameters
    ----------
    W_query : array_like, shape (n_W,)
        Must be the same grid the DOS was tabulated on.
    dos : array_like, shape (n_W,)
        :math:`g(W)` tabulated on ``W_query`` (e.g. ``result.dos.total`` or
        one row of ``result.dos.per_band``).

    Returns
    -------
    ndarray, shape (n_W,)
        :math:`\re G(W)` on the same grid.

    Notes
    -----
    :math:`O(n_W^2)` -- fine for the few-hundred-point grids this package
    targets, not intended for very large ``W_query`` arrays.
    """
    W_query = np.asarray(W_query, dtype=np.float64)
    dos = np.asarray(dos, dtype=np.float64)
    a, b = W_query[0], W_query[-1]
    dos_spline = CubicSpline(W_query, dos)
    dos_prime = dos_spline(W_query, 1)

    ReG = np.zeros_like(W_query)
    for i, W in enumerate(W_query):
        diff = W - W_query
        with np.errstate(divide="ignore", invalid="ignore"):
            integrand = np.where(
                diff != 0.0, (dos - dos[i]) / diff, -dos_prime[i]
            )
        regular_part = np.trapezoid(integrand, W_query)
        log_part = (
            dos[i] * np.log(abs((W - a) / (b - W))) if a < W < b else 0.0
        )
        ReG[i] = regular_part + log_part
    return ReG
