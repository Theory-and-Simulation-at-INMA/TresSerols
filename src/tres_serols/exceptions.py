"""Exceptions of tres_serols. Errors raised in the C++ core arrive as these
classes too."""

from __future__ import annotations


class TresSerolsError(Exception):
    """Base class of every tres_serols error."""


class InvalidInput(TresSerolsError, ValueError):
    """Inconsistent or invalid input: shapes, grid sizes, non-finite values,
    options."""


class GammaIsolationError(InvalidInput):
    r"""The three acoustic bands are not isolated from the other bands near
    :math:`\Gamma` (a crossing within the nodes the :math:`\Gamma` treatment
    reads, or a too-coarse grid): the :math:`\Gamma` treatment cannot be
    applied."""


class IntegrationError(TresSerolsError, RuntimeError):
    """The integration itself failed."""


# the phonon layer's historical name for shape errors
GridShapeError = InvalidInput
