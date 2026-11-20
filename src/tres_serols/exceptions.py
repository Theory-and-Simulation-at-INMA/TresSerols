"""Exceptions and warnings of tres_serols. Errors raised in the C++ core
arrive as these classes too, and its warnings as
:class:`TresSerolsWarning`."""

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


class TresSerolsWarning(UserWarning):
    """A warning about the input or the result (a model that cannot follow
    a band, a fallback taken, a suspicious gauge): the computation goes on.
    A :class:`UserWarning`, so filters for those catch it too; to turn only
    these into errors: ``warnings.simplefilter("error",
    TresSerolsWarning)``."""


# the phonon layer's historical name for shape errors
GridShapeError = InvalidInput
