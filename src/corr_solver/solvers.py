"""Reusable cutting-plane solver cores for the correlation oracles.

A *core* drives the ``ellalgo`` cutting-plane loop for one oracle and returns
``(coefficients, num_iters, feasible)``, matching the ``corr_core`` argument of
:func:`~corr_solver.basis.fit`.

The least-squares family augments the coefficient vector with a trailing
objective variable (``x[-1]``); the maximum-likelihood family does not. That
difference is encapsulated by the :class:`Layout` strategies, so the cores no
longer guess dimensions or hardcode the initial ellipsoid values.
"""

from dataclasses import dataclass
from typing import Any, Optional, Protocol, Tuple, Union

import numpy as np
from ellalgo.cutting_plane import BSearchAdaptor, bsearch, cutting_plane_optim
from ellalgo.ell import Ell
from ellalgo.ell_config import Options

from .types import Arr, CoreResult


@dataclass(frozen=True)
class SolverConfig:
    """Numeric constants for the cutting-plane and bisection cores.

    The initial radii are deliberately close to the coefficient scale: an
    ellipsoid much larger than the solution wastes iterations (the method needs
    ``O(n^2 log(R/r))``), while one that is too small makes the subproblem
    infeasible. The MLE radius is shared by :func:`cccp_mle`, whose outer loop
    starts from the LSQ solution rather than the origin.

    :param mle_r0: initial MLE / CCP ellipsoid scale
    :param lsq_bs_r0: initial ellipsoid scale for the bisection feasibility core
    :param lsq_aug_r0: initial ellipsoid scale for the augmented LSQ core
    :param lsq_frob_scale: multiplier on ``||Y||_F^2`` for the augmented bound
    :param tolerance: convergence tolerance forwarded to the ellalgo solvers
    :param max_iters: iteration cap forwarded to the ellalgo solvers
    """

    mle_r0: float = 4.0
    lsq_bs_r0: float = 16.0
    lsq_aug_r0: float = 16.0
    lsq_frob_scale: float = 1.0
    tolerance: float = 1e-12
    max_iters: int = 2000

    def options(self) -> Options:
        """Return the ellalgo :class:`~ellalgo.ell_config.Options` for this config.

        Assign the fields instead of passing constructor kwargs: released
        ``ellalgo`` defines :class:`Options` with class-level defaults and no
        ``__init__``, which works with both that and the dev dataclass.

        Examples:
            >>> config = SolverConfig(max_iters=7, tolerance=1e-3)
            >>> options = config.options()
            >>> options.max_iters, options.tolerance
            (7, 0.001)
        """
        options = Options()
        options.max_iters = self.max_iters
        options.tolerance = self.tolerance
        return options


class Layout(Protocol):
    """Strategy describing the solver's variable vector."""

    config: SolverConfig

    def initial(self, Y: Arr, n: int) -> Tuple[Union[float, Arr], Arr]:
        """Return the initial ellipsoid value and point."""
        ...

    def extract(self, x: Arr) -> Arr:
        """Return the coefficients from the solver's variable vector."""
        ...


class MleLayout:
    """Plain coefficient vector of length ``n`` (maximum-likelihood).

    Examples:
        >>> layout = MleLayout()
        >>> value, point = layout.initial(np.eye(2), 3)
        >>> value, point.tolist()
        (4.0, [1.0, 0.0, 0.0])
        >>> layout.extract(point).tolist()
        [1.0, 0.0, 0.0]
    """

    def __init__(self, config: SolverConfig = SolverConfig()) -> None:
        self.config = config

    def initial(self, Y: Arr, n: int) -> Tuple[Union[float, Arr], Arr]:
        """Return a scalar ellipsoid value and a plain coefficient vector."""
        x = np.zeros(n)
        x[0] = 1.0
        return self.config.mle_r0, x

    def extract(self, x: Arr) -> Arr:
        """Return the coefficients unchanged."""
        return x


class LSQBsearchLayout:
    """Plain coefficient vector of length ``n`` (least-squares feasibility).

    Examples:
        >>> layout = LSQBsearchLayout()
        >>> value, point = layout.initial(np.eye(2), 2)
        >>> value, point.tolist()
        (16.0, [1.0, 0.0])
    """

    def __init__(self, config: SolverConfig = SolverConfig()) -> None:
        self.config = config

    def initial(self, Y: Arr, n: int) -> Tuple[Union[float, Arr], Arr]:
        """Return a scalar ellipsoid value and a plain coefficient vector."""
        x = np.zeros(n)
        x[0] = 1.0
        return self.config.lsq_bs_r0, x

    def extract(self, x: Arr) -> Arr:
        """Return the coefficients unchanged."""
        return x


class LSQAugmentedLayout:
    """Augmented ``(coeffs..., t)`` of length ``n + 1`` (least-squares optimization).

    Examples:
        >>> layout = LSQAugmentedLayout()
        >>> value, point = layout.initial(np.eye(2), 2)
        >>> len(value), len(point), float(point[0]), bool(np.isclose(point[-1], 1.0))
        (3, 3, 1.0, True)
        >>> layout.extract(np.array([1.0, 2.0, 3.0])).tolist()
        [1.0, 2.0]
    """

    def __init__(self, config: SolverConfig = SolverConfig()) -> None:
        self.config = config

    def initial(self, Y: Arr, n: int) -> Tuple[Union[float, Arr], Arr]:
        """Return a per-variable ellipsoid value and an augmented point."""
        normY = np.linalg.norm(Y, "fro")
        normY2 = self.config.lsq_frob_scale * normY * normY
        val = self.config.lsq_aug_r0 * np.ones(n + 1)
        val[-1] = normY2 * normY2
        x = np.zeros(n + 1)
        x[0] = 1.0
        x[-1] = normY2 / 2
        return val, x

    def extract(self, x: Arr) -> Arr:
        """Drop the trailing objective variable."""
        return x[:-1]


def cutting_plane_core(Y: Arr, n: int, omega: Any, layout: Layout) -> CoreResult:
    """Run ``cutting_plane_optim`` with the given layout.

    :return: a :class:`~corr_solver.types.CoreResult`

    Examples:
        >>> class Oracle:
        ...     def assess_optim(self, xc, t):
        ...         return (np.ones_like(xc), 0.0), float(xc @ xc)
        >>> result = cutting_plane_core(
        ...     np.eye(2), 2, Oracle(), MleLayout(SolverConfig(max_iters=3))
        ... )
        >>> len(result.coeffs)
        2
    """
    val, x = layout.initial(Y, n)
    xbest, _, num_iters = cutting_plane_optim(
        omega, Ell(val, x), float("inf"), layout.config.options()
    )
    if xbest is None:
        return CoreResult(None, num_iters, False)
    return CoreResult(layout.extract(xbest), num_iters, True)


def bsearch_core(Y: Arr, n: int, Q: Any, layout: Layout) -> CoreResult:
    """Run bisection on the objective with the given layout.

    :return: a :class:`~corr_solver.types.CoreResult`

    Examples:
        >>> class Feas:
        ...     def update(self, t): pass
        ...     def assess_feas(self, x): return None
        >>> result = bsearch_core(
        ...     np.eye(2), 2, Feas(), LSQBsearchLayout(SolverConfig(max_iters=20))
        ... )
        >>> len(result.coeffs)
        2
    """
    val, x = layout.initial(Y, n)
    options = layout.config.options()
    omega = BSearchAdaptor(Q, Ell(val, x), options)
    upper = np.linalg.norm(Y, "fro") ** 2
    t, num_iters = bsearch(omega, (0.0, upper), options)
    return CoreResult(layout.extract(omega.x_best), num_iters, t != upper)


def lsq_corr_core(
    Y: Arr, n: int, Q: Any, config: Optional[SolverConfig] = None
) -> CoreResult:
    """Least-squares core: bisection on the objective value.

    :param Y: biased sample covariance matrix
    :param n: number of coefficients
    :param Q: feasibility oracle
    :param config: solver constants; defaults to :class:`SolverConfig`
    :return: a :class:`~corr_solver.types.CoreResult`

    Examples:
        >>> class Feas:
        ...     def update(self, t): pass
        ...     def assess_feas(self, x): return None
        >>> result = lsq_corr_core(
        ...     np.eye(2), 2, Feas(), SolverConfig(max_iters=20)
        ... )
        >>> len(result.coeffs)
        2
    """
    return bsearch_core(Y, n, Q, LSQBsearchLayout(config or SolverConfig()))


def lsq_corr_core2(
    Y: Arr, n: int, omega: Any, config: Optional[SolverConfig] = None
) -> CoreResult:
    """Least-squares core: augmented ``(x, t)`` cutting-plane optimization.

    :param Y: biased sample covariance matrix
    :param n: number of coefficients
    :param omega: optimization oracle
    :param config: solver constants; defaults to :class:`SolverConfig`
    :return: a :class:`~corr_solver.types.CoreResult`

    Examples:
        >>> class Oracle:
        ...     def assess_optim(self, xc, t):
        ...         return (np.ones_like(xc), 0.0), float(xc @ xc)
        >>> result = lsq_corr_core2(
        ...     np.eye(2), 2, Oracle(), SolverConfig(max_iters=3)
        ... )
        >>> len(result.coeffs)
        2
    """
    res = cutting_plane_core(Y, n, omega, LSQAugmentedLayout(config or SolverConfig()))
    if res.coeffs is None:
        return CoreResult(np.zeros(n), res.num_iters, False)
    return res


def mle_corr_core(
    Y: Arr, n: int, omega: Any, config: Optional[SolverConfig] = None
) -> CoreResult:
    """Maximum-likelihood core.

    :param Y: biased sample covariance matrix (unused; kept for the core signature)
    :param n: number of coefficients
    :param omega: optimization oracle
    :param config: solver constants; defaults to :class:`SolverConfig`
    :return: a :class:`~corr_solver.types.CoreResult`

    Examples:
        >>> class Oracle:
        ...     def assess_optim(self, xc, t):
        ...         return (np.ones_like(xc), 0.0), float(xc @ xc)
        >>> result = mle_corr_core(
        ...     np.eye(2), 2, Oracle(), SolverConfig(max_iters=3)
        ... )
        >>> len(result.coeffs)
        2
    """
    return cutting_plane_core(Y, n, omega, MleLayout(config or SolverConfig()))
