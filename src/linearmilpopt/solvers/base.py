"""Backend interface, factory and generic row generation."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import replace
from enum import StrEnum
from typing import ClassVar

from linearmilpopt.core.backends import resolve_backend
from linearmilpopt.core.config import BackendName, SolverSettings
from linearmilpopt.core.ir import FloatArray, LinearModel
from linearmilpopt.core.result import Cut, LazyOracle, RawSolution, SolveStatus


class Capability(StrEnum):
    """Optional features a backend may support."""

    DUALS = "duals"
    LAZY_IN_TREE = "lazy_in_tree"
    PROGRESS = "progress"
    WARM_START = "warm_start"
    IIS = "iis"
    USER_CUTS = "user_cuts"
    EXPORT = "export"


class LicenseLimitError(RuntimeError):
    """The model exceeds the size limit of the installed solver licence."""


class SolverBackend(ABC):
    """Translate a :class:`LinearModel`, solve it, and harmonise the result."""

    name: ClassVar[BackendName]
    capabilities: ClassVar[frozenset[Capability]]

    @abstractmethod
    def version(self) -> str:
        """Version string of the underlying solver."""

    @abstractmethod
    def solve(
        self,
        model: LinearModel,
        settings: SolverSettings,
        *,
        lazy: LazyOracle | None = None,
        warm_start: FloatArray | None = None,
        user_cuts: LazyOracle | None = None,
    ) -> RawSolution:
        """Solve the model and collect backend results."""

    def write_model(self, model: LinearModel, path: str) -> None:
        """Export the model in the format indicated by the file extension."""
        raise NotImplementedError(f"{self.name} cannot export models")

    def compute_iis(self, model: LinearModel, settings: SolverSettings) -> list[str]:
        """Names of constraints/bounds in an irreducible infeasible subsystem."""
        raise NotImplementedError(f"{self.name} does not support IIS computation")

    def supports(self, capability: Capability) -> bool:
        """Whether this backend provides ``capability``."""
        return capability in self.capabilities


def solve_by_row_generation(
    solve: Callable[[LinearModel, SolverSettings], RawSolution],
    model: LinearModel,
    settings: SolverSettings,
    oracle: LazyOracle,
    max_rounds: int = 10_000,
) -> RawSolution:
    """Add violated cuts and solve again until separation finishes."""
    t0 = time.perf_counter()
    cuts: list[Cut] = []
    rounds = 0
    violated = False
    while True:
        remaining = max(settings.time_limit - (time.perf_counter() - t0), 1e-3)
        raw = solve(model.with_cuts(cuts), settings.model_copy(update={"time_limit": remaining}))
        if raw.x is None or raw.status is not SolveStatus.OPTIMAL:
            violated = False
            break
        new = list(oracle(raw.x))
        violated = bool(new)
        if not new or rounds >= max_rounds or time.perf_counter() - t0 >= settings.time_limit:
            break
        cuts.extend(new)
        rounds += 1
    extra = {**raw.extra, "lazy_rounds": rounds, "lazy_cuts": len(cuts)}
    if violated:
        return replace(raw, status=SolveStatus.TIME_LIMIT, x=None, objective=None, extra=extra)
    duals = raw.duals[: model.num_constrs] if raw.duals is not None else None
    return replace(raw, duals=duals, extra=extra)


def create_backend(name: BackendName = BackendName.AUTO) -> SolverBackend:
    """Create the requested solver or select an available backend."""
    resolved = resolve_backend(name)
    if resolved is BackendName.GUROBI:
        from linearmilpopt.solvers.gurobi import GurobiBackend

        return GurobiBackend()
    from linearmilpopt.solvers.highs import HighsBackend

    return HighsBackend()
