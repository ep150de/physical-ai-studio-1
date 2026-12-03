# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pluggable Reinforcement Learning engine contract and entry-point registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path
    from threading import Event

    from .spec import RLExportArtifacts, RLMetrics, RLTaskSpec

RL_ENGINE_ENTRYPOINT_GROUP = "physicalai.rl_engines"


class RLEngine(ABC):
    """Framework-neutral interface for an RL training backend (e.g. duckvec + XPU PPO).

    Engines are discovered via the ``physicalai.rl_engines`` entry-point group so
    each simulator/RL stack can live in its own plugin package without coupling
    ``physicalai-train`` to simulator-specific dependencies.
    """

    name: str
    supported_tasks: tuple[str, ...] = ()

    @abstractmethod
    def run(
        self,
        spec: RLTaskSpec,
        *,
        on_metrics: Callable[[RLMetrics], None] | None = None,
        cancel_event: Event | Any | None = None,
    ) -> RLExportArtifacts:
        """Execute an RL training run and export robot-ready policy artifacts."""

    def evaluate(self, onnx_path: Path, spec: RLTaskSpec) -> dict[str, Any]:
        """Optional deterministic sim-to-sim evaluation of an exported ONNX policy."""
        msg = f"RL engine '{self.name}' does not implement evaluate()"
        raise NotImplementedError(msg)


def list_rl_engines() -> dict[str, type[RLEngine]]:
    """Discover all installed RL engine classes via entry points."""
    engines: dict[str, type[RLEngine]] = {}
    for ep in entry_points(group=RL_ENGINE_ENTRYPOINT_GROUP):
        loaded = ep.load()
        engines[ep.name] = loaded
    return engines


def get_rl_engine(name: str) -> RLEngine:
    """Instantiate a registered RL engine by entry-point name."""
    engines = list_rl_engines()
    if name not in engines:
        available = ", ".join(sorted(engines)) or "<none>"
        msg = f"Unknown RL engine {name!r}. Installed engines: {available}"
        raise KeyError(msg)
    cls = engines[name]
    return cls()
