# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Data contracts for Reinforcement Learning training and export in Physical AI Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RLTaskSpec:
    """Declarative specification for a headless vectorized RL training run."""

    task: str = "velocity_rough_backlash"
    robot_type: str = "MicroDuck_Biped"
    num_envs: int = 2048
    max_iterations: int = 1500
    save_every: int = 250
    device: str = "auto"  # "auto" | "xpu" | "cpu"
    num_threads: int | None = None
    seed: int = 0
    domain_randomization: bool = True
    curriculum: bool = True
    metal_gears: bool = True
    mirror_loss_coeff: float = 0.5
    resume_checkpoint: Path | None = None
    output_dir: Path = field(default_factory=lambda: Path("runs/microduck_rl"))
    run_name: str = "microduck_rl"
    export_openvino: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RLMetrics:
    """Per-iteration telemetry emitted by an RL training engine."""

    iteration: int
    total_iterations: int
    fps: int
    env_s: float
    learn_s: float
    mean_return: float | None = None
    mean_ep_len: float | None = None
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    kl: float = 0.0
    lr: float = 0.0
    action_std: float = 0.0
    mirror_loss: float = 0.0
    reward_terms: dict[str, float] = field(default_factory=dict)
    curriculum: dict[str, float] = field(default_factory=dict)

    @property
    def progress_pct(self) -> int:
        if self.total_iterations <= 0:
            return 100
        return min(100, max(0, int((self.iteration + 1) * 100 / self.total_iterations)))


@dataclass(slots=True)
class RLExportArtifacts:
    """Artifacts produced at the end of an RL training run."""

    output_dir: Path
    onnx_path: Path
    manifest_path: Path
    checkpoint_path: Path | None = None
    openvino_xml_path: Path | None = None
    final_metrics: RLMetrics | None = None
