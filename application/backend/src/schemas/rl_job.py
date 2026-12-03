# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pydantic schemas for Reinforcement Learning training jobs (no demonstration dataset required)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from schemas.base_job import BaseJob, JobType


class RLTrainJobPayload(BaseModel):
    """Configuration payload for a headless vectorized RL training job."""

    model_config = ConfigDict(extra="forbid")

    project_id: UUID
    engine: str = Field(default="microduck_duckvec", description="Registered physicalai.rl_engines entry-point name")
    task: str = Field(
        default="velocity_rough_backlash",
        description="Simulation task identifier (e.g. velocity, velocity_backlash, velocity_rough, velocity_rough_backlash)",
    )
    robot_type: str = Field(default="MicroDuck_Biped", description="Target robot type from Studio catalog")
    model_name: str = Field(..., min_length=1, description="Human-readable name for the trained policy run")
    num_envs: int = Field(default=2048, ge=1, le=32768, description="Number of parallel simulation environments")
    max_iterations: int = Field(default=1500, ge=1, le=100_000, description="Number of PPO iterations")
    save_every: int = Field(default=250, ge=1, description="Checkpoint/ONNX export interval in iterations")
    device: Literal["auto", "xpu", "cpu"] = Field(default="auto", description="RL learner device (Intel XPU or CPU)")
    num_threads: int | None = Field(default=None, ge=1, description="CPU worker threads for vectorized physics")
    seed: int = Field(default=0, ge=0, description="Random seed")
    domain_randomization: bool = Field(default=True, description="Enable sim-to-real domain randomization")
    curriculum: bool = Field(default=True, description="Enable progressive reward/command/terrain curricula")
    metal_gears: bool = Field(default=True, description="Enable 1 A supply current limit on metal-gear XL330 joints")
    mirror_loss_coeff: float = Field(default=0.5, ge=0.0, description="Bilateral symmetry mirror loss weight")
    export_openvino: bool = Field(default=False, description="Also export OpenVINO IR alongside robot ONNX")
    resume_checkpoint: str | None = Field(default=None, description="Optional checkpoint path to resume from")

    @field_serializer("project_id")
    def serialize_project_id(self, project_id: UUID, _info: Any) -> str:
        return str(project_id)


class RLTrainJob(BaseJob):
    type: Literal[JobType.RL_TRAINING] = JobType.RL_TRAINING  # type: ignore[valid-type]
    payload: RLTrainJobPayload
