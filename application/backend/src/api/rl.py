# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""API endpoints describing available Reinforcement Learning tasks and engines."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/rl", tags=["RL"])


class RLTaskDescriptor(BaseModel):
    """Metadata for a trainable RL task surfaced in the Studio UI."""

    id: str = Field(..., description="Task identifier passed to RLTrainJobPayload.task")
    display_name: str = Field(..., description="Human-readable task label")
    description: str = Field(..., description="Short summary of the task objective and sim-to-real recipe")
    engine: str = Field(default="microduck_duckvec", description="RL engine entry-point name")
    robot_type: str = Field(default="MicroDuck_Biped", description="Target robot type from Studio catalog")
    terrain: Literal["flat", "rough"] = Field(default="flat", description="Terrain category")
    backlash: bool = Field(default=False, description="Whether +/-1 deg per-joint gearbox backlash is enabled")
    policy_slot: str = Field(default="walk", description="Default robotctl policy slot on MicroDuck")
    default_num_envs: int = Field(default=1024, ge=1)
    default_max_iterations: int = Field(default=1500, ge=1)


MICRODUCK_RL_TASKS: tuple[RLTaskDescriptor, ...] = (
    RLTaskDescriptor(
        id="velocity",
        display_name="Velocity Walk (Flat)",
        description="Omnidirectional walking + head pose tracking on flat ground (61-D obs -> 14-D actions).",
        terrain="flat",
        backlash=False,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="velocity_backlash",
        display_name="Velocity Walk (Flat + Backlash)",
        description="Flat walking with +/-1 deg per-joint gearbox backlash and 1 A metal-gear current limits.",
        terrain="flat",
        backlash=True,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="velocity_rough",
        display_name="Velocity Walk (Rough Terrain)",
        description="Stairs, slopes, and uneven terrain traversal with progressive terrain difficulty curriculum.",
        terrain="rough",
        backlash=False,
        policy_slot="walk",
        default_num_envs=1024,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="velocity_rough_backlash",
        display_name="Velocity Walk (Rough + Backlash)",
        description="Full NVIDIA-parity sim-to-real recipe: rough terrain + +/-1 deg backlash + BAM M6 + 1 A MG limits.",
        terrain="rough",
        backlash=True,
        policy_slot="walk",
        default_num_envs=1024,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="standup",
        display_name="Stand Up (Fall Recovery)",
        description="Stand up from face-down, face-up, side, or seated poses using full body-floor collisions.",
        terrain="flat",
        backlash=False,
        policy_slot="stand",
        default_num_envs=1024,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="standup_backlash",
        display_name="Stand Up (Fall Recovery + Backlash)",
        description="Fall recovery from arbitrary fallen poses with +/-1 deg gearbox backlash and 1 A MG limits.",
        terrain="flat",
        backlash=True,
        policy_slot="stand",
        default_num_envs=1024,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="velstand",
        display_name="VelStand (Walk + Fall Recovery)",
        description="Unified walking + automatic fall recovery in one hot-swappable policy (robotd default slot).",
        terrain="flat",
        backlash=False,
        policy_slot="walk",
        default_num_envs=1024,
        default_max_iterations=2500,
    ),
    RLTaskDescriptor(
        id="velstand_backlash",
        display_name="VelStand (Walk + Fall Recovery + Backlash)",
        description="Unified walking + fall recovery with +/-1 deg gearbox backlash and full sim-to-real DR.",
        terrain="flat",
        backlash=True,
        policy_slot="walk",
        default_num_envs=1024,
        default_max_iterations=2500,
    ),
    RLTaskDescriptor(
        id="sitstand",
        display_name="Sit <-> Stand (Commanded Posture)",
        description="Gentle commanded sit/stand transitions (posture flag in twist[0]) with head pose tracking.",
        terrain="flat",
        backlash=False,
        policy_slot="sitstand",
        default_num_envs=1024,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="sitstand_backlash",
        display_name="Sit <-> Stand (+ Backlash)",
        description="Commanded sit/stand transitions with +/-1 deg gearbox backlash and 1 A metal-gear limits.",
        terrain="flat",
        backlash=True,
        policy_slot="sitstand",
        default_num_envs=1024,
        default_max_iterations=1500,
    ),
    RLTaskDescriptor(
        id="roulade",
        display_name="Roulade (Forward Somersault)",
        description="Supported forward somersault over the flat top of the head returning to a clean stand.",
        terrain="flat",
        backlash=False,
        policy_slot="roulade",
        default_num_envs=1024,
        default_max_iterations=3000,
    ),
    RLTaskDescriptor(
        id="roulade_backlash",
        display_name="Roulade (Forward Somersault + Backlash)",
        description="Forward somersault with +/-1 deg gearbox backlash, sagittal symmetry, and 1 A metal-gear limits.",
        terrain="flat",
        backlash=True,
        policy_slot="roulade",
        default_num_envs=1024,
        default_max_iterations=3000,
    ),
    RLTaskDescriptor(
        id="butt_scoot",
        display_name="Butt Scoot (Sitting Back-Scuttle)",
        description="Head-up seated backward/forward butt-scoot with steerable yaw.",
        terrain="flat",
        backlash=False,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=750,
    ),
    RLTaskDescriptor(
        id="butt_scoot_backlash",
        display_name="Butt Scoot (Sitting Back-Scuttle + Backlash)",
        description="Head-up seated backward/forward butt-scoot with +/-1 deg gearbox backlash and 1 A metal-gear limits.",
        terrain="flat",
        backlash=True,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=750,
    ),
    RLTaskDescriptor(
        id="headstand",
        display_name="Headstand Toggle (Stand <-> Vertical Headstand)",
        description="Command-toggled vertical headstand balance on the flat top of the head (cmd_x=1) and flip back to feet (cmd_x=0).",
        terrain="flat",
        backlash=False,
        policy_slot="roulade",
        default_num_envs=2048,
        default_max_iterations=1000,
    ),
    RLTaskDescriptor(
        id="headstand_backlash",
        display_name="Headstand Toggle (Stand <-> Vertical Headstand + Backlash)",
        description="Command-toggled vertical headstand & return-to-feet with +/-1 deg gearbox backlash and 1 A metal-gear limits.",
        terrain="flat",
        backlash=True,
        policy_slot="roulade",
        default_num_envs=2048,
        default_max_iterations=1000,
    ),
    RLTaskDescriptor(
        id="happy_jump",
        display_name="Happy Jump (Two-Foot Bunny Hop)",
        description="Command-toggled excited vertical two-foot hopping (cmd_x=1) and calm balanced stand (cmd_x=0).",
        terrain="flat",
        backlash=False,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=750,
    ),
    RLTaskDescriptor(
        id="happy_jump_backlash",
        display_name="Happy Jump (Two-Foot Bunny Hop + Backlash)",
        description="Command-toggled excited vertical two-foot hopping with +/-1 deg gearbox backlash and 1 A metal-gear limits.",
        terrain="flat",
        backlash=True,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=750,
    ),
    RLTaskDescriptor(
        id="cute_dance",
        display_name="Cute Dance (Rhythmic Bounce, Sway & Head Bob)",
        description="Command-toggled 1.6 Hz playful duck dance with synchronized knee-bounce, side-to-side sway, and head wiggle.",
        terrain="flat",
        backlash=False,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=750,
    ),
    RLTaskDescriptor(
        id="cute_dance_backlash",
        display_name="Cute Dance (Rhythmic Bounce, Sway & Head Bob + Backlash)",
        description="Command-toggled 1.6 Hz playful duck dance with +/-1 deg gearbox backlash and 1 A metal-gear limits.",
        terrain="flat",
        backlash=True,
        policy_slot="walk",
        default_num_envs=2048,
        default_max_iterations=750,
    ),
)


@router.get("/tasks", response_model=list[RLTaskDescriptor])
async def list_rl_tasks(robot_type: str | None = None) -> list[RLTaskDescriptor]:
    """List trainable RL tasks, optionally filtered by robot_type."""
    if robot_type is None:
        return list(MICRODUCK_RL_TASKS)
    return [task for task in MICRODUCK_RL_TASKS if task.robot_type == robot_type]
