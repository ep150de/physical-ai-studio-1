# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Studio catalog definition, network probe, and safety-gated robotctl deployer for MicroDuck."""

from __future__ import annotations

import socket
import subprocess  # nosec B404 - list-form ssh/scp calls with shell=False
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MAX_ONNX_BYTES = 64 * 1024 * 1024  # Microduck Arena / robotd 64 MiB limit

# Exact 14-DOF policy joint ordering (left leg 0-4, neck/head 5-8, right leg 9-13).
MICRODUCK_JOINTS: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)


class MicroDuckPayload(BaseModel):
    """Network/SSH connection parameters for an onboard-policy MicroDuck robot."""

    host: str = Field(..., min_length=1, description="Robot hostname or IP (e.g. microduck.local)")
    user: str = Field(default="microduck", description="SSH username on the robot")
    ssh_port: int = Field(default=22, ge=1, le=65535, description="SSH port")
    slot: str = Field(default="walk", description="Target robotctl policy slot (e.g. walk, stand)")
    sim_host: str | None = Field(
        default=None,
        description="Optional duck-body TCP host:port for HIL-free robotd --sim verification",
    )


def validate_microduck_onnx(onnx_path: Path) -> dict[str, Any]:
    """Verify an ONNX policy satisfies the MicroDuck robotd & Arena contract: [1,61]->[1,14], <=64 MiB, finite."""
    import numpy as np
    import onnxruntime as ort

    path = Path(onnx_path)
    if not path.is_file():
        msg = f"ONNX policy not found: {path}"
        raise FileNotFoundError(msg)
    size_bytes = path.stat().st_size
    if size_bytes > MAX_ONNX_BYTES:
        msg = f"ONNX policy size {size_bytes} exceeds 64 MiB Microduck limit"
        raise ValueError(msg)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    dummy = np.zeros((1, 61), dtype=np.float32)
    y = sess.run(None, {inp.name: dummy})[0]
    if y.shape != (1, 14):
        msg = f"Expected action output shape (1, 14), got {y.shape}"
        raise ValueError(msg)
    if not np.isfinite(y).all():
        msg = "ONNX policy produced non-finite actions on zero observation"
        raise ValueError(msg)
    return {
        "path": str(path),
        "size_bytes": size_bytes,
        "input_name": inp.name,
        "output_name": out.name,
        "output_shape": list(y.shape),
        "valid": True,
    }


class MicroDuckProbe:
    """Network reachability probe and safety-gated robotctl deployer for MicroDuck."""

    def discover(self) -> list[dict[str, Any]]:
        """Network-attached robots are configured by host/mDNS rather than serial enumeration."""
        return []

    def is_online(self, payload: MicroDuckPayload | dict[str, Any], timeout_s: float = 2.0) -> bool:
        cfg = MicroDuckPayload.model_validate(payload)
        try:
            with socket.create_connection((cfg.host, cfg.ssh_port), timeout=timeout_s):
                return True
        except OSError:
            return False

    def list_policies(self, payload: MicroDuckPayload | dict[str, Any]) -> str:
        cfg = MicroDuckPayload.model_validate(payload)
        cmd = ["ssh", "-p", str(cfg.ssh_port), f"{cfg.user}@{cfg.host}", "robotctl", "policy", "list"]
        return subprocess.check_output(cmd, text=True, timeout=15)  # noqa: S603

    def deploy_policy(
        self,
        payload: MicroDuckPayload | dict[str, Any],
        onnx_path: Path,
        *,
        remote_name: str = "studio_walking.onnx",
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Safety-gated policy deployment: validates ONNX contract and requires explicit human confirmation."""
        cfg = MicroDuckPayload.model_validate(payload)
        validation = validate_microduck_onnx(onnx_path)
        remote_path = f"/home/{cfg.user}/{remote_name}"
        if not confirmed:
            return {
                "deployed": False,
                "reason": "Human confirmation required (confirmed=True) before loading onto physical MicroDuck.",
                "validation": validation,
                "planned_commands": [
                    f"scp -P {cfg.ssh_port} {onnx_path} {cfg.user}@{cfg.host}:{remote_path}",
                    f"ssh -p {cfg.ssh_port} {cfg.user}@{cfg.host} sudo robotctl policy load {cfg.slot} {remote_path}",
                ],
            }
        subprocess.check_call(  # noqa: S603
            ["scp", "-P", str(cfg.ssh_port), str(onnx_path), f"{cfg.user}@{cfg.host}:{remote_path}"],
            timeout=60,
        )
        subprocess.check_call(  # noqa: S603
            [
                "ssh", "-p", str(cfg.ssh_port), f"{cfg.user}@{cfg.host}",
                "sudo", "robotctl", "policy", "load", cfg.slot, remote_path,
            ],
            timeout=30,
        )
        return {"deployed": True, "remote_path": remote_path, "slot": cfg.slot, "validation": validation}

    def reset_policy(self, payload: MicroDuckPayload | dict[str, Any]) -> None:
        cfg = MicroDuckPayload.model_validate(payload)
        subprocess.check_call(  # noqa: S603
            ["ssh", "-p", str(cfg.ssh_port), f"{cfg.user}@{cfg.host}", "sudo", "robotctl", "policy", "reset", cfg.slot],
            timeout=30,
        )


@dataclass
class _MicroDuckCatalogStub:
    """Fallback catalog definition when physicalai-studio-plugin is not installed in a minimal env."""

    type: str
    display_name: str
    role: str
    robot_payload: type[BaseModel]
    probe: MicroDuckProbe
    joint_map: dict[str, list[str]]
    asset: Any = None
    zero_calibration: Any = None


def build_catalog_definition() -> Any:
    """Build the RobotCatalogDefinition for Pollen Robotics MicroDuck."""
    from .urdf_gen import microduck_joint_map, resolve_microduck_asset_root

    joint_map = microduck_joint_map()
    try:
        from physicalai_studio_plugin import RobotAsset, RobotCatalogDefinition

        asset = RobotAsset(
            urdf_relative_path=Path("microduck/microduck.urdf"),
            packages={"microduck": Path("microduck")},
            joint_map=joint_map,
            root_resolver=resolve_microduck_asset_root,
        )
        return RobotCatalogDefinition(
            type="MicroDuck_Biped",
            display_name="Pollen Robotics MicroDuck",
            role="autonomous",
            robot_payload=MicroDuckPayload,
            probe=MicroDuckProbe(),
            asset=asset,
        )
    except ImportError:
        return _MicroDuckCatalogStub(
            type="MicroDuck_Biped",
            display_name="Pollen Robotics MicroDuck",
            role="autonomous",
            robot_payload=MicroDuckPayload,
            probe=MicroDuckProbe(),
            joint_map=joint_map,
        )


def register(registry: Any) -> None:
    """Entry point for ``physicalai.studio.catalog_plugins``."""
    registry.register_robot(build_catalog_definition())
