# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 integration tests: Physical AI Studio RL engine, autonomous MicroDuck plugin, and XPU smoke run."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from physicalai.rl import RLEngine, RLExportArtifacts, RLMetrics, RLTaskSpec
from physicalai_microduck_plugin import (
    MICRODUCK_JOINTS,
    MicroDuckPayload,
    MicroDuckProbe,
    register,
    validate_microduck_onnx,
)
from physicalai_microduck_rl_plugin import MicroDuckRLEngine


def test_plugin_manifest_includes_autonomous_microduck() -> None:
    from plugins.manifest import load_plugin_manifest

    entries = load_plugin_manifest()
    md = next((e for e in entries if e.id == "physicalai-microduck-plugin"), None)
    assert md is not None
    assert len(md.robots) == 1
    assert md.robots[0].type == "MicroDuck_Biped"
    assert md.robots[0].role == "autonomous"


def test_rl_job_schema_requires_no_dataset_id() -> None:
    from schemas.base_job import JobType
    from schemas.rl_job import RLTrainJob, RLTrainJobPayload

    pid = uuid4()
    payload = RLTrainJobPayload(
        project_id=pid,
        task="velocity_rough_backlash",
        model_name="microduck_walk_xpu",
        num_envs=1024,
        max_iterations=500,
        device="xpu",
        metal_gears=True,
    )
    job = RLTrainJob(id=uuid4(), project_id=pid, payload=payload)
    assert job.type == JobType.RL_TRAINING
    assert job.payload.engine == "microduck_duckvec"
    assert job.payload.robot_type == "MicroDuck_Biped"


def test_microduck_catalog_plugin_registration_and_payload() -> None:
    registered: list[object] = []

    class _FakeRegistry:
        def register_robot(self, defn: object) -> None:
            registered.append(defn)

    register(_FakeRegistry())
    assert len(registered) == 1
    defn = registered[0]
    assert getattr(defn, "type") == "MicroDuck_Biped"
    assert getattr(defn, "role") == "autonomous"
    assert len(MICRODUCK_JOINTS) == 14

    p = MicroDuckPayload(host="microduck.local")
    assert p.user == "microduck"
    assert p.slot == "walk"


def test_microduck_rl_engine_end_to_end_xpu_and_safety_gated_deploy(tmp_path: Path) -> None:
    """End-to-end Phase 2 verification: MicroDuckRLEngine -> XPU PPO -> ONNX + manifest -> safety-gated deploy."""
    engine = MicroDuckRLEngine()
    assert isinstance(engine, RLEngine)
    assert "velocity_rough_backlash" in engine.supported_tasks

    seen_metrics: list[RLMetrics] = []
    spec = RLTaskSpec(
        task="velocity_rough_backlash",
        num_envs=32,
        max_iterations=2,
        save_every=2,
        device="auto",
        metal_gears=True,
        mirror_loss_coeff=0.5,
        output_dir=tmp_path / "run_xpu",
        run_name="studio_phase2_smoke",
    )
    artifacts = engine.run(spec, on_metrics=seen_metrics.append)
    assert isinstance(artifacts, RLExportArtifacts)
    assert len(seen_metrics) == 2
    assert seen_metrics[-1].progress_pct == 100
    assert artifacts.onnx_path.is_file()
    assert artifacts.manifest_path.is_file()

    manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["obs_len"] == 61
    assert manifest["action_len"] == 14
    assert manifest["robot"]["servos"] == "xl330-mg"
    assert manifest["training"]["engine"] == "microduck_duckvec"

    # Validate ONNX contract and verify human-confirmation safety gate blocks unconfirmed deploy.
    val = validate_microduck_onnx(artifacts.onnx_path)
    assert val["valid"] is True
    assert val["output_shape"] == [1, 14]

    probe = MicroDuckProbe()
    res = probe.deploy_policy(MicroDuckPayload(host="microduck.local"), artifacts.onnx_path, confirmed=False)
    assert res["deployed"] is False
    assert "Human confirmation required" in res["reason"]
    assert len(res["planned_commands"]) == 2
