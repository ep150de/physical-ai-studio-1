# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Phase 3 end-to-end tests: MicroDuck Agent Harness Toolkit & MCP JSON-RPC 2.0 server."""

from __future__ import annotations

import json
from pathlib import Path

from microduck_harness.mcp_server import handle_request


def _call_tool(name: str, arguments: dict) -> dict:
    resp = handle_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert resp is not None
    assert resp["result"]["isError"] is False, resp["result"]["content"]
    return json.loads(resp["result"]["content"][0]["text"])


def test_mcp_initialize_and_list_tools() -> None:
    init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "microduck-agent-harness"

    listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {
        "harness_probe_hardware",
        "harness_run_experiment",
        "harness_query_telemetry",
        "harness_compare_experiments",
        "harness_evaluate_policy",
        "harness_deploy_hil",
    }


def test_mcp_probe_hardware_detects_intel_xpu() -> None:
    hw = _call_tool("harness_probe_hardware", {})
    assert hw["cuda_required"] is False
    assert hw["cpu_threads"] >= 1
    assert hw["mujoco_version"] is not None
    assert hw["recommended"]["device"] in ("xpu", "cpu")
    if hw["xpu_available"]:
        assert hw["recommended"]["device"] == "xpu"
        assert len(hw["xpu_devices"]) >= 1


def test_mcp_agentic_loop_train_lineage_telemetry_eval_and_safety_gate(tmp_path: Path) -> None:
    """Full autonomous agent loop through MCP: run v0 -> mutate to v1 -> compare -> eval -> safety-gated deploy."""
    root = tmp_path / "harness_runs"

    # 1. Baseline experiment v0
    v0 = _call_tool("harness_run_experiment", {
        "root_dir": str(root),
        "run_id": "exp_v0",
        "task": "velocity_backlash",
        "num_envs": 16,
        "max_iterations": 2,
        "mirror_loss_coeff": 0.0,
        "hypothesis": "Baseline flat backlash without mirror loss",
    })
    assert v0["status"] == "completed"
    assert Path(v0["onnx_path"]).is_file()

    # 2. Mutated child experiment v1 with lineage tracking
    v1 = _call_tool("harness_run_experiment", {
        "root_dir": str(root),
        "run_id": "exp_v1",
        "task": "velocity_backlash",
        "num_envs": 16,
        "max_iterations": 2,
        "mirror_loss_coeff": 0.5,
        "parent_run_id": "exp_v0",
        "hypothesis": "Add bilateral symmetry mirror loss (0.5) to reduce yaw drift",
    })
    assert v1["status"] == "completed"
    assert v1["parent_run_id"] == "exp_v0"
    assert v1["config_diff"]["mirror_loss_coeff"] == {"before": 0.0, "after": 0.5}

    # 3. Query telemetry & compare
    telem = _call_tool("harness_query_telemetry", {"run_dir": v1["output_dir"], "last_n": 10})
    assert telem["num_iterations"] == 2
    assert "track_linear_velocity" in telem["latest_reward_terms"]

    cmp = _call_tool("harness_compare_experiments", {"root_dir": str(root), "run_ids": ["exp_v0", "exp_v1"]})
    assert len(cmp["experiments"]) == 2
    assert cmp["experiments"][1]["config_diff"]["mirror_loss_coeff"]["after"] == 0.5

    # 4. Arena-style scorecard evaluation (contract + latency + 6-command sweep)
    scorecard = _call_tool("harness_evaluate_policy", {
        "onnx_path": v1["onnx_path"],
        "task": "velocity_backlash",
        "num_envs": 4,
        "steps_per_cmd": 15,
    })
    assert scorecard["contract"]["valid"] is True
    assert scorecard["latency_ms"]["p99_ms"] < 20.0
    assert set(scorecard["commands"].keys()) == {"stand", "fwd_0.15", "fwd_0.30", "back_0.20", "left_0.20", "turn_0.80"}

    # 5. Safety-gated HIL deploy must block when eval fails or confirmed=False
    dep = _call_tool("harness_deploy_hil", {
        "host": "microduck.local",
        "onnx_path": v1["onnx_path"],
        "confirmed": False,
        "require_eval_pass": False,
    })
    assert dep["deployed"] is False
    assert "Human confirmation required" in dep["reason"]
