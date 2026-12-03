# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio server for MicroDuck RL."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .deploy import deploy_hil
from .evaluator import evaluate_policy
from .experiments import compare_experiments, query_telemetry, run_experiment
from .hardware import probe_hardware

SERVER_INFO = {"name": "microduck-agent-harness", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "harness_probe_hardware",
        "description": "Detect Intel CPU/XPU/OpenVINO/MuJoCo capabilities and recommend RL num_envs and threads.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "harness_run_experiment",
        "description": "Launch a lineage-tracked MicroDuck RL training run on Intel CPU+XPU with config diffing.",
        "inputSchema": {
            "type": "object",
            "required": ["root_dir", "run_id"],
            "properties": {
                "root_dir": {"type": "string"},
                "run_id": {"type": "string"},
                "task": {"type": "string", "default": "velocity_rough_backlash"},
                "num_envs": {"type": "integer", "default": 1024},
                "max_iterations": {"type": "integer", "default": 500},
                "device": {"type": "string", "default": "auto"},
                "metal_gears": {"type": "boolean", "default": True},
                "mirror_loss_coeff": {"type": "number", "default": 0.5},
                "parent_run_id": {"type": "string"},
                "hypothesis": {"type": "string"},
            },
        },
    },
    {
        "name": "harness_query_telemetry",
        "description": "Query structured reward breakdown, KL, FPS, and anomaly diagnostics from an RL run.",
        "inputSchema": {
            "type": "object",
            "required": ["run_dir"],
            "properties": {
                "run_dir": {"type": "string"},
                "last_n": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "harness_compare_experiments",
        "description": "Compare multiple lineage-tracked RL runs side-by-side.",
        "inputSchema": {
            "type": "object",
            "required": ["root_dir", "run_ids"],
            "properties": {
                "root_dir": {"type": "string"},
                "run_ids": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "harness_evaluate_policy",
        "description": "Run deterministic ONNX contract, 50 Hz latency, and 6-command sim-to-sim scorecard.",
        "inputSchema": {
            "type": "object",
            "required": ["onnx_path"],
            "properties": {
                "onnx_path": {"type": "string"},
                "task": {"type": "string", "default": "velocity_backlash"},
                "num_envs": {"type": "integer", "default": 16},
                "steps_per_cmd": {"type": "integer", "default": 150},
                "domain_randomization": {"type": "boolean", "default": True},
                "metal_gears": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "harness_deploy_hil",
        "description": "Safety-gated MicroDuck policy deployment via robotctl (requires scorecard pass + confirmed=true).",
        "inputSchema": {
            "type": "object",
            "required": ["host", "onnx_path"],
            "properties": {
                "host": {"type": "string"},
                "onnx_path": {"type": "string"},
                "user": {"type": "string", "default": "microduck"},
                "slot": {"type": "string", "default": "walk"},
                "confirmed": {"type": "boolean", "default": False},
                "require_eval_pass": {"type": "boolean", "default": True},
            },
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute one registered harness tool and return JSON-serializable output."""
    if name == "harness_probe_hardware":
        return probe_hardware()
    if name == "harness_run_experiment":
        kw = dict(args)
        kw["root_dir"] = Path(kw["root_dir"])
        return run_experiment(**kw)
    if name == "harness_query_telemetry":
        return query_telemetry(Path(args["run_dir"]), last_n=int(args.get("last_n", 20)))
    if name == "harness_compare_experiments":
        return compare_experiments(Path(args["root_dir"]), list(args["run_ids"]))
    if name == "harness_evaluate_policy":
        kw = dict(args)
        kw["onnx_path"] = Path(kw["onnx_path"])
        return evaluate_policy(**kw).to_dict()
    if name == "harness_deploy_hil":
        kw = dict(args)
        kw["onnx_path"] = Path(kw["onnx_path"])
        return deploy_hil(**kw)
    msg = f"Unknown MCP tool: {name!r}"
    raise KeyError(msg)


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC 2.0 request object."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            payload = dispatch_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Run line-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


def main() -> None:
    serve_stdio()


if __name__ == "__main__":
    main()
