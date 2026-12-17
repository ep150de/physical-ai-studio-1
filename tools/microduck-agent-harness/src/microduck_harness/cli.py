# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point for the MicroDuck Agent Harness Toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .deploy import deploy_hil
from .evaluator import evaluate_policy
from .experiments import compare_experiments, query_telemetry, run_experiment
from .hardware import probe_hardware
from .mcp_server import serve_stdio


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="microduck-harness", description="MicroDuck Agent Harness Toolkit (Intel stack)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="Inspect Intel CPU/XPU/OpenVINO/MuJoCo capabilities")

    p_run = sub.add_parser("run", help="Launch a lineage-tracked RL experiment")
    p_run.add_argument("--root", type=Path, default=Path("runs"))
    p_run.add_argument("--run-id", required=True)
    p_run.add_argument("--task", default="velocity_rough_backlash")
    p_run.add_argument("--envs", type=int, default=1024)
    p_run.add_argument("--iters", type=int, default=500)
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--resume", type=Path, default=None)
    p_run.add_argument("--warm-start", action="store_true")
    p_run.add_argument("--warm-start-std", type=float, default=None, help="Reset action std to exact value on --warm-start")
    p_run.add_argument("--entropy-coef", type=float, default=0.01, help="PPO entropy coefficient (default 0.01)")
    p_run.add_argument("--lin-vel-w", type=float, default=None, help="Override track_linear_velocity reward weight")
    p_run.add_argument("--ang-vel-w", type=float, default=None, help="Override track_angular_velocity reward weight")
    p_run.add_argument("--max-action-rate-w", type=float, default=None, help="Cap action_rate_l2 penalty (e.g. -0.3)")
    p_run.add_argument("--export-openvino", action="store_true", help="Also export OpenVINO IR (.xml/.bin)")
    p_run.add_argument("--parent", default=None)
    p_run.add_argument("--hypothesis", default="")

    p_tel = sub.add_parser("telemetry", help="Query structured telemetry summary from a run")
    p_tel.add_argument("run_dir", type=Path)
    p_tel.add_argument("--last-n", type=int, default=20)

    p_cmp = sub.add_parser("compare", help="Compare multiple RL experiments")
    p_cmp.add_argument("--root", type=Path, default=Path("runs"))
    p_cmp.add_argument("run_ids", nargs="+")

    p_ev = sub.add_parser("eval", help="Run Arena-style ONNX policy scorecard")
    p_ev.add_argument("onnx_path", type=Path)
    p_ev.add_argument("--task", default="velocity_backlash")
    p_ev.add_argument("--envs", type=int, default=16)
    p_ev.add_argument("--steps", type=int, default=150)

    p_dep = sub.add_parser("deploy", help="Safety-gated robotctl deployment")
    p_dep.add_argument("onnx_path", type=Path)
    p_dep.add_argument("--host", required=True)
    p_dep.add_argument("--slot", default="walk")
    p_dep.add_argument("--confirm", action="store_true", help="Explicit human confirmation to load onto robot")

    sub.add_parser("mcp", help="Start MCP JSON-RPC 2.0 stdio server")

    a = p.parse_args(argv)
    if a.cmd == "mcp":
        serve_stdio()
        return

    if a.cmd == "probe":
        out = probe_hardware()
    elif a.cmd == "run":
        w_ov = {}
        if a.lin_vel_w is not None:
            w_ov["track_linear_velocity"] = a.lin_vel_w
        if a.ang_vel_w is not None:
            w_ov["track_angular_velocity"] = a.ang_vel_w
        out = run_experiment(
            root_dir=a.root, run_id=a.run_id, task=a.task, num_envs=a.envs,
            max_iterations=a.iters, device=a.device, resume_checkpoint=a.resume,
            warm_start=a.warm_start, warm_start_std=a.warm_start_std, entropy_coef=a.entropy_coef, w_overrides=w_ov or None,
            max_action_rate_w=a.max_action_rate_w, export_openvino=a.export_openvino,
            parent_run_id=a.parent, hypothesis=a.hypothesis,
        )
    elif a.cmd == "telemetry":
        out = query_telemetry(a.run_dir, last_n=a.last_n)
    elif a.cmd == "compare":
        out = compare_experiments(a.root, a.run_ids)
    elif a.cmd == "eval":
        out = evaluate_policy(a.onnx_path, task=a.task, num_envs=a.envs, steps_per_cmd=a.steps).to_dict()
    elif a.cmd == "deploy":
        out = deploy_hil(host=a.host, onnx_path=a.onnx_path, slot=a.slot, confirmed=a.confirm)
    else:
        raise ValueError(f"Unknown command: {a.cmd}")

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
