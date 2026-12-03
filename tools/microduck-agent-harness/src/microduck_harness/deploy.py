# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Safety-gated Hardware-in-the-Loop (HIL) deployment for physical MicroDuck robots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .evaluator import evaluate_policy


def deploy_hil(
    *,
    host: str,
    onnx_path: Path,
    user: str = "microduck",
    ssh_port: int = 22,
    slot: str = "walk",
    confirmed: bool = False,
    require_eval_pass: bool = True,
    eval_task: str = "velocity_backlash",
) -> dict[str, Any]:
    """Safety-gated deployment to a physical MicroDuck via `robotctl`.

    Non-negotiable guardrails:
    1. Validates ONNX contract ([1,61] -> [1,14], <= 64 MiB, finite).
    2. Runs `evaluate_policy()` scorecard gate when `require_eval_pass=True`.
    3. Refuses to execute `scp`/`robotctl policy load` unless `confirmed=True` (human-in-the-loop gate).
    """
    from physicalai_microduck_plugin import MicroDuckPayload, MicroDuckProbe

    scorecard = None
    if require_eval_pass:
        sc = evaluate_policy(Path(onnx_path), task=eval_task, num_envs=8, steps_per_cmd=50)
        scorecard = sc.to_dict()
        if not sc.passed:
            return {
                "deployed": False,
                "reason": f"Blocked by evaluation gate: {', '.join(sc.failures)}",
                "scorecard": scorecard,
            }

    payload = MicroDuckPayload(host=host, user=user, ssh_port=ssh_port, slot=slot)
    probe = MicroDuckProbe()
    res = probe.deploy_policy(payload, Path(onnx_path), confirmed=confirmed)
    if scorecard is not None:
        res["scorecard"] = scorecard
    return res


def reset_hil(*, host: str, user: str = "microduck", ssh_port: int = 22, slot: str = "walk") -> dict[str, Any]:
    """Emergency rollback: reset a policy slot on the physical MicroDuck."""
    from physicalai_microduck_plugin import MicroDuckPayload, MicroDuckProbe

    payload = MicroDuckPayload(host=host, user=user, ssh_port=ssh_port, slot=slot)
    MicroDuckProbe().reset_policy(payload)
    return {"reset": True, "host": host, "slot": slot}
