# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deterministic CUDA-free Microduck Arena-style policy evaluator and scorecard gate."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

# Standard 6-command locomotion stress sweep matching intel/rl/evaluate.py.
DEFAULT_SWEEP: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("stand", (0.0, 0.0, 0.0)),
    ("fwd_0.15", (0.15, 0.0, 0.0)),
    ("fwd_0.30", (0.30, 0.0, 0.0)),
    ("back_0.20", (-0.20, 0.0, 0.0)),
    ("left_0.20", (0.0, 0.20, 0.0)),
    ("turn_0.80", (0.0, 0.0, 0.80)),
)


@dataclass
class EvalScorecard:
    """Machine-readable verification scorecard gating sim-to-real deployment."""

    onnx_path: str
    task: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    contract: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    commands: dict[str, dict[str, float]] = field(default_factory=dict)
    summary: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _benchmark_ort_latency(sess: ort.InferenceSession, iters: int = 200) -> dict[str, float]:
    iname = sess.get_inputs()[0].name
    dummy = np.zeros((1, 61), dtype=np.float32)
    # Warmup
    for _ in range(10):
        sess.run(None, {iname: dummy})
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {iname: dummy})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(arr.max()), 4),
    }


def evaluate_policy(
    onnx_path: Path,
    *,
    task: str = "velocity_backlash",
    num_envs: int = 16,
    steps_per_cmd: int = 150,
    domain_randomization: bool = True,
    metal_gears: bool = True,
    max_falls_per_min: float = 2.0,
    max_lin_rms_err: float = 0.15,
    max_p99_latency_ms: float = 15.0,
    seed: int = 123,
) -> EvalScorecard:
    """Run deterministic contract, latency, and multi-command sim-to-sim verification."""
    from intel.duckvec.env import DuckVecEnv, VelocityTaskCfg
    from physicalai_microduck_plugin import validate_microduck_onnx

    path = Path(onnx_path)
    failures: list[str] = []
    contract = validate_microduck_onnx(path)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    latency = _benchmark_ort_latency(sess)
    if latency["p99_ms"] > max_p99_latency_ms:
        failures.append(f"p99_latency_exceeded:{latency['p99_ms']}ms>{max_p99_latency_ms}ms")

    cfg = VelocityTaskCfg(
        task=task,
        domain_randomization=domain_randomization,
        curriculum=False,
        metal_gears=metal_gears,
        twist_resample_s=(1e9, 1e9),
        head_resample_s=(1e9, 1e9),
        episode_length_steps=steps_per_cmd + 10,
    )
    env = DuckVecEnv(num_envs, cfg, seed=seed)
    cmd_results: dict[str, dict[str, float]] = {}
    all_falls: list[float] = []
    all_lin_err: list[float] = []
    try:
        for label, (vx, vy, wz) in DEFAULT_SWEEP:
            obs = env.reset()
            env.command[:] = 0.0
            env.command[:, 0] = vx
            env.command[:, 1] = vy
            env.command[:, 2] = wz

            falls = 0
            lin_sq_err = 0.0
            yaw_sq_err = 0.0
            for _ in range(steps_per_cmd):
                acts = np.empty((num_envs, 14), dtype=np.float64)
                for i in range(num_envs):
                    acts[i] = sess.run(None, {iname: obs[i : i + 1].astype(np.float32)})[0][0]
                obs, _, done, info = env.step(acts)
                falls += int((done & ~info["timeout"]).sum())
                vel = env.base_lin_vel()
                lin_sq_err += float(np.mean((vel[:, 0] - vx) ** 2 + (vel[:, 1] - vy) ** 2))
                gyro_z = env.sens[:, env.gyro][:, 2]
                yaw_sq_err += float(np.mean((gyro_z - wz) ** 2))

            total_sim_min = (num_envs * steps_per_cmd * env.dt) / 60.0
            fpm = falls / max(total_sim_min, 1e-6)
            lin_rms = float(np.sqrt(lin_sq_err / steps_per_cmd))
            yaw_rms = float(np.sqrt(yaw_sq_err / steps_per_cmd))
            cmd_results[label] = {
                "falls_per_min": round(fpm, 3),
                "lin_rms_err": round(lin_rms, 4),
                "yaw_rms_err": round(yaw_rms, 4),
            }
            all_falls.append(fpm)
            all_lin_err.append(lin_rms)
    finally:
        env.close()

    mean_fpm = round(float(np.mean(all_falls)), 3)
    mean_lin_err = round(float(np.mean(all_lin_err)), 4)
    if mean_fpm > max_falls_per_min:
        failures.append(f"falls_per_min_exceeded:{mean_fpm}>{max_falls_per_min}")
    if mean_lin_err > max_lin_rms_err:
        failures.append(f"lin_rms_err_exceeded:{mean_lin_err}>{max_lin_rms_err}")

    return EvalScorecard(
        onnx_path=str(path),
        task=task,
        passed=len(failures) == 0,
        failures=failures,
        contract=contract,
        latency_ms=latency,
        commands=cmd_results,
        summary={
            "mean_falls_per_min": mean_fpm,
            "mean_lin_rms_err": mean_lin_err,
            "p99_latency_ms": latency["p99_ms"],
        },
    )
