# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""MicroDuckRLEngine: bridges Physical AI Studio RLEngine to duckvec (OpenMP MuJoCo) + Intel XPU PPO."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physicalai.rl import RLEngine, RLExportArtifacts, RLMetrics, RLTaskSpec


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"


def _task_id(task: str) -> str:
    bl = "-Backlash" if "backlash" in task else ""
    if task.startswith("standup"):
        return f"Duckvec-StandUp-Flat{bl}-MicroDuck"
    if task.startswith("velstand"):
        return f"Duckvec-VelStand-Flat{bl}-MicroDuck"
    if task.startswith("sitstand"):
        return f"Duckvec-SitStand-Flat{bl}-MicroDuck"
    if task.startswith("roulade"):
        return f"Duckvec-Roulade-Flat{bl}-MicroDuck"
    if task.startswith("butt_scoot"):
        return f"Duckvec-ButtScoot-Flat{bl}-MicroDuck"
    if task.startswith("headstand"):
        return f"Duckvec-Headstand-Flat{bl}-MicroDuck"
    if task.startswith("happy_jump"):
        return f"Duckvec-HappyJump-Flat{bl}-MicroDuck"
    if task.startswith("cute_dance"):
        return f"Duckvec-CuteDance-Flat{bl}-MicroDuck"
    if task.startswith("flamingo"):
        return f"Duckvec-Flamingo-Flat{bl}-MicroDuck"
    if task.startswith("polite_bow"):
        return f"Duckvec-PoliteBow-Flat{bl}-MicroDuck"
    if task.startswith("pirouette"):
        return f"Duckvec-Pirouette-Flat{bl}-MicroDuck"
    if task.startswith("soccer_kick"):
        return f"Duckvec-SoccerKick-Flat{bl}-MicroDuck"
    if task.startswith("moonwalk"):
        return f"Duckvec-Moonwalk-Flat{bl}-MicroDuck"
    if task.startswith("nap"):
        return f"Duckvec-Nap-Flat{bl}-MicroDuck"
    if task.startswith("turbo_sprint"):
        return f"Duckvec-TurboSprint-Flat{bl}-MicroDuck"
    if task.startswith("back_roulade"):
        return f"Duckvec-BackRoulade-Flat{bl}-MicroDuck"
    if task.startswith("mouth_stoop"):
        return f"Duckvec-MouthStoop-Flat{bl}-MicroDuck"
    terrain = "Rough" if "rough" in task else "Flat"
    return f"Duckvec-Velocity-{terrain}{bl}-MicroDuck"


def _export_openvino_ir(onnx_path: Path, out_dir: Path) -> Path:
    import openvino as ov

    ov_model = ov.convert_model(str(onnx_path))
    xml_path = out_dir / "policy_openvino.xml"
    ov.save_model(ov_model, str(xml_path))
    return xml_path


class MicroDuckRLEngine(RLEngine):
    """Zero-CUDA Intel RL engine: OpenMP C++ MuJoCo + BAM M6 physics on CPU, PPO on Intel XPU."""

    name = "microduck_duckvec"
    supported_tasks = (
        "velocity",
        "velocity_backlash",
        "velocity_rough",
        "velocity_rough_backlash",
        "standup",
        "standup_backlash",
        "velstand",
        "velstand_backlash",
        "sitstand",
        "sitstand_backlash",
        "roulade",
        "roulade_backlash",
        "butt_scoot",
        "butt_scoot_backlash",
        "headstand",
        "headstand_backlash",
        "happy_jump",
        "happy_jump_backlash",
        "cute_dance",
        "cute_dance_backlash",
        "flamingo",
        "flamingo_backlash",
        "polite_bow",
        "polite_bow_backlash",
        "pirouette",
        "pirouette_backlash",
        "soccer_kick",
        "soccer_kick_backlash",
        "moonwalk",
        "moonwalk_backlash",
        "nap",
        "nap_backlash",
        "turbo_sprint",
        "turbo_sprint_backlash",
        "back_roulade",
        "back_roulade_backlash",
        "mouth_stoop",
        "mouth_stoop_backlash",
    )

    def run(
        self,
        spec: RLTaskSpec,
        *,
        on_metrics: Callable[[RLMetrics], None] | None = None,
        cancel_event: Any | None = None,
    ) -> RLExportArtifacts:
        from intel.duckvec.env import DuckVecEnv, VelocityTaskCfg
        from intel.rl.ppo import PPO, PPOCfg
        from intel.rl.rollout import AsyncRolloutCollector, HybridRolloutCollector

        if spec.task not in self.supported_tasks:
            msg = f"Unsupported task {spec.task!r}; expected one of {self.supported_tasks}"
            raise ValueError(msg)

        device = _resolve_device(spec.device)
        threads = spec.num_threads or os.cpu_count() or 1
        out_dir = Path(spec.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(spec.seed)
        cfg = VelocityTaskCfg(
            task=spec.task,
            domain_randomization=spec.domain_randomization,
            curriculum=spec.curriculum,
            metal_gears=spec.metal_gears,
        )
        for rk, rv in (spec.extra.get("w_overrides") or {}).items():
            cfg.w[rk] = float(rv)
        max_ar_w = spec.extra.get("max_action_rate_w")
        env = DuckVecEnv(spec.num_envs, cfg, seed=spec.seed, num_threads=threads)
        try:
            obs = env.reset()
            cobs = env.critic_observation()
            rollout_mode = str(spec.extra.get("rollout_mode", "hybrid"))
            amp_bf16 = bool(spec.extra.get("amp_bf16", device == "xpu"))
            ppo = PPO(
                env.obs_dim,
                env.critic_dim,
                env.act_dim,
                spec.num_envs,
                device,
                PPOCfg(
                    mirror_loss_coeff=spec.mirror_loss_coeff,
                    amp_bf16=amp_bf16,
                    entropy_coef=float(spec.extra.get("entropy_coef", 0.01)),
                ),
            )
            collector = (
                HybridRolloutCollector(env, ppo)
                if rollout_mode == "hybrid"
                else AsyncRolloutCollector(env, ppo)
            )
            start_iter = 0
            if spec.resume_checkpoint is not None:
                ck = torch.load(spec.resume_checkpoint, map_location=ppo.device)
                ppo.ac.load_state_dict(ck["model"])
                if spec.extra.get("warm_start", False):
                    # Cross-task warm-start: keep weights & normalizers, reset iter counter,
                    # clamp exploration std into [min_std, max_std].
                    default_min = 0.75 if spec.task.startswith("roulade") else 0.35
                    min_std = float(spec.extra.get("warm_start_min_std", default_min))
                    max_std = spec.extra.get("warm_start_max_std")
                    with torch.no_grad():
                        ppo.ac.log_std.clamp_(
                            min=float(np.log(min_std)),
                            max=float(np.log(float(max_std))) if max_std is not None else None,
                        )
                    start_iter = 0
                else:
                    ppo.opt.load_state_dict(ck["opt"])
                    start_iter = int(ck["iter"]) + 1

            dev = ppo.device
            to = lambda x: torch.as_tensor(x, device=dev)  # noqa: E731
            recent_ret: list[float] = []
            recent_len: list[float] = []
            last_metrics: RLMetrics | None = None
            last_ckpt: Path | None = None
            onnx_path = out_dir / "policy.onnx"
            log_path = out_dir / "log.jsonl"

            with log_path.open("a", encoding="utf-8") as log:
                for it in range(start_iter, spec.max_iterations):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    cur = env.set_iteration(it)
                    if max_ar_w is not None and env.action_rate_weight < float(max_ar_w):
                        env.action_rate_weight = float(max_ar_w)
                        cur["action_rate_w"] = env.action_rate_weight
                    t0 = time.perf_counter()
                    env.term_sums = {}
                    if rollout_mode == "hybrid":
                        obs, cobs, r_ret, r_len, t_env = collector.collect(obs, cobs)
                    elif rollout_mode == "async":
                        obs, cobs, r_ret, r_len, t_env = collector.collect_async(obs, cobs)
                    else:
                        obs, cobs, r_ret, r_len, t_env = collector.collect_sync(obs, cobs)
                    recent_ret.extend(r_ret)
                    recent_len.extend(r_len)

                    t_collect = time.perf_counter() - t0
                    stats = ppo.update(to(cobs))
                    dt = time.perf_counter() - t0
                    recent_ret = recent_ret[-500:]
                    recent_len = recent_len[-500:]
                    steps = spec.num_envs * ppo.cfg.steps_per_env
                    terms = {
                        k: round(float(np.mean(v)) / ppo.cfg.steps_per_env, 4)
                        for k, v in env.term_sums.items()
                    }
                    metrics = RLMetrics(
                        iteration=it,
                        total_iterations=spec.max_iterations,
                        fps=round(steps / max(dt, 1e-6)),
                        env_s=round(t_env, 3),
                        learn_s=round(dt - t_collect, 3),
                        mean_return=float(np.mean(recent_ret)) if recent_ret else None,
                        mean_ep_len=float(np.mean(recent_len)) if recent_len else None,
                        policy_loss=float(stats["policy_loss"]),
                        value_loss=float(stats["value_loss"]),
                        entropy=float(stats["entropy"]),
                        kl=float(stats["kl"]),
                        lr=float(stats["lr"]),
                        action_std=float(stats["action_std"]),
                        mirror_loss=float(stats["mirror_loss"]),
                        reward_terms=terms,
                        curriculum={k: float(v) for k, v in cur.items()},
                    )
                    last_metrics = metrics
                    log.write(json.dumps({
                        "iter": metrics.iteration,
                        "fps": metrics.fps,
                        "env_s": metrics.env_s,
                        "learn_s": metrics.learn_s,
                        "mean_return": metrics.mean_return,
                        "mean_ep_len": metrics.mean_ep_len,
                        **stats,
                        "terms": terms,
                        "curriculum": cur,
                    }) + "\n")
                    log.flush()
                    if on_metrics is not None:
                        on_metrics(metrics)

                    if (it + 1) % spec.save_every == 0 or it == spec.max_iterations - 1:
                        last_ckpt = out_dir / f"model_{it}.pt"
                        torch.save(
                            {"model": ppo.ac.state_dict(), "opt": ppo.opt.state_dict(), "iter": it},
                            last_ckpt,
                        )
                        ppo.export_onnx(str(onnx_path))

            if not onnx_path.exists():
                ppo.export_onnx(str(onnx_path))

            manifest_path = out_dir / "manifest.json"
            is_sitstand = spec.task.startswith("sitstand")
            slot = "sitstand" if is_sitstand else ("stand" if spec.task.startswith("standup") else "walk")
            kind = "scripted" if is_sitstand else "perpetual"
            cmd_meta = (
                {"encoding": "posture_flag", "slot": "twist[0]", "stand": 0.0, "sit": 1.0}
                if is_sitstand
                else {"encoding": "constant", "idle": [0, 0, 0]}
            )
            manifest = {
                "schema_version": 2,
                "model_api": 1,
                "obs_len": 61,
                "action_len": 14,
                "robot": {
                    "model": "microduck",
                    "hw_rev": 1,
                    "servos": "xl330-mg" if spec.metal_gears else "xl330",
                    "control_hz": 50,
                },
                "name": spec.run_name,
                "kind": kind,
                "slot": slot,
                "entry_pose": "standing",
                "description": f"{spec.task} trained via Physical AI Studio (duckvec Intel CPU + XPU PPO).",
                "command": cmd_meta,
                "training": {
                    "engine": self.name,
                    "task_id": _task_id(spec.task),
                    "run": spec.run_name,
                    "checkpoint": last_metrics.iteration if last_metrics else 0,
                    "exported": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            ov_xml = _export_openvino_ir(onnx_path, out_dir) if spec.export_openvino else None
            return RLExportArtifacts(
                output_dir=out_dir,
                onnx_path=onnx_path,
                manifest_path=manifest_path,
                checkpoint_path=last_ckpt,
                openvino_xml_path=ov_xml,
                final_metrics=last_metrics,
            )
        finally:
            if "collector" in locals():
                collector.close()
            env.close()

    def evaluate(self, onnx_path: Path, spec: RLTaskSpec) -> dict[str, Any]:
        from intel.rl.evaluate import evaluate as eval_policy

        return eval_policy(str(onnx_path), envs=min(spec.num_envs, 64), dr=spec.domain_randomization)
