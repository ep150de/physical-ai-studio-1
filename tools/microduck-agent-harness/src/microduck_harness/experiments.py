# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lineage-tracked RL experiment runner and structured telemetry query engine."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentRecord:
    """Persisted metadata & lineage for one agent-driven RL experiment."""

    run_id: str
    task: str
    output_dir: str
    created_at: str
    config: dict[str, Any]
    parent_run_id: str | None = None
    config_diff: dict[str, dict[str, Any]] = field(default_factory=dict)
    hypothesis: str = ""
    status: str = "created"
    onnx_path: str | None = None
    manifest_path: str | None = None
    final_metrics: dict[str, Any] | None = None


class ExperimentStore:
    """File-backed index of RL experiments with parent lineage and config diffs."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "experiments.json"

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.is_file():
            return {}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save(self, data: dict[str, dict[str, Any]]) -> None:
        self.index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get(self, run_id: str) -> ExperimentRecord | None:
        raw = self._load().get(run_id)
        return ExperimentRecord(**raw) if raw is not None else None

    def list_all(self) -> list[ExperimentRecord]:
        return [ExperimentRecord(**v) for v in self._load().values()]

    def upsert(self, record: ExperimentRecord) -> None:
        data = self._load()
        data[record.run_id] = asdict(record)
        self._save(data)


def _diff_configs(parent_cfg: dict[str, Any], child_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    diff: dict[str, dict[str, Any]] = {}
    for key in sorted(set(parent_cfg) | set(child_cfg)):
        if parent_cfg.get(key) != child_cfg.get(key):
            diff[key] = {"before": parent_cfg.get(key), "after": child_cfg.get(key)}
    return diff


def run_experiment(
    *,
    root_dir: Path,
    run_id: str,
    task: str = "velocity_rough_backlash",
    num_envs: int = 1024,
    max_iterations: int = 500,
    save_every: int = 250,
    device: str = "auto",
    num_threads: int | None = None,
    seed: int = 0,
    domain_randomization: bool = True,
    curriculum: bool = True,
    metal_gears: bool = True,
    mirror_loss_coeff: float = 0.5,
    export_openvino: bool = False,
    resume_checkpoint: Path | None = None,
    warm_start: bool = False,
    warm_start_std: float | None = None,
    entropy_coef: float = 0.01,
    w_overrides: dict[str, float] | None = None,
    max_action_rate_w: float | None = None,
    parent_run_id: str | None = None,
    hypothesis: str = "",
) -> dict[str, Any]:
    """Launch a lineage-tracked MicroDuck RL experiment via MicroDuckRLEngine."""
    from physicalai.rl import RLTaskSpec
    from physicalai_microduck_rl_plugin import MicroDuckRLEngine

    store = ExperimentStore(root_dir)
    out_dir = Path(root_dir) / run_id
    config = {
        "task": task,
        "num_envs": num_envs,
        "max_iterations": max_iterations,
        "save_every": save_every,
        "device": device,
        "num_threads": num_threads,
        "seed": seed,
        "domain_randomization": domain_randomization,
        "curriculum": curriculum,
        "metal_gears": metal_gears,
        "mirror_loss_coeff": mirror_loss_coeff,
        "export_openvino": export_openvino,
        "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        "warm_start": warm_start,
        "warm_start_std": warm_start_std,
        "entropy_coef": entropy_coef,
        "w_overrides": w_overrides or {},
        "max_action_rate_w": max_action_rate_w,
    }
    config_diff: dict[str, dict[str, Any]] = {}
    if parent_run_id:
        parent = store.get(parent_run_id)
        if parent is not None:
            config_diff = _diff_configs(parent.config, config)

    rec = ExperimentRecord(
        run_id=run_id,
        task=task,
        output_dir=str(out_dir),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config=config,
        parent_run_id=parent_run_id,
        config_diff=config_diff,
        hypothesis=hypothesis,
        status="running",
    )
    store.upsert(rec)

    spec = RLTaskSpec(
        task=task,
        num_envs=num_envs,
        max_iterations=max_iterations,
        save_every=save_every,
        device=device,
        num_threads=num_threads,
        seed=seed,
        domain_randomization=domain_randomization,
        curriculum=curriculum,
        metal_gears=metal_gears,
        mirror_loss_coeff=mirror_loss_coeff,
        resume_checkpoint=Path(resume_checkpoint) if resume_checkpoint else None,
        output_dir=out_dir,
        run_name=run_id,
        export_openvino=export_openvino,
        extra={
            "warm_start": warm_start,
            **({"warm_start_min_std": warm_start_std, "warm_start_max_std": warm_start_std}
               if warm_start_std is not None else {}),
            "entropy_coef": entropy_coef,
            "w_overrides": w_overrides or {},
            "max_action_rate_w": max_action_rate_w,
        },
    )
    engine = MicroDuckRLEngine()
    try:
        artifacts = engine.run(spec)
        rec.status = "completed"
        rec.onnx_path = str(artifacts.onnx_path)
        rec.manifest_path = str(artifacts.manifest_path)
        if artifacts.final_metrics is not None:
            fm = artifacts.final_metrics
            rec.final_metrics = {
                "iteration": fm.iteration,
                "fps": fm.fps,
                "mean_return": fm.mean_return,
                "mean_ep_len": fm.mean_ep_len,
                "kl": fm.kl,
                "lr": fm.lr,
                "action_std": fm.action_std,
                "reward_terms": fm.reward_terms,
                "curriculum": fm.curriculum,
            }
        store.upsert(rec)
    except Exception as exc:
        rec.status = f"failed: {exc}"
        store.upsert(rec)
        raise

    return asdict(rec)


def query_telemetry(run_dir: Path, *, last_n: int = 20) -> dict[str, Any]:
    """Parse `log.jsonl` into a structured diagnostic summary for AI agents."""
    log_path = Path(run_dir) / "log.jsonl"
    if not log_path.is_file():
        msg = f"Telemetry log not found: {log_path}"
        raise FileNotFoundError(msg)

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return {"run_dir": str(run_dir), "num_iterations": 0, "anomalies": ["empty_log"]}

    window = rows[-max(1, last_n):]
    latest = rows[-1]
    returns = [r["mean_return"] for r in window if r.get("mean_return") is not None]
    ep_lens = [r["mean_ep_len"] for r in window if r.get("mean_ep_len") is not None]
    fps_vals = [r["fps"] for r in window if r.get("fps") is not None]
    kls = [r["kl"] for r in window if r.get("kl") is not None]

    anomalies: list[str] = []
    if latest.get("kl", 0.0) > 0.05:
        anomalies.append(f"high_kl:{latest['kl']:.4f}")
    if latest.get("action_std", 1.0) > 2.0:
        anomalies.append(f"exploding_action_std:{latest['action_std']:.2f}")
    if returns and len(returns) >= 4 and returns[-1] < returns[0] * 0.8 and returns[0] > 0:
        anomalies.append("declining_return")
    if latest.get("terms", {}).get("self_collisions", 0.0) > 0.1:
        anomalies.append("high_self_collisions")

    return {
        "run_dir": str(run_dir),
        "num_iterations": len(rows),
        "latest_iter": latest.get("iter"),
        "mean_fps": round(sum(fps_vals) / len(fps_vals), 1) if fps_vals else 0.0,
        "latest_return": latest.get("mean_return"),
        "window_mean_return": round(sum(returns) / len(returns), 3) if returns else None,
        "latest_ep_len": latest.get("mean_ep_len"),
        "window_mean_ep_len": round(sum(ep_lens) / len(ep_lens), 1) if ep_lens else None,
        "latest_kl": round(float(latest.get("kl", 0.0)), 5),
        "window_mean_kl": round(sum(kls) / len(kls), 5) if kls else 0.0,
        "latest_lr": latest.get("lr"),
        "latest_action_std": latest.get("action_std"),
        "latest_reward_terms": latest.get("terms", {}),
        "latest_curriculum": latest.get("curriculum", {}),
        "anomalies": anomalies,
    }


def compare_experiments(root_dir: Path, run_ids: list[str]) -> dict[str, Any]:
    """Compare multiple tracked RL runs side-by-side by return, ep_len, FPS, and config diff."""
    store = ExperimentStore(root_dir)
    entries = []
    for rid in run_ids:
        rec = store.get(rid)
        if rec is None:
            entries.append({"run_id": rid, "found": False})
            continue
        telem = None
        if (Path(rec.output_dir) / "log.jsonl").is_file():
            telem = query_telemetry(Path(rec.output_dir))
        entries.append({
            "run_id": rid,
            "found": True,
            "status": rec.status,
            "task": rec.task,
            "parent_run_id": rec.parent_run_id,
            "config_diff": rec.config_diff,
            "hypothesis": rec.hypothesis,
            "telemetry": telem,
        })
    return {"experiments": entries}
