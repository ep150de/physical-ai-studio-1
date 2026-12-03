# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Process worker that executes vectorized RL training jobs via physicalai.rl.RLEngine."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from core.settings import get_settings
from db import get_async_db_session_ctx
from schemas.base_job import JobStatus, JobType
from schemas.rl_job import RLTrainJobPayload
from services.job_service import JobService
from workers.base import ProcessWorker

if TYPE_CHECKING:
    import multiprocessing as mp
    from multiprocessing.synchronize import Event as EventClass
    from uuid import UUID

    from physicalai.rl.spec import RLMetrics


class RLTrainingWorker(ProcessWorker):
    """Short-lived child process executing a single RL training job."""

    def __init__(
        self,
        job_id: UUID,
        stop_event: EventClass,
        cancel_event: EventClass,
        queue: mp.Queue,
    ) -> None:
        super().__init__(stop_event=stop_event, name=f"rl-training-{job_id}")
        self._job_id = job_id
        self._cancel_event = cancel_event
        self._queue = queue

    async def run_loop(self, context: None) -> None:  # noqa: ARG002
        from physicalai.rl import RLTaskSpec, get_rl_engine

        async with get_async_db_session_ctx() as session:
            service = JobService(session)
            job = await service.claim_pending_job(self._job_id, JobType.RL_TRAINING)
            if job is None:
                logger.info("RL job {} is no longer pending; exiting worker", self._job_id)
                return
            payload = RLTrainJobPayload.model_validate(job.payload)

        output_dir = Path(get_settings().data_dir) / "projects" / str(payload.project_id) / "rl_runs" / str(self._job_id)
        spec = RLTaskSpec(
            task=payload.task,
            robot_type=payload.robot_type,
            num_envs=payload.num_envs,
            max_iterations=payload.max_iterations,
            save_every=payload.save_every,
            device=payload.device,
            num_threads=payload.num_threads,
            seed=payload.seed,
            domain_randomization=payload.domain_randomization,
            curriculum=payload.curriculum,
            metal_gears=payload.metal_gears,
            mirror_loss_coeff=payload.mirror_loss_coeff,
            resume_checkpoint=Path(payload.resume_checkpoint) if payload.resume_checkpoint else None,
            output_dir=output_dir,
            run_name=payload.model_name,
            export_openvino=payload.export_openvino,
        )

        loop = asyncio.get_running_loop()

        def on_metrics(metrics: RLMetrics) -> None:
            summary = {
                "iteration": metrics.iteration,
                "fps": metrics.fps,
                "mean_return": metrics.mean_return,
                "mean_ep_len": metrics.mean_ep_len,
                "kl": metrics.kl,
                "lr": metrics.lr,
                "action_std": metrics.action_std,
                "reward_terms": metrics.reward_terms,
                "curriculum": metrics.curriculum,
            }
            msg = f"Iter {metrics.iteration + 1}/{metrics.total_iterations} | {metrics.fps} fps"
            if metrics.mean_return is not None:
                msg += f" | ret={metrics.mean_return:.2f}"
            asyncio.run_coroutine_threadsafe(
                self._update_progress(metrics.progress_pct, msg, summary),
                loop,
            )

        try:
            engine = get_rl_engine(payload.engine)
            artifacts = await asyncio.to_thread(
                engine.run,
                spec,
                on_metrics=on_metrics,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set() or self.should_stop():
                await self._finish(JobStatus.CANCELED, "RL training canceled by user", None)
                return
            extra = {
                "onnx_path": str(artifacts.onnx_path),
                "manifest_path": str(artifacts.manifest_path),
                "checkpoint_path": str(artifacts.checkpoint_path) if artifacts.checkpoint_path else None,
                "openvino_xml_path": str(artifacts.openvino_xml_path) if artifacts.openvino_xml_path else None,
            }
            await self._finish(JobStatus.COMPLETED, f"Exported {artifacts.onnx_path.name}", extra)
        except Exception as exc:
            logger.exception("RL training job {} failed", self._job_id)
            await self._finish(JobStatus.FAILED, f"RL training failed: {exc}", None)

    async def _update_progress(self, progress: int, message: str, extra_info: dict) -> None:
        async with get_async_db_session_ctx() as session:
            service = JobService(session)
            await service.update_job_status(
                self._job_id,
                JobStatus.RUNNING,
                progress=progress,
                message=message,
                extra_info=extra_info,
            )

    async def _finish(self, status: JobStatus, message: str, extra_info: dict | None) -> None:
        async with get_async_db_session_ctx() as session:
            service = JobService(session)
            await service.update_job_status(
                self._job_id,
                status,
                progress=100 if status == JobStatus.COMPLETED else None,
                message=message,
                extra_info=extra_info,
            )
