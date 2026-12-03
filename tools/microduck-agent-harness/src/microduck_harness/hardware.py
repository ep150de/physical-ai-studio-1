# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Intel hardware/software capability probe and RL sizing recommender."""

from __future__ import annotations

import os
import platform
from typing import Any


def probe_hardware() -> dict[str, Any]:
    """Inspect local Intel CPU, PyTorch XPU, OpenVINO, and MuJoCo capabilities.

    Returns recommended `device`, `num_threads`, and `num_envs` tailored to
    Intel Core Ultra (Arc iGPU) laptops and Intel Arc B-series workstations.
    """
    cpu_count = os.cpu_count() or 1
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_threads": cpu_count,
        "torch_version": None,
        "xpu_available": False,
        "xpu_devices": [],
        "openvino_available": False,
        "openvino_devices": [],
        "mujoco_version": None,
        "onnxruntime_version": None,
        "cuda_required": False,
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            info["xpu_available"] = True
            devs = []
            for idx in range(torch.xpu.device_count()):
                props = torch.xpu.get_device_properties(idx)
                devs.append({
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                })
            info["xpu_devices"] = devs
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = str(exc)

    try:
        import openvino as ov

        info["openvino_available"] = True
        info["openvino_devices"] = list(ov.Core().available_devices)
    except Exception:  # noqa: BLE001
        info["openvino_available"] = False

    try:
        import mujoco

        info["mujoco_version"] = mujoco.__version__
    except Exception:  # noqa: BLE001
        pass

    try:
        import onnxruntime as ort

        info["onnxruntime_version"] = ort.__version__
    except Exception:  # noqa: BLE001
        pass

    # Sizing recommendation for duckvec CPU physics + XPU PPO:
    # - Core Ultra mobile (<=12 threads, Arc iGPU): 1024-2048 envs balances L3 cache & XPU batching.
    # - Arc B-series / Xeon workstation (>=16 threads): 2048-4096 envs maximizes throughput.
    rec_device = "xpu" if info["xpu_available"] else "cpu"
    if cpu_count >= 16:
        rec_envs = 4096
    elif cpu_count >= 8:
        rec_envs = 2048
    else:
        rec_envs = 512

    info["recommended"] = {
        "device": rec_device,
        "num_threads": cpu_count,
        "num_envs": rec_envs,
    }
    return info
