# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Physical AI Studio catalog plugin for Pollen Robotics MicroDuck."""

from .plugin import (
    MICRODUCK_JOINTS,
    MAX_ONNX_BYTES,
    MicroDuckPayload,
    MicroDuckProbe,
    register,
    validate_microduck_onnx,
)

__all__ = [
    "MAX_ONNX_BYTES",
    "MICRODUCK_JOINTS",
    "MicroDuckPayload",
    "MicroDuckProbe",
    "register",
    "validate_microduck_onnx",
]
