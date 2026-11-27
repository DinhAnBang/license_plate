"""Shared ONNX Runtime session configuration for CPU and CUDA inference."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import onnxruntime as ort


def default_providers() -> list[str]:
    """Return available providers prioritizing CUDA when present."""

    available = ort.get_available_providers()
    providers: list[str] = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def build_session_options(providers: Sequence[str]) -> ort.SessionOptions:
    """Configure ONNX Runtime options to avoid multi-session CPU spin contention."""

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if "CUDAExecutionProvider" not in providers:
        # Each ONNX session creates its own busy-spinning intra-op pool by default.
        # Interleaving VehicleDetector and PlateDetector causes severe core thrashing
        # unless spinning is disabled and threads are capped near physical cores.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        cpu_count = os.cpu_count() or 4
        options.intra_op_num_threads = max(2, min(8, cpu_count // 2))
        options.inter_op_num_threads = 1
    return options


def create_onnx_session(
    model_path: Path,
    providers: Sequence[str] | None = None,
    *,
    allow_cuda_fallback: bool = False,
) -> ort.InferenceSession:
    """Create one optimized ONNX Runtime session with optional CUDA fallback."""

    selected = list(providers) if providers else default_providers()
    options = build_session_options(selected)
    try:
        return ort.InferenceSession(str(model_path), sess_options=options, providers=selected)
    except Exception:
        if not allow_cuda_fallback or "CUDAExecutionProvider" not in selected:
            raise
        cpu_providers = ["CPUExecutionProvider"]
        return ort.InferenceSession(
            str(model_path),
            sess_options=build_session_options(cpu_providers),
            providers=cpu_providers,
        )


__all__ = ["build_session_options", "create_onnx_session", "default_providers"]
