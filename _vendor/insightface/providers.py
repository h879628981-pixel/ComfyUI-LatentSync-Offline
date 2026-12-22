"""Shared ONNX Runtime provider selection for InsightFace inference."""

from __future__ import annotations

import threading
from collections.abc import Sequence

from .. import onnxruntime


DEFAULT_PROVIDER_PRIORITY = (
    "CoreMLExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)
_CUDA_PRELOAD_LOCK = threading.Lock()
_CUDA_PRELOAD_COMPLETE = False


def preload_cuda_libraries(providers: Sequence[object]) -> None:
    """Ask ORT to discover CUDA/cuDNN installed in the active environment."""

    global _CUDA_PRELOAD_COMPLETE
    names = [
        str(provider[0] if isinstance(provider, tuple) else provider)
        for provider in providers
    ]
    if _CUDA_PRELOAD_COMPLETE or "CUDAExecutionProvider" not in names:
        return
    preload = getattr(onnxruntime, "preload_dlls", None)
    if not callable(preload):
        return
    with _CUDA_PRELOAD_LOCK:
        if _CUDA_PRELOAD_COMPLETE:
            return
        preload()
        _CUDA_PRELOAD_COMPLETE = True
