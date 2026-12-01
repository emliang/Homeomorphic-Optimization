"""Shared runtime context for experiment execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import platform
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch


def _runtime_metadata():
    cuda_available = bool(torch.cuda.is_available())
    cuda_devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            cuda_devices.append(torch.cuda.get_device_name(index))
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_count": len(cuda_devices),
        "cuda_devices": cuda_devices,
    }


@dataclass
class ExperimentContext:
    """Execution context propagated by script entrypoints."""

    entrypoint: str
    name: Optional[str] = None
    seed: Optional[int] = None
    device: Optional[str] = None
    requested_device: Optional[str] = None
    effective_device: Optional[str] = None
    device_resolution_reason: Optional[str] = None
    dtype: Optional[str] = None
    output_dir: Optional[str] = None
    runtime: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return {key: value for key, value in payload.items() if value is not None}

    @classmethod
    def from_script(cls, name: str, params: Mapping[str, Any], output_dir):
        params = dict(params or {})
        return cls(
            entrypoint="script",
            name=name,
            seed=params.get("seed"),
            device=params.get("effective_device", params.get("device")),
            requested_device=params.get("requested_device", params.get("device")),
            effective_device=params.get("effective_device", params.get("device")),
            device_resolution_reason=params.get("device_resolution_reason"),
            dtype=params.get("dtype"),
            output_dir=str(Path(output_dir)),
            runtime=_runtime_metadata(),
        )
