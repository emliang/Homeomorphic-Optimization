"""Standardized experiment result helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
from typing import Any, Dict, Optional

import numpy as np

from homopt.records.artifacts import result_comparison_generation
from homopt.utils.io import atomic_write_text


@dataclass
class ExperimentResult:
    name: str
    objective: Optional[float] = None
    feasible: Optional[bool] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def save_result(result: ExperimentResult, output_dir, config=None):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    generation = result_comparison_generation(output_path, result.artifacts)
    if generation is not None:
        previous_generation = result.context.get("comparison_generation")
        if previous_generation not in (None, generation):
            raise ValueError("Comparison result generation mismatch: cannot publish a stale result.")
        result.context["comparison_generation"] = generation

    result_path = output_path / 'result.json'
    result_payload = _json_safe(result.to_dict())
    if config is not None:
        config_file = output_path / 'config.json'
        atomic_write_text(
            config_file,
            json.dumps(_json_safe(config), indent=2, sort_keys=True),
        )

    # result.json is the run-level commit marker and is therefore replaced last.
    atomic_write_text(result_path, json.dumps(result_payload, indent=2, sort_keys=True))

    return result_path


def load_result(output_dir):
    output_path = Path(output_dir)
    payload = json.loads((output_path / 'result.json').read_text())
    generation = result_comparison_generation(output_path, payload.get("artifacts"))
    if generation is not None and (payload.get("context") or {}).get("comparison_generation") != generation:
        raise ValueError("Comparison result generation mismatch: result.json is not the active completed run.")
    return ExperimentResult(**payload)
