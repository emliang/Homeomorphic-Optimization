"""Bootstrap and re-export shared helpers for script experiment entrypoints."""

from pathlib import Path
import os
import sys


def _find_repo_root(start):
    for path in (start, *start.parents):
        if (path / "src" / "homopt").exists():
            return path
    raise RuntimeError(f"Could not locate HomOPT repo root from {start}")


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
MPLCONFIGDIR = REPO_ROOT / "results" / "_cache" / "matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from homopt.experiments.script_runtime import (  # noqa: E402
    convex_problem_scale_label,
    make_benchmark_entrypoint as _make_benchmark_entrypoint,
    merge_param_layers,
    merge_params,
    run_script_cli,
    script_family as _script_family,
)
from homopt.experiments.common.naming import sanitize_label, scale_label  # noqa: E402


def script_family(script_file):
    return _script_family(script_file, scripts_root=SCRIPTS_ROOT)


def make_benchmark_entrypoint(
    name,
    benchmark,
    params,
    *,
    output_dir=None,
    family=None,
    instances=None,
    label_builder=None,
):
    return _make_benchmark_entrypoint(
        name,
        benchmark,
        params,
        repo_root=REPO_ROOT,
        output_dir=output_dir,
        family=family,
        instances=instances,
        label_builder=label_builder,
    )


__all__ = [
    "convex_problem_scale_label",
    "make_benchmark_entrypoint",
    "merge_param_layers",
    "merge_params",
    "run_script_cli",
    "script_family",
    "sanitize_label",
    "scale_label",
]
