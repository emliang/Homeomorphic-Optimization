"""Runtime helpers for directly runnable experiment scripts."""

from __future__ import annotations

from argparse import ArgumentParser
import copy
from pathlib import Path

import torch

from homopt.experiments import default_script_output_dir, record_script_run
from homopt.experiments.common.config import deep_merged
from homopt.experiments.common.naming import labeled_run_name, sanitize_label, scale_label


_CUDA_FALLBACK_WARNED = set()
_DEVICE_PROVENANCE_KEYS = {
    "requested_device",
    "effective_device",
    "device_resolution_reason",
}
SCRIPT_ONLY_PARAM_KEYS = {"result_label", "scale_label", *_DEVICE_PROVENANCE_KEYS}


def _warn_cuda_fallback(original, replacement, reason):
    key = (str(original), str(replacement), reason)
    if key in _CUDA_FALLBACK_WARNED:
        return
    _CUDA_FALLBACK_WARNED.add(key)
    print(
        f"[HomOPT scripts] Resolved device={original!r} to device={replacement!r} "
        f"because {reason}."
    )


def _device_with_cuda_fallback(value):
    if isinstance(value, torch.device):
        device_text = str(value)
    else:
        device_text = str(value).strip().lower() if value is not None else ""
    if not device_text:
        return value
    if device_text == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        _warn_cuda_fallback(value, "cpu", "CUDA is unavailable")
        return "cpu"
    # Explicit requests are never downgraded.  Device construction/allocation
    # will fail loudly if the requested backend or index is unavailable.
    return value


def _device_resolution(value, replacement):
    requested = str(value)
    effective = str(replacement)
    payload = {
        "requested": requested,
        "effective": effective,
        "mode": "auto" if requested.strip().lower() == "auto" else "explicit",
    }
    if requested.strip().lower() == "auto":
        payload["reason"] = (
            "CUDA is available; selected cuda:0."
            if effective.startswith("cuda")
            else "CUDA is unavailable; selected cpu."
        )
    return payload


def merge_params(base, overrides=None):
    """Deep-merge overrides without resolving runtime policy."""

    return deep_merged(base, overrides)


def merge_param_layers(*layers):
    """Deep-merge multiple config layers without resolving runtime policy."""

    result = {}
    for layer in layers:
        result = deep_merged(result, layer)
    return result


def apply_runtime_device_fallback(params):
    """Resolve the script's top-level ``device='auto'`` and record its provenance.

    Nested dictionaries are benchmark-owned configuration, not a second device
    policy surface.  Rewriting them recursively made otherwise inert metadata
    alter the active configuration and obscured which device the benchmark
    itself consumes.
    """

    normalized = copy.deepcopy(params or {})
    if not isinstance(normalized, dict):
        return normalized
    for key in _DEVICE_PROVENANCE_KEYS:
        normalized.pop(key, None)
    if "device" not in normalized:
        return normalized
    requested = normalized["device"]
    effective = _device_with_cuda_fallback(requested)
    normalized["device"] = effective
    provenance = _device_resolution(requested, effective)
    normalized["requested_device"] = provenance["requested"]
    normalized["effective_device"] = provenance["effective"]
    if provenance.get("reason"):
        normalized["device_resolution_reason"] = provenance["reason"]
    return normalized


def convex_problem_scale_label(params):
    """Build a convex experiment label from the final problem dimensions."""

    pieces = [
        str((params or {}).get("problem_type", "socp")),
        f"n{int(params['n_var'])}",
    ]
    n_linear = int((params or {}).get("n_linear_cons", 0) or 0)
    n_soc = int((params or {}).get("n_soc_cons", 0) or 0)
    n_qua = int((params or {}).get("n_qua_cons", 0) or 0)
    n_eq = int((params or {}).get("n_lin_eq", 0) or 0)
    if n_linear:
        pieces.append(f"lin{n_linear}")
    if n_soc:
        pieces.append(f"soc{n_soc}")
    if n_qua:
        pieces.append(f"q{n_qua}")
    if n_eq:
        pieces.append(f"eq{n_eq}")
    return "_".join(pieces)


def script_family(script_file, *, scripts_root):
    """Return the experiment family from a script path under scripts/."""

    path = Path(script_file).resolve()
    try:
        relative = path.relative_to(Path(scripts_root).resolve())
    except ValueError as exc:
        raise ValueError(f"Script path is not under scripts/: {path}") from exc
    return relative.parts[0]


def _script_output_dir(name, *, repo_root, output_root=None, family=None):
    root = Path(repo_root) / output_root if output_root is not None else Path(repo_root) / "results"
    if family is not None:
        root = root / str(family)
    return default_script_output_dir(name, output_root=root)


def result_subfolder_label(params):
    """Return the run-level subfolder label for script outputs."""

    explicit_label = (params or {}).get("result_label")
    if explicit_label:
        return sanitize_label(explicit_label, fallback="")
    label = scale_label(params, fallback="")
    if label:
        return label
    problem_type = (params or {}).get("problem_type")
    if problem_type:
        return sanitize_label(problem_type, fallback="")
    return ""


def benchmark_params(params):
    """Return params intended for the package benchmark call, excluding script metadata."""

    return {
        key: value
        for key, value in dict(params or {}).items()
        if key not in SCRIPT_ONLY_PARAM_KEYS
    }


def _script_run_output_dir(name, *, repo_root, params=None, output_root=None, family=None):
    output_dir = _script_output_dir(name, repo_root=repo_root, output_root=output_root, family=family)
    label = result_subfolder_label(params)
    return output_dir / label if label else output_dir


def _labeled_child_output_dir(parent_output_dir, params=None):
    label = result_subfolder_label(params)
    parent = Path(parent_output_dir)
    return parent / label if label else parent


def _labeled_params(base_params, label, overrides=None, *, label_builder=None):
    params = apply_runtime_device_fallback(merge_params(base_params, overrides or {}))
    if label:
        params["scale_label"] = str(label)
    elif label_builder is not None:
        params["scale_label"] = label_builder(params)
    return params


def make_benchmark_entrypoint(
    name,
    benchmark,
    params,
    *,
    repo_root,
    output_dir=None,
    family=None,
    instances=None,
    label_builder=None,
):
    """Build a benchmark runner with optional output redirection on `main`."""

    if instances is None:
        runtime_params = apply_runtime_device_fallback(params)
        target_output_dir = output_dir or _script_run_output_dir(
            name,
            repo_root=repo_root,
            params=runtime_params,
            family=family,
        )

        def _run(run_dir):
            return benchmark(output_dir=run_dir, **benchmark_params(runtime_params))

        def run():
            return _run(target_output_dir)

        def main(*, output_dir=None):
            run_dir = target_output_dir if output_dir is None else Path(output_dir)
            return record_script_run(
                name=name,
                params=runtime_params,
                run_fn=lambda: _run(run_dir),
                output_dir=run_dir,
            )

        return run, main, target_output_dir

    base_params = params
    target_output_dir = output_dir or _script_output_dir(name, repo_root=repo_root, family=family)

    def run(label=None, overrides=None):
        return _record_labeled_benchmark_instance(
            name,
            benchmark,
            base_params,
            label,
            overrides,
            label_builder=label_builder,
            parent_output_dir=target_output_dir,
        )

    def main(selected_instances=None, *, output_dir=None):
        return _record_labeled_benchmark_instances(
            name,
            benchmark,
            base_params,
            instances if selected_instances is None else selected_instances,
            label_builder=label_builder,
            parent_output_dir=target_output_dir if output_dir is None else Path(output_dir),
        )

    return run, main, target_output_dir


def run_script_cli(main, argv=None):
    """Run an experiment from the command line with an optional result directory."""

    parser = ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write results here. Multi-instance scripts create a subdirectory for each instance.",
    )
    args = parser.parse_args(argv)
    return main(output_dir=args.output_dir)


def _record_labeled_benchmark_instance(
    name,
    benchmark,
    base_params,
    label,
    overrides=None,
    *,
    label_builder=None,
    parent_output_dir,
):
    params = _labeled_params(base_params, label, overrides, label_builder=label_builder)
    run_name = labeled_run_name(name, params)
    output_dir = _labeled_child_output_dir(parent_output_dir, params=params)

    def _run():
        return benchmark(output_dir=output_dir, **benchmark_params(params))

    return record_script_run(
        name=run_name,
        params=params,
        run_fn=_run,
        output_dir=output_dir,
    )


def _record_labeled_benchmark_instances(
    name,
    benchmark,
    base_params,
    instances,
    *,
    label_builder=None,
    parent_output_dir,
):
    if not instances:
        return [
            _record_labeled_benchmark_instance(
                name,
                benchmark,
                base_params,
                None,
                None,
                label_builder=label_builder,
                parent_output_dir=parent_output_dir,
            )
        ]
    results = []
    for index, instance in enumerate(instances):
        if not isinstance(instance, (tuple, list)) or len(instance) != 2:
            raise ValueError(
                "Each benchmark instance must be a (scale_label, overrides) pair; "
                f"entry {index} is {instance!r}."
            )
        label, overrides = instance
        display_params = merge_params(base_params, overrides or {})
        display_label = label or (label_builder(display_params) if label_builder is not None else "unlabeled")
        print(f"\n=== Running {display_label} ===")
        results.append(
            _record_labeled_benchmark_instance(
                name,
                benchmark,
                base_params,
                label,
                overrides,
                label_builder=label_builder,
                parent_output_dir=parent_output_dir,
            )
        )
    return results


__all__ = [
    "SCRIPT_ONLY_PARAM_KEYS",
    "apply_runtime_device_fallback",
    "benchmark_params",
    "convex_problem_scale_label",
    "make_benchmark_entrypoint",
    "merge_param_layers",
    "merge_params",
    "result_subfolder_label",
    "run_script_cli",
    "script_family",
]
