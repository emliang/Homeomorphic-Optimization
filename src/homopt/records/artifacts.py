"""Artifact and benchmark payload helpers."""

from __future__ import annotations

import csv
from copy import deepcopy
import io
import json
import os
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from homopt.records.comparison import build_single_instance_comparison_views
from homopt.utils.identity import canonicalize_identity, stable_fingerprint
from homopt.utils.io import atomic_save_numpy, atomic_write_text, ensure_dir


def artifact_root(output_dir):
    if output_dir is None:
        return None
    return ensure_dir(Path(output_dir) / "artifacts")


def artifact_ref(output_dir, path):
    if output_dir is None or path is None:
        return None
    output_path = Path(output_dir)
    artifact_path = Path(path)
    try:
        return str(artifact_path.relative_to(output_path))
    except ValueError:
        return os.path.relpath(artifact_path, output_path)


def artifact_mapping(output_dir, **named_paths):
    return {
        name: artifact_ref(output_dir, path)
        for name, path in named_paths.items()
        if path is not None
    }


def build_benchmark_payload(*, objective, feasible, artifacts=None, **metrics):
    return {
        "objective": objective,
        "feasible": feasible,
        "artifacts": dict(artifacts or {}),
        "metrics": dict(metrics),
    }


def build_visualize_only_benchmark_payload(
    *,
    previous_result,
    summaries,
    artifacts,
    requested_algorithms,
    algorithms=None,
    results_key="results",
):
    previous_metrics = dict(previous_result.get("metrics", {}) or {})
    carry_metrics = {
        key: value
        for key, value in previous_metrics.items()
        # The outer runner owns invocation timing, including a replay's timing.
        if key not in {results_key, "results", "algorithms", "requested_algorithms", "visualization_only", "elapsed_sec"}
    }
    effective_algorithms = list(algorithms or previous_metrics.get("algorithms") or [])
    replay_metrics = {
        **carry_metrics,
        results_key: summaries,
        "algorithms": effective_algorithms,
        "requested_algorithms": previous_metrics.get("requested_algorithms", list(requested_algorithms)),
        "visualization_only": True,
    }
    return build_benchmark_payload(
        objective=previous_result.get("objective", previous_metrics.get("objective")),
        feasible=previous_result.get("feasible", previous_metrics.get("feasible")),
        artifacts=artifacts,
        **replay_metrics,
    )


def save_json(path, payload):
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def save_numpy(path, payload):
    return atomic_save_numpy(path, payload, allow_pickle=True)


def save_text(path, text):
    return atomic_write_text(path, text, encoding="utf-8")


def write_csv(path, rows, fieldnames):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return atomic_write_text(path, buffer.getvalue(), encoding="utf-8")


COMPARISON_STORAGE_VERSION = 2
COMPARISON_IDENTITY_VERSION = 1


def build_comparison_run_identity(payload):
    """Build the immutable identity stored with incremental comparison records."""

    canonical_payload = canonicalize_identity(payload)
    return {
        "version": COMPARISON_IDENTITY_VERSION,
        "fingerprint": stable_fingerprint(payload),
        "payload": canonical_payload,
    }


def _build_algorithm_config_entry(config):
    """Return the effective configuration metadata for one active record."""

    return {
        "fingerprint": stable_fingerprint(config),
        "effective_config": canonicalize_identity(config),
    }


def _require_matching_comparison_run_identity(manifest, identity, path):
    stored_identity = manifest.get("run_identity")
    if not isinstance(stored_identity, dict):
        raise ValueError(
            f"Existing comparison artifacts at {path} lack a run identity. "
            "Rerun the comparison into a fresh output directory before adding methods."
        )
    if stored_identity.get("version") != COMPARISON_IDENTITY_VERSION:
        raise ValueError(
            f"Unsupported comparison run identity at {path}: "
            f"version={stored_identity.get('version')!r}; "
            f"expected {COMPARISON_IDENTITY_VERSION}."
        )
    if stored_identity.get("fingerprint") != identity["fingerprint"]:
        raise ValueError(
            f"Comparison artifact run identity mismatch at {path}. Existing records belong to "
            "a different base experiment; use a fresh output directory instead of merging them."
        )


def _require_current_comparison_manifest(manifest, path):
    version = manifest.get("version")
    if version not in (1, COMPARISON_STORAGE_VERSION):
        raise ValueError(
            f"Unsupported comparison artifact schema at {path}: version={version!r}; "
            f"expected {COMPARISON_STORAGE_VERSION}. Rerun the experiment to regenerate artifacts."
        )
    if version == 2 and (not manifest.get("generation") or not manifest.get("summary")):
        raise ValueError(f"Comparison manifest at {path} lacks its generation or summary reference.")


COMPARISON_RECORDS_DIRNAME = "records"
COMPARISON_MANIFEST_NAME = "manifest.json"
COMPARISON_SUMMARY_NAME = "summary.json"


def _safe_algorithm_filename(name):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    # Sanitizing alone aliases distinct names such as "A/B" and "A B".
    digest = stable_fingerprint({"algorithm": str(name)})[:16]
    return f"{safe or 'algorithm'}_{digest}.npy"


def _json_scalar(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.item()
        return None
    if hasattr(value, "item"):
        try:
            item = value.item()
        except Exception:
            return None
        if item is value:
            return None
        return _json_scalar(item)
    return None


def _slim_json_payload(payload, *, allow_sequences, context):
    """Validate the JSON boundary without silently dropping experiment data."""

    scalar = _json_scalar(payload)
    if scalar is not None or payload is None:
        return scalar
    if isinstance(payload, dict):
        normalized = {}
        for key, value in payload.items():
            normalized[str(key)] = _slim_json_payload(
                value,
                allow_sequences=allow_sequences,
                context=f"{context}.{key}",
            )
        return normalized
    if isinstance(payload, (list, tuple)):
        if not allow_sequences:
            raise TypeError(
                f"{context} contains a sequence. Comparison summaries must contain scalar metrics only; "
                "store trajectories in the per-method record."
            )
        return [
            _slim_json_payload(value, allow_sequences=True, context=f"{context}[{index}]")
            for index, value in enumerate(payload)
        ]
    raise TypeError(
        f"{context} has unsupported type {type(payload).__name__}. "
        "Store non-JSON experiment data in the per-method record."
    )


def slim_comparison_summary(summary):
    return _slim_json_payload(
        dict(summary or {}),
        allow_sequences=False,
        context="comparison summary",
    )


def comparison_storage_paths(output_dir):
    """Locate the active store, resolving v2 summaries through its manifest."""

    root = artifact_root(output_dir)
    if root is None:
        return None
    manifest_path = root / COMPARISON_MANIFEST_NAME
    manifest = _read_json_or_empty(manifest_path)
    summary_ref = manifest.get("summary")
    return {
        "root": root,
        "records_dir": root / COMPARISON_RECORDS_DIRNAME,
        "manifest": manifest_path,
        "summary": (
            _absolute_record_path(output_dir, summary_ref)
            if summary_ref is not None
            else root / COMPARISON_SUMMARY_NAME
        ),
    }


def _read_json_or_empty(path):
    if path is None or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_incremental_comparison_artifacts(output_dir, *, run_identity):
    """Check an existing comparison directory before expensive work starts.

    The identity deliberately covers only shared experiment state.  Per-method
    optimizer settings are tracked separately in ``algorithm_configs`` and may
    be replaced in place when that method is rerun.
    """

    if output_dir is None:
        return
    manifest_path = Path(output_dir) / "artifacts" / COMPARISON_MANIFEST_NAME
    if not manifest_path.exists():
        return
    manifest = _read_json_or_empty(manifest_path)
    if not manifest:
        raise ValueError(f"Missing comparison manifest artifact: {manifest_path}")
    _require_current_comparison_manifest(manifest, manifest_path)
    if run_identity is None:
        raise ValueError(
            "validate_incremental_comparison_artifacts requires run_identity when output_dir is set."
        )
    _require_matching_comparison_run_identity(
        manifest,
        build_comparison_run_identity(run_identity),
        manifest_path,
    )


def _merge_order(*groups):
    seen = set()
    merged_order = []
    for group in groups:
        for name in list(group or []):
            if name in seen:
                continue
            seen.add(name)
            merged_order.append(name)
    return merged_order


def ordered_algorithm_subset(available_algorithms, preferred_order=None):
    """Return available algorithms, optionally front-loaded by a preferred plot order."""

    available = list(available_algorithms or [])
    if preferred_order is None:
        return available
    preferred = [algorithm for algorithm in preferred_order if algorithm in available]
    preferred.extend(algorithm for algorithm in available if algorithm not in preferred)
    return preferred


def _absolute_record_path(output_dir, record_ref):
    path = Path(record_ref)
    if path.is_absolute():
        return path
    return Path(output_dir) / path


def _comparison_summary_path(output_dir, manifest):
    if manifest.get("version") == 2:
        return _absolute_record_path(output_dir, manifest["summary"])
    return Path(output_dir) / "artifacts" / COMPARISON_SUMMARY_NAME


def _require_matching_result_generation(result, manifest, output_dir):
    """A v2 replay needs the report published for this exact record generation."""

    generation = manifest.get("generation")
    if generation is None:  # Completed v1 artifacts predate generation tracking.
        return
    result_generation = (result.get("context") or {}).get("comparison_generation")
    if result_generation != generation:
        raise ValueError(
            f"Comparison result generation mismatch at {output_dir}: "
            "the active records have no matching completed result.json. "
            "Finish publishing the benchmark with run_and_record/save_result before replaying."
        )


def result_comparison_generation(output_dir, artifacts):
    """Resolve a result's generation only when it references the active summary."""

    manifest_ref = dict(artifacts or {}).get("manifest")
    if manifest_ref is None:
        return None
    manifest_path = _absolute_record_path(output_dir, manifest_ref)
    manifest = _read_json_or_empty(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"Missing comparison manifest artifact: {manifest_path}")
    _require_current_comparison_manifest(manifest, manifest_path)
    generation = manifest.get("generation")
    if generation is not None:
        summary_ref = artifacts.get("summary")
        if summary_ref is None or (
            _absolute_record_path(output_dir, summary_ref).resolve()
            != _comparison_summary_path(output_dir, manifest).resolve()
        ):
            raise ValueError(
                f"Comparison result generation mismatch at {output_dir}: "
                "the result does not reference the active manifest's summary."
            )
    return generation


def load_incremental_comparison_manifest(output_dir, *, expected_run_identity=None):
    """Load and validate the active comparison manifest without loading records."""

    if output_dir is None:
        raise ValueError("Loading an active comparison manifest requires output_dir.")
    paths = comparison_storage_paths(output_dir)
    manifest = _read_json_or_empty(paths["manifest"])
    if not manifest:
        raise FileNotFoundError(f"Missing comparison manifest artifact: {paths['manifest']}")
    _require_current_comparison_manifest(manifest, paths["manifest"])
    if expected_run_identity is not None:
        _require_matching_comparison_run_identity(
            manifest,
            build_comparison_run_identity(expected_run_identity),
            paths["manifest"],
        )
    return manifest


def read_method_mapping_configs(manifest, algorithms, *, mapping_algorithms):
    """Read the recorded map settings for active methods that require a map."""

    entries = (manifest or {}).get("algorithm_configs") or {}
    configs = {}
    for algorithm in algorithms:
        if algorithm not in mapping_algorithms:
            continue
        effective_config = entries.get(algorithm, {}).get("effective_config") or {}
        mapping = effective_config.get("mapping")
        if not isinstance(mapping, dict):
            raise RuntimeError(
                f"Active {algorithm} record is missing method-owned mapping provenance in manifest."
            )
        configs[algorithm] = deepcopy(mapping)
    return configs


def load_incremental_comparison_artifacts(
    output_dir,
    *,
    algorithms=None,
    expected_run_identity=None,
):
    """Load comparison records from the manifest-backed per-algorithm store."""

    if output_dir is None:
        raise ValueError("visualize_only=True requires output_dir so existing records can be loaded.")
    manifest = load_incremental_comparison_manifest(
        output_dir,
        expected_run_identity=expected_run_identity,
    )
    summary_path = _comparison_summary_path(output_dir, manifest)
    if manifest.get("version") == 2 and not summary_path.is_file():
        raise FileNotFoundError(f"Missing comparison summary artifact: {summary_path}")
    summaries = _read_json_or_empty(summary_path)
    result_path = Path(output_dir) / "result.json"
    previous_result = _read_json_or_empty(result_path)
    requested = list(algorithms or manifest.get("algorithms") or [])
    record_refs = dict(manifest.get("records") or {})
    missing = [name for name in requested if name not in record_refs]
    if missing:
        raise FileNotFoundError(
            "Missing comparison records for requested algorithms: "
            + ", ".join(str(name) for name in missing)
        )
    records = {}
    for name in requested:
        record_path = _absolute_record_path(output_dir, record_refs[name])
        if not record_path.exists():
            raise FileNotFoundError(f"Missing comparison record for {name}: {record_path}")
        records[name] = np.load(record_path, allow_pickle=True).item()
    loaded_summaries = {name: summaries.get(name, {}) for name in requested}
    return records, loaded_summaries, previous_result, manifest


def load_visualize_only_comparison_artifacts(
    output_dir,
    *,
    algorithms=None,
    plot_algorithm_order=None,
    expected_run_identity=None,
):
    """Load existing comparison state for a visualize-only benchmark pass."""

    records, summaries, previous_result, manifest = load_incremental_comparison_artifacts(
        output_dir,
        algorithms=algorithms,
        expected_run_identity=expected_run_identity,
    )
    _require_matching_result_generation(previous_result, manifest, output_dir)
    stored_algorithms = list(records.keys()) or list(manifest.get("algorithms") or algorithms or [])
    return {
        "records": records,
        "summaries": summaries,
        "previous_result": previous_result,
        "manifest": manifest,
        "artifacts": dict(previous_result.get("artifacts", {}) or {}),
        "stored_algorithms": stored_algorithms,
        "plot_algorithms": ordered_algorithm_subset(stored_algorithms, plot_algorithm_order),
        "metrics": dict(previous_result.get("metrics", {}) or {}),
    }


def save_incremental_comparison_artifacts(
    output_dir,
    *,
    records,
    summaries,
    algorithm_order=None,
    manifest_metadata=None,
    run_identity=None,
    algorithm_configs=None,
):
    """Save comparison records per algorithm and keep a lightweight manifest/summary.

    ``run_identity`` must capture the shared instance and comparison settings.
    It deliberately excludes the selected method list so compatible partial
    method runs can be added later, while preventing records from distinct
    instances/configurations from being merged into one result directory.

    Each supplied record replaces the same algorithm's active reference.
    ``algorithm_configs`` stores the exact effective optimizer configuration
    for those replacements.  Config entries for untouched algorithms remain
    unchanged. Records and summaries are immutable; the manifest publishes
    their complete generation in one atomic replacement. If a caller rewrites a record
    without providing its configuration, any previous configuration entry for
    that record is removed rather than falsely claiming it is still current.
    """

    records = dict(records or {})
    summaries = dict(summaries or {})
    algorithm_configs = dict(algorithm_configs or {})
    unexpected_configs = sorted(set(algorithm_configs) - set(records))
    if unexpected_configs:
        raise ValueError(
            "algorithm_configs may only describe records written in the same call; "
            f"unexpected entries: {unexpected_configs}"
        )
    config_entries = {
        algorithm: _build_algorithm_config_entry(config)
        for algorithm, config in algorithm_configs.items()
    }
    validated_summaries = {
        algorithm: slim_comparison_summary(summary)
        for algorithm, summary in summaries.items()
    }
    validated_manifest_metadata = (
        None
        if manifest_metadata is None
        else _slim_json_payload(
            manifest_metadata,
            allow_sequences=True,
            context="manifest metadata",
        )
    )

    root_paths = comparison_storage_paths(output_dir)
    if root_paths is None:
        comparison_views = build_single_instance_comparison_views(
            validated_summaries,
            route="iterative",
            runtime_key="total_iter_time",
        )
        return {}, comparison_views, records, validated_summaries

    old_manifest = _read_json_or_empty(root_paths["manifest"])
    if old_manifest:
        _require_current_comparison_manifest(old_manifest, root_paths["manifest"])
    if run_identity is None:
        raise ValueError(
            "save_incremental_comparison_artifacts requires run_identity when output_dir is set. "
            "Pass the shared problem and comparison configuration used by every method."
        )
    identity = build_comparison_run_identity(run_identity)
    if old_manifest:
        _require_matching_comparison_run_identity(old_manifest, identity, root_paths["manifest"])
    old_summaries = _read_json_or_empty(_comparison_summary_path(output_dir, old_manifest))
    old_record_refs = dict(old_manifest.get("records") or {})
    old_algorithm_configs = dict(old_manifest.get("algorithm_configs") or {})
    records_dir = root_paths["records_dir"]
    generation = uuid4().hex
    generation_dir = records_dir / generation
    generation_dir.mkdir(parents=True, exist_ok=True)

    record_refs = dict(old_record_refs)
    slim_summaries = dict(old_summaries)
    active_algorithm_configs = {
        algorithm: config
        for algorithm, config in old_algorithm_configs.items()
        if algorithm in old_record_refs
    }
    for algorithm, record in records.items():
        record_path = generation_dir / _safe_algorithm_filename(algorithm)
        save_numpy(record_path, record)
        record_refs[algorithm] = artifact_ref(output_dir, record_path)
        if algorithm in config_entries:
            active_algorithm_configs[algorithm] = config_entries[algorithm]
        else:
            active_algorithm_configs.pop(algorithm, None)
        summary = dict(validated_summaries.get(algorithm, {}))
        summary["record_path"] = record_refs[algorithm]
        slim_summaries[algorithm] = summary

    stored_algorithms = _merge_order(
        old_manifest.get("algorithms"),
        algorithm_order,
        records.keys(),
        record_refs.keys(),
    )
    stored_algorithms = [name for name in stored_algorithms if name in record_refs]
    manifest = {
        "version": COMPARISON_STORAGE_VERSION,
        "generation": generation,
        "summary": artifact_ref(output_dir, generation_dir / COMPARISON_SUMMARY_NAME),
        "run_identity": identity,
        "algorithms": stored_algorithms,
        "records": {name: record_refs[name] for name in stored_algorithms},
    }
    stored_algorithm_configs = {
        name: active_algorithm_configs[name]
        for name in stored_algorithms
        if name in active_algorithm_configs
    }
    if stored_algorithm_configs:
        manifest["algorithm_configs"] = stored_algorithm_configs
    metadata = old_manifest.get("metadata")
    if validated_manifest_metadata is not None:
        metadata = validated_manifest_metadata
    if metadata is not None:
        manifest["metadata"] = metadata
    merged_records = {}
    for algorithm in stored_algorithms:
        if algorithm in records:
            merged_records[algorithm] = records[algorithm]
            continue
        record_path = _absolute_record_path(output_dir, record_refs[algorithm])
        if not record_path.is_file():
            raise FileNotFoundError(f"Missing comparison record for {algorithm}: {record_path}")
        merged_records[algorithm] = np.load(record_path, allow_pickle=True).item()
    merged_summaries = {name: slim_summaries[name] for name in stored_algorithms if name in slim_summaries}
    comparison_views = build_single_instance_comparison_views(
        merged_summaries,
        route="iterative",
        runtime_key="total_iter_time",
    )
    summary_path = _comparison_summary_path(output_dir, manifest)
    save_json(summary_path, merged_summaries)
    # Every referenced file is immutable. A failed write leaves the previous
    # manifest and all of its records, summaries, and configs intact.
    save_json(root_paths["manifest"], manifest)

    artifacts = {
        "records": artifact_ref(output_dir, records_dir),
        "records_dir": artifact_ref(output_dir, records_dir),
        "manifest": artifact_ref(output_dir, root_paths["manifest"]),
        "summary": artifact_ref(output_dir, summary_path),
    }
    return artifacts, comparison_views, merged_records, merged_summaries


def save_table_artifacts(
    output_dir,
    *,
    base_name,
    rows,
    fieldnames,
    markdown_text=None,
    json_key="summary_json",
    csv_key="summary_csv",
    markdown_key="summary_markdown",
):
    root = artifact_root(output_dir)
    if root is None:
        return {}, None, None, None
    json_path = save_json(root / f"{base_name}.json", rows)
    csv_path = write_csv(root / f"{base_name}.csv", rows, fieldnames=fieldnames)
    markdown_path = None
    if markdown_text is not None:
        markdown_path = save_text(root / f"{base_name}.md", markdown_text)
    artifacts = artifact_mapping(
        output_dir,
        **{
            json_key: json_path,
            csv_key: csv_path,
            markdown_key: markdown_path,
        },
    )
    return artifacts, json_path, csv_path, markdown_path


__all__ = [
    "artifact_mapping",
    "artifact_ref",
    "artifact_root",
    "build_comparison_run_identity",
    "build_benchmark_payload",
    "build_visualize_only_benchmark_payload",
    "comparison_storage_paths",
    "load_incremental_comparison_manifest",
    "load_incremental_comparison_artifacts",
    "load_visualize_only_comparison_artifacts",
    "ordered_algorithm_subset",
    "result_comparison_generation",
    "save_incremental_comparison_artifacts",
    "save_json",
    "save_numpy",
    "save_table_artifacts",
    "save_text",
    "slim_comparison_summary",
    "validate_incremental_comparison_artifacts",
    "write_csv",
]
