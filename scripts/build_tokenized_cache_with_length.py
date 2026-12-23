#!/usr/bin/env python3
"""Build or migrate a LlamaFactory tokenized cache with a persisted length column.

The script supports PT and SFT YAML files.  If ``--source-cache`` is supplied,
it migrates that existing cache to the configured or explicitly selected output.
Otherwise it reuses the configured cache when present, or invokes LlamaFactory's
normal preprocessing pipeline when absent.
The final cache is written through a sibling temporary directory and renamed
only after schema, row-count, full length, and provenance checks pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Features, Value, load_from_disk
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "length_cache_manifest.json"
MANIFEST_SCHEMA_VERSION = 2
PT_EXP2_DATASET = "BrickNet-PT-exp2-text8m"
PT_EXP2_EXPECTED_ROWS = 7_698_261
PT_EXP2_EVAL_DATASET = "BrickNet-PT-exp2-text-val1000"
PT_EXP2_EVAL_EXPECTED_ROWS = 1_000
PT_EXP2_EVAL_SCHEMA_VERSION = 1
PT_EXP2_EVAL_EXPERIMENT = "PT-exp2-text8m"
PT_EXP2_EVAL_ROLE = "official_style_pt_loss_validation"
PT_EXP2_EVAL_SEED = 0
PT_EXP2_MODEL = "Qwen/Qwen3.5-0.8B"
PT_EXP2_MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
PT_EXP2_SNAPSHOT = (
    Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
    / "snapshots"
    / PT_EXP2_MODEL_REVISION
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_config(path: Path) -> dict[str, Any]:
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"config is not a mapping: {path}")
    return config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _builder_script_sha256() -> str:
    return _sha256(Path(__file__).resolve())


def _json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _dataset_names(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return [item.strip() for item in value if item.strip()]
    raise ValueError(f"dataset selection must be a string or list of strings, got {value!r}")


def _package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": sys.version.split()[0]}
    for package in ("llamafactory", "datasets", "transformers", "pyarrow", "omegaconf"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def _git_state() -> dict[str, Any]:
    result: dict[str, Any] = {"root": str(ROOT), "commit": None, "dirty": None, "status_sha256": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short", "--untracked-files=no"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return result
    result.update({"commit": commit, "dirty": bool(status), "status_sha256": _json_sha256(status)})
    return result


def _dataset_registry_contract(config: dict[str, Any]) -> dict[str, Any]:
    train_datasets = _dataset_names(config.get("dataset"))
    eval_datasets = _dataset_names(config.get("eval_dataset"))
    selected = list(dict.fromkeys([*train_datasets, *eval_datasets]))
    dataset_dir = _resolve(config.get("dataset_dir", "data")).resolve()
    registry_path = dataset_dir / "dataset_info.json"
    entries: dict[str, Any] = {}
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        if not isinstance(registry, dict):
            raise ValueError(f"dataset registry is not a mapping: {registry_path}")
        entries = {name: registry.get(name) for name in selected}
    elif PT_EXP2_DATASET in train_datasets:
        raise FileNotFoundError(f"PT-exp2 dataset registry is missing: {registry_path}")
    return {
        "train": train_datasets,
        "eval": eval_datasets,
        "dataset_dir": str(dataset_dir),
        "registry": str(registry_path),
        # Only selected entries are bound. Unrelated registry additions must
        # not stale an already-built cache.
        "selected_entries": entries,
        "selected_entries_sha256": _json_sha256(entries),
    }


def _strict_int(value: Any, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}, got {value!r}")
    return value


def _strict_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 hex string, got {value!r}")
    return value


def _resolve_registry_file(dataset_contract: dict[str, Any], dataset_name: str) -> Path:
    """Resolve a selected registry file against the dataset directory."""
    entry = dataset_contract["selected_entries"].get(dataset_name)
    if not isinstance(entry, dict) or not isinstance(entry.get("file_name"), str):
        raise ValueError(f"{dataset_name} has no valid file_name in the dataset registry")
    dataset_dir = Path(dataset_contract["dataset_dir"]).resolve()
    return (dataset_dir / entry["file_name"]).resolve(strict=False)


def _pt_exp2_snapshot_contract() -> dict[str, Any]:
    """Return the local snapshot of the pinned revision without any hub access."""
    snapshot = PT_EXP2_SNAPSHOT.resolve()
    if not snapshot.is_dir():
        raise FileNotFoundError(f"PT-exp2 model snapshot is missing: {snapshot}")
    return {
        "path": str(snapshot),
        "revision": PT_EXP2_MODEL_REVISION,
    }


def _inspect_pt_exp2_shards(
    manifest_path: Path,
    manifest: dict[str, Any],
    registered: Path,
    expected_rows: int,
) -> dict[str, Any]:
    """Check the canonical manifest structure and return its declared evidence.

    Shard contents are not read here; the manifest's declared rows, bytes and
    hashes are recorded as provenance only.
    """
    stats = manifest.get("stats")
    if not isinstance(stats, dict):
        raise ValueError("PT-exp2 canonical manifest has no valid stats object")
    declared_rows = _strict_int(stats.get("unique_rows"), "stats.unique_rows")
    if declared_rows != expected_rows:
        raise ValueError(
            f"PT-exp2 canonical row count is {declared_rows!r}, expected {expected_rows}"
        )

    audit = manifest.get("audit")
    if not isinstance(audit, dict):
        raise ValueError("PT-exp2 canonical manifest has no valid audit object")
    if audit.get("completed") is not True:
        raise ValueError("PT-exp2 canonical manifest audit is not completed")
    if audit.get("parse_eligible") is not True:
        raise ValueError("PT-exp2 canonical manifest audit is not parse-eligible")
    if audit.get("eligible") is not True:
        raise ValueError("PT-exp2 canonical manifest audit is not eligible")
    if type(audit.get("rows_audited")) is not int or audit.get("rows_audited") != declared_rows:
        raise ValueError("PT-exp2 canonical manifest audit row count is stale")
    if "expected_rows" in audit and (
        type(audit.get("expected_rows")) is not int or audit.get("expected_rows") != declared_rows
    ):
        raise ValueError("PT-exp2 canonical manifest audit expected row count is stale")
    if audit.get("parse_errors") != []:
        raise ValueError("PT-exp2 canonical manifest audit contains parse errors")

    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("PT-exp2 canonical manifest has no shards")
    names: list[str] = []
    shard_evidence: list[dict[str, Any]] = []
    for index, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise ValueError(f"PT-exp2 canonical shard {index} is not an object")
        name = shard.get("file")
        # ``Path.name`` alone is not sufficient on POSIX because a backslash
        # is an ordinary character there; reject both path separator forms.
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or name != Path(name).name
            or "/" in name
            or "\\" in name
            or "\x00" in name
        ):
            raise ValueError(f"PT-exp2 canonical shard {index} has an unsafe basename: {name!r}")
        if name in names:
            raise ValueError(f"PT-exp2 canonical shard names are duplicated: {name!r}")
        if not name.endswith(".jsonl"):
            raise ValueError(f"PT-exp2 canonical shard is not JSONL: {name!r}")
        rows = _strict_int(shard.get("rows"), f"shards[{index}].rows")
        byte_count = _strict_int(shard.get("bytes"), f"shards[{index}].bytes")
        names.append(name)
        shard_evidence.append(
            {"file": name, "rows": rows, "bytes": byte_count, "sha256": shard.get("sha256")}
        )
    if names != sorted(names):
        raise ValueError("PT-exp2 canonical shard list is not in deterministic order")
    total_rows = sum(item["rows"] for item in shard_evidence)
    if total_rows != declared_rows:
        raise ValueError(
            f"PT-exp2 canonical shard rows total {total_rows:,} != declared {declared_rows:,}"
        )

    if not registered.is_dir():
        raise FileNotFoundError(f"PT-exp2 registered train view is missing: {registered}")
    view_names = sorted(path.name for path in registered.iterdir())
    if view_names != names:
        raise ValueError("PT-exp2 registered train view does not match the canonical shard set")

    canonical_root = manifest_path.parent.resolve()
    canonical_names = sorted(path.name for path in canonical_root.glob("part-*.jsonl"))
    if canonical_names != names:
        raise ValueError("PT-exp2 canonical directory does not match the declared shard set")
    for name in names:
        canonical_shard = canonical_root / name
        view_shard = registered / name
        if not canonical_shard.is_file():
            raise ValueError(f"PT-exp2 canonical shard is missing: {canonical_shard}")
        if not view_shard.is_file() or view_shard.resolve() != canonical_shard.resolve():
            raise ValueError(f"PT-exp2 train view shard is not bound to its canonical shard: {view_shard}")

    return {
        "rows": declared_rows,
        "bytes": sum(item["bytes"] for item in shard_evidence),
        "shards": len(shard_evidence),
        "shard_evidence": shard_evidence,
        "ordered_corpus_sha256": manifest.get("ordered_corpus_sha256"),
        "shard_set_sha256": manifest.get("shard_set_sha256"),
        "dataset_sha256": manifest.get("dataset_sha256"),
    }


def _pt_exp2_canonical_contract(dataset_contract: dict[str, Any]) -> dict[str, Any] | None:
    if PT_EXP2_DATASET not in dataset_contract["train"]:
        return None
    entry = dataset_contract["selected_entries"].get(PT_EXP2_DATASET)
    if not isinstance(entry, dict) or not isinstance(entry.get("file_name"), str):
        raise ValueError(f"{PT_EXP2_DATASET} has no valid file_name in the dataset registry")
    registered = Path(entry["file_name"])
    if not registered.is_absolute():
        registered = Path(dataset_contract["dataset_dir"]) / registered
    registered = registered.resolve()
    manifest_path = registered.parent / "text8m" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"PT-exp2 canonical manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"PT-exp2 canonical manifest is not a mapping: {manifest_path}")
    live = _inspect_pt_exp2_shards(
        manifest_path,
        manifest,
        registered,
        PT_EXP2_EXPECTED_ROWS,
    )
    snapshot = _pt_exp2_snapshot_contract()
    return {
        "dataset": PT_EXP2_DATASET,
        "registered_train_view": str(registered),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
        **live,
        "audit": {
            "completed": True,
            "parse_eligible": True,
            "eligible": True,
            "rows_audited": live["rows"],
            "parse_errors": [],
        },
        "snapshot": snapshot,
        "audit_eligible": True,
    }


def _inspect_pt_exp2_eval_file(path: Path, expected_rows: int) -> dict[str, Any]:
    """Hash and strictly parse the small PT loss validation JSONL."""
    digest = hashlib.sha256()
    rows = 0
    byte_count = 0
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            digest.update(raw)
            byte_count += len(raw)
            rows += 1
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"PT-exp2 eval JSONL row {line_number} is invalid") from exc
            if type(row) is not dict or set(row) != {"text"} or type(row["text"]) is not str:
                raise ValueError(
                    f"PT-exp2 eval JSONL row {line_number} must contain only a text string"
                )
    if rows != expected_rows:
        raise ValueError(f"PT-exp2 eval JSONL has {rows} rows, expected {expected_rows}")
    return {"rows": rows, "bytes": byte_count, "sha256": digest.hexdigest()}


def _pt_exp2_eval_contract(dataset_contract: dict[str, Any]) -> dict[str, Any] | None:
    """Bind the live VAL1000 file and its sidecar for the strict PT path."""
    if PT_EXP2_DATASET not in dataset_contract["train"]:
        return None
    if dataset_contract["eval"] != [PT_EXP2_EVAL_DATASET]:
        raise ValueError(
            f"PT-exp2 eval_dataset must be exactly [{PT_EXP2_EVAL_DATASET!r}], "
            f"got {dataset_contract['eval']!r}"
        )

    eval_path = _resolve_registry_file(dataset_contract, PT_EXP2_EVAL_DATASET)
    if eval_path.suffix != ".jsonl":
        raise ValueError(f"PT-exp2 eval file must be JSONL: {eval_path}")
    if not eval_path.is_file():
        raise FileNotFoundError(f"PT-exp2 eval file is missing: {eval_path}")
    live = _inspect_pt_exp2_eval_file(eval_path, PT_EXP2_EVAL_EXPECTED_ROWS)

    sidecar_path = eval_path.with_suffix(".manifest.json")
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"PT-exp2 eval sidecar is missing: {sidecar_path}")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"PT-exp2 eval sidecar is invalid: {sidecar_path}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"PT-exp2 eval sidecar is not a mapping: {sidecar_path}")

    if (
        type(sidecar.get("schema_version")) is not int
        or sidecar.get("schema_version") != PT_EXP2_EVAL_SCHEMA_VERSION
    ):
        raise ValueError("PT-exp2 eval sidecar schema_version is not 1")
    if sidecar.get("experiment") != PT_EXP2_EVAL_EXPERIMENT:
        raise ValueError("PT-exp2 eval sidecar experiment is not PT-exp2-text8m")
    if sidecar.get("role") != PT_EXP2_EVAL_ROLE:
        raise ValueError("PT-exp2 eval sidecar role is not official_style_pt_loss_validation")
    if type(sidecar.get("seed")) is not int or sidecar.get("seed") != PT_EXP2_EVAL_SEED:
        raise ValueError("PT-exp2 eval sidecar seed is not 0")
    if (
        type(sidecar.get("rows")) is not int
        or sidecar.get("rows") != PT_EXP2_EVAL_EXPECTED_ROWS
    ):
        raise ValueError("PT-exp2 eval sidecar rows is not 1000")
    declared_output_sha = _strict_sha256(
        sidecar.get("output_sha256"), "PT-exp2 eval sidecar output_sha256"
    )
    if declared_output_sha != live["sha256"]:
        raise ValueError("PT-exp2 eval sidecar output_sha256 does not match the live JSONL")
    if sidecar.get("not_val511_overfit") is not True:
        raise ValueError("PT-exp2 eval sidecar not_val511_overfit must be true")

    sidecar_bytes = sidecar_path.stat().st_size
    return {
        "dataset": PT_EXP2_EVAL_DATASET,
        "path": str(eval_path),
        **live,
        "manifest": str(sidecar_path),
        "manifest_bytes": sidecar_bytes,
        "manifest_sha256": _sha256(sidecar_path),
        "manifest_contract": {
            "schema_version": PT_EXP2_EVAL_SCHEMA_VERSION,
            "experiment": PT_EXP2_EVAL_EXPERIMENT,
            "role": PT_EXP2_EVAL_ROLE,
            "seed": PT_EXP2_EVAL_SEED,
            "rows": PT_EXP2_EVAL_EXPECTED_ROWS,
            "output": str(eval_path),
            "output_sha256": live["sha256"],
            "not_val511_overfit": True,
        },
    }


def _input_contract(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    dataset_contract = _dataset_registry_contract(config)
    model_name = config.get("model_name_or_path")
    model_revision = config.get("model_revision", "main")
    eval_dataset = _pt_exp2_eval_contract(dataset_contract)
    canonical = _pt_exp2_canonical_contract(dataset_contract)
    if canonical is not None:
        if model_name != PT_EXP2_MODEL:
            raise ValueError(f"PT-exp2 model must be {PT_EXP2_MODEL!r}, got {model_name!r}")
        if model_revision != PT_EXP2_MODEL_REVISION:
            raise ValueError(f"PT-exp2 model_revision must be {PT_EXP2_MODEL_REVISION!r}, got {model_revision!r}")
    model_contract = {
        "name_or_path": model_name,
        "revision": model_revision,
        "revision_explicit": "model_revision" in config,
    }
    if canonical is not None:
        model_contract["snapshot"] = canonical["snapshot"]
        canonical = {key: value for key, value in canonical.items() if key != "snapshot"}
    return {
        "config": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "model": model_contract,
        "dataset": dataset_contract,
        "preprocessing": {
            "stage": config.get("stage"),
            "template": config.get("template"),
            "cutoff_len": config.get("cutoff_len"),
            "packing": config.get("packing", False),
        },
        "canonical_dataset": canonical,
        "eval_dataset": eval_dataset,
    }


def _cache_datasets(path: Path) -> DatasetDict:
    loaded = load_from_disk(str(path))
    return DatasetDict({"train": loaded}) if isinstance(loaded, Dataset) else loaded


def _cache_schema(datasets: DatasetDict) -> dict[str, list[str]]:
    return {split: dataset.column_names for split, dataset in datasets.items()}


def _detailed_schema(datasets: DatasetDict) -> dict[str, Any]:
    return {
        split: {"columns": dataset.column_names, "features": dataset.features.to_dict()}
        for split, dataset in datasets.items()
    }


def _feature_dtype(dataset: Dataset, column: str) -> str:
    feature = dataset.features[column]
    return str(getattr(feature, "dtype", feature))


def _full_length_validation(dataset: Dataset, length_column: str, input_column: str) -> dict[str, Any]:
    declared = dataset.data.column(length_column)
    actual = pc.list_value_length(dataset.data.column(input_column))
    mismatch = pc.fill_null(pc.not_equal(declared, actual), True)
    mismatch_count = int(pc.sum(mismatch.cast("int64")).as_py() or 0)
    return {
        "method": "pyarrow.compute.list_value_length",
        "rows": len(dataset),
        "mismatch_count": mismatch_count,
        "eligible": mismatch_count == 0,
    }


def _recorded_length_validation_clean(recorded: Any, datasets: DatasetDict) -> bool:
    """Whether the manifest records a clean full length scan of every split."""
    if not isinstance(recorded, dict) or set(recorded) != set(datasets):
        return False
    return all(
        isinstance(item, dict)
        and item.get("eligible") is True
        and item.get("mismatch_count") == 0
        and item.get("rows") == len(datasets[split])
        for split, item in recorded.items()
    )


def _pt_exp2_eval_split(datasets: DatasetDict) -> str:
    """Return the current LlamaFactory validation split for strict PT caches."""
    candidates = [split for split in datasets if split == "validation" or split.startswith("validation_")]
    if len(candidates) != 1:
        raise ValueError(
            "PT-exp2 tokenized cache must contain exactly one validation split "
            f"(validation or validation_*), got {candidates!r}"
        )
    split = candidates[0]
    if len(datasets[split]) != PT_EXP2_EVAL_EXPECTED_ROWS:
        raise ValueError(
            f"PT-exp2 tokenized cache eval split {split!r} has {len(datasets[split])} rows, "
            f"expected {PT_EXP2_EVAL_EXPECTED_ROWS}"
        )
    return split


# Manifest fields compared by ``check_cache``.  Absolute paths and content
# hashes are recorded in the manifest as provenance but are not compared.
_CONTRACT_COMPARED_KEYS = {
    "model": ("name_or_path", "revision"),
    "dataset": ("train", "eval", "selected_entries"),
    "canonical_dataset": ("dataset", "rows", "bytes", "shards", "shard_evidence", "audit", "audit_eligible"),
    "eval_dataset": ("dataset", "rows", "bytes", "manifest_contract"),
}


def _entry_without_path_prefix(entry: Any) -> Any:
    """Keep only the last two segments of a registry entry's ``file_name``.

    The directory prefix is spelled differently on each machine, and as an
    absolute path in registries written before they moved to relative paths.
    The file it names is the same; every other key of the entry is compared.
    """
    if not isinstance(entry, dict) or not isinstance(entry.get("file_name"), str):
        return entry
    return {**entry, "file_name": "/".join(Path(entry["file_name"]).parts[-2:])}


def _comparable(field: str, value: Any) -> Any:
    """Project one manifest field onto the keys that ``check_cache`` compares."""
    keys = _CONTRACT_COMPARED_KEYS.get(field)
    if keys is None or not isinstance(value, dict):
        return value
    result = {key: value.get(key) for key in keys}
    if field == "dataset" and isinstance(result["selected_entries"], dict):
        result["selected_entries"] = {
            name: _entry_without_path_prefix(entry) for name, entry in result["selected_entries"].items()
        }
    if field == "canonical_dataset" and isinstance(result["shard_evidence"], list):
        result["shard_evidence"] = [
            {key: item_value for key, item_value in item.items() if key != "sha256"}
            if isinstance(item, dict)
            else item
            for item in result["shard_evidence"]
        ]
    if field == "eval_dataset" and isinstance(result["manifest_contract"], dict):
        result["manifest_contract"] = {
            key: item_value
            for key, item_value in result["manifest_contract"].items()
            if key not in {"output", "output_sha256"}
        }
    return result


def check_cache(
    path: Path,
    length_column: str,
    input_column: str = "input_ids",
    *,
    config_path: Path | None = None,
    require_manifest: bool = False,
    full_length_validation: bool = False,
) -> dict[str, Any]:
    """Validate cache structure and, when supplied, its persisted input contract.

    Callers that gate training should pass ``config_path`` and
    ``require_manifest=True``.  Every row's length is rescanned only with
    ``full_length_validation``; the builder does that once after a build.
    Without it, a required manifest must record that scan as clean.
    """
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_dir(),
        "length_column": length_column,
        "input_column": input_column,
        "eligible": False,
    }
    if not path.is_dir():
        result["error"] = "CACHE_MISSING"
        return result

    try:
        datasets = _cache_datasets(path)
        schema = _cache_schema(datasets)
    except Exception as exc:
        result["error"] = f"CACHE_LOAD_FAILED: {exc}"
        return result

    result["schema"] = schema
    if "train" not in schema:
        result["error"] = "TRAIN_SPLIT_MISSING"
        return result
    elif input_column not in schema["train"]:
        result["error"] = "INPUT_COLUMN_MISSING"
        return result
    elif length_column not in schema["train"]:
        result["error"] = "LENGTH_COLUMN_MISSING"
        return result

    contract: dict[str, Any] | None = None
    strict_manifest = require_manifest
    if config_path is not None:
        try:
            config_path = config_path.resolve()
            contract = _input_contract(config_path, _load_config(config_path))
        except Exception as exc:
            result["error"] = f"CACHE_CONTRACT_INPUT_INVALID: {type(exc).__name__}: {exc}"
            return result
        strict_manifest = strict_manifest or contract["canonical_dataset"] is not None

    pt_eval_split: str | None = None
    if contract is not None and contract["canonical_dataset"] is not None:
        try:
            pt_eval_split = _pt_exp2_eval_split(datasets)
        except ValueError as exc:
            result["error"] = f"PT_EXP2_EVAL_SPLIT_INVALID: {exc}"
            return result

    result["train_rows"] = len(datasets["train"])
    result["length_dtype"] = _feature_dtype(datasets["train"], length_column)
    # ``require_manifest`` is the explicit strict gate when no YAML is
    # available; with a YAML, the PT canonical contract is the strict gate.
    must_validate_all_lengths = full_length_validation
    if must_validate_all_lengths:
        try:
            if pt_eval_split is None:
                validation = _full_length_validation(datasets["train"], length_column, input_column)
            else:
                validation = {
                    split: _full_length_validation(datasets[split], length_column, input_column)
                    for split in ("train", pt_eval_split)
                }
        except Exception as exc:
            result["error"] = f"FULL_LENGTH_VALIDATION_FAILED: {type(exc).__name__}: {exc}"
            return result
        result["length_validation"] = validation
        eligible = validation["eligible"] if pt_eval_split is None else all(
            split_validation["eligible"] for split_validation in validation.values()
        )
        if not eligible:
            result["error"] = "LENGTH_VALUE_MISMATCH"
            return result

    manifest_path = path / MANIFEST_NAME
    result["manifest_path"] = str(manifest_path)
    if config_path is None:
        if require_manifest:
            if not manifest_path.is_file():
                result["error"] = "CACHE_MANIFEST_MISSING"
                return result
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                result["error"] = f"CACHE_MANIFEST_INVALID: {exc}"
                return result
            if not isinstance(manifest, dict):
                result["error"] = "CACHE_MANIFEST_INVALID"
                return result
            mismatches = []
            if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
                mismatches.append("schema_version")
            if manifest.get("kind") != "llamafactory_tokenized_cache_with_length":
                mismatches.append("kind")
            if mismatches:
                result["contract_mismatches"] = mismatches
                result["error"] = "CACHE_MANIFEST_CONTRACT_MISMATCH"
                return result
        result["eligible"] = True
        return result

    assert contract is not None
    if not manifest_path.is_file():
        if strict_manifest:
            result["error"] = "CACHE_MANIFEST_MISSING"
            return result
        result["eligible"] = True
        return result
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result["error"] = f"CACHE_MANIFEST_INVALID: {exc}"
        return result
    result["manifest_sha256"] = _sha256(manifest_path)
    if not isinstance(manifest, dict):
        result["error"] = "CACHE_MANIFEST_INVALID"
        return result
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION and not strict_manifest:
        result["legacy_manifest"] = True
        result["eligible"] = True
        return result

    mismatches: list[str] = []
    expected = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "kind": "llamafactory_tokenized_cache_with_length",
        "model": contract["model"],
        "dataset": contract["dataset"],
        "preprocessing": contract["preprocessing"],
        "canonical_dataset": contract["canonical_dataset"],
        "input_column": input_column,
        "length_column": length_column,
        "length_dtype": result["length_dtype"],
        "train_rows": result["train_rows"],
    }
    if contract["eval_dataset"] is not None:
        expected["eval_dataset"] = contract["eval_dataset"]
    if pt_eval_split is not None:
        expected["eval_split"] = pt_eval_split
    for field, expected_value in expected.items():
        if _comparable(field, manifest.get(field)) != _comparable(field, expected_value):
            mismatches.append(field)
    manifest_stats = manifest.get("stats", {})
    stats_train = manifest_stats.get("train") if isinstance(manifest_stats, dict) else None
    if not isinstance(stats_train, dict) or stats_train.get("rows") != result["train_rows"]:
        mismatches.append("stats.train.rows")
    if must_validate_all_lengths:
        live_stats = {split: _length_stats(dataset, length_column) for split, dataset in datasets.items()}
        if manifest.get("stats") != live_stats:
            mismatches.append("stats")
        live_validations = {
            split: _full_length_validation(dataset, length_column, input_column)
            for split, dataset in datasets.items()
        }
        if manifest.get("length_validation") != live_validations:
            mismatches.append("length_validation")
        live_samples = {
            split: _validate_lengths(dataset, length_column, input_column) for split, dataset in datasets.items()
        }
        if manifest.get("sampled_validation_rows") != live_samples:
            mismatches.append("sampled_validation_rows")
    elif strict_manifest and not _recorded_length_validation_clean(manifest.get("length_validation"), datasets):
        mismatches.append("length_validation")
    if manifest.get("dataset_schema") != _detailed_schema(datasets):
        mismatches.append("dataset_schema")
    if mismatches:
        result["contract_mismatches"] = sorted(set(mismatches))
        result["error"] = "CACHE_MANIFEST_CONTRACT_MISMATCH"
        return result
    result["contract_verified"] = True
    result["eligible"] = True
    return result


def _add_length(
    dataset: Dataset,
    length_column: str,
    input_column: str,
    batch_size: int,
    num_proc: int,
    cache_file: Path,
) -> Dataset:
    if input_column not in dataset.column_names:
        raise ValueError(f"input column {input_column!r} is missing from {dataset.column_names}")
    if length_column in dataset.column_names:
        return dataset

    features = Features({**dataset.features, length_column: Value("int32")})

    def compute_lengths(batch: dict[str, list[Any]]) -> dict[str, np.ndarray]:
        return {length_column: np.fromiter((len(ids) for ids in batch[input_column]), dtype=np.int32)}

    return dataset.map(
        compute_lengths,
        batched=True,
        batch_size=batch_size,
        num_proc=num_proc,
        features=features,
        cache_file_name=str(cache_file),
        desc=f"Adding {length_column} column",
    )


def _length_stats(dataset: Dataset, length_column: str) -> dict[str, int | float | None]:
    column = dataset.data.column(length_column)
    if not len(dataset):
        return {"rows": 0, "nulls": 0, "non_nulls": 0, "sum": 0, "min": None, "max": None, "mean": None}
    bounds = pc.min_max(column).as_py()
    total = pc.sum(column).as_py()
    non_nulls = len(dataset) - column.null_count
    return {
        "rows": len(dataset),
        "nulls": column.null_count,
        "non_nulls": non_nulls,
        "sum": int(total) if total is not None else None,
        "min": int(bounds["min"]) if bounds["min"] is not None else None,
        "max": int(bounds["max"]) if bounds["max"] is not None else None,
        "mean": float(total / non_nulls) if total is not None and non_nulls else None,
    }


def _validate_lengths(dataset: Dataset, length_column: str, input_column: str) -> list[int]:
    if not len(dataset):
        return []
    indices = sorted({0, len(dataset) // 4, len(dataset) // 2, 3 * len(dataset) // 4, len(dataset) - 1})
    for index in indices:
        row = dataset[index]
        if int(row[length_column]) != len(row[input_column]):
            raise ValueError(f"length mismatch at row {index}")
    return indices


def _cache_metadata_evidence(
    datasets: DatasetDict,
    path: Path,
) -> dict[str, Any]:
    metadata_files = []
    for candidate in sorted(path.rglob("*")):
        if candidate.name in {"dataset_dict.json", "dataset_info.json", "state.json"}:
            if not candidate.is_file():
                continue
            metadata_files.append(
                {
                    "path": str(candidate.relative_to(path)),
                    "bytes": candidate.stat().st_size,
                    "sha256": _sha256(candidate),
                }
            )
    return {
        "rows": {split: len(dataset) for split, dataset in datasets.items()},
        "fingerprints": {split: dataset._fingerprint for split, dataset in datasets.items()},
        "schema": _detailed_schema(datasets),
        "metadata_files": metadata_files,
        "metadata_set_sha256": _json_sha256(metadata_files),
    }


def _write_json_fsync(path: Path, value: Any) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _parse_build_args(config: dict[str, Any], output: Path) -> tuple[Any, Any, Any, Any]:
    from transformers import HfArgumentParser

    from llamafactory.hparams import (
        DataArguments,
        FinetuningArguments,
        GeneratingArguments,
        ModelArguments,
        TrainingArguments,
    )

    build_config = dict(config)
    build_config.update(
        {
            "tokenized_path": str(output),
            "do_train": False,
            "do_eval": False,
            "do_predict": False,
            "report_to": "none",
            # Cache construction is tokenizer-only.  Do not let training YAML
            # precision flags or visible GPUs change parser behavior here.
            "use_cpu": True,
            "bf16": False,
            "fp16": False,
        }
    )
    # The project train parser intentionally rejects a non-distributed process.
    # Cache construction must remain single-process at the launcher level, so
    # parse the same dataclasses without applying train-launch-only validation.
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments, FinetuningArguments, GeneratingArguments)
    )
    model_args, data_args, training_args, finetuning_args, _ = parser.parse_dict(build_config)
    return model_args, data_args, training_args, finetuning_args


def _build_base_cache(config: dict[str, Any], output: Path) -> None:
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.model import load_tokenizer

    model_args, data_args, training_args, finetuning_args = _parse_build_args(config, output)
    if finetuning_args.stage not in {"pt", "sft"}:
        raise ValueError(f"only PT and SFT are supported, got stage={finetuning_args.stage!r}")

    tokenizer_module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)
    get_dataset(
        template,
        model_args,
        data_args,
        training_args,
        stage=finetuning_args.stage,
        **tokenizer_module,
    )
    if not output.is_dir():
        raise RuntimeError(f"LlamaFactory did not create tokenized cache: {output}")


def build_with_length(
    config_path: Path,
    source: Path | None,
    output: Path,
    length_column: str,
    input_column: str,
    batch_size: int,
    num_proc: int,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    output_argument = Path(output).expanduser()
    raw_output = output_argument if output_argument.is_absolute() else ROOT / output_argument
    requested_source = source.resolve() if source is not None else None
    script_path = Path(__file__).resolve()
    initial_script_sha256 = _builder_script_sha256()
    config = _load_config(config_path)
    initial_contract = _input_contract(config_path, config)
    output = raw_output.resolve()
    if initial_contract["canonical_dataset"] is not None and requested_source is not None:
        raise ValueError(
            "PT-exp2 cache must be built from the pinned YAML and canonical train view; "
            "an externally supplied source cache cannot establish dataset provenance"
        )

    if output.exists():
        check = check_cache(
            output,
            length_column,
            input_column,
            config_path=config_path,
            require_manifest=initial_contract["canonical_dataset"] is not None,
            full_length_validation=initial_contract["canonical_dataset"] is not None,
        )
        if check["eligible"]:
            return {"action": "reuse", **check}
        raise FileExistsError(f"output exists but is not eligible: {json.dumps(check, ensure_ascii=False)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.parent / f".{output.name}.building-{os.getpid()}"
    base = work / "base"
    maps = work / "maps"
    final = work / "final"
    if work.exists():
        raise FileExistsError(f"temporary work directory already exists: {work}")
    work.mkdir()
    maps.mkdir()

    try:
        if source is None:
            _build_base_cache(config, base)
            source = base
        elif not source.is_dir():
            raise FileNotFoundError(f"source cache does not exist: {source}")

        source_dict = _cache_datasets(source)
        source_evidence = _cache_metadata_evidence(
            source_dict,
            source,
        )
        output_dict = DatasetDict(
            {
                split: _add_length(
                    dataset,
                    length_column,
                    input_column,
                    batch_size,
                    num_proc,
                    maps / f"{split}.arrow",
                )
                for split, dataset in source_dict.items()
            }
        )
        eval_split = _pt_exp2_eval_split(output_dict) if initial_contract["canonical_dataset"] is not None else None
        stats = {split: _length_stats(dataset, length_column) for split, dataset in output_dict.items()}
        samples = {
            split: _validate_lengths(dataset, length_column, input_column) for split, dataset in output_dict.items()
        }
        full_validations = {
            split: _full_length_validation(dataset, length_column, input_column)
            for split, dataset in output_dict.items()
        }
        failed_splits = [split for split, result in full_validations.items() if not result["eligible"]]
        if failed_splits:
            raise RuntimeError(f"length validation failed for splits: {failed_splits}")
        train_rows = stats.get("train", {}).get("rows")
        train_length_dtype = _feature_dtype(output_dict["train"], length_column) if "train" in output_dict else None
        canonical = initial_contract["canonical_dataset"]
        if canonical is not None and train_rows != canonical["rows"]:
            raise RuntimeError(f"PT-exp2 cache has {train_rows!r} train rows, expected {canonical['rows']}")
        if canonical is not None and train_length_dtype != "int32":
            raise RuntimeError(f"PT-exp2 cache length dtype is {train_length_dtype!r}, expected 'int32'")
        cutoff_len = initial_contract["preprocessing"]["cutoff_len"]
        if canonical is not None and isinstance(cutoff_len, int) and stats["train"]["max"] > cutoff_len:
            raise RuntimeError(
                f"PT-exp2 cache max length {stats['train']['max']} exceeds configured cutoff {cutoff_len}"
            )
        output_dict.save_to_disk(str(final), num_proc=num_proc)

        # ``save_to_disk`` persists Dataset metadata that can change the
        # Dataset fingerprint.  From this point onward the persisted,
        # reloaded DatasetDict is the sole source for manifest evidence and
        # validation, so a later strict check observes the same identity.
        output_dict = _cache_datasets(final)
        eval_split = _pt_exp2_eval_split(output_dict) if canonical is not None else None
        stats = {split: _length_stats(dataset, length_column) for split, dataset in output_dict.items()}
        samples = {
            split: _validate_lengths(dataset, length_column, input_column) for split, dataset in output_dict.items()
        }
        full_validations = {
            split: _full_length_validation(dataset, length_column, input_column)
            for split, dataset in output_dict.items()
        }
        failed_splits = [split for split, result in full_validations.items() if not result["eligible"]]
        if failed_splits:
            raise RuntimeError(f"persisted cache length validation failed for splits: {failed_splits}")
        train_rows = stats.get("train", {}).get("rows")
        train_length_dtype = _feature_dtype(output_dict["train"], length_column) if "train" in output_dict else None
        if canonical is not None and train_rows != canonical["rows"]:
            raise RuntimeError(f"persisted PT-exp2 cache has {train_rows!r} train rows, expected {canonical['rows']}")
        if canonical is not None and train_length_dtype != "int32":
            raise RuntimeError(f"persisted PT-exp2 cache length dtype is {train_length_dtype!r}, expected 'int32'")
        if canonical is not None and isinstance(cutoff_len, int) and stats["train"]["max"] > cutoff_len:
            raise RuntimeError(
                f"persisted PT-exp2 cache max length {stats['train']['max']} exceeds configured cutoff {cutoff_len}"
            )

        check = check_cache(final, length_column, input_column, full_length_validation=True)
        if not check["eligible"]:
            raise RuntimeError(f"new cache failed validation: {check}")
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "kind": "llamafactory_tokenized_cache_with_length",
            "action": "build",
            "created_at": datetime.now(UTC).isoformat(),
            "config": initial_contract["config"],
            "config_sha256": initial_contract["config_sha256"],
            "model": initial_contract["model"],
            "dataset": initial_contract["dataset"],
            "preprocessing": initial_contract["preprocessing"],
            "canonical_dataset": canonical,
            "source_cache": str(requested_source) if requested_source is not None else None,
            "source_cache_evidence": source_evidence,
            "output_cache": str(output),
            "input_column": input_column,
            "length_column": length_column,
            "length_dtype": train_length_dtype,
            "train_rows": train_rows,
            "dataset_schema": _detailed_schema(output_dict),
            "stats": stats,
            "length_validation": full_validations,
            "sampled_validation_rows": samples,
            "builder": {
                "script": str(script_path),
                "script_sha256": initial_script_sha256,
                "mode": "migrate_source_cache" if requested_source is not None else "build_from_config",
                "batch_size": batch_size,
                "num_proc": num_proc,
                "atomic_publish": "sibling_staging_directory_then_rename",
                "git": _git_state(),
                "software": _package_versions(),
            },
        }
        if initial_contract["eval_dataset"] is not None:
            manifest["eval_dataset"] = initial_contract["eval_dataset"]
            manifest["eval_split"] = eval_split
        _write_json_fsync(final / MANIFEST_NAME, manifest)
        # Validate the logical destination before publishing. The staged cache
        # remains invisible at ``output`` until every contract check has passed.
        staged_manifest = json.loads((final / MANIFEST_NAME).read_text(encoding="utf-8"))
        if staged_manifest != manifest:
            raise RuntimeError("staged cache manifest failed round-trip validation")
        if output.exists():
            raise FileExistsError(f"output appeared during cache construction: {output}")
        final.rename(output)
        return {"action": "build", "eligible": True, **manifest}
    finally:
        if work.exists():
            shutil.rmtree(work)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="PT or SFT training YAML")
    parser.add_argument("--source-cache", type=Path, help="existing cache to migrate; omit to build from YAML")
    parser.add_argument(
        "--output-cache",
        type=Path,
        help="override YAML tokenized_path; use a new path when migrating the configured cache",
    )
    parser.add_argument("--length-column", help="override YAML length_column_name")
    parser.add_argument("--input-column", default="input_ids")
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--num-proc", type=int, default=1)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--require-manifest",
        action="store_true",
        help="fail check-only when the cache has no schema-v2 provenance manifest",
    )
    parser.add_argument(
        "--full-length-validation",
        action="store_true",
        help="in check-only mode compare every persisted length against input_ids",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.num_proc < 1:
        raise SystemExit("--num-proc must be positive")
    config_path = _resolve(args.config)
    config = _load_config(config_path)
    output_value = args.output_cache or config.get("tokenized_path")
    if not output_value:
        raise SystemExit("tokenized_path is missing; set it in YAML or pass --output-cache")
    length_column = args.length_column or config.get("length_column_name")
    if not length_column:
        raise SystemExit("length_column_name is missing; set it in YAML or pass --length-column")

    output = _resolve(output_value)
    if not args.check_only and args.source_cache and _resolve(args.source_cache).resolve() == output.resolve():
        raise SystemExit("--source-cache and output cache must differ; pass --output-cache with a new path")
    if args.check_only:
        result = check_cache(
            output,
            str(length_column),
            args.input_column,
            config_path=config_path,
            require_manifest=args.require_manifest,
            full_length_validation=args.full_length_validation,
        )
    else:
        source = _resolve(args.source_cache) if args.source_cache else None
        result = build_with_length(
            config_path=config_path,
            source=source,
            output=output,
            length_column=str(length_column),
            input_column=args.input_column,
            batch_size=args.batch_size,
            num_proc=args.num_proc,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("eligible"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
