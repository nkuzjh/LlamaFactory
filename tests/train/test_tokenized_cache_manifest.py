from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from datasets import Dataset, DatasetDict


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/build_tokenized_cache_with_length.py"
SPEC = importlib.util.spec_from_file_location("build_tokenized_cache_with_length", SCRIPT)
assert SPEC and SPEC.loader
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_config(
    path: Path,
    *,
    dataset: str = "tiny",
    eval_dataset: str | None = None,
    dataset_dir: Path | None = None,
) -> None:
    fields = [
        "model_name_or_path: example/model",
        "model_revision: pinned-revision",
        "stage: pt",
        f"dataset: {dataset}",
        "template: qwen3_5_nothink",
        "cutoff_len: 16",
        "packing: false",
        "length_column_name: length",
    ]
    if eval_dataset is not None:
        fields.append(f"eval_dataset: {eval_dataset}")
    if dataset_dir is not None:
        fields.append(f"dataset_dir: {dataset_dir}")
    path.write_text("\n".join(fields) + "\n", encoding="utf-8")


def _save_source(path: Path, *, eval_rows: int | None = None) -> None:
    train = Dataset.from_dict(
        {
            "input_ids": [[1], [2, 3, 4], [5, 6]],
            "attention_mask": [[1], [1, 1, 1], [1, 1]],
        }
    )
    if eval_rows is None:
        train.save_to_disk(str(path))
        return
    validation = Dataset.from_dict(
        {
            "input_ids": [[index + 10] for index in range(eval_rows)],
            "attention_mask": [[1] for _ in range(eval_rows)],
        }
    )
    DatasetDict({"train": train, "validation": validation}).save_to_disk(str(path))


def _ordered_sha(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _write_pt_fixture(
    data: Path,
    *,
    texts: list[str] | None = None,
    audit: dict[str, object] | None = None,
) -> Path:
    texts = texts or ["a", "b", "c"]
    registered = "bricknet_pt_exp2/text8m_train"
    canonical_path = data / "bricknet_pt_exp2/text8m/manifest.json"
    shard_path = canonical_path.parent / "part-00000.jsonl"
    raw = b"".join(
        (json.dumps({"text": text}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for text in texts
    )
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    shard_path.write_bytes(raw)
    shard_sha = hashlib.sha256(raw).hexdigest()
    ordered = _ordered_sha(texts)
    manifest_audit: dict[str, object] = {
        "completed": True,
        "parse_eligible": True,
        "eligible": True,
        "rows_audited": len(texts),
        "expected_rows": len(texts),
        "parse_errors": [],
    }
    if audit:
        manifest_audit.update(audit)
    _write_json(
        data / "dataset_info.json",
        {
            BUILDER.PT_EXP2_DATASET: {"file_name": registered},
            BUILDER.PT_EXP2_EVAL_DATASET: {
                "file_name": "bricknet_pt_exp2/val/PT-exp2-text-val1000.jsonl"
            },
        },
    )
    _write_json(
        canonical_path,
        {
            "stats": {"unique_rows": len(texts)},
            "audit": manifest_audit,
            "dataset_sha256": ordered,
            "ordered_corpus_sha256": ordered,
            "shard_set_sha256": hashlib.sha256(shard_sha.encode("ascii")).hexdigest(),
            "shards": [{"file": shard_path.name, "rows": len(texts), "bytes": len(raw), "sha256": shard_sha}],
        },
    )
    train_view = data / registered
    train_view.mkdir(parents=True, exist_ok=True)
    (train_view / shard_path.name).symlink_to(shard_path)
    eval_path = data / "bricknet_pt_exp2/val/PT-exp2-text-val1000.jsonl"
    eval_raw = b"".join(
        (json.dumps({"text": f"val-{index}"}, separators=(",", ":")) + "\n").encode("utf-8")
        for index in range(BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)
    )
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_bytes(eval_raw)
    _write_json(
        eval_path.with_suffix(".manifest.json"),
        {
            "schema_version": BUILDER.PT_EXP2_EVAL_SCHEMA_VERSION,
            "experiment": BUILDER.PT_EXP2_EVAL_EXPERIMENT,
            "role": BUILDER.PT_EXP2_EVAL_ROLE,
            "seed": BUILDER.PT_EXP2_EVAL_SEED,
            "rows": BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS,
            "output": str(eval_path.resolve()),
            "output_sha256": hashlib.sha256(eval_raw).hexdigest(),
            "not_val511_overfit": True,
        },
    )
    return canonical_path


@contextmanager
def _fake_pt_snapshot(root: Path) -> Iterator[Path]:
    snapshot = root / "snapshot"
    snapshot.mkdir()
    with mock.patch.object(BUILDER, "PT_EXP2_SNAPSHOT", snapshot):
        yield snapshot


def _pt_config(path: Path, data: Path) -> None:
    _write_config(
        path,
        dataset=BUILDER.PT_EXP2_DATASET,
        eval_dataset=BUILDER.PT_EXP2_EVAL_DATASET,
        dataset_dir=data,
    )
    path.write_text(
        path.read_text(encoding="utf-8")
        .replace("example/model", BUILDER.PT_EXP2_MODEL)
        .replace("pinned-revision", BUILDER.PT_EXP2_MODEL_REVISION),
        encoding="utf-8",
    )


class TokenizedCacheManifestTest(unittest.TestCase):
    def test_cache_parser_forces_cpu_and_disables_mixed_precision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "train.yaml"
            _write_config(config)
            config.write_text(
                config.read_text(encoding="utf-8") + "bf16: true\nfp16: true\n",
                encoding="utf-8",
            )

            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
                _, _, training_args, _ = BUILDER._parse_build_args(
                    BUILDER._load_config(config), root / "cache"
                )

            assert training_args.use_cpu is True
            assert training_args.bf16 is False
            assert training_args.fp16 is False
            assert str(training_args.device) == "cpu"

    def test_build_writes_bound_manifest_and_full_length_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_config(config)
            _save_source(source)

            result = BUILDER.build_with_length(config, source, output, "length", "input_ids", 2, 1)

            assert result["eligible"]
            manifest = json.loads((output / BUILDER.MANIFEST_NAME).read_text(encoding="utf-8"))
            assert manifest["schema_version"] == 2
            assert manifest["config_sha256"] == BUILDER._sha256(config)
            assert manifest["model"]["name_or_path"] == "example/model"
            assert manifest["model"]["revision"] == "pinned-revision"
            assert manifest["preprocessing"]["template"] == "qwen3_5_nothink"
            assert manifest["preprocessing"]["cutoff_len"] == 16
            assert not manifest["preprocessing"]["packing"]
            assert manifest["train_rows"] == 3
            assert manifest["stats"]["train"]["sum"] == 6
            assert manifest["length_validation"]["train"]["mismatch_count"] == 0
            assert manifest["builder"]["batch_size"] == 2
            assert manifest["builder"]["num_proc"] == 1
            assert manifest["builder"]["mode"] == "migrate_source_cache"
            assert "features" in manifest["dataset_schema"]["train"]
            assert not any(output.parent.glob(f".{output.name}.building-*"))

            check = BUILDER.check_cache(
                output,
                "length",
                config_path=config,
                require_manifest=True,
                full_length_validation=True,
            )
            assert check["eligible"], check
            assert check["contract_verified"]

            config.write_text(config.read_text(encoding="utf-8").replace("cutoff_len: 16", "cutoff_len: 15"))
            drift = BUILDER.check_cache(output, "length", config_path=config, require_manifest=True)
            assert not drift["eligible"]
            assert drift["error"] == "CACHE_MANIFEST_CONTRACT_MISMATCH"
            assert "preprocessing" in drift["contract_mismatches"]

    def test_pt_exp2_binds_canonical_manifest_and_rejects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            canonical_path = _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
            ):
                BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)
                manifest = json.loads((output / BUILDER.MANIFEST_NAME).read_text(encoding="utf-8"))
                assert manifest["canonical_dataset"]["manifest"] == str(canonical_path.resolve())
                assert manifest["canonical_dataset"]["manifest_sha256"] == BUILDER._sha256(canonical_path)
                assert manifest["canonical_dataset"]["dataset_sha256"] == _ordered_sha(["a", "b", "c"])
                assert manifest["model"]["snapshot"]["revision"] == BUILDER.PT_EXP2_MODEL_REVISION
                strict = BUILDER.check_cache(
                    output,
                    "length",
                    input_column="input_ids",
                    config_path=config,
                    require_manifest=True,
                    full_length_validation=True,
                )
                assert strict["eligible"], strict
                eval_path = data / "bricknet_pt_exp2/val/PT-exp2-text-val1000.jsonl"
                assert manifest["eval_dataset"]["path"] == str(eval_path.resolve())
                assert manifest["eval_dataset"]["rows"] == BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS
                assert manifest["eval_dataset"]["sha256"] == BUILDER._sha256(eval_path)
                assert manifest["eval_dataset"]["manifest_contract"]["not_val511_overfit"] is True

                canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
                canonical["shards"][0]["bytes"] += 1
                _write_json(canonical_path, canonical)
                drift = BUILDER.check_cache(output, "length", config_path=config)
            assert not drift["eligible"]
            assert drift["error"] == "CACHE_MANIFEST_CONTRACT_MISMATCH"
            assert "canonical_dataset" in drift["contract_mismatches"]

    def test_pt_exp2_eval_payload_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
            ):
                BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)
                eval_path = data / "bricknet_pt_exp2/val/PT-exp2-text-val1000.jsonl"
                eval_path.write_bytes(eval_path.read_bytes().replace(b'"val-0"', b'"drift"', 1))
                result = BUILDER.check_cache(output, "length", config_path=config, require_manifest=True)

            assert not result["eligible"]
            assert result["error"].startswith("CACHE_CONTRACT_INPUT_INVALID: ValueError:")
            assert "output_sha256 does not match" in result["error"]

    def test_pt_exp2_requires_the_pinned_eval_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            _write_pt_fixture(data)
            _write_config(
                config,
                dataset=BUILDER.PT_EXP2_DATASET,
                eval_dataset="wrong-eval",
                dataset_dir=data,
            )
            config.write_text(
                config.read_text(encoding="utf-8")
                .replace("example/model", BUILDER.PT_EXP2_MODEL)
                .replace("pinned-revision", BUILDER.PT_EXP2_MODEL_REVISION),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "eval_dataset must be exactly"):
                BUILDER._input_contract(config, BUILDER._load_config(config))

    def test_pt_exp2_cache_requires_exact_validation_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
            ):
                with self.assertRaisesRegex(ValueError, "must contain exactly one validation split"):
                    BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)

            assert not output.exists()
            assert not any(output.parent.glob(f".{output.name}.building-*"))

    def test_pt_exp2_cache_requires_1000_validation_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=999)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
            ):
                with self.assertRaisesRegex(ValueError, "has 999 rows, expected 1000"):
                    BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)

            assert not output.exists()
            assert not any(output.parent.glob(f".{output.name}.building-*"))

    def test_pt_exp2_eval_split_length_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
            ):
                BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)
                original = BUILDER._cache_datasets(output)
                validation = original["validation"]
                tampered_validation = Dataset.from_dict(
                    {
                        "input_ids": validation["input_ids"],
                        "attention_mask": validation["attention_mask"],
                        "length": [999] * len(validation),
                    }
                )
                replacement = root / "replacement"
                DatasetDict(
                    {"train": original["train"], "validation": tampered_validation}
                ).save_to_disk(str(replacement))
                (replacement / BUILDER.MANIFEST_NAME).write_bytes(
                    (output / BUILDER.MANIFEST_NAME).read_bytes()
                )
                shutil.rmtree(output)
                replacement.rename(output)
                result = BUILDER.check_cache(
                    output, "length", config_path=config, require_manifest=True, full_length_validation=True
                )

            assert not result["eligible"]
            assert result["error"] == "LENGTH_VALUE_MISMATCH"
            assert result["length_validation"]["validation"]["mismatch_count"] == 1000

    def test_pt_exp2_row_mismatch_is_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 4),
            ):
                with self.assertRaisesRegex(ValueError, "canonical row count"):
                    BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)
            assert not output.exists()
            assert not any(output.parent.glob(f".{output.name}.building-*"))

    def test_pt_exp2_tampered_length_is_found_by_the_full_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
            ):
                BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)
                tampered = Dataset.from_dict(
                    {
                        "input_ids": [[1], [2, 3, 4], [5, 6]],
                        "attention_mask": [[1], [1, 1, 1], [1, 1]],
                        "length": [999, 3, 2],
                    }
                )
                original = BUILDER._cache_datasets(output)
                replacement = root / "replacement"
                DatasetDict({"train": tampered, "validation": original["validation"]}).save_to_disk(
                    str(replacement)
                )
                (replacement / BUILDER.MANIFEST_NAME).write_bytes(
                    (output / BUILDER.MANIFEST_NAME).read_bytes()
                )
                shutil.rmtree(output)
                replacement.rename(output)
                result = BUILDER.check_cache(
                    output, "length", config_path=config, require_manifest=True, full_length_validation=True
                )

            assert not result["eligible"]
            assert result["error"] == "LENGTH_VALUE_MISMATCH"
            assert result["length_validation"]["train"]["mismatch_count"] == 1

    def test_pt_exp2_check_without_full_flag_relies_on_the_recorded_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data)
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                mock.patch.object(
                    BUILDER, "_build_base_cache", side_effect=lambda _config, path: shutil.copytree(source, path)
                ),
                _fake_pt_snapshot(root),
                mock.patch.object(BUILDER, "_full_length_validation", wraps=BUILDER._full_length_validation) as scan,
            ):
                BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)
                scan.reset_mock()
                launch = BUILDER.check_cache(output, "length", config_path=config, require_manifest=True)
                assert launch["eligible"], launch
                scan.assert_not_called()

                manifest_path = output / BUILDER.MANIFEST_NAME
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["length_validation"]["train"].update({"mismatch_count": 1, "eligible": False})
                _write_json(manifest_path, manifest)
                unclean = BUILDER.check_cache(output, "length", config_path=config, require_manifest=True)

            assert not unclean["eligible"]
            assert unclean["error"] == "CACHE_MANIFEST_CONTRACT_MISMATCH"
            assert unclean["contract_mismatches"] == ["length_validation"]

    def test_registry_entries_are_compared_without_the_path_prefix(self) -> None:
        def contract(file_name: str) -> dict:
            entry = {"file_name": file_name, "formatting": "sharegpt"}
            return {"train": ["D"], "eval": [], "selected_entries": {"D": entry}, "registry": file_name}

        relative = BUILDER._comparable("dataset", contract("../../BrickNet/outputs_preprocess/10k/D.jsonl"))
        absolute = BUILDER._comparable("dataset", contract("/data/old/BrickNet/outputs_preprocess/10k/D.jsonl"))
        assert relative == absolute
        other_directory = BUILDER._comparable("dataset", contract("../../BrickNet/outputs_preprocess/smoke64/D.jsonl"))
        other_file = BUILDER._comparable("dataset", contract("../../BrickNet/outputs_preprocess/10k/E.jsonl"))
        assert relative != other_directory
        assert relative != other_file
        changed = contract("../../BrickNet/outputs_preprocess/10k/D.jsonl")
        changed["selected_entries"]["D"]["formatting"] = "alpaca"
        assert relative != BUILDER._comparable("dataset", changed)

    def test_pt_exp2_incomplete_audit_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            config = root / "train.yaml"
            source = root / "source"
            output = root / "cache"
            _write_pt_fixture(data, audit={"completed": False})
            _pt_config(config, data)
            _save_source(source, eval_rows=BUILDER.PT_EXP2_EVAL_EXPECTED_ROWS)

            with (
                mock.patch.object(BUILDER, "PT_EXP2_EXPECTED_ROWS", 3),
                _fake_pt_snapshot(root),
            ):
                with self.assertRaisesRegex(ValueError, "audit is not completed"):
                    BUILDER.build_with_length(config, None, output, "length", "input_ids", 2, 1)

    def test_require_manifest_without_config_rejects_legacy_kind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "cache"
            # A lightweight cache fixture is enough for the no-config gate;
            # the dataset itself is not part of this manifest-schema test.
            Dataset.from_dict({"input_ids": [[1]], "length": [1]}).save_to_disk(str(output))
            manifest_path = output / BUILDER.MANIFEST_NAME
            _write_json(manifest_path, {"schema_version": 1, "kind": "legacy"})

            result = BUILDER.check_cache(output, "length", require_manifest=True)

            assert not result["eligible"]
            assert result["error"] == "CACHE_MANIFEST_CONTRACT_MISMATCH"
            assert result["contract_mismatches"] == ["schema_version", "kind"]


if __name__ == "__main__":
    unittest.main()
