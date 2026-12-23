#!/usr/bin/env python3
"""Fail-closed launcher for the rowbal-cont3 ep3 downstream arms.

``exp4_4_3`` and ``exp4_7_3`` are deliberately separate from the Text250k
downstream launcher.  Both arms bind the exact rowbal-cont3
``checkpoint-50646`` endpoint, then train a fresh Stage-2 LoRA adapter on one
of the two canonical 10k datasets.  The endpoint is a user-approved
sensitivity arm; it must not be silently replaced by the rowbal point-estimate
recommendation (``checkpoint-33764``) or by an alias.

The default is a read-only dry-run.  Training execution additionally requires
``--rowbal-ep3-approved``.  ``--gpus`` selects the physical CUDA device.  No
training, prediction, or evaluation subprocess is invoked without
``--execute``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
BRICKNET_ROOT = ROOT.parent / "BrickNet"
CONFIG_ROOT = ROOT / "examples/train_lora"
SAVE_ROOT = ROOT / "saves/Qwen3.5-0.8B-Thinking/lora"
DATASET_REGISTRY = ROOT / "data/dataset_info.json"
EVALUATION_ROOT = BRICKNET_ROOT / "outputs_val/qwen35_08b"
EXPECTED_VAL_SAMPLES = 512
EXPECTED_SFT_STEPS_PER_EPOCH = 625
EXPECTED_SFT_MAX_STEPS = 1_875

ROWBAL_PARENT_OUTPUT_NAME = (
    "train_PT_exp2_mm_rowbal_cont3_qwen35_08b_text8m250k_mm135051_text135051_ep3_bs2_gbs16_lora64_len6400"
)
ROWBAL_PARENT_OUTPUT = SAVE_ROOT / ROWBAL_PARENT_OUTPUT_NAME
ROWBAL_PARENT = ROWBAL_PARENT_OUTPUT / "checkpoint-50646"
ROWBAL_PARENT_RELATIVE = str(ROWBAL_PARENT.relative_to(ROOT))
# The downstream arms only load the parent adapter weights.
ROWBAL_PARENT_REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors")

STAGE2_DATASETS = {
    "control_train": {
        "registry_key": "BrickNet-Stage2-NonThinking-Control-10k",
        "path": ROOT / "data/bricknet_stage2/10k/BrickNet-Stage2-NonThinking-Control.jsonl",
        "count": 10_000,
    },
    "lean_train": {
        "registry_key": "BrickNet-Stage2-ThinkingHard-V2-LeanState-10k",
        "path": ROOT / "data/bricknet_stage2_v2/10k/BrickNet-Stage2-ThinkingHard-V2-LeanState.jsonl",
        "count": 10_000,
    },
    "control_eval": {
        "registry_key": "BrickNet-Stage2-NonThinking-Control-VAL512-Eval",
        "path": BRICKNET_ROOT
        / "outputs_preprocess/BrickNet-MM-Reasoning/validation/datasets/BrickNet-Stage2-NonThinking-Control-VAL512-Eval.jsonl",
        "count": 512,
    },
    "lean_eval": {
        "registry_key": "BrickNet-Stage2-ThinkingHard-V2-LeanState-VAL512-Eval",
        "path": BRICKNET_ROOT
        / "outputs_preprocess/BrickNet-MM-Reasoning/stage2_v2/validation/datasets/BrickNet-Stage2-ThinkingHard-V2-LeanState-VAL512-Eval.jsonl",
        "count": 512,
    },
}


@dataclass(frozen=True)
class Run:
    experiment: str
    variant: str
    train_dataset: str
    eval_dataset: str
    train_file: Path
    eval_file: Path
    train_config: Path
    predict_config: Path
    train_output: Path
    predict_output: Path
    cache_path: Path
    train_audit_key: str
    eval_audit_key: str


RUNS = {
    "exp4_4_3": Run(
        experiment="exp4_4_3",
        variant="nonthinking-control",
        train_dataset="BrickNet-Stage2-NonThinking-Control-10k",
        eval_dataset="BrickNet-Stage2-NonThinking-Control-VAL512-Eval",
        train_file=STAGE2_DATASETS["control_train"]["path"],
        eval_file=STAGE2_DATASETS["control_eval"]["path"],
        train_config=CONFIG_ROOT
        / "qwen35_08b_bricknet_stage2_exp4_4_3_nonthinking_control_10k_pt_exp2_mm_rowbal_cont3_ep3.yaml",
        predict_config=CONFIG_ROOT
        / "qwen35_08b_bricknet_stage2_exp4_4_3_nonthinking_control_predict_pt_exp2_mm_rowbal_cont3_ep3.yaml",
        train_output=SAVE_ROOT
        / "train_exp4_4_3_qwen35_08b_PT_exp2_mm_rowbal_cont3_ep3_stage2_nonthinking_control_10k_ep3_bs1_ga16_lora64_len16384",
        predict_output=SAVE_ROOT
        / "eval_exp4_4_3_PT_exp2_mm_rowbal_cont3_ep3_nonthinking_control_10k_val512_in16384_out16384_p95_t1_k20",
        cache_path=ROOT
        / ".llamafactory_cache/tokenized_dataset/exp4_4_3-PT_exp2_mm_rowbal_cont3-ep3-nonthinking-control-10k-qwen35-08b-len16384",
        train_audit_key="NonThinking-Control",
        eval_audit_key="NonThinking-Control-VAL512",
    ),
    "exp4_7_3": Run(
        experiment="exp4_7_3",
        variant="thinking-hard-v2-lean-state",
        train_dataset="BrickNet-Stage2-ThinkingHard-V2-LeanState-10k",
        eval_dataset="BrickNet-Stage2-ThinkingHard-V2-LeanState-VAL512-Eval",
        train_file=STAGE2_DATASETS["lean_train"]["path"],
        eval_file=STAGE2_DATASETS["lean_eval"]["path"],
        train_config=CONFIG_ROOT
        / "qwen35_08b_bricknet_stage2_exp4_7_3_thinking_hard_v2_lean_state_10k_pt_exp2_mm_rowbal_cont3_ep3.yaml",
        predict_config=CONFIG_ROOT
        / "qwen35_08b_bricknet_stage2_exp4_7_3_thinking_hard_v2_lean_state_predict_pt_exp2_mm_rowbal_cont3_ep3.yaml",
        train_output=SAVE_ROOT
        / "train_exp4_7_3_qwen35_08b_PT_exp2_mm_rowbal_cont3_ep3_stage2_thinking_hard_v2_lean_state_10k_ep3_bs1_ga16_lora64_len16384",
        predict_output=SAVE_ROOT
        / "eval_exp4_7_3_PT_exp2_mm_rowbal_cont3_ep3_thinking_hard_v2_lean_state_10k_val512_in16384_out16384_p95_t1_k20",
        cache_path=ROOT
        / ".llamafactory_cache/tokenized_dataset/exp4_7_3-PT_exp2_mm_rowbal_cont3-ep3-thinking-hard-v2-lean-state-10k-qwen35-08b-len16384",
        train_audit_key="Thinking-Hard-V2-Lean-State",
        eval_audit_key="Thinking-Hard-V2-Lean-State-VAL512",
    ),
}


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load launcher helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Reuse the existing Stage-2 dataset/audit/evaluator checks without
# modifying the shared launcher.  This import is read-only and does not run
# its ``main`` function.
_STAGE2_SHARED = _load_module(
    ROOT / "scripts/launch_bricknet_pt_exp2_text250k_downstream.py",
    "_bricknet_stage2_text250k_shared_for_rowbal_downstream",
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", choices=tuple(RUNS), required=True)
    parser.add_argument("--action", choices=("train", "predict", "evaluate"), required=True)
    parser.add_argument(
        "--gpus",
        required=True,
        help="Physical CUDA device index exported as CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--rowbal-ep3-approved",
        action="store_true",
        help="Explicit approval required to execute a rowbal ep3 train action.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Invoke the selected command after all gates pass. Default is dry-run.",
    )
    return parser.parse_args()


def _validate_rowbal_parent(checks: dict[str, Any], blockers: list[str]) -> None:
    checks["rowbal_parent"] = str(ROWBAL_PARENT)
    checks["rowbal_parent_relative"] = ROWBAL_PARENT_RELATIVE
    checks["rowbal_parent_is_dir"] = ROWBAL_PARENT.is_dir()
    if not checks["rowbal_parent_is_dir"]:
        blockers.append("ROWBAL_EP3_PARENT_CHECKPOINT_MISSING")
    file_checks: dict[str, Any] = {}
    for name in ROWBAL_PARENT_REQUIRED_FILES:
        path = ROWBAL_PARENT / name
        nonempty = path.is_file() and path.stat().st_size > 0
        file_checks[name] = {"nonempty": nonempty}
        if not nonempty:
            blockers.append(f"ROWBAL_EP3_PARENT_{name.upper().replace('.', '_')}_MISSING")
    checks["rowbal_parent_files"] = file_checks


def _validate_stage2_data(checks: dict[str, Any], blockers: list[str]) -> None:
    try:
        dataset_checks: dict[str, Any] = {}
        dataset_blockers: list[str] = []
        _STAGE2_SHARED._validate_datasets(dataset_checks, dataset_blockers)
        checks["stage2_datasets"] = dataset_checks
        blockers.extend(f"STAGE2_{item}" for item in dataset_blockers)
        for report_name, expected_names in (
            ("train10k", ("NonThinking-Control", "Thinking-Hard-V2-Lean-State")),
            ("eval_val512", ("NonThinking-Control-VAL512", "Thinking-Hard-V2-Lean-State-VAL512")),
        ):
            report_blockers: list[str] = []
            report_checks: dict[str, Any] = {}
            _STAGE2_SHARED._validate_audit(report_name, expected_names, report_checks, report_blockers)
            checks[f"stage2_{report_name}"] = report_checks
            blockers.extend(f"STAGE2_{item}" for item in report_blockers)
    except Exception as exc:
        blockers.append(f"STAGE2_DATA_VALIDATION_EXCEPTION:{type(exc).__name__}")
        checks["stage2_data_exception"] = str(exc)


def _validate_config(run: Run, action: str, checks: dict[str, Any], blockers: list[str]) -> None:
    path = run.train_config if action == "train" else run.predict_config
    checks["config"] = str(path)
    if not path.is_file():
        blockers.append("CONFIG_MISSING")
        return
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        config = None
    if not isinstance(config, dict):
        blockers.append("CONFIG_INVALID_YAML")
        return
    binding = config.get("adapter_name_or_path")
    if not isinstance(binding, str) or ROWBAL_PARENT_RELATIVE not in binding:
        blockers.append("ROWBAL_EP3_PARENT_BINDING_MISSING")
    if isinstance(binding, str) and any(
        token in binding.lower() for token in ("pt-exp2-v2", "pt_exp2_v2", "mm_e1", "mm_e2", "mm_e3")
    ):
        blockers.append("FORBIDDEN_PT_EXP2_ALIAS_OR_OLD_MM_ADAPTER")


def _adapter_complete(path: Path) -> bool:
    required = (
        path / "adapter_config.json",
        path / "adapter_model.safetensors",
        path / "trainer_state.json",
        path / "train_results.json",
        path / "all_results.json",
    )
    if not path.is_dir() or not all(item.is_file() and item.stat().st_size > 0 for item in required):
        return False
    state = _load_json(path / "trainer_state.json")
    if state is None:
        return False
    return bool(
        isinstance(state.get("global_step"), int)
        and not isinstance(state.get("global_step"), bool)
        and isinstance(state.get("max_steps"), int)
        and not isinstance(state.get("max_steps"), bool)
        and state.get("global_step") == EXPECTED_SFT_MAX_STEPS
        and state.get("max_steps") == EXPECTED_SFT_MAX_STEPS
        and isinstance(state.get("num_train_epochs"), (int, float))
        and not isinstance(state.get("num_train_epochs"), bool)
        and math.isclose(float(state.get("num_train_epochs")), 3.0, rel_tol=0.0, abs_tol=1e-12)
        and isinstance(state.get("epoch"), (int, float))
        and not isinstance(state.get("epoch"), bool)
        and math.isclose(float(state.get("epoch")), 3.0, rel_tol=0.0, abs_tol=1e-6)
        and state.get("train_batch_size") == 1
    )


def _prediction_complete(path: Path) -> bool:
    return _STAGE2_SHARED._prediction_complete(path)


def _evaluation_path(run: Run) -> Path:
    return EVALUATION_ROOT / run.predict_output.name


def _evaluation_complete(run: Run) -> bool:
    return _STAGE2_SHARED._evaluation_complete(run)


def _output_state(run: Run, action: str) -> tuple[Path, bool, bool]:
    if action == "train":
        path = run.train_output
        return path, path.exists(), _adapter_complete(path)
    if action == "predict":
        path = run.predict_output
        return path, path.exists(), _prediction_complete(path)
    path = _evaluation_path(run)
    return path, path.exists(), _evaluation_complete(run)


def _command(run: Run, action: str, execute: bool = False) -> list[str]:
    return _STAGE2_SHARED._command(run, action, execute)


def _single_gpu_env(gpus: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    for name in ("FORCE_TORCHRUN", "NPROC_PER_NODE", "NNODES", "LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env.pop(name, None)
    return env


def main() -> None:
    args = parse_args()
    run = RUNS[args.run]
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "run": run.experiment,
        "action": args.action,
        "gpus": args.gpus,
        "execution_authorized": bool(args.execute),
    }

    _validate_rowbal_parent(checks, blockers)
    _validate_stage2_data(checks, blockers)
    _validate_config(run, args.action, checks, blockers)

    output, output_exists, output_complete = _output_state(run, args.action)
    checks["output"] = str(output)
    checks["output_exists"] = output_exists
    checks["output_complete"] = output_complete
    checks["output_action_safe_noop"] = output_complete
    if output_exists and not output_complete:
        blockers.append("OUTPUT_EXISTS_INCOMPLETE_REVIEW_REQUIRED")

    if args.action == "train":
        checks["rowbal_ep3_approved"] = args.rowbal_ep3_approved
        if not args.rowbal_ep3_approved:
            blockers.append("ROWBAL_EP3_APPROVAL_REQUIRED_FOR_TRAIN")
    else:
        checks["train_adapter"] = str(run.train_output)
        checks["train_adapter_complete"] = _adapter_complete(run.train_output)
        if not checks["train_adapter_complete"]:
            blockers.append("WAIT_FINAL_SFT_TRAIN_ADAPTER")
    if args.action == "evaluate":
        checks["prediction_output"] = str(run.predict_output)
        checks["prediction_output_complete"] = _prediction_complete(run.predict_output)
        if not checks["prediction_output_complete"]:
            blockers.append("WAIT_FINAL_SFT_PREDICTION")

    command = _command(run, args.action, args.execute)
    result = {
        "experiment": run.experiment,
        "action": args.action,
        "mode": "execute" if args.execute else "dry-run",
        "gpus": args.gpus,
        "ready": not blockers,
        "already_complete": output_complete,
        "checks": checks,
        "blockers": blockers,
        "command": shlex.join(command),
        "executed": False,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.execute:
        return
    if blockers:
        raise SystemExit("rowbal-cont3 downstream launch blocked; resolve the reported gates first")
    if output_complete:
        print(f"Already complete; safe no-op: {output}")
        return

    subprocess.run(command, cwd=ROOT, env=_single_gpu_env(args.gpus), check=True)
    if args.action == "train" and not _adapter_complete(run.train_output):
        raise SystemExit("Training command returned without a complete SFT adapter")
    if args.action == "predict" and not _prediction_complete(run.predict_output):
        raise SystemExit("Prediction command returned without 512 complete rows")
    if args.action == "evaluate" and not _evaluation_complete(run):
        raise SystemExit("Evaluation command returned without a complete VAL512 alignment manifest")


if __name__ == "__main__":
    main()
