"""SGRC-Net / GLR-DRCFNet: original-training-compatible repeated experiments.

Reproduction-first revision: the original main.py performed complexity
profiling BEFORE Trainer initialization/training, and validation/test loaders
used the global PyTorch RNG. Restore those original behaviors to minimize
unintentional changes to the training trajectory. The published split and
multi-run statistics features remain unchanged.

For direct IDE execution, first run the diagnostic defaults below (one seed).
Check DEFAULT_EPOCHS against the actual original config.json; the uploaded
original main.py default was 60, but an old successful run may have overridden it.
After confirming the configuration, set DEFAULT_TRAIN_REPEATS = 5.
Do not select seeds, epochs, or models based on official test performance.


Usage (run in the project root, next to dataset.py and the models/ directory):
    # Formal full model, five independent training seeds; official split:
    python main.py --dataset AID-Multilabel --experiments E --protocol official --repeats 5
    # Development: split 12.5% from official TRAIN only (2100/300 on AID):
    python main.py --dataset AID-Multilabel --protocol development --experiments E --seeds 42 100 202 3407 2026 --refine-ratio 0.15
    # Formal ablations on the same split and training seeds:
    python main.py --dataset AID-Multilabel --experiments ABCDE --seeds 42 100 202 3407 2026

Official and development outputs are isolated. Development NEVER evaluates the
official test loader. Select hyperparameters using development CSVs, then pass
the chosen parameters to a NEW official run. No automatic test-based tuning.
Training seeds and split seed are separate; fixed split seed also fixes MLRSNet.
The original dataset.py, trainer.py, metrics.py and model implementations remain
unchanged. All seven paper metrics are already percentages in metrics.py.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import random
import re
import statistics
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

# Must be set before CUDA initialization for deterministic cuBLAS behavior.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn

# Optional complexity profiling tools.
# Install with: pip install thop fvcore
try:
    from thop import profile as thop_profile
except Exception:
    thop_profile = None

try:
    from fvcore.nn import FlopCountAnalysis
except Exception:
    FlopCountAnalysis = None

import time

from torch.utils.data import DataLoader
from dataset import (
    normalize_dataset_name, prepare_splits, RemoteSensingMultiLabelDataset,
    build_transforms, _worker_init_fn,
)
from models import build_model
from models.resnet101_baseline import ResNet101Baseline
from trainer import Trainer
from utils import seed_everything, load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "datasets"
SPLIT_ROOT = PROJECT_ROOT / "splits"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
EXPECTED_LOCAL_PROJECT_NAME = "AAAAA"

# ---------------------------------------------------------------------------
# Direct-run settings (edit these in the IDE, no command line required).
# First reproduce the original training configuration with seed 42.
# Then set DEFAULT_TRAIN_REPEATS = 5 to run 42, 43, 44, 45, 46.
# Set DEFAULT_EPOCHS to the documented original experiment configuration;
# uploaded original main.py default = 60, latest main(3).py default = 80.
# ---------------------------------------------------------------------------
DEFAULT_TRAIN_REPEATS = 5
DEFAULT_TRAIN_SEED = 42
DEFAULT_EPOCHS = 60
TRAINING_RNG_PROTOCOL = "original_pretraining_profile_and_global_eval_rng"



# -----------------------------------------------------------------------------
# A baseline is intentionally isolated in models/resnet101_baseline.py.
# Do not re-implement it in this file and do not import a backbone wrapper from
# glr_drcf_net.py; this prevents future B/C/D/E model edits from changing A.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Ablation definitions
# -----------------------------------------------------------------------------


EXPERIMENTS = {
    "A": {
        "name": "A_ResNet101",
        "description": "Pure ResNet101 baseline",
        "pure_cnn": True,
        "use_cmrde": False,
        "use_local_refinement": False,
        "use_ls_scna": False,
        "use_drcf": False,
    },
    "B": {
        "name": "B_FAVOR",
        "description": "ResNet101 + FAVOR+ global relation",
        "pure_cnn": False,
        "use_cmrde": False,
        "use_local_refinement": False,
        "use_ls_scna": False,
        "use_drcf": False,
    },
    "C": {
        "name": "C_CMRDE_Local",
        "description": "B + CMRDE + sparse local refinement",
        "pure_cnn": False,
        "use_cmrde": True,
        "use_local_refinement": True,
        "use_ls_scna": False,
        "use_drcf": False,
    },
    "D": {
        "name": "D_LSSCNA",
        "description": "C + Label-Semantic-Guided SCNA",
        "pure_cnn": False,
        "use_cmrde": True,
        "use_local_refinement": True,
        "use_ls_scna": True,
        "use_drcf": False,
    },
    "E": {
        "name": "E_Full",
        "description": "D + DRCF full model",
        "pure_cnn": False,
        "use_cmrde": True,
        "use_local_refinement": True,
        "use_ls_scna": True,
        "use_drcf": True,
    },
}


# -----------------------------------------------------------------------------
# Arguments
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reset A/B/C/D/E ablation runner for GLR-DRCFNet"
    )

    parser.add_argument(
        "--experiments",
        default="E",
        help="Any combination of A/B/C/D/E. Default: E (full model)",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "train_test"],
        default="train_test",
    )

    # Dataset / split protocol.
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument(
        "--dataset",
        default="AID-Multilabel",
        help="AID-Multilabel | DFC15-Multilabel | MLRSNet",
    )
    parser.add_argument("--split-root", default=str(SPLIT_ROOT))
    parser.add_argument("--overwrite-splits", action="store_true")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    # Split seed controls only dataset membership. Training seeds control model
    # initialization, dropout, shuffle, augmentation and worker RNG.
    parser.add_argument("--protocol", choices=["official", "development"],
                        default="official",
                        help="official: original splits; development: validation only")
    parser.add_argument("--val-ratio", type=float, default=0.125,
                        help="Temporary holdout from official train only (AID: 300/2400)")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Fixed independently of training seeds; also used for MLRSNet")
    parser.add_argument("--dev-checkpoint", choices=["final", "best"], default="final",
                        help="AID/DFC15 development checkpoint: final epoch (default) or best val mAP")
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED,
                        help="First training seed when --seeds is not provided")
    parser.add_argument("--repeats", type=int, default=None,
                        help="Independent runs; default DEFAULT_TRAIN_REPEATS for training, 1 for test/resume")
    parser.add_argument("--seeds", nargs="+", default=None,
                        help="Explicit distinct training seeds, space or comma separated")
    parser.add_argument("--threshold", type=float, default=0.5)

    # Optimization: kept close to the previous stable runner.
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--aux-weight", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    # Model: intentionally unchanged in this reset stage.
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--favor-features", type=int, default=64)
    parser.add_argument(
        "--favor-orthogonal-scaling",
        type=int,
        choices=[0, 1],
        default=0,
    )
    parser.add_argument("--refine-ratio", type=float, default=0.15)
    parser.add_argument("--min-refine-nodes", type=int, default=4)
    parser.add_argument(
        "--local-kernel-size",
        type=int,
        choices=[3, 5],
        default=3,
    )
    parser.add_argument("--ls-scna-temperature", type=float, default=0.2)
    parser.add_argument("--anchor-temperature", type=float, default=0.25,
                        help="ASRC/DRCF label-wise confidence anchor temperature (Fig. 3); E only")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--gnn-correction-grad-scale",
        type=float,
        default=0.25,
        help=(
            "Gradient scale from the E2/E2.1 relation-correction path into the "
            "upstream GNN branch. 0=no correction-path gradient, "
            "1=full gradient. Default: 0.25."
        ),
    )
    parser.add_argument("--backbone-weights", default="")

    # Visualization diagnostics for Sec. 3.4.
    parser.add_argument(
        "--export-visualization-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "During final test, save branch probabilities, ASRC label-wise "
            "diagnostics, and SGLR-GNN node-level maps for qualitative analysis."
        ),
    )
    parser.add_argument(
        "--visualization-node-limit",
        type=int,
        default=5000,
        help=(
            "Maximum number of test samples whose node-level maps are saved. "
            "0 saves all. AID/DFC15 are fully covered by the default 5000; "
            "MLRSNet is capped to avoid very large files."
        ),
    )

    # Complexity analysis
    parser.add_argument(
        "--complexity-analysis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Output Params/FLOPs/MACs/FPS/latency/GPU memory statistics. "
            "Requires thop or fvcore for FLOPs."
        ),
    )
    parser.add_argument("--no-pretrained", action="store_true")

    # Runtime.
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--amp-dtype",
        choices=["fp16", "bf16"],
        default="bf16",
    )
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--matmul-precision",
        choices=["highest", "high", "medium"],
        default="high",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--detect-anomaly", action="store_true")
    parser.add_argument("--data-parallel", action="store_true")
    parser.add_argument("--disable-tqdm", action="store_true")

    # Compatibility / explicit test checkpoint.
    parser.add_argument("--resume", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output-dir", default="",
                        help="New results session directory; for test without --checkpoint, point to previous session")
    parser.add_argument(
        "--run-tag",
        default="revision",
        help=(
            "Short tag appended to output folders so successive B versions do not "
            "overwrite each other. Example: B0_diag, B1_readout, B2_favor128."
        ),
    )
    return parser


# -----------------------------------------------------------------------------
# Runtime helpers
# -----------------------------------------------------------------------------


def _validate_project_paths(args) -> None:
    print(f"[Path] main.py:      {Path(__file__).resolve()}")
    print(f"[Path] project root: {PROJECT_ROOT}")
    print(f"[Path] data root:    {args.data_root}")
    print(f"[Path] split root:   {args.split_root}")
    print(f"[Path] output root:  {OUTPUT_ROOT}")

    if not Path(args.data_root).is_dir():
        raise FileNotFoundError(
            f"datasets directory not found: {args.data_root}\n"
            "Expected local layout: C:\\AAAAA\\datasets\n"
            "Expected server layout: /home/datasets"
        )

    models_dir = PROJECT_ROOT / "models"
    if not models_dir.exists() or not models_dir.is_dir():
        raise FileNotFoundError(
            f"models directory not found: {models_dir}"
        )

    if PROJECT_ROOT.drive and PROJECT_ROOT.name != EXPECTED_LOCAL_PROJECT_NAME:
        print(
            f"[Path][Warning] Windows project folder is '{PROJECT_ROOT.name}', "
            f"not '{EXPECTED_LOCAL_PROJECT_NAME}'."
        )


def _resolve_device(device_arg: str) -> torch.device:
    arg = str(device_arg).strip().lower()
    if arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if arg == "cuda":
        arg = "cuda:0"
    if arg.startswith("cuda") and not torch.cuda.is_available():
        print("[Runtime] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    try:
        return torch.device(arg)
    except Exception as exc:
        raise ValueError(f"Invalid --device value: {device_arg}") from exc


def _auto_num_workers(requested: int) -> int:
    if requested >= 0:
        return requested
    cpu_count = os.cpu_count() or 4
    return max(2, min(8, cpu_count // 2))


def _version_tuple(value: str | None) -> Tuple[int, int]:
    if not value:
        return (0, 0)
    parts = value.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except Exception:
        return (0, 0)


def _configure_reproducibility(args) -> None:
    if not bool(args.deterministic):
        return

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def _configure_cuda(device: torch.device, args) -> None:
    _configure_reproducibility(args)
    torch.set_float32_matmul_precision(args.matmul_precision)

    if device.type != "cuda":
        return

    torch.cuda.set_device(device)
    if bool(args.deterministic):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.tf32)

    idx = device.index or 0
    props = torch.cuda.get_device_properties(idx)
    cc = torch.cuda.get_device_capability(idx)
    cuda_build = torch.version.cuda
    print(
        f"[GPU] {props.name} | VRAM={props.total_memory/(1024**3):.1f} GB | "
        f"compute capability={cc[0]}.{cc[1]} | PyTorch={torch.__version__} | "
        f"PyTorch CUDA={cuda_build}"
    )

    if cc[0] >= 12 and _version_tuple(cuda_build) < (12, 8):
        raise RuntimeError(
            "Blackwell GPU detected, but PyTorch CUDA build is older than 12.8."
        )


def _parse_experiments(raw: str) -> List[str]:
    cleaned = str(raw).upper().replace(",", "").replace(" ", "")
    selected: List[str] = []
    for ch in cleaned:
        if ch not in EXPERIMENTS:
            raise ValueError(
                f"Unknown experiment '{ch}'. Valid experiments: A/B/C/D/E."
            )
        if ch not in selected:
            selected.append(ch)
    if not selected:
        raise ValueError("No experiments selected.")
    return selected


def _build_experiment_model(letter: str, args, num_classes: int) -> nn.Module:
    cfg = EXPERIMENTS[letter]
    if cfg["pure_cnn"]:
        return ResNet101Baseline(
            num_classes=num_classes,
            pretrained_backbone=not args.no_pretrained,
            backbone_weights=args.backbone_weights,
        )

    model = build_model(
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        favor_features=args.favor_features,
        favor_orthogonal_scaling=args.favor_orthogonal_scaling,
        refine_ratio=args.refine_ratio,
        min_refine_nodes=args.min_refine_nodes,
        local_kernel_size=args.local_kernel_size,
        ls_scna_temperature=args.ls_scna_temperature,
        dropout=args.dropout,
        pretrained_backbone=not args.no_pretrained,
        backbone_weights=args.backbone_weights,
        use_cmrde=bool(cfg["use_cmrde"]),
        use_local_refinement=bool(cfg["use_local_refinement"]),
        use_drcf=bool(cfg["use_drcf"]),
        use_ls_scna=bool(cfg["use_ls_scna"]),
        gnn_correction_grad_scale=args.gnn_correction_grad_scale,
    )
    if cfg["use_drcf"]:
        demand = getattr(model, "label_correction_demand", None)
        if demand is None or not hasattr(demand, "anchor_temperature"):
            raise AttributeError("The supplied GLRDRCFNet needs label_correction_demand.anchor_temperature.")
        # This is a non-trainable Python scalar in the supplied model. Set it
        # before training AND evaluation, and preserve it in config/CSV.
        demand.anchor_temperature = float(args.anchor_temperature)
    return model


def _print_ablation_plan(selected: List[str]) -> None:
    print("\n" + "=" * 104)
    print("RESET V2 A/B/C/D/E ABLATION PLAN")
    print("=" * 104)
    print(
        f"{'ID':<3} {'ResNet101':<10} {'FAVOR+':<8} {'CMRDE+Local':<13} "
        f"{'LS-SCNA':<9} {'DRCF':<6} Description"
    )
    print("-" * 104)
    for letter in selected:
        cfg = EXPERIMENTS[letter]
        favor = not cfg["pure_cnn"]
        print(
            f"{letter:<3} {'Y':<10} {('Y' if favor else 'N'):<8} "
            f"{('Y' if cfg['use_cmrde'] and cfg['use_local_refinement'] else 'N'):<13} "
            f"{('Y' if cfg['use_ls_scna'] else 'N'):<9} "
            f"{('Y' if cfg['use_drcf'] else 'N'):<6} {cfg['description']}"
        )
    print("=" * 104 + "\n")


# -----------------------------------------------------------------------------
# Complexity analysis
# -----------------------------------------------------------------------------

def _profile_model_complexity(model: nn.Module, image_size: int, device: torch.device):
    """
    Profile model complexity using a dummy image.
    Outputs:
      - Parameters
      - FLOPs
      - MACs
      - Single-image latency
      - FPS
      - Peak CUDA memory
    """
    result = {
        "params_M": float("nan"),
        "flops_G": float("nan"),
        "macs_G": float("nan"),
        "latency_ms": float("nan"),
        "fps": float("nan"),
        "peak_memory_GB": float("nan"),
    }

    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    result["params_M"] = total_params / 1e6

    dummy = torch.randn(
        1, 3, image_size, image_size, device=device
    )

    # FLOPs / MACs
    try:
        if thop_profile is not None:
            macs, params = thop_profile(
                model,
                inputs=(dummy,),
                verbose=False,
            )
            result["macs_G"] = macs / 1e9
            result["flops_G"] = 2 * macs / 1e9
        elif FlopCountAnalysis is not None:
            flops = FlopCountAnalysis(model, dummy).total()
            result["flops_G"] = flops / 1e9
    except Exception as exc:
        print(f"[Complexity][Warning] FLOPs profiling failed: {exc}")

    # Inference latency
    try:
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.time()
            repeat = 50
            for _ in range(repeat):
                _ = model(dummy)

            if device.type == "cuda":
                torch.cuda.synchronize()

            latency = (time.time() - start) / repeat * 1000
            result["latency_ms"] = latency
            result["fps"] = 1000.0 / latency

            if device.type == "cuda":
                result["peak_memory_GB"] = (
                    torch.cuda.max_memory_allocated(device)
                    / (1024 ** 3)
                )

    except Exception as exc:
        print(f"[Complexity][Warning] latency profiling failed: {exc}")

    return result


def _print_complexity(info: Dict[str, object], letter: str):
    print(
        f"[Complexity] {letter}: "
        f"Params={info['params_M']:.2f}M | "
        f"FLOPs={info['flops_G']:.2f}G | "
        f"FPS={info['fps']:.2f}"
    )


# -----------------------------------------------------------------------------
# Fixed data protocol, independent training RNG
# -----------------------------------------------------------------------------

METRIC_KEYS = ("mAP", "OP", "OR", "OF1", "CP", "CR", "CF1")
PROFILE_KEYS = ("params_M", "flops_G", "macs_G", "fps", "latency_ms", "peak_memory_GB")


def _resolve_seeds(args) -> List[int]:
    if args.seeds:
        tokens = [part for value in args.seeds for part in re.split(r"[,\s]+", value) if part]
        seeds = [int(value) for value in tokens]
        if args.repeats is not None and args.repeats != len(seeds):
            raise ValueError("--repeats must equal the number of explicit --seeds.")
    else:
        n = args.repeats if args.repeats is not None else (
            1 if args.mode == "test" or args.resume or args.checkpoint else DEFAULT_TRAIN_REPEATS
        )
        if n < 1:
            raise ValueError("--repeats must be positive.")
        seeds = list(range(args.seed, args.seed + n))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct.")
    if any(not 0 <= seed < 2**32 for seed in [args.split_seed, *seeds]):
        raise ValueError("Split/training seeds must be in [0, 2**32).")
    return seeds


def _identity(record) -> str:
    # Stable per-image ID; paths in SampleRecord are relative to dataset_root.
    return str(record.path).replace("\\", "/")


def _check_disjoint(splits) -> None:
    seen = set()
    for name, records in splits.items():
        ids = [_identity(record) for record in records]
        if not ids:
            raise ValueError(f"Empty {name} split.")
        unique = set(ids)
        if len(unique) != len(ids):
            raise ValueError(f"Duplicate image IDs within {name}.")
        overlap = seen.intersection(unique)
        if overlap:
            raise ValueError(f"Overlapping data splits: {name}, example {next(iter(overlap))}")
        seen.update(unique)


def _temporary_holdout(records, ratio: float, seed: int):
    """Exact-size deterministic random holdout, from official train only.

    Sorting IDs before shuffling makes the split insensitive to input record
    order; this RNG does not consume or depend on any model training RNG.
    No external stratification dependency is required. Class support is
    recorded below so missing/rare labels are visible rather than concealed.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError("--val-ratio must be strictly between 0 and 1.")
    if len(records) < 2:
        raise ValueError("A temporary split needs at least two training records.")
    ordered = sorted(records, key=_identity)
    n_val = max(1, min(len(ordered) - 1, int(round(len(ordered) * ratio))))
    indices = list(range(len(ordered)))
    random.Random(seed).shuffle(indices)
    val_indices = set(indices[:n_val])
    train = [r for i, r in enumerate(ordered) if i not in val_indices]
    val = [r for i, r in enumerate(ordered) if i in val_indices]
    return train, val


def _support(records, class_names):
    counts = [0] * len(class_names)
    for record in records:
        if len(record.target) != len(counts):
            raise ValueError(f"Unexpected label count: {_identity(record)}")
        for i, target in enumerate(record.target):
            counts[i] += int(target)
    return dict(zip(class_names, counts))


def _fingerprint(records) -> str:
    """Stable checksum of the exact ordered paths and their label vectors."""
    digest = hashlib.sha256()
    for record in records:
        digest.update(json.dumps([_identity(record), list(map(int, record.target))],
                                 ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _write_json(path: Path, obj) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False, default=str)
    temp.replace(path)


def _prepare_protocol(args, session_dir: Path):
    # Call the project's existing split preparation ONCE, using the split seed.
    # In AID/DFC15 it verifies the official folders; for MLRSNet it controls
    # the project's original deterministic 40/10/50 protocol.
    dataset_root, class_names, original = prepare_splits(
        data_root=args.data_root,
        dataset_name=args.dataset,
        split_root=args.split_root,
        seed=args.split_seed,
        overwrite=bool(args.overwrite_splits),
    )
    _check_disjoint(original)
    temporary = args.protocol == "development" and "val" not in original
    if temporary:
        train, val = _temporary_holdout(original["train"], args.val_ratio, args.split_seed)
        active = {"train": train, "val": val}
        assert {_identity(r) for r in train + val} == {
            _identity(r) for r in original["train"]
        }
        _check_disjoint({**active, "official_test": original["test"]})
        policy = "temporary_validation_from_official_train_only"
    elif args.protocol == "development":
        # MLRSNet already has a validation split. Do not re-split or test it.
        active = {"train": original["train"], "val": original["val"]}
        policy = "existing_validation_only"
    else:
        active = original
        policy = "original_official_protocol"
    _check_disjoint(active)

    split_dir = session_dir / "split_manifest"
    split_dir.mkdir(parents=True, exist_ok=False)
    # Record actual active split member IDs, labels and class support; do not
    # alter official cache files or copy any test samples into development.
    for name, records in active.items():
        with (split_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps({"path": _identity(r), "target": list(map(int, r.target))},
                                   ensure_ascii=False) + "\n")

    manifest = {
        "dataset": args.dataset,
        "dataset_root": str(dataset_root),
        "protocol": args.protocol,
        "policy": policy,
        "split_seed": args.split_seed,
        "temporary_val_ratio": args.val_ratio if temporary else None,
        "temporary_split_method": "sorted_ids_seeded_random_holdout" if temporary else None,
        "official_counts": {k: len(v) for k, v in original.items()},
        "active_counts": {k: len(v) for k, v in active.items()},
        "official_test_evaluated_in_this_protocol": args.protocol == "official" and args.mode != "train",
        "official_test_metadata_sha256": _fingerprint(original["test"]),
        "active_split_sha256": {k: _fingerprint(v) for k, v in active.items()},
        "class_names": list(class_names),
        "class_support": {k: _support(v, class_names) for k, v in active.items()},
    }
    _write_json(split_dir / "protocol.json", manifest)
    print(f"[Protocol] {args.dataset} | {policy} | split_seed={args.split_seed}")
    print(f"[Protocol] Original: {manifest['official_counts']}; active: {manifest['active_counts']}")
    if temporary:
        for name in ("train", "val"):
            absent = [label for label, count in manifest["class_support"][name].items() if not count]
            if absent:
                print(f"[Protocol][Warning] {name} lacks positive samples for: {absent}. "
                      "Inspect this fixed split before the sweep; metrics.py excludes absent classes.")
    return dataset_root, list(class_names), active, manifest


def _build_seed_loaders(args, dataset_root, active_splits, training_seed):
    """Use original dataset.build_dataloaders RNG semantics, fixed split records.

    Original training uses a dedicated Generator(seed), while non-shuffled
    evaluation loaders have no generator argument. In particular, do NOT
    attach separate generators to those evaluation loaders: doing so changes
    global RNG consumption (also between epochs for MLRSNet validation).
    """
    train_ds = RemoteSensingMultiLabelDataset(
        dataset_root, active_splits["train"], build_transforms(args.image_size, True)
    )
    if args.protocol == "official":
        test_ds = RemoteSensingMultiLabelDataset(
            dataset_root, active_splits["test"], build_transforms(args.image_size, False)
        )
    generator = torch.Generator()
    generator.manual_seed(training_seed)
    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and torch.cuda.is_available(),
        worker_init_fn=_worker_init_fn,
        persistent_workers=args.num_workers > 0,
    )
    if args.num_workers > 0:
        common["prefetch_factor"] = max(int(args.prefetch_factor), 1)

    loaders = {
        "train": DataLoader(train_ds, shuffle=True, drop_last=False,
                            generator=generator, **common),
    }
    if args.protocol == "official":
        loaders["test"] = DataLoader(test_ds, shuffle=False, drop_last=False, **common)
    if "val" in active_splits:
        val_ds = RemoteSensingMultiLabelDataset(
            dataset_root, active_splits["val"], build_transforms(args.image_size, False)
        )
        loaders["val"] = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    if args.protocol == "development":
        # The Trainer requires a "test" key, but only the temporary (or
        # MLRSNet existing) validation loader is present; no official test
        # loader is created, and trainer.test() is never called in this mode.
        assert "val" in loaders and "test" not in loaders
        loaders["test"] = loaders["val"]
    return loaders


def _checkpoint_policy(args, active_splits) -> str:
    if args.protocol == "development" and args.dataset != "MLRSNet" and args.dev_checkpoint == "final":
        return "development_fixed_final_epoch"
    return "best_validation_mAP" if "val" in active_splits else "fixed_final_epoch"


def _expected_checkpoint(run_dir: Path, policy: str) -> Path:
    filename = {
        "development_fixed_final_epoch": "last.pth",
        "best_validation_mAP": "best.pth",
        "fixed_final_epoch": "final.pth",
    }[policy]
    path = run_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Expected {policy} checkpoint not found: {path}")
    return path


def _evaluate_validation(trainer, checkpoint: Path) -> Dict[str, object]:
    """Keep validation outputs correctly named (rather than test_metrics.json)."""
    load_checkpoint(checkpoint, trainer.model, strict=True, map_location="cpu")
    trainer.model.to(trainer.device)
    with torch.no_grad():
        loss, metrics, diagnostics = trainer._run_epoch("val", 0, False, True)
    payload = {
        "checkpoint": str(checkpoint),
        "evaluation_split": "val",
        "checkpoint_policy": trainer.args.effective_checkpoint_policy,
        "loss": loss,
        **metrics,
        **diagnostics,
    }
    _write_json(trainer.output_dir / "val_metrics.json", _json_safe(payload))
    return metrics


# -----------------------------------------------------------------------------
# Outputs: raw runs and independent-run statistics (sample standard deviation)
# -----------------------------------------------------------------------------


def _finite(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _json_safe(obj):
    # Strict JSON: no non-standard NaN/Inf tokens.
    if isinstance(obj, dict):
        return {key: _json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_json_safe(value) for value in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_csv(path: Path, fields, rows) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _aggregate(rows, expected_seeds, selected):
    display_rows, numeric_rows = [], []
    # Metrics are the original percentages (0-100), not fraction × 100 again.
    for letter in selected:
        group = [r for r in rows if r["experiment"] == letter]
        if not group:
            continue
        evaluated = [r for r in group if r["evaluation_split"] != "none"]
        purposes = {r["evaluation_split"] for r in group}
        if len(purposes) != 1:
            raise RuntimeError("Refusing to aggregate validation and test results together.")
        base = {
            "dataset": group[0]["dataset"], "protocol": group[0]["protocol"],
            "evaluation_split": group[0]["evaluation_split"],
            "experiment": letter, "name": group[0]["name"],
            "split_seed": group[0]["split_seed"],
            "refine_ratio": group[0]["refine_ratio"],
            "anchor_temperature": group[0]["anchor_temperature"],
            "ls_scna_temperature": group[0]["ls_scna_temperature"],
            "runs_completed": len(group), "runs_expected": len(expected_seeds),
            "evaluated_runs": len(evaluated),
            "independent_training_runs": sum(bool(r["independent_training"]) for r in group),
            "training_seeds": ",".join(str(r["seed"]) for r in group),
            "status": "complete" if len(group) == len(expected_seeds) else "partial",
        }
        display, numeric = dict(base), dict(base)
        for key in (*METRIC_KEYS, "final_train_mAP", "selection_mAP", *PROFILE_KEYS):
            values = [v for r in group if (v := _finite(r.get(key))) is not None]
            # Optional diagnostics may be unavailable; expose the valid count.
            if key in METRIC_KEYS and evaluated and len(values) != len(evaluated):
                raise RuntimeError(f"Missing evaluated {key}; refusing partial metric statistics.")
            mean = statistics.mean(values) if values else None
            std = statistics.stdev(values) if len(values) >= 2 else None  # ddof=1
            display[key] = (
                f"{mean:.2f} ± {std:.2f}" if std is not None
                else f"{mean:.2f} ± N/A" if mean is not None else ""
            )
            numeric[f"{key}_mean"] = mean
            numeric[f"{key}_std"] = std
            numeric[f"{key}_n"] = len(values)
        display_rows.append(display)
        numeric_rows.append(numeric)
    return display_rows, numeric_rows


def _save_summary(session_dir: Path, rows, expected_seeds, selected):
    common = [
        "dataset", "protocol", "evaluation_split", "experiment", "name",
        "split_seed", "refine_ratio", "anchor_temperature", "ls_scna_temperature",
        "runs_completed", "runs_expected", "evaluated_runs", "independent_training_runs",
        "training_seeds", "status",
    ]
    fields = [
        "dataset", "protocol", "evaluation_split", "experiment", "name", "seed",
        "split_seed", "checkpoint_policy", "selection_mAP", "final_train_mAP",
        *METRIC_KEYS, *PROFILE_KEYS, "refine_ratio", "ls_scna_temperature",
        "anchor_temperature", "checkpoint", "output_dir", "independent_training",
    ]
    display, numeric = _aggregate(rows, expected_seeds, selected)
    keys = [*METRIC_KEYS, "final_train_mAP", "selection_mAP", *PROFILE_KEYS]
    _write_csv(session_dir / "runs.csv", fields, rows)
    _write_csv(session_dir / "summary.csv", common + keys, display)
    _write_csv(session_dir / "summary_numeric.csv",
               common + [f"{key}_{suffix}" for key in keys for suffix in ("mean", "std", "n")],
               numeric)
    _write_json(session_dir / "runs.json", _json_safe(rows))
    print(f"[Results] Updated {session_dir / 'summary.csv'}")
    for row in display:
        print(f"  {row['name']} ({row['evaluation_split']}; "
              f"{row['runs_completed']}/{row['runs_expected']} runs): "
              + " | ".join(f"{key}={row[key] or '-'}" for key in METRIC_KEYS))


# -----------------------------------------------------------------------------
# Sessions and independent runs
# -----------------------------------------------------------------------------


def _session_dir(args, selected):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = re.sub(r"[^\w.-]+", "_", str(args.run_tag)).strip("._-") or "revision"
    default = (OUTPUT_ROOT / "ablations_reset_v3" / args.dataset / args.protocol /
               f"{stamp}_{''.join(selected)}_{tag}")
    source = None
    if args.mode == "test" and not args.checkpoint:
        if not args.output_dir:
            raise ValueError("For test-only, supply --checkpoint for one run or "
                             "--output-dir pointing to an earlier training session (and matching seeds).")
        source = Path(args.output_dir).expanduser().resolve()
        if not source.is_dir():
            raise FileNotFoundError(source)
        session = source / f"evaluation_{stamp}"
    elif args.output_dir:
        session = Path(args.output_dir).expanduser().resolve()
    else:
        session = default
    if session.exists() and (not session.is_dir() or any(session.iterdir())):
        raise FileExistsError(f"Not overwriting existing outputs: {session}. Use a new --output-dir.")
    session.mkdir(parents=True, exist_ok=True)
    return session, source


def _run_dir(session_dir, letter, seed):
    return session_dir / EXPERIMENTS[letter]["name"] / f"seed_{seed}"


def _check_prior_config(checkpoint, args, seed, manifest, letter):
    # Only for test-only/explicit resume; protect against wrong data protocols.
    config_path = checkpoint.parent / "config.json"
    if not config_path.is_file():
        if args.protocol == "development":
            raise ValueError("Development evaluation/resume needs a previous development checkpoint "
                             "with verified split metadata; do not evaluate an official-training "
                             "checkpoint on part of its own training set.")
        print(f"[Checkpoint][Warning] Missing {config_path}; ensure checkpoint matches data/model/seed.")
        return
    prior = json.loads(config_path.read_text(encoding="utf-8"))
    if args.protocol == "development" and (
        prior.get("protocol") != "development" or "active_split_sha256" not in prior
    ):
        raise ValueError("Development mode requires a development checkpoint with the matching "
                         "held-out split fingerprint; official or unverifiable checkpoints are not allowed.")
    expected = {
        "dataset": args.dataset, "protocol": args.protocol,
        "split_seed": args.split_seed, "seed": seed, "experiment_letter": letter,
        "active_split_sha256": manifest["active_split_sha256"],
        "refine_ratio": args.refine_ratio, "ls_scna_temperature": args.ls_scna_temperature,
        "anchor_temperature": args.anchor_temperature,
        "embed_dim": args.embed_dim, "num_heads": args.num_heads,
        "favor_features": args.favor_features, "favor_orthogonal_scaling": args.favor_orthogonal_scaling,
        "local_kernel_size": args.local_kernel_size, "min_refine_nodes": args.min_refine_nodes,
        "gnn_correction_grad_scale": args.gnn_correction_grad_scale,
        "image_size": args.image_size, "threshold": args.threshold,
        "effective_checkpoint_policy": _checkpoint_policy(args, manifest["active_counts"]),
    }
    for key, current in expected.items():
        if key in prior and prior[key] != current:
            raise ValueError(f"Checkpoint config differs for {key}: {prior[key]!r} vs {current!r}.")
    if "active_split_sha256" not in prior:
        print("[Checkpoint][Warning] Legacy checkpoint has no split fingerprint; "
              "its original split/seed must be verified manually.")


def _run_one(args, letter, training_seed, dataset_root, class_names, active_splits,
             manifest, session_dir, source_session, device):
    cfg = EXPERIMENTS[letter]
    # Complete RNG reset BEFORE dataset/model initialization.
    seed_everything(training_seed, deterministic=args.deterministic)
    loaders = _build_seed_loaders(args, dataset_root, active_splits, training_seed)
    model = _build_experiment_model(letter, args, len(class_names))
    model.to(device)

    # Restore original main.py: model -> complexity profiling -> DataParallel
    # -> Trainer -> train -> evaluation. The profiling dummy torch.randn()
    # intentionally consumes RNG exactly where it did in the original code.
    # Do NOT move it after train or add another seed reset here.
    complexity = {}
    if args.complexity_analysis:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        complexity = _profile_model_complexity(model, args.image_size, device)
        _print_complexity(complexity, letter)

    if args.data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    exp_args = argparse.Namespace(**vars(args))
    exp_args.seed = training_seed
    exp_args.training_rng_protocol = TRAINING_RNG_PROTOCOL
    exp_args.experiment_letter = letter
    exp_args.active_split_sha256 = manifest["active_split_sha256"]
    policy = _checkpoint_policy(args, active_splits)
    exp_args.effective_checkpoint_policy = policy
    exp_args.output_dir = str(_run_dir(session_dir, letter, training_seed))
    exp_args.disable_cmrde = not bool(cfg["use_cmrde"])
    exp_args.disable_local_refinement = not bool(cfg["use_local_refinement"])
    exp_args.disable_ls_scna = not bool(cfg["use_ls_scna"])
    exp_args.disable_drcf = not bool(cfg["use_drcf"])
    # Retain the caller's visualization setting. During parameter sweeps use
    # --no-export-visualization-data to reduce storage. A development export
    # is named val_* and may support later calibration/diagnostic analysis.

    if args.resume:
        # Explicit single-run continuation only. Preserve original history and
        # best checkpoint; never count a resumed run as independent training.
        resume = Path(args.resume).expanduser().resolve()
        if not resume.is_file() or resume.name != "last.pth":
            raise ValueError("--resume must point to an existing last.pth.")
        _check_prior_config(resume, args, training_seed, manifest, letter)
        exp_args.resume = str(resume)
        exp_args.output_dir = str(resume.parent)
        if policy == "best_validation_mAP" and not (resume.parent / "best.pth").is_file():
            raise FileNotFoundError("Resuming validation-selected training requires earlier best.pth.")
    run_dir = Path(exp_args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=bool(args.resume))
    print(f"\n[Run] {args.dataset} | {letter} | seed={training_seed} | {policy}")
    print(f"[Run] Output: {run_dir}")

    trainer = Trainer(model, loaders, class_names, exp_args, device)
    train_info = {}
    checkpoint = None
    eval_metrics = {}
    eval_split = "none"
    if args.mode in ("train", "train_test"):
        if args.resume and trainer.start_epoch >= args.epochs:
            raise ValueError("Resume start_epoch must be smaller than --epochs.")
        train_info = trainer.train()
        checkpoint = _expected_checkpoint(run_dir, policy)
    if args.mode in ("test", "train_test"):
        if args.mode == "test":
            if args.checkpoint:
                checkpoint = Path(args.checkpoint).expanduser().resolve()
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
            else:
                checkpoint = _expected_checkpoint(_run_dir(source_session, letter, training_seed), policy)
            _check_prior_config(checkpoint, args, training_seed, manifest, letter)
        assert checkpoint is not None
        if args.protocol == "development":
            eval_split = "val"
            eval_metrics = _evaluate_validation(trainer, checkpoint)
        else:
            eval_split = "test"
            # The only call to Trainer.test is under official protocol.
            eval_metrics = trainer.test(str(checkpoint))
        missing = [key for key in METRIC_KEYS if _finite(eval_metrics.get(key)) is None]
        if missing:
            raise FloatingPointError(f"Missing/non-finite evaluation metrics: {missing}")

    selection_map = train_info.get("selection_mAP")
    if eval_split == "val":
        # Report the actual selected checkpoint's validation mAP. For the
        # default fixed-final development policy do not report best-of-epochs.
        selection_map = eval_metrics["mAP"]
    elif policy == "development_fixed_final_epoch":
        selection_map = None

    row = {
        "dataset": args.dataset, "protocol": args.protocol,
        "evaluation_split": eval_split, "experiment": letter, "name": cfg["name"],
        "seed": training_seed, "split_seed": args.split_seed,
        "checkpoint_policy": policy,
        "selection_mAP": _finite(selection_map),
        "final_train_mAP": _finite(train_info.get("final_train_mAP")),
        **{key: _finite(eval_metrics.get(key)) for key in METRIC_KEYS},
        **{key: _finite(complexity.get(key)) for key in PROFILE_KEYS},
        "refine_ratio": args.refine_ratio, "ls_scna_temperature": args.ls_scna_temperature,
        "anchor_temperature": args.anchor_temperature,
        "checkpoint": str(checkpoint) if checkpoint else "",
        "output_dir": str(run_dir),
        "independent_training": args.mode != "test" and not bool(args.resume),
    }
    _write_json(run_dir / "run_result.json", row)
    # All optimizer/scheduler/model/DataLoader state goes out of scope here.
    return row


def run(args) -> None:
    args.dataset = normalize_dataset_name(args.dataset)
    args.data_root = str(Path(args.data_root).expanduser().resolve())
    args.split_root = str(Path(args.split_root).expanduser().resolve())
    args.num_workers = _auto_num_workers(args.num_workers)
    selected = _parse_experiments(args.experiments)
    seeds = _resolve_seeds(args)
    if not math.isfinite(args.anchor_temperature) or args.anchor_temperature <= 0:
        raise ValueError("--anchor-temperature must be positive and finite.")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive.")
    if args.protocol == "development" and not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be strictly between 0 and 1.")
    if (args.resume or args.checkpoint) and (len(selected) != 1 or len(seeds) != 1):
        raise ValueError("Explicit --resume/--checkpoint is single-model, single-seed only.")
    if args.resume and (args.mode == "test" or args.checkpoint):
        raise ValueError("--resume is only for continuing one training run.")
    if args.checkpoint and args.mode != "test":
        raise ValueError("--checkpoint is test-only. Fresh independent training must not load a checkpoint.")
    _validate_project_paths(args)
    # Original main.py also seeds once before CUDA runtime configuration.
    # Every actual run then resets independently to its own training seed.
    seed_everything(seeds[0], deterministic=args.deterministic)
    device = _resolve_device(args.device)
    _configure_cuda(device, args)
    _print_ablation_plan(selected)
    session_dir, source_session = _session_dir(args, selected)
    dataset_root, class_names, active_splits, manifest = _prepare_protocol(args, session_dir)
    print(f"[Session] {session_dir}")
    print(f"[Session] training seeds={seeds}; split seed={args.split_seed}")
    print(f"[Session] epochs={args.epochs}; RNG protocol={TRAINING_RNG_PROTOCOL}; "
          f"pre-training complexity profiling={args.complexity_analysis}")
    print(f"[Session] total model-seed runs={len(selected) * len(seeds)}")
    print(f"[Session] evaluation={'validation only' if args.protocol == 'development' else 'official test'}")
    _write_json(session_dir / "session_config.json", {
        **vars(args), "training_seeds": seeds, "experiments_selected": selected,
        "split_manifest": "split_manifest/protocol.json", "metric_units": "percent",
        "training_rng_protocol": TRAINING_RNG_PROTOCOL,
        "std_definition": "sample standard deviation (n-1); N/A when n < 2",
        "expected_runs": len(selected) * len(seeds),
    })
    _write_json(session_dir / "session_status.json", {
        "status": "running", "completed_runs": 0,
        "expected_runs": len(selected) * len(seeds),
    })
    # Save after every successful repeat, so a later failure does not erase
    # completed results. No failed run is silently skipped or treated as zero.
    rows = []
    try:
        for letter in selected:
            for training_seed in seeds:
                row = _run_one(args, letter, training_seed, dataset_root, class_names,
                               active_splits, manifest, session_dir, source_session, device)
                rows.append(row)
                _save_summary(session_dir, rows, seeds, selected)
                _write_json(session_dir / "session_status.json", {
                    "status": "running", "completed_runs": len(rows),
                    "expected_runs": len(selected) * len(seeds),
                })
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    except BaseException:
        _write_json(session_dir / "session_status.json", {
            "status": "incomplete", "completed_runs": len(rows),
            "expected_runs": len(selected) * len(seeds),
        })
        raise
    _write_json(session_dir / "session_status.json", {
        "status": "complete", "completed_runs": len(rows),
        "expected_runs": len(selected) * len(seeds),
    })
    print(f"\n[Done] Raw per-seed: {session_dir / 'runs.csv'}")
    print(f"[Done] Paper mean ± SD: {session_dir / 'summary.csv'}")
    print(f"[Done] Numeric stats: {session_dir / 'summary_numeric.csv'}")


if __name__ == "__main__":
    run(build_parser().parse_args())
