"""Strict, CPU-only configuration loading for the frozen Chapter V protocol."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """An invalid configuration or inconsistent frozen input."""


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader: _UniqueLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ConfigError(f"YAML mapping keys must be strings at {key_node.start_mark}")
        if key in result:
            raise ConfigError(f"duplicate YAML key {key!r} at {key_node.start_mark}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)

SOURCES = ("fkg_ub", "iium")
SPLITS = ("train", "val", "test")
LABELS = {"female": 0, "male": 1}
EXPECTED_COUNTS = {
    "fkg_ub": {"train": {"female": 137, "male": 82},
               "val": {"female": 29, "male": 18},
               "test": {"female": 29, "male": 18}},
    "iium": {"train": {"female": 562, "male": 320},
             "val": {"female": 120, "male": 69},
             "test": {"female": 120, "male": 69}},
}
SCENARIOS = {
    "E1": {"model_source": "fkg_ub", "test_source": "fkg_ub"},
    "E2": {"model_source": "fkg_ub", "test_source": "iium"},
    "E3": {"model_source": "iium", "test_source": "iium"},
    "E4": {"model_source": "iium", "test_source": "fkg_ub"},
}

# Required structure is explicit, not inferred from a mutable draft on disk.
_STRUCTURE = {
    "schema_version": None, "planning_only": None, "execution_enabled": None,
    "reference": {"proposal_pdf": None, "proposal_sha256": None},
    "paths": dict.fromkeys(("base", "dataset_root", "inclusion_manifest", "split_manifest",
                            "split_summary", "gradcam_examples", "output_root")),
    "data": dict.fromkeys(("minimum_age_years", "expected_images", "expected_groups", "sources",
                           "image_location", "class_balancing", "label_encoding", "positive_label",
                           "group_column", "inclusion_sha256", "split_sha256",
                           "gradcam_examples_sha256", "expected_counts")),
    "reproducibility": dict.fromkeys(("split_seed", "reuse_existing_split", "search_seed",
        "final_seeds", "pythonhashseed_from_run_seed", "cublas_workspace_config",
        "deterministic_algorithms", "cudnn_benchmark", "dataloader_worker_seeding")),
    "model": dict.fromkeys(("architecture", "pretrained_dataset", "weights_id", "output_logits",
                            "finetune_backbone", "dropout_probability")),
    "preprocessing": {
        "output_size": None, "grayscale_to_channels": None,
        "padding": dict.fromkeys(("placement", "target", "fill_value")),
        "resize_interpolation": None,
        "normalization": dict.fromkeys(("source", "mean", "std")),
        "augmentation": dict.fromkeys(("apply_to", "operation_order", "rotation_degrees",
            "translation_fraction", "brightness_range", "contrast_range", "probabilities")),
    },
    "runtime": dict.fromkeys(("expected_gpu", "device", "num_workers", "mixed_precision",
                              "software_versions")),
    "training": {
        "batch_size": None, "preflight_batch_candidates": None, "max_epochs": None,
        "optimizer": dict.fromkeys(("name", "betas", "epsilon")),
        "objective": dict.fromkeys(("name", "reduction", "class_weights", "pos_weight")),
        "baseline": dict.fromkeys(("learning_rate", "weight_decay")),
        "checkpoint": dict.fromkeys(("primary_metric", "primary_mode", "tie_breakers")),
        "early_stopping": dict.fromkeys(("monitor", "mode", "patience", "min_delta",
                                         "reset_patience_on_bce_tie_break")),
        "failed_run_policy": dict.fromkeys(("max_infrastructure_retries", "retry_from",
                                            "preserve_config_and_seed", "record_failure_reason")),
        "identical_baseline_and_selected": None,
    },
    "search": dict.fromkeys(("strategy", "selection_split", "select_separately_per_source",
                             "candidate_tie_breakers", "candidates")),
    "evaluation": dict.fromkeys(("threshold", "primary_metric", "supplementary_metrics",
        "undefined_metric", "include_undefined_reason", "auc_input", "comparisons", "seed_summary",
        "development_complete_for_both_sources_before_test_predictions", "scenarios")),
    "gradcam": dict.fromkeys(("expected_unique_images", "training_seed", "target_class",
        "positive_class_score", "negative_class_score", "target_layer", "use_model_eval_mode",
        "enable_gradients_for_class_score", "optimizer_step", "map_interpolation",
        "normalization", "colormap", "overlay_alpha")),
    "pending_before_experiments": None,
}


def _shape(value: Any, schema: dict, prefix: str = "config") -> None:
    if not isinstance(value, dict):
        raise ConfigError(f"{prefix} must be a mapping")
    missing, extra = schema.keys() - value.keys(), value.keys() - schema.keys()
    if missing:
        raise ConfigError(f"{prefix}: missing keys {sorted(missing)}")
    if extra:
        raise ConfigError(f"{prefix}: unknown keys {sorted(extra)}")
    for key, child in schema.items():
        if isinstance(child, dict):
            _shape(value[key], child, f"{prefix}.{key}")


def _get(config: dict, key: str) -> Any:
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ConfigError(f"missing configuration key {key}")
        value = value[part]
    return value


def _exact(config: dict, key: str, expected: Any) -> None:
    # JSON distinguishes true/1 even inside nested lists and mappings.
    if json.dumps(_get(config, key), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ConfigError(f"{key} must be {expected!r} (frozen research protocol)")


def _number(value: Any, key: str, low: float | None = None,
            high: float | None = None, integer: bool = False) -> None:
    if (type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value)
            or (low is not None and value < low) or (high is not None and value > high)):
        raise ConfigError(f"{key} must be a finite {'integer' if integer else 'number'}"
                          f" in [{low}, {high}], got {value!r}")


def _text(value: Any, key: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a nonempty string")


def _vector(value: Any, key: str, length: int, low: float, high: float | None = None) -> None:
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"{key} must be a list of length {length}")
    for item in value:
        _number(item, key, low, high)


def _merge(parent: dict, child: dict) -> dict:
    result = copy.deepcopy(parent)
    for key, value in child.items():
        result[key] = (_merge(result[key], value)
                       if isinstance(value, dict) and isinstance(result.get(key), dict)
                       else copy.deepcopy(value))
    return result


def _read(path: Path, chain: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in chain:
        raise ConfigError(f"extends cycle: {' -> '.join(map(str, (*chain, path)))}")
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.load(stream, Loader=_UniqueLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read YAML {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigError(f"{path}: configuration must be a mapping")
    has_parent = "extends" in config
    parent = config.pop("extends", None)
    if has_parent:
        _text(parent, "extends")
        if Path(parent).is_absolute():
            raise ConfigError("extends must be a relative parent YAML path")
        config = _merge(_read(path.parent / parent, (*chain, path)), config)
    return config


def resolve_path(config: dict, key: str) -> Path:
    """Resolve a paths key (or dotted key) inside the repository, including symlinks."""
    value = _get(config, key if "." in key else f"paths.{key}")
    _text(value, key)
    if "_repo_root" not in config:
        raise ConfigError("config has no _repo_root; use load_config first")
    root = Path(config["_repo_root"]).resolve()
    relative = Path(value)
    if relative.is_absolute():
        raise ConfigError(f"{key} must be repository-relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ConfigError(f"{key} escapes repository root: {value}")
    return path


def config_digest(config: dict) -> str:
    """SHA-256 of effective JSON, excluding all underscore-prefixed internal keys."""
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if not key.startswith("_")}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    try:
        payload = json.dumps(clean(config), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ConfigError(f"configuration is not canonical JSON: {exc}") from exc
    return hashlib.sha256(payload).hexdigest()


def load_config(path: str | Path, repo_root: str | Path | None = None,
                stage: str = "validate") -> dict:
    """Load/merge YAML and enforce schema, protocol and stage-specific readiness.

    validate allows draft nulls; preflight requires usable model/transforms/runtime
    but not software-version locking or Grad-CAM settings. Experiment (and CLI
    experiment-stage aliases) requires a frozen, enabled, fully resolved config.
    This function never imports tensor libraries or checks GPU availability.
    """
    experiments = {"experiment", "search", "train-final", "evaluate", "gradcam", "aggregate"}
    if stage not in {"validate", "preflight"} | experiments:
        raise ConfigError(f"unknown stage {stage!r}")
    config = _read(Path(path))
    # Fail with ConfigError for YAML dates, sets, alias cycles and nonfinite
    # numbers before any individual invariant attempts JSON comparison.
    config_digest(config)
    _shape(config, _STRUCTURE)
    config["_repo_root"] = str(Path(repo_root).resolve() if repo_root is not None
                               else Path(__file__).resolve().parents[3])
    config["_stage"] = stage
    for key in ("planning_only", "execution_enabled"):
        if type(config[key]) is not bool:
            raise ConfigError(f"{key} must be a boolean")
    invariants = {
        "schema_version": 1, "paths.base": "repository_root",
        "data.minimum_age_years": 18.0, "data.expected_images": 1573,
        "data.expected_groups": 1505, "data.sources": list(SOURCES),
        "data.image_location": "source_subfolders", "data.class_balancing": "none",
        "data.label_encoding": LABELS, "data.positive_label": "male",
        "data.group_column": "split_group_id", "data.expected_counts": EXPECTED_COUNTS,
        "reproducibility.split_seed": 20260929, "reproducibility.search_seed": 8128,
        "reproducibility.final_seeds": [1103, 2207, 3301],
        "reproducibility.reuse_existing_split": True,
        "reproducibility.pythonhashseed_from_run_seed": True,
        "reproducibility.cublas_workspace_config": ":4096:8",
        "reproducibility.deterministic_algorithms": True,
        "reproducibility.cudnn_benchmark": False,
        "reproducibility.dataloader_worker_seeding": True,
        "model.architecture": "efficientnet_b4", "model.pretrained_dataset": "ImageNet",
        "model.output_logits": 1, "model.finetune_backbone": True,
        "preprocessing.output_size": [380, 380], "preprocessing.grayscale_to_channels": 3,
        "preprocessing.padding.placement": "symmetric", "preprocessing.padding.target": "square",
        "preprocessing.normalization.source": "verified_pretrained_weights",
        "preprocessing.augmentation.apply_to": "train",
        "training.optimizer.name": "Adam", "training.objective.name": "BCEWithLogitsLoss",
        "training.objective.reduction": "mean", "training.objective.class_weights": None,
        "training.objective.pos_weight": None,
        "training.checkpoint.primary_metric": "val_balanced_accuracy",
        "training.checkpoint.primary_mode": "max",
        "training.checkpoint.tie_breakers": ["val_bce_ascending", "epoch_ascending"],
        "training.early_stopping.monitor": "val_balanced_accuracy",
        "training.early_stopping.mode": "max",
        "training.early_stopping.reset_patience_on_bce_tie_break": False,
        "training.failed_run_policy.retry_from": "start",
        "training.failed_run_policy.preserve_config_and_seed": True,
        "training.failed_run_policy.record_failure_reason": True,
        "training.identical_baseline_and_selected": "reuse_run_with_explicit_alias",
        "search.strategy": "ordered_grid", "search.selection_split": "source_val",
        "search.select_separately_per_source": True,
        "search.candidate_tie_breakers": ["val_bce_ascending", "candidate_order_ascending"],
        "evaluation.threshold": 0.5, "evaluation.primary_metric": "balanced_accuracy",
        "evaluation.supplementary_metrics": ["accuracy", "precision", "sensitivity", "specificity",
                                               "f1", "auc_roc", "tp", "fp", "fn", "tn"],
        "evaluation.undefined_metric": "NA", "evaluation.include_undefined_reason": True,
        "evaluation.auc_input": "probability_before_threshold",
        "evaluation.comparisons": "descriptive",
        "evaluation.seed_summary": {"mean": True, "std_ddof": 1, "report_valid_seed_count": True},
        "evaluation.development_complete_for_both_sources_before_test_predictions": True,
        "evaluation.scenarios": SCENARIOS,
        "gradcam.expected_unique_images": 8, "gradcam.training_seed": 1103,
        "gradcam.target_class": "ground_truth", "gradcam.positive_class_score": "z",
        "gradcam.negative_class_score": "negative_z", "gradcam.use_model_eval_mode": True,
        "gradcam.enable_gradients_for_class_score": True, "gradcam.optimizer_step": False,
    }
    for key, value in invariants.items():
        _exact(config, key, value)
    for key in config["paths"]:
        if key != "base":
            resolve_path(config, key)
    resolve_path(config, "reference.proposal_pdf")
    for key in ("reference.proposal_sha256", "data.inclusion_sha256", "data.split_sha256",
                "data.gradcam_examples_sha256"):
        if not isinstance(_get(config, key), str) or not re.fullmatch(r"[0-9a-f]{64}", _get(config, key)):
            raise ConfigError(f"{key} must be a lowercase SHA-256 hex digest")
    for key, low in (("training.batch_size", 1), ("training.max_epochs", 1),
                     ("training.early_stopping.patience", 1),
                     ("training.failed_run_policy.max_infrastructure_retries", 0)):
        _number(_get(config, key), key, low, integer=True)
    candidates = config["training"]["preflight_batch_candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ConfigError("training.preflight_batch_candidates must be a nonempty list")
    for value in candidates:
        _number(value, "training.preflight_batch_candidates", 1, integer=True)
    if len(set(candidates)) != len(candidates):
        raise ConfigError("training.preflight_batch_candidates contains duplicates")
    for key, low, high in (("model.dropout_probability", 0, 1),
            ("training.optimizer.epsilon", 1e-30, None),
            ("training.baseline.learning_rate", 1e-30, None),
            ("training.baseline.weight_decay", 0, None),
            ("training.early_stopping.min_delta", 0, None)):
        _number(_get(config, key), key, low, high)
    if _get(config, "model.dropout_probability") == 1:
        raise ConfigError("model.dropout_probability must be less than 1")
    _vector(_get(config, "training.optimizer.betas"), "training.optimizer.betas", 2, 0, 1)
    if any(v == 1 for v in _get(config, "training.optimizer.betas")):
        raise ConfigError("training.optimizer.betas must be less than 1")
    candidates = config["search"]["candidates"]
    if not isinstance(candidates, list) or len(candidates) != 4:
        raise ConfigError("search.candidates must contain four ordered candidates")
    ids, pairs = set(), set()
    for candidate in candidates:
        _shape(candidate, dict.fromkeys(("id", "learning_rate", "weight_decay")), "search.candidates")
        _text(candidate["id"], "search.candidates.id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", candidate["id"]):
            raise ConfigError("search.candidates.id must be safe letters/digits/underscore/hyphen")
        _number(candidate["learning_rate"], "search.candidates.learning_rate", 1e-30)
        _number(candidate["weight_decay"], "search.candidates.weight_decay", 0)
        pair = candidate["learning_rate"], candidate["weight_decay"]
        if candidate["id"] in ids or pair in pairs:
            raise ConfigError("search.candidates contains duplicate id or hyperparameters")
        ids.add(candidate["id"])
        pairs.add(pair)
    pending = config["pending_before_experiments"]
    if not isinstance(pending, list) or any(not isinstance(v, str) or not v.strip() for v in pending):
        raise ConfigError("pending_before_experiments must be a list of nonempty strings")
    _operational(config)
    if stage == "preflight" or stage in experiments:
        required = ["model.weights_id", "preprocessing.padding.fill_value",
                    "preprocessing.resize_interpolation", "preprocessing.normalization.mean",
                    "preprocessing.normalization.std", "runtime.num_workers", "runtime.mixed_precision"]
        required += [f"preprocessing.augmentation.{key}" for key in
                     _STRUCTURE["preprocessing"]["augmentation"] if key != "apply_to"]
        for key in required:
            if _get(config, key) is None:
                raise ConfigError(f"{stage} requires {key} to be set")
    if stage in experiments:
        if config["planning_only"] or not config["execution_enabled"]:
            raise ConfigError("experiment requires planning_only=false and execution_enabled=true")
        if pending:
            raise ConfigError("experiment requires pending_before_experiments to be empty")
        def no_null(value: Any, prefix: str = "") -> None:
            if value is None and prefix not in {"training.objective.class_weights", "training.objective.pos_weight"}:
                raise ConfigError(f"experiment requires {prefix} to be set")
            if isinstance(value, dict):
                for key, child in value.items():
                    no_null(child, f"{prefix}.{key}" if prefix else key)
            elif isinstance(value, list):
                for i, child in enumerate(value):
                    no_null(child, f"{prefix}[{i}]")
        no_null(config)
    # Also reject non-JSON YAML values (dates, sets, non-finite scalars).
    config_digest(config)
    return config


def _operational(config: dict) -> None:
    """Validate every operational value that is populated, even in draft mode."""
    for key in ("model.weights_id", "runtime.expected_gpu", "gradcam.target_layer",
                "gradcam.normalization", "gradcam.colormap"):
        value = _get(config, key)
        if value is not None:
            _text(value, key)
    weights = _get(config, "model.weights_id")
    if weights is not None and weights != "EfficientNet_B4_Weights.IMAGENET1K_V1":
        raise ConfigError("model.weights_id must be EfficientNet_B4_Weights.IMAGENET1K_V1")
    for key, allowed in (("gradcam.normalization", {"per_image_max", "per_image_minmax"}),
                         ("gradcam.colormap", {"jet", "red"})):
        value = _get(config, key)
        if value is not None and value not in allowed:
            raise ConfigError(f"{key}: unsupported value {value!r}")
    interpolation = _get(config, "gradcam.map_interpolation")
    if interpolation is not None and interpolation != "bilinear":
        raise ConfigError("Grad-CAM map interpolation must be bilinear")
    for key in ("preprocessing.resize_interpolation", "gradcam.map_interpolation"):
        value = _get(config, key)
        if value is not None and value not in ("nearest", "bilinear", "bicubic"):
            raise ConfigError(f"{key}: unsupported interpolation {value!r}")
    if config["runtime"]["device"] not in ("cpu", "cuda"):
        raise ConfigError("runtime.device must be cpu or cuda")
    value = _get(config, "runtime.num_workers")
    if value is not None:
        _number(value, "runtime.num_workers", 0, integer=True)
    value = _get(config, "runtime.mixed_precision")
    if value is not None and type(value) is not bool:
        raise ConfigError("runtime.mixed_precision must be a boolean")
    versions = _get(config, "runtime.software_versions")
    if versions is not None:
        if not isinstance(versions, dict) or not versions:
            raise ConfigError("runtime.software_versions must be a nonempty version mapping")
        for name, version in versions.items():
            _text(name, "runtime.software_versions key")
            _text(version, f"runtime.software_versions.{name}")
    for key, low, high in (("preprocessing.padding.fill_value", 0, 255),
                          ("preprocessing.augmentation.rotation_degrees", 0, 180),
                          ("gradcam.overlay_alpha", 0, 1)):
        value = _get(config, key)
        if value is not None:
            _number(value, key, low, high, integer=key == "preprocessing.padding.fill_value")
    for name in ("mean", "std"):
        key = f"preprocessing.normalization.{name}"
        value = _get(config, key)
        if value is not None:
            _vector(value, key, 3, 0, 1)
            if name == "std" and any(v <= 0 for v in value):
                raise ConfigError(f"{key} entries must be positive")
    aug = _get(config, "preprocessing.augmentation")
    order = aug["operation_order"]
    if order is not None and (not isinstance(order, list) or len(order) != 3
                             or any(not isinstance(v, str) for v in order)
                             or set(order) != {"affine", "brightness", "contrast"}):
        raise ConfigError("preprocessing.augmentation.operation_order must order affine, brightness, contrast once each")
    for key in ("translation_fraction", "brightness_range", "contrast_range"):
        value = aug[key]
        if value is not None:
            _vector(value, f"preprocessing.augmentation.{key}", 2, 0,
                    1 if key == "translation_fraction" else None)
            if key != "translation_fraction" and (value[0] <= 0 or value[0] > value[1]):
                raise ConfigError(f"preprocessing.augmentation.{key} must be a positive ascending range")
    probabilities = aug["probabilities"]
    if probabilities is not None:
        _shape(probabilities, dict.fromkeys(("affine", "brightness", "contrast")),
               "preprocessing.augmentation.probabilities")
        for name, value in probabilities.items():
            _number(value, f"preprocessing.augmentation.probabilities.{name}", 0, 1)
