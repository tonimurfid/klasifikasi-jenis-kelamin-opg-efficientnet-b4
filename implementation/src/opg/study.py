"""Configuration freeze, study identity and final-development registry."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import platform
import math

import yaml

from .artifacts import contained, read_json, sha256, source_digest, write_json
from .config import ConfigError, config_digest, load_config, resolve_path
from .manifests import audit_manifests


def software_versions():
    versions = {"python": platform.python_version()}
    for package in ["torch", "torchvision", "numpy", "Pillow", "PyYAML"]:
        versions[package] = importlib.metadata.version(package)
    return versions


def freeze_configuration(config, output):
    """An explicit operator command locks the reviewed server settings."""
    import torch
    from .model import build_model

    if config["runtime"]["device"] == "cuda" and not torch.cuda.is_available():
        raise ConfigError("Freeze CUDA settings on the CUDA experiment server")
    if config["runtime"]["mixed_precision"] and config["runtime"]["device"] != "cuda":
        raise ConfigError("Mixed precision requires CUDA")
    candidate = copy.deepcopy({k: v for k, v in config.items() if not k.startswith("_")})
    candidate.update(planning_only=False, execution_enabled=True, pending_before_experiments=[])
    candidate["runtime"]["software_versions"] = software_versions()
    if any(candidate["gradcam"][key] is None for key in
           ["target_layer", "map_interpolation", "normalization", "colormap", "overlay_alpha"]):
        raise ConfigError("Complete the Grad-CAM settings before freezing")
    model = build_model(candidate, pretrained=False)
    model.get_submodule(candidate["gradcam"]["target_layer"])
    output = Path(output).resolve()
    if not output.is_relative_to(Path(config["_repo_root"])):
        raise ConfigError("The frozen YAML must be stored inside this repository")
    # Validate through a temporary YAML before publishing the immutable config.
    import tempfile
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", dir=output.parent) as temporary:
        yaml.safe_dump(candidate, temporary, sort_keys=False)
        temporary.flush()
        resolved = load_config(temporary.name, repo_root=config["_repo_root"], stage="experiment")
        audit_manifests(resolved)
    with output.open("x") as stream:
        yaml.safe_dump(candidate, stream, sort_keys=False)
    return {"frozen_config": str(output), "configuration_sha256": config_digest(resolved)}


def study_directory(config):
    return resolve_path(config, "output_root") / ("study_" + config_digest(config)[:16])


def ensure_study(config, create=False):
    if software_versions() != config["runtime"]["software_versions"]:
        raise ConfigError("Runtime versions differ from the frozen YAML; use its original environment")
    directory = study_directory(config)
    signature = {"configuration_sha256": config_digest(config), "source_sha256": source_digest(),
                 "inclusion_sha256": config["data"]["inclusion_sha256"],
                 "split_sha256": config["data"]["split_sha256"]}
    record = directory / "study.json"
    if not record.exists():
        if not create:
            raise ConfigError("Study not found; run search first")
        audit_manifests(config)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(record, dict(signature, created_utc=datetime.now(timezone.utc).isoformat()))
        with (directory / "frozen_config.yaml").open("x") as stream:
            yaml.safe_dump({k: v for k, v in config.items() if not k.startswith("_")}, stream, sort_keys=False)
    saved = read_json(record)
    if any(saved.get(key) != value for key, value in signature.items()):
        raise ConfigError("Study code/config/data identity changed; use a new output_root and document the revision")
    return directory


def result_path(study, source, configuration, seed, kind="final"):
    return Path(study) / kind / source / configuration / f"seed_{seed}" / "result.json"


def verified_result(study, path, expected=None):
    result = read_json(path)
    if result.get("status") != "completed":
        raise ConfigError(f"Incomplete run: {path}")
    if expected and any(result.get(key) != value for key, value in expected.items()):
        raise ConfigError(f"Run identity mismatch: {path}")
    checkpoint = contained(study, result["checkpoint"])
    if not checkpoint.is_file() or sha256(checkpoint) != result["checkpoint_sha256"]:
        raise ConfigError(f"Checkpoint integrity mismatch: {path}")
    return result


def selection_payload(config, study, source):
    """Reconstruct the source-only winner from all four verified search runs."""
    completed, records = [], []
    for order, candidate in enumerate(config["search"]["candidates"]):
        path = result_path(study, source, candidate["id"], config["reproducibility"]["search_seed"], "search")
        if not path.exists():
            raise ConfigError(f"Complete all four source search runs before selecting {source}")
        parameters = {key: candidate[key] for key in ["learning_rate", "weight_decay"]}
        run = verified_result(study, path, {"kind": "search", "source": source,
                              "configuration": candidate["id"], "seed": config["reproducibility"]["search_seed"],
                              "configuration_sha256": config_digest(config), "hyperparameters": parameters})
        ba, bce = run["val_metrics"]["balanced_accuracy"], run["val_bce"]
        if ba is None or not math.isfinite(ba) or not 0 <= ba <= 1 or not math.isfinite(bce) or bce < 0:
            raise ConfigError("Search validation BA/BCE must be defined and finite")
        completed.append((run, order))
        records.append({"result": str(path.relative_to(study)), "sha256": sha256(path)})
    winner, _ = min(completed, key=lambda pair: (-pair[0]["val_metrics"]["balanced_accuracy"],
                                               pair[0]["val_bce"], pair[1]))
    return {"source": source, "configuration_sha256": config_digest(config),
            "candidate": winner["configuration"], "hyperparameters": winner["hyperparameters"],
            "val_metrics": winner["val_metrics"], "val_bce": winner["val_bce"], "search_results": records}


def verified_selection(config, study, source):
    chosen = read_json(study / f"selected_{source}.json")
    if chosen != selection_payload(config, study, source):
        raise ConfigError("Source selection differs from the verified BA/BCE/order search winner")
    return chosen


def seal_development(config, study):
    """Publish only after both source selections and every final slot exist."""
    selections, runs = {}, []
    for source in config["data"]["sources"]:
        selection = study / f"selected_{source}.json"
        if not selection.exists():
            return None
        chosen = verified_selection(config, study, source)
        if (chosen.get("source") != source or chosen.get("configuration_sha256") != config_digest(config)
                or chosen.get("hyperparameters") not in [
                    {key: candidate[key] for key in ["learning_rate", "weight_decay"]}
                    for candidate in config["search"]["candidates"]]):
            raise ConfigError("Invalid source-only configuration selection")
        selections[source] = sha256(selection)
        for configuration in ["baseline", "selected"]:
            for seed in config["reproducibility"]["final_seeds"]:
                path = result_path(study, source, configuration, seed)
                if not path.exists():
                    return None
                parameters = config["training"]["baseline"] if configuration == "baseline" else chosen["hyperparameters"]
                run = verified_result(study, path, {"configuration_sha256": config_digest(config),
                                                   "hyperparameters": parameters})
                if (run["source"], run["configuration"], run["seed"], run["kind"]) != (
                        source, configuration, seed, "final"):
                    raise ConfigError("Final slot identity mismatch")
                if configuration == "baseline" and run.get("alias_of") is not None:
                    raise ConfigError("A baseline run cannot alias another slot")
                if configuration == "selected":
                    baseline_path = result_path(study, source, "baseline", seed)
                    baseline = verified_result(study, baseline_path)
                    identical = parameters == config["training"]["baseline"]
                    if identical and (run.get("alias_of") != str(baseline_path.relative_to(study)) or
                                      run["checkpoint_sha256"] != baseline["checkpoint_sha256"] or
                                      run["checkpoint"] != baseline["checkpoint"]):
                        raise ConfigError("Identical selected configuration must explicitly reuse its baseline")
                    if not identical and run.get("alias_of") is not None:
                        raise ConfigError("Different configurations cannot share a baseline alias")
                runs.append({"result": str(path.relative_to(study)), "sha256": sha256(path)})
    payload = {"configuration_sha256": config_digest(config), "selections": selections, "runs": runs}
    target = study / "development_complete.json"
    if target.exists():
        if read_json(target) != payload:
            raise ConfigError("Completed development registry changed")
    else:
        write_json(target, payload)
    return target


def require_development(config, study):
    registry = study / "development_complete.json"
    if not registry.exists():
        raise ConfigError("Finish both source selections and all final runs before opening test predictions")
    saved = read_json(registry)
    current = seal_development(config, study)
    if current is None or read_json(current) != saved:
        raise ConfigError("Development registry is no longer complete")
    return saved
