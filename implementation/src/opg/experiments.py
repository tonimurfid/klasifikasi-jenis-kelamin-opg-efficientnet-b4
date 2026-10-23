"""Sequential source-only search and final runs, each in a fresh seeded process."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import errno
import os
from pathlib import Path
import subprocess
import sys
import time

from .artifacts import read_json, sha256, write_json
from .config import ConfigError, config_digest
from .study import (ensure_study, result_path, seal_development, verified_result,
                    selection_payload, verified_selection)


def hyperparameters(config, study, source, kind, configuration):
    if kind == "search":
        candidate = next((c for c in config["search"]["candidates"] if c["id"] == configuration), None)
        if candidate is None:
            raise ConfigError("Unknown candidate ID")
        return {k: candidate[k] for k in ["learning_rate", "weight_decay"]}
    if configuration == "baseline":
        return dict(config["training"]["baseline"])
    if configuration == "selected":
        chosen = verified_selection(config, study, source)
        candidate = next((c for c in config["search"]["candidates"] if c["id"] == chosen.get("candidate")), None)
        if (chosen.get("source") != source or chosen.get("configuration_sha256") != config_digest(config)
                or candidate is None or chosen.get("hyperparameters") != {
                    key: candidate[key] for key in ["learning_rate", "weight_decay"]}):
            raise ConfigError("Source selection does not match the frozen study/candidate")
        return chosen["hyperparameters"]
    raise ConfigError("Unknown final configuration")


def fit_run(config, source, kind, configuration, seed):
    import torch
    from .cli import environment_report
    from .data import build_loader
    from .engine import fit_model, make_optimizer
    from .model import build_model, resolve_weights
    from .reproducibility import configure_run

    if source not in config["data"]["sources"] or kind not in {"search", "final"}:
        raise ConfigError("Invalid source or run kind")
    allowed_seeds = [config["reproducibility"]["search_seed"]] if kind == "search" else config["reproducibility"]["final_seeds"]
    if seed not in allowed_seeds:
        raise ConfigError("Seed does not belong to this run stage")
    study = ensure_study(config)
    target = result_path(study, source, configuration, seed, kind)
    expected = {"source": source, "kind": kind, "configuration": configuration, "seed": seed,
                "configuration_sha256": config_digest(config)}
    if target.exists():
        return verified_result(study, target, expected)
    parameters = hyperparameters(config, study, source, kind, configuration)
    base = target.parent
    base.mkdir(parents=True, exist_ok=True)
    attempts = sorted(base.glob("attempt_*"))
    if len(attempts) >= 1 + config["training"]["failed_run_policy"]["max_infrastructure_retries"]:
        raise ConfigError("Retry budget exhausted; inspect the recorded failure before revising the protocol")
    if attempts:
        prior = attempts[-1] / "status.json"
        if not prior.exists() or not read_json(prior).get("retryable", False):
            raise ConfigError("Previous failure needs review; this run cannot be retried automatically")
    directory = base / f"attempt_{len(attempts)+1:03d}"
    directory.mkdir(exist_ok=False)
    effective = copy.deepcopy(config)
    effective["training"]["baseline"] = parameters
    run = {"kind": kind, "source": source, "configuration": configuration, "seed": seed,
           "configuration_sha256": config_digest(config), "hyperparameters": parameters,
           "environment": environment_report(), "started_utc": datetime.now(timezone.utc).isoformat()}
    start = time.monotonic()
    try:
        device = effective["runtime"]["device"]
        if device == "cuda" and not torch.cuda.is_available():
            raise ConfigError("CUDA unavailable; use the experiment server")
        generator = configure_run(seed)
        run["environment"].update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        if device == "cuda":
            run["environment"]["gpu"] = torch.cuda.get_device_name()
        torch.hub.set_dir(str(study.parent / "weights_cache"))
        train_loader = build_loader(effective, source, "train", generator)
        val_generator = torch.Generator().manual_seed(seed)
        val_loader = build_loader(effective, source, "val", val_generator)
        model = build_model(effective, pretrained=True).to(device)
        weights_file = resolve_weights(effective["model"]["weights_id"]).url.rsplit("/", 1)[-1]
        run["pretrained_weights_sha256"] = sha256(Path(torch.hub.get_dir()) / "checkpoints" / weights_file)
        optimizer = make_optimizer(model, effective)
        import yaml
        with (directory / "effective_config.yaml").open("x") as stream:
            yaml.safe_dump({k: v for k, v in effective.items() if not k.startswith("_")}, stream, sort_keys=False)
        training = fit_model(model, train_loader, val_loader, optimizer, generator, effective, directory, run)
        checkpoint = Path(training.pop("checkpoint"))
        run.update(training, status="completed", checkpoint=str(checkpoint.relative_to(study)),
                   checkpoint_sha256=sha256(checkpoint), seconds=time.monotonic()-start,
                   alias_of=None)
        write_json(directory / "status.json", run)
        write_json(target, run)
        return run
    except Exception as error:
        retryable = isinstance(error, (TimeoutError, ConnectionError)) or (
            isinstance(error, OSError) and error.errno in {errno.ECONNRESET, errno.ETIMEDOUT})
        write_json(directory / "status.json", dict(run, status="failed", retryable=retryable,
                   error_type=type(error).__name__, error=str(error), seconds=time.monotonic()-start))
        raise


def launch_fit(config, config_path, study, source, kind, configuration, seed):
    path = result_path(study, source, configuration, seed, kind)
    expected = {"source": source, "kind": kind, "configuration": configuration, "seed": seed,
                "configuration_sha256": config_digest(config)}
    if path.exists():
        return verified_result(study, path, expected)
    environment = dict(os.environ, PYTHONHASHSEED=str(seed), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    command = [sys.executable, "-m", "opg", "_fit", "--config", str(Path(config_path).resolve()),
               "--source", source, "--kind", kind, "--configuration", configuration, "--seed", str(seed)]
    for retry in range(config["training"]["failed_run_policy"]["max_infrastructure_retries"] + 1):
        process = subprocess.run(command, env=environment, check=False)
        if process.returncode == 0 and path.exists():
            return verified_result(study, path, expected)
        failures = sorted(path.parent.glob("attempt_*/status.json"))
        if not failures or not read_json(failures[-1]).get("retryable", False):
            break
    raise ConfigError(f"Run failed: {source}/{kind}/{configuration}/{seed}; inspect {path.parent}")


def run_search(config, config_path, source="both"):
    study = ensure_study(config, create=True)
    sources = config["data"]["sources"] if source == "both" else [source]
    for current in sources:
        for index, candidate in enumerate(config["search"]["candidates"]):
            run = launch_fit(config, config_path, study, current, "search", candidate["id"],
                             config["reproducibility"]["search_seed"])
        selection = selection_payload(config, study, current)
        target = study / f"selected_{current}.json"
        if target.exists():
            if read_json(target) != selection:
                raise ConfigError("Source selection changed after publication")
        else:
            write_json(target, selection)
    return {"study": str(study), "completed_sources": sources}


def run_final(config, config_path, source="both"):
    study = ensure_study(config)
    sources = config["data"]["sources"] if source == "both" else [source]
    for current in sources:
        if not (study / f"selected_{current}.json").exists():
            raise ConfigError(f"Run source-only search for {current} first")
        identical = hyperparameters(config, study, current, "final", "selected") == config["training"]["baseline"]
        for seed in config["reproducibility"]["final_seeds"]:
            baseline = launch_fit(config, config_path, study, current, "final", "baseline", seed)
            if identical:
                target = result_path(study, current, "selected", seed)
                alias = dict(baseline, configuration="selected", alias_of=str(
                    result_path(study, current, "baseline", seed).relative_to(study)))
                if not target.exists():
                    write_json(target, alias)
                else:
                    if verified_result(study, target) != alias:
                        raise ConfigError("Final alias identity mismatch")
            else:
                launch_fit(config, config_path, study, current, "final", "selected", seed)
    registry = seal_development(config, study)
    return {"study": str(study), "completed_sources": sources,
            "development_complete": str(registry) if registry else None}
