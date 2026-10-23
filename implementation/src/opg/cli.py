"""Explicit commands for validation, preflight and the frozen research pipeline."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import yaml

from .config import ConfigError, config_digest, load_config, resolve_path
from .manifests import audit_manifests
from .artifacts import source_digest


def public_config(config):
    return {key: value for key, value in config.items() if not key.startswith("_")}


def environment_report():
    report = {"python": platform.python_version(), "platform": platform.platform()}
    source_root = Path(__file__).resolve().parent
    report["implementation_source_sha256"] = source_digest()
    for name in ["torch", "torchvision", "numpy", "Pillow", "PyYAML"]:
        try:
            report[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report[name] = None
    try:
        report["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source_root.parents[2],
            stderr=subprocess.DEVNULL, text=True).strip()
        report["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=source_root.parents[2],
            stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        report["git_revision"] = None
    return report


def ensure_launch_environment(seed, argv):
    desired = {"PYTHONHASHSEED": str(seed), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    if any(os.environ.get(key) != value for key, value in desired.items()):
        environment = dict(os.environ, **desired)
        os.execve(sys.executable, [sys.executable, "-m", "opg", *argv], environment)


def run_preflight(config, args, argv):
    # A diagnostic override is recorded and never changes the frozen split/config.
    config = copy.deepcopy(config)
    config["runtime"]["device"] = args.device
    config["training"]["batch_size"] = args.batch_size
    seed = config["reproducibility"]["search_seed"]
    ensure_launch_environment(seed, argv)
    output_root = resolve_path(config, "output_root")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = output_root / "preflight" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "effective_config.yaml").open("x") as stream:
        yaml.safe_dump(public_config(config), stream, sort_keys=False)
    report = {"stage": "preflight_train_only", "run_id": run_id, "source": args.source,
              "seed": seed, "device": args.device, "configuration_sha256": config_digest(config),
              "environment": environment_report(), "pretrained_requested": not args.random_init,
              "pretrained": None, "test_predictions_created": False,
              "experiment_configuration_frozen": False, "status": "running"}
    start = time.monotonic()
    try:
        import torch
        from .data import build_loader
        from .engine import load_checkpoint, make_optimizer, save_checkpoint, train_step
        from .model import binary_logits, build_model, model_summary, resolve_weights
        from .reproducibility import configure_run

        if args.device == "cuda" and not torch.cuda.is_available():
            raise ConfigError("CUDA is unavailable on this machine; run GPU preflight on the L40 server")
        torch.set_num_threads(args.threads)
        generator = configure_run(seed)
        report["data_audit"] = audit_manifests(config, verify_images=False)
        torch.hub.set_dir(str(output_root / "weights_cache"))
        loader = build_loader(config, args.source, "train", generator, limit=args.batch_size)
        batch = next(iter(loader))
        report["sample_ids"] = list(batch["sample_id"])
        report["input_shape"] = list(batch["image"].shape)
        report["input_finite"] = bool(torch.isfinite(batch["image"]).all())
        model = build_model(config, pretrained=not args.random_init).to(args.device)
        report["pretrained"] = not args.random_init
        report["model"] = model_summary(model)
        report["weights_id"] = config["model"]["weights_id"] if not args.random_init else "random_diagnostic_only"
        if not args.random_init:
            filename = resolve_weights(config["model"]["weights_id"]).url.rsplit("/", 1)[-1]
            cached = Path(torch.hub.get_dir()) / "checkpoints" / filename
            report["weights_sha256"] = hashlib.sha256(cached.read_bytes()).hexdigest()
        optimizer = make_optimizer(model, config)
        head_before = model.classifier[1].weight.detach().clone()
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if config["runtime"]["mixed_precision"]:
            from .engine import train_epoch
            if args.device != "cuda":
                raise ConfigError("Mixed precision preflight requires CUDA")
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            loss = train_epoch(model, [batch], optimizer, args.device, scaler)
            report["training_step"] = {"loss": loss, "batch_size": len(batch["label"]), "mixed_precision": True}
        else:
            report["training_step"] = train_step(model, batch, optimizer, args.device)
        if torch.equal(head_before, model.classifier[1].weight):
            raise ValueError("Optimizer did not change the classification weights")
        report["head_parameters_updated"] = True
        report["checkpoint_reload_verified"] = False
        if args.check_checkpoint:
            required = report["model"]["parameters"] * 12 + 32 * 1024**2
            if shutil.disk_usage(directory).free < required:
                raise ValueError("Insufficient free disk for temporary full-model/Adam checkpoint")
            model.eval()
            images = batch["image"].to(args.device)
            with torch.no_grad():
                prediction = binary_logits(model, images).cpu()
            with tempfile.TemporaryDirectory(prefix="checkpoint_", dir=directory) as temporary:
                checkpoint = Path(temporary) / "preflight.pt"
                save_checkpoint(checkpoint, model, optimizer, generator,
                                config=public_config(config), metadata={"preflight": True, "seed": seed})
                with torch.no_grad():
                    model.classifier[1].weight.zero_()
                metadata = load_checkpoint(checkpoint, model, optimizer, generator)
                with torch.no_grad():
                    reloaded = binary_logits(model, images).cpu()
                if not torch.equal(prediction, reloaded) or metadata["seed"] != seed:
                    raise ValueError("Reloaded checkpoint did not reproduce the train-image eval logits")
            report["checkpoint_reload_verified"] = True
            report["temporary_checkpoint_removed"] = True
        if args.device == "cuda":
            torch.cuda.synchronize()
            report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["environment"]["gpu"] = torch.cuda.get_device_name()
            report["environment"]["cuda"] = torch.version.cuda
            report["environment"]["cudnn"] = torch.backends.cudnn.version()
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
    report["duration_seconds"] = time.monotonic() - start
    with (directory / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({"status": report["status"], "report": str(directory / "report.json"),
                      "error": report.get("error")}, indent=2))
    return 0 if report["status"] == "passed" else 1


def main(argv=None):
    default = Path(__file__).resolve().parents[2] / "configs/experiment_draft.yaml"
    parser = argparse.ArgumentParser(description="Frozen adult OPG experiment pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="Audit YAML, manifests, metadata, and image paths")
    validate.add_argument("--config", type=Path, default=default)
    validate.add_argument("--verify-images", action="store_true", help="Also hash all source image bytes")
    preflight = subparsers.add_parser("preflight", help="One train-only B4 forward/backward/Adam step")
    preflight.add_argument("--config", type=Path, default=default.with_name("preflight.yaml"))
    preflight.add_argument("--source", choices=["fkg_ub", "iium"], required=True)
    preflight.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    preflight.add_argument("--batch-size", type=int, default=1, help="Diagnostic batch size; not final experiment setting")
    preflight.add_argument("--threads", type=int, default=2)
    preflight.add_argument("--random-init", action="store_true", help="Offline diagnostic; does not validate pretrained loading")
    preflight.add_argument("--check-checkpoint", action="store_true")
    frozen_default = default.with_name("experiment_frozen.yaml")
    freeze = subparsers.add_parser("freeze", help="Freeze reviewed server settings and actual software versions")
    freeze.add_argument("--config", type=Path, default=default.with_name("server.example.yaml"))
    freeze.add_argument("--output", type=Path, default=frozen_default)
    for name in ["search", "train-final"]:
        command = subparsers.add_parser(name)
        command.add_argument("--config", type=Path, default=frozen_default)
        command.add_argument("--source", choices=["both", "fkg_ub", "iium"], default="both")
    for name in ["evaluate", "aggregate", "gradcam"]:
        command = subparsers.add_parser(name)
        command.add_argument("--config", type=Path, default=frozen_default)
        if name == "aggregate":
            command.add_argument("--evaluation", type=Path, help="Specific results.json; defaults to latest completed evaluation")
    fit = subparsers.add_parser("_fit", help="Internal isolated-run worker, launched by search/train-final")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--source", choices=["fkg_ub", "iium"], required=True)
    fit.add_argument("--kind", choices=["search", "final"], required=True)
    fit.add_argument("--configuration", required=True)
    fit.add_argument("--seed", type=int, required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    try:
        stage = "preflight" if args.command == "freeze" else "experiment" if args.command == "_fit" else args.command
        config = load_config(args.config, stage=stage)
        if args.command == "validate":
            report = audit_manifests(config, verify_images=args.verify_images)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "preflight":
            if args.batch_size < 1 or args.threads < 1:
                raise ConfigError("Diagnostic batch size and CPU threads must be positive")
            return run_preflight(config, args, argv)
        if args.command == "freeze":
            from .study import freeze_configuration
            result = freeze_configuration(config, args.output)
        elif args.command in {"search", "train-final"}:
            from .experiments import run_final, run_search
            function = run_search if args.command == "search" else run_final
            result = function(config, args.config, args.source)
        elif args.command == "_fit":
            ensure_launch_environment(args.seed, argv)
            from .experiments import fit_run
            result = fit_run(config, args.source, args.kind, args.configuration, args.seed)
        else:
            if args.command in {"evaluate", "gradcam"}:
                ensure_launch_environment(config["reproducibility"]["final_seeds"][0], argv)
            from .inference import run_aggregation, run_evaluation, run_visualizations
            result = (run_evaluation(config) if args.command == "evaluate" else
                      run_visualizations(config) if args.command == "gradcam" else
                      run_aggregation(config, args.evaluation))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ConfigError, ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"opg: {error}", file=sys.stderr)
        return 2
