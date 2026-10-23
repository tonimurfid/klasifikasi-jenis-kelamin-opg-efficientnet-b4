"""Gated E1–E4 inference, transparent CSV outputs and seed summaries."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import uuid

from .artifacts import contained, read_json, sha256, write_json
from .config import ConfigError, config_digest
from .manifests import load_records
from .study import ensure_study, require_development, result_path, verified_result


def new_output(study, kind):
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = study / kind / identifier
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Refusing to write an empty result table")
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: ("NA" if v is None else v) for k, v in row.items()} for row in rows)


def check_checkpoint_identity(config, run, checkpoint_metadata):
    expected_configuration = "baseline" if run.get("alias_of") else run["configuration"]
    expected = {"source": run["source"], "kind": "final", "seed": run["seed"],
                "configuration": expected_configuration,
                "configuration_sha256": config_digest(config),
                "hyperparameters": run["hyperparameters"]}
    if any(checkpoint_metadata.get(key) != value for key, value in expected.items()):
        raise ConfigError("Checkpoint metadata differs from its final run record")


def run_evaluation(config):
    import torch
    from .data import build_loader
    from .engine import evaluate_loader, load_checkpoint
    from .model import build_model
    from .reproducibility import configure_run

    study = ensure_study(config)
    require_development(config, study)
    configure_run(config["reproducibility"]["final_seeds"][0])
    device = config["runtime"]["device"]
    directory = new_output(study, "evaluation")
    rows, outputs, cache = [], [], {}
    for source in config["data"]["sources"]:
        scenarios = [(name, spec["test_source"]) for name, spec in config["evaluation"]["scenarios"].items()
                     if spec["model_source"] == source]
        for configuration in ["baseline", "selected"]:
            for seed in config["reproducibility"]["final_seeds"]:
                run = verified_result(study, result_path(study, source, configuration, seed))
                # Aliases reuse the same predictions and still declare both report slots.
                if any((run["checkpoint_sha256"], target) not in cache for _, target in scenarios):
                    model = build_model(config, pretrained=False).to(device)
                    metadata = load_checkpoint(contained(study, run["checkpoint"]), model)
                    check_checkpoint_identity(config, run, metadata)
                    for _, target in scenarios:
                        generator = torch.Generator().manual_seed(seed)
                        loader = build_loader(config, target, "test", generator, allow_test=True)
                        cache[run["checkpoint_sha256"], target] = evaluate_loader(
                            model, loader, device, config["evaluation"]["threshold"],
                            config["runtime"]["mixed_precision"])
                    del model
                for scenario, target in scenarios:
                    result = cache[run["checkpoint_sha256"], target]
                    expected_n = sum(config["data"]["expected_counts"][target]["test"].values())
                    if len(result["predictions"]) != expected_n:
                        raise ConfigError("Test prediction coverage differs from the frozen split")
                    identity = {"scenario": scenario, "configuration": configuration, "seed": seed,
                                "model_source": source, "test_source": target,
                                "checkpoint_sha256": run["checkpoint_sha256"], "alias_of": run.get("alias_of")}
                    filename = f"{scenario}_{configuration}_{seed}.csv"
                    write_csv(directory / filename, [dict(identity, **p) for p in result["predictions"]])
                    outputs.append({"scenario": scenario, "configuration": configuration, "seed": seed,
                                    "file": filename, "sha256": sha256(directory / filename)})
                    rows.append(dict(identity, metrics=result["metrics"], bce=result["bce"]))
    payload = {"configuration_sha256": config_digest(config),
               "development_sha256": sha256(study / "development_complete.json"),
               "rows": rows, "predictions": outputs}
    write_json(directory / "results.json", payload)
    return {"evaluation": str(directory / "results.json"), "report_slots": len(rows),
            "unique_checkpoint_test_pairs": len(cache)}


def verified_evaluation(config, study, evaluation=None):
    from .metrics import binary_metrics
    from .reporting import aggregate_results

    require_development(config, study)
    if evaluation is None:
        paths = sorted((study / "evaluation").glob("*/results.json"))
        if not paths:
            raise ConfigError("No completed evaluation found")
        path = paths[-1]
    else:
        path = Path(evaluation).resolve()
        if not path.is_relative_to(study.resolve()):
            raise ConfigError("Evaluation must belong to this study")
    result = read_json(path)
    if (result["configuration_sha256"] != config_digest(config) or
            result["development_sha256"] != sha256(study / "development_complete.json")):
        raise ConfigError("Evaluation belongs to a different configuration/development registry")
    aggregate_results(result["rows"], config["reproducibility"]["final_seeds"])
    indexed = {(row["scenario"], row["configuration"], row["seed"]): row for row in result["rows"]}
    if len(indexed) != len(result["rows"]):
        raise ConfigError("Duplicate evaluation result slot")
    expected_records = {source: {r.sample_id: r for r in load_records(config, source, "test")}
                        for source in config["data"]["sources"]}
    seen = set()
    for record in result["predictions"]:
        key = record["scenario"], record["configuration"], record["seed"]
        if key not in indexed or key in seen:
            raise ConfigError("Prediction table identity mismatch")
        seen.add(key)
        row = indexed[key]
        scenario = config["evaluation"]["scenarios"][key[0]]
        run = verified_result(study, result_path(study, scenario["model_source"], key[1], key[2]))
        if (row["model_source"] != scenario["model_source"] or row["test_source"] != scenario["test_source"]
                or row["checkpoint_sha256"] != run["checkpoint_sha256"]):
            raise ConfigError("Evaluation model/source/checkpoint identity mismatch")
        file = contained(path.parent, record["file"])
        if sha256(file) != record["sha256"]:
            raise ConfigError("Prediction CSV integrity mismatch")
        with file.open(newline="") as stream:
            predictions = list(csv.DictReader(stream))
        source = config["evaluation"]["scenarios"][key[0]]["test_source"]
        expected = expected_records[source]
        ids = [p["sample_id"] for p in predictions]
        if len(ids) != len(set(ids)) or set(ids) != set(expected):
            raise ConfigError("Prediction CSV does not cover the fixed test identities exactly")
        for p in predictions:
            if int(p["label"]) != expected[p["sample_id"]].label:
                raise ConfigError("Prediction label differs from frozen metadata")
            if (p["scenario"] != key[0] or p["configuration"] != key[1] or int(p["seed"]) != key[2]
                    or p["model_source"] != scenario["model_source"] or p["test_source"] != source
                    or p["checkpoint_sha256"] != run["checkpoint_sha256"]
                    or int(p["prediction"]) != int(float(p["probability"]) >= config["evaluation"]["threshold"])):
                raise ConfigError("Prediction CSV provenance/threshold identity mismatch")
        metrics = binary_metrics([int(p["label"]) for p in predictions],
                                 [float(p["probability"]) for p in predictions],
                                 config["evaluation"]["threshold"])
        if metrics != row["metrics"]:
            raise ConfigError("Stored metrics differ from recomputed prediction CSV metrics")
    if seen != set(indexed):
        raise ConfigError("Missing prediction tables")
    return path, result


def run_aggregation(config, evaluation=None):
    from .reporting import aggregate_results

    study = ensure_study(config)
    evaluation_path, result = verified_evaluation(config, study, evaluation)
    summary = aggregate_results(result["rows"], config["reproducibility"]["final_seeds"])
    directory = new_output(study, "reports")
    write_json(directory / "summary.json", dict(summary, evaluation=str(evaluation_path.relative_to(study)),
                                               evaluation_sha256=sha256(evaluation_path)))
    for name, entries in summary.items():
        records = []
        for entry in entries:
            identity = {k: v for k, v in entry.items() if k != "metrics"}
            identity["seeds"] = ";".join(map(str, identity["seeds"]))
            for metric, statistics in entry["metrics"].items():
                records.append(dict(identity, metric=metric, **statistics))
        write_csv(directory / f"{name}.csv", records)
    per_run = []
    for row in result["rows"]:
        flat = {k: v for k, v in row.items() if k != "metrics"}
        flat.update({k: v for k, v in row["metrics"].items() if k != "undefined_reasons"})
        flat["undefined_reasons"] = "; ".join(f"{k}: {v}" for k, v in row["metrics"]["undefined_reasons"].items())
        per_run.append(flat)
    write_csv(directory / "per_run.csv", per_run)
    return {"reports": str(directory)}


def run_visualizations(config):
    import torch
    from torch.utils.data import DataLoader
    from .data import OPGDataset
    from .engine import load_checkpoint
    from .gradcam import gradcam_maps, render_maps
    from .model import binary_logits, binary_probabilities, build_model
    from .reproducibility import configure_run
    from .transforms import OPGTransform

    study = ensure_study(config)
    require_development(config, study)
    seed = config["gradcam"]["training_seed"]
    configure_run(seed)
    device = config["runtime"]["device"]
    examples_path = Path(config["_repo_root"]) / config["paths"]["gradcam_examples"]
    with examples_path.open(newline="") as stream:
        ids = [row["sample_id"] for row in csv.DictReader(stream)]
    records_by_id = {record.sample_id: record for record in load_records(config)}
    dataset = OPGDataset([records_by_id[key] for key in ids], OPGTransform(config))
    directory = new_output(study, "gradcam")
    records = []
    for source in config["data"]["sources"]:
        for configuration in ["baseline", "selected"]:
            run = verified_result(study, result_path(study, source, configuration, seed))
            model = build_model(config, pretrained=False).to(device).eval()
            metadata = load_checkpoint(contained(study, run["checkpoint"]), model)
            check_checkpoint_identity(config, run, metadata)
            for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
                images, labels = batch["image"].to(device), batch["label"].to(device)
                with torch.no_grad(), torch.autocast(device_type=device, enabled=config["runtime"]["mixed_precision"]):
                    probability = binary_probabilities(binary_logits(model, images)).item()
                settings = config["gradcam"]
                with torch.autocast(device_type=device, enabled=config["runtime"]["mixed_precision"]):
                    maps = gradcam_maps(model, images, labels, settings["target_layer"],
                                        normalization=settings["normalization"])
                norm = config["preprocessing"]["normalization"]
                heatmap, overlay, image = render_maps(images[0], maps[0], norm["mean"], norm["std"],
                                                      settings["overlay_alpha"], settings["colormap"])
                sample_id = batch["sample_id"][0]
                base = directory / f"{sample_id}_{source}_{configuration}_{seed}"
                image.save(str(base) + "_input.png")
                heatmap.save(str(base) + "_heatmap.png")
                overlay.save(str(base) + "_overlay.png")
                records.append({"sample_id": sample_id, "source": batch["source"][0],
                                "model_source": source, "configuration": configuration, "seed": seed,
                                "label": int(labels.item()), "target_class": int(labels.item()),
                                "probability": probability,
                                "prediction": int(probability >= config["evaluation"]["threshold"]),
                                "correct": int(probability >= config["evaluation"]["threshold"]) == int(labels.item()),
                                "checkpoint_sha256": run["checkpoint_sha256"], "alias_of": run.get("alias_of"),
                                "file_prefix": base.name})
            del model
    write_csv(directory / "metadata.csv", records)
    write_json(directory / "provenance.json", {"configuration_sha256": config_digest(config),
              "development_sha256": sha256(study / "development_complete.json"),
              "examples_sha256": config["data"]["gradcam_examples_sha256"],
              "visualization_slots": len(records)})
    return {"visualizations": str(directory), "slots": len(records)}
