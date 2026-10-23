"""Synthetic, local integration checks. No research test images are opened."""

import copy
import csv
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader
from PIL import Image

from opg.artifacts import read_json, sha256, write_json
from opg.config import ConfigError, config_digest, load_config
from opg.engine import SelectionState, evaluate_loader, fit_model, save_checkpoint
from opg.manifests import ImageRecord
from opg.metrics import binary_metrics
from opg.study import (ensure_study, require_development, software_versions, result_path,
                       verified_result, selection_payload, verified_selection)

ROOT = Path(__file__).resolve().parents[2]


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 2, 1), nn.SiLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(2, 1))

    def forward(self, images):
        return self.classifier(self.pool(self.features(images)).flatten(1))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = load_config(ROOT / "implementation/configs/server.example.yaml", stage="preflight")
        self.config.update(_repo_root=str(self.root), planning_only=False, execution_enabled=True,
                           pending_before_experiments=[])
        self.config["runtime"].update(device="cpu", num_workers=0, software_versions=software_versions())
        self.config["paths"]["output_root"] = "outputs"
        self.config["training"]["max_epochs"] = 2
        self.config["gradcam"]["target_layer"] = "features.0"
        self.audit = patch("opg.study.audit_manifests", return_value={"synthetic": True})
        self.audit.start()
        self.addCleanup(self.audit.stop)
        self.study = ensure_study(self.config, create=True)
        self.metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])

    def fake_final(self, config, config_path, study, source, kind, configuration, seed):
        path = result_path(study, source, configuration, seed, kind)
        if path.exists():
            return verified_result(study, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = path.parent / "best.pt"
        parameters = config["training"]["baseline"] if kind == "final" else {
            key: next(c for c in config["search"]["candidates"] if c["id"] == configuration)[key]
            for key in ["learning_rate", "weight_decay"]}
        metadata = {"source": source, "kind": kind, "configuration": configuration, "seed": seed,
                    "configuration_sha256": config_digest(config),
                    "hyperparameters": parameters}
        model = TinyModel()
        save_checkpoint(checkpoint, model, torch.optim.Adam(model.parameters()),
                        torch.Generator().manual_seed(seed), config={}, metadata=metadata)
        run = dict(metadata, status="completed", checkpoint=str(checkpoint.relative_to(study)),
                   checkpoint_sha256=sha256(checkpoint), alias_of=None,
                   val_metrics=self.metrics, val_bce=0.1, best_epoch=1)
        write_json(path, run)
        return run

    def selected_sources(self):
        for source in self.config["data"]["sources"]:
            for candidate in self.config["search"]["candidates"]:
                self.fake_final(self.config, "unused", self.study, source, "search", candidate["id"], 8128)
            write_json(self.study / f"selected_{source}.json", selection_payload(self.config, self.study, source))

    def synthetic_records(self):
        image = self.root / "synthetic.png"
        Image.frombytes("L", (8, 4), bytes(range(32))).save(image)
        records = []
        for source in self.config["data"]["sources"]:
            self.config["data"]["expected_counts"][source]["test"] = {"female": 2, "male": 2}
            for index in range(4):
                records.append(ImageRecord(f"{source}_{index}", source, index % 2,
                               "male" if index % 2 else "female", "test", f"g_{source}_{index}",
                               sha256(image), image, 18.0))
        examples = self.root / "examples.csv"
        with examples.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id"])
            writer.writeheader()
            writer.writerows({"sample_id": record.sample_id} for record in records)
        self.config["paths"]["gradcam_examples"] = "examples.csv"
        return records

    def test_selection_tie_break_does_not_reset_patience(self):
        state = SelectionState(patience=2)
        self.assertEqual(state.update(0.6, 0.5, 1), (True, False))
        self.assertEqual(state.update(0.6, 0.4, 2), (True, False))
        self.assertEqual(state.update(0.6, 0.4, 3), (False, True))
        with self.assertRaises(ValueError):
            state.update(None, 0.2, 4)

    def test_fit_saves_selected_epoch_and_complete_adam_rng_state(self):
        directory = self.root / "fit"
        directory.mkdir()
        model = TinyModel()
        samples = [{"image": torch.rand(3, 8, 8), "label": torch.tensor(float(i % 2)),
                    "sample_id": str(i)} for i in range(3)]
        loader = DataLoader(samples, batch_size=2)
        result = fit_model(model, loader, loader, torch.optim.Adam(model.parameters()),
                           torch.Generator().manual_seed(1), self.config, directory, {"synthetic": True})
        payload = torch.load(directory / "best.pt", weights_only=True)
        self.assertIn("optimizer", payload)
        self.assertIn("rng", payload)
        self.assertIn("scaler", payload)
        self.assertEqual(payload["metadata"]["epoch"], result["best_epoch"])
        self.assertEqual(len((directory / "history.jsonl").read_text().splitlines()), 2)

    def test_uneven_batches_produce_sample_weighted_validation_bce(self):
        model = TinyModel().eval()
        samples = [{"image": torch.ones(3, 2, 2) * i, "label": torch.tensor(float(i % 2)),
                    "sample_id": str(i)} for i in range(3)]
        result = evaluate_loader(model, DataLoader(samples, batch_size=2), "cpu")
        with torch.no_grad():
            logits = model(torch.stack([row["image"] for row in samples])).squeeze(1)
            expected = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.stack([row["label"] for row in samples])).item()
        self.assertAlmostEqual(result["bce"], expected, places=6)

    def test_search_uses_validation_ba_then_bce_then_order(self):
        from opg.experiments import run_search
        scores = [(0.6, 0.1), (0.8, 0.5), (0.8, 0.4), (0.8, 0.4)]
        def fake(config, path, study, source, kind, configuration, seed):
            index = int(configuration[-1]) - 1
            metrics = dict(self.metrics, balanced_accuracy=scores[index][0])
            run = {"configuration": configuration, "hyperparameters": {
                key: config["search"]["candidates"][index][key] for key in ["learning_rate", "weight_decay"]},
                "val_metrics": metrics, "val_bce": scores[index][1], "source": source, "kind": kind,
                "seed": seed, "status": "completed", "configuration_sha256": config_digest(config)}
            target = result_path(study, source, configuration, seed, kind)
            target.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = target.parent / "synthetic.pt"
            checkpoint.write_bytes(b"synthetic search checkpoint")
            run.update(checkpoint=str(checkpoint.relative_to(study)), checkpoint_sha256=sha256(checkpoint))
            write_json(target, run)
            return run
        with patch("opg.experiments.launch_fit", side_effect=fake) as launcher:
            run_search(self.config, "unused.yaml", source="both")
        self.assertEqual(launcher.call_count, 8)
        self.assertTrue(all(call.args[3] in {"fkg_ub", "iium"} and call.args[4] == "search"
                            and call.args[6] == 8128 for call in launcher.call_args_list))
        self.assertEqual(read_json(self.study / "selected_fkg_ub.json")["candidate"], "C03")

    def test_selection_cannot_bypass_search_or_claim_a_different_winner(self):
        source = "fkg_ub"
        chosen = self.study / f"selected_{source}.json"
        write_json(chosen, {"source": source, "candidate": "C01", "configuration_sha256": config_digest(self.config),
                            "hyperparameters": self.config["training"]["baseline"]})
        with self.assertRaisesRegex(ConfigError, "Complete all four"):
            verified_selection(self.config, self.study, source)
        for candidate in self.config["search"]["candidates"]:
            self.fake_final(self.config, "unused", self.study, source, "search", candidate["id"], 8128)
        selection = selection_payload(self.config, self.study, source)
        selection["candidate"] = "C02"
        chosen.write_text(json.dumps(selection))
        with self.assertRaisesRegex(ConfigError, "search winner"):
            verified_selection(self.config, self.study, source)

    def test_worker_launch_uses_isolated_seeded_process_arguments(self):
        from opg.experiments import launch_fit
        def fake_process(command, env, check):
            self.assertEqual(env["PYTHONHASHSEED"], "1103")
            self.assertEqual(env["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertIn("_fit", command)
            self.fake_final(self.config, "unused", self.study, "fkg_ub", "final", "baseline", 1103)
            return SimpleNamespace(returncode=0)
        with patch("opg.experiments.subprocess.run", side_effect=fake_process):
            result = launch_fit(self.config, "unused", self.study, "fkg_ub", "final", "baseline", 1103)
        self.assertEqual(result["seed"], 1103)

    def test_freeze_resolves_versions_and_refuses_overwrite(self):
        from opg.study import freeze_configuration
        config = load_config(ROOT / "implementation/configs/server.example.yaml", stage="preflight")
        config["runtime"]["device"] = "cpu"
        output_root = ROOT / "implementation/outputs"
        output_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output_root) as directory:
            path = Path(directory) / "frozen.yaml"
            with patch("opg.model.build_model", return_value=SimpleNamespace(get_submodule=lambda key: None)):
                freeze_configuration(config, path)
                frozen = load_config(path, stage="experiment")
                self.assertFalse(frozen["planning_only"])
                self.assertTrue(frozen["execution_enabled"])
                self.assertEqual(frozen["runtime"]["software_versions"], software_versions())
                self.assertEqual(frozen["pending_before_experiments"], [])
                digest = sha256(path)
                with self.assertRaises(FileExistsError):
                    freeze_configuration(config, path)
                self.assertEqual(sha256(path), digest)

    def test_final_aliases_and_two_source_development_gate(self):
        from opg.experiments import run_final
        self.selected_sources()
        with patch("opg.experiments.launch_fit", side_effect=self.fake_final) as launcher:
            first = run_final(self.config, "unused", source="fkg_ub")
            self.assertIsNone(first["development_complete"])
            with self.assertRaisesRegex(ConfigError, "Finish both"):
                require_development(self.config, self.study)
            second = run_final(self.config, "unused", source="iium")
        self.assertEqual(launcher.call_count, 6)
        self.assertTrue(second["development_complete"])
        registry = require_development(self.config, self.study)
        self.assertEqual(len(registry["runs"]), 12)
        alias = verified_result(self.study, result_path(self.study, "fkg_ub", "selected", 1103))
        self.assertIsNotNone(alias["alias_of"])
        checkpoint = self.study / alias["checkpoint"]
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ConfigError, "Checkpoint integrity"):
            require_development(self.config, self.study)

    def test_synthetic_evaluation_aggregation_and_32_gradcam_slots(self):
        from opg.experiments import run_final
        from opg.inference import run_aggregation, run_evaluation, run_visualizations, verified_evaluation
        records = self.synthetic_records()
        # The fixture changes the tiny test supports before creating its study.
        self.study = ensure_study(self.config, create=True)
        self.selected_sources()
        with patch("opg.experiments.launch_fit", side_effect=self.fake_final):
            run_final(self.config, "unused")
        def record_filter(config, source=None, split=None):
            return [record for record in records if source is None or record.source == source]
        def loader(config, source, split, generator, **kwargs):
            self.assertEqual(split, "test")
            self.assertTrue(kwargs["allow_test"])
            return DataLoader([{"image": torch.ones(3, 8, 8) * (r.label + 0.2),
                                "label": torch.tensor(float(r.label)), "sample_id": r.sample_id}
                               for r in records if r.source == source], batch_size=3)
        with patch.dict(os.environ, {"PYTHONHASHSEED": "1103", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}), \
                patch("opg.model.build_model", side_effect=lambda *a, **kw: TinyModel()), \
                patch("opg.data.build_loader", side_effect=loader), \
                patch("opg.inference.load_records", side_effect=record_filter):
            evaluation = run_evaluation(self.config)
            self.assertEqual(evaluation["report_slots"], 24)
            self.assertEqual(evaluation["unique_checkpoint_test_pairs"], 12)
            report = run_aggregation(self.config, evaluation["evaluation"])
            self.assertTrue((Path(report["reports"]) / "per_scenario.csv").exists())
            visualizations = run_visualizations(self.config)
            self.assertEqual(visualizations["slots"], 32)
            self.assertEqual(len(list(Path(visualizations["visualizations"]).glob("*_overlay.png"))), 32)
            payload = read_json(evaluation["evaluation"])
            first = next(p for p in payload["predictions"] if p["scenario"] == "E1" and p["seed"] == 1103 and p["configuration"] == "baseline")
            second = next(p for p in payload["predictions"] if p["scenario"] == "E1" and p["seed"] == 1103 and p["configuration"] == "selected")
            first["file"], second["file"] = second["file"], first["file"]
            first["sha256"], second["sha256"] = second["sha256"], first["sha256"]
            Path(evaluation["evaluation"]).write_text(json.dumps(payload))
            with self.assertRaisesRegex(ConfigError, "provenance/threshold"):
                verified_evaluation(self.config, self.study, evaluation["evaluation"])
            first["file"], second["file"] = second["file"], first["file"]
            first["sha256"], second["sha256"] = second["sha256"], first["sha256"]
            Path(evaluation["evaluation"]).write_text(json.dumps(payload))
            csv_file = Path(evaluation["evaluation"]).parent / payload["predictions"][0]["file"]
            csv_file.write_text("corrupt")
            with self.assertRaisesRegex(ConfigError, "CSV integrity"):
                verified_evaluation(self.config, self.study, evaluation["evaluation"])

    def test_artifact_paths_and_publication_are_immutable(self):
        from opg.artifacts import contained
        target = self.root / "record.json"
        write_json(target, {"a": 1})
        with self.assertRaises(FileExistsError):
            write_json(target, {"a": 2})
        self.assertEqual(read_json(target), {"a": 1})
        with self.assertRaises(ValueError):
            contained(self.root, "../outside")


if __name__ == "__main__":
    unittest.main()
