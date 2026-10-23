"""CPU-only config/manifest tests; synthetic images are opaque byte strings.

Run: python -B -m unittest discover -s implementation/tests -p test_config_manifests.py -v
Set OPG_REAL_AUDIT=1 to include the read-only frozen-release audit. No downloads,
tensor packages, real image decoders or mutable dataset operations are used.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import yaml

from opg.config import ConfigError, config_digest, load_config, resolve_path
from opg.manifests import ImageRecord, audit_manifests, load_records


REPO = Path(__file__).resolve().parents[2]
DRAFT = REPO / "implementation/configs/experiment_draft.yaml"
SOURCES = ("fkg_ub", "iium")
LABELS = ("female", "male")
SPLITS = ("train", "val", "test")


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "draft.yaml"
        self.draft = yaml.safe_load(DRAFT.read_text(encoding="utf-8"))
        self.write(self.draft)

    def write(self, value, path=None):
        (path or self.path).write_text(yaml.safe_dump(value), encoding="utf-8")

    def load(self, stage="validate"):
        return load_config(self.path, self.root, stage)

    def concrete(self):
        config = copy.deepcopy(self.draft)
        config["model"]["weights_id"] = "EfficientNet_B4_Weights.IMAGENET1K_V1"
        pre = config["preprocessing"]
        pre["padding"]["fill_value"] = 0
        pre["resize_interpolation"] = "bicubic"
        pre["normalization"].update(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        pre["augmentation"].update(operation_order=["affine", "brightness", "contrast"],
            rotation_degrees=5.0, translation_fraction=[0.03, 0.03],
            brightness_range=[0.9, 1.1], contrast_range=[0.9, 1.1],
            probabilities={"affine": 0.5, "brightness": 0.5, "contrast": 0.5})
        config["runtime"].update(num_workers=0, mixed_precision=False)
        return config

    def test_draft_and_repository_root(self):
        config = self.load()
        self.assertTrue(config["planning_only"])
        self.assertIsNone(config["model"]["weights_id"])
        self.assertEqual(config["_repo_root"], str(self.root))
        self.assertEqual(load_config(DRAFT)["_repo_root"], str(REPO))
        self.assertEqual(resolve_path(config, "dataset_root"), self.root / "dataset_filtered_final")

    def test_duplicate_yaml_keys_at_both_depths(self):
        for content in ("schema_version: 1\nschema_version: 1\n",
                        "model:\n  output_logits: 1\n  output_logits: 1\n"):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ConfigError, "duplicate YAML key"):
                    self.load()

    def test_bad_yaml_and_missing_file(self):
        for content in ("model: [", "[]", "", "true: 1"):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaises(ConfigError):
                    self.load()
        with self.assertRaisesRegex(ConfigError, "cannot read YAML"):
            load_config(self.root / "missing.yaml")

    def test_non_json_yaml_values_raise_config_error(self):
        for value in (float("nan"), float("inf"), {"fkg_ub", "iium"}):
            config = copy.deepcopy(self.draft)
            config["data"]["sources"] = value
            self.write(config)
            with self.subTest(value=value), self.assertRaisesRegex(ConfigError, "canonical JSON"):
                self.load()

    def test_missing_and_unknown_schema_keys(self):
        for key, value in (("surprise", 1), ("_repo_root", "/")):
            config = copy.deepcopy(self.draft)
            config[key] = value
            self.write(config)
            with self.assertRaisesRegex(ConfigError, "unknown keys"):
                self.load()
        config = copy.deepcopy(self.draft)
        del config["runtime"]["num_workers"]
        self.write(config)
        with self.assertRaisesRegex(ConfigError, "missing keys"):
            self.load()

    def test_protocol_mutations(self):
        mutations = [
            ("schema_version", True), ("planning_only", 1),
            ("data.label_encoding", {"female": 1, "male": 0}),
            ("data.label_encoding", {"female": False, "male": True}),
            ("data.sources", ["iium", "fkg_ub"]), ("data.minimum_age_years", 17.9),
            ("data.expected_images", 1572), ("data.expected_groups", 1504),
            ("model.output_logits", 2), ("model.output_logits", True),
            ("model.architecture", "efficientnet_b0"),
            ("preprocessing.output_size", [224, 224]),
            ("reproducibility.final_seeds", [1, 2, 3]),
            ("reproducibility.search_seed", 0), ("reproducibility.split_seed", 1),
            ("training.objective.pos_weight", 1.0),
            ("evaluation.scenarios.E2.test_source", "fkg_ub"),
            ("evaluation.threshold", 0.4), ("gradcam.training_seed", 2207),
        ]
        for key, value in mutations:
            with self.subTest(key=key, value=value):
                config = copy.deepcopy(self.draft)
                target = config
                parts = key.split(".")
                for part in parts[:-1]:
                    target = target[part]
                target[parts[-1]] = value
                self.write(config)
                with self.assertRaisesRegex(ConfigError, parts[-1]):
                    self.load()

    def test_populated_operational_values_are_checked_in_validate(self):
        mutations = [
            ("training.batch_size", True), ("runtime.num_workers", True),
            ("runtime.mixed_precision", "false"), ("runtime.software_versions", {}),
            ("model.dropout_probability", 1.0), ("model.dropout_probability", float("nan")),
            ("model.weights_id", "DEFAULT"), ("preprocessing.padding.fill_value", 0.5),
            ("preprocessing.padding.fill_value", -1), ("preprocessing.padding.fill_value", 256),
            ("preprocessing.resize_interpolation", "lanczos"),
            ("preprocessing.normalization.std", [0.1, 0, 0.2]),
            ("preprocessing.normalization.mean", [0.1, 0.2]),
            ("preprocessing.augmentation.operation_order", ["affine", "affine", "contrast"]),
            ("preprocessing.augmentation.translation_fraction", [0.1, 2]),
            ("preprocessing.augmentation.brightness_range", [1.1, 0.9]),
            ("preprocessing.augmentation.probabilities", {"affine": 1.1, "brightness": 0.5, "contrast": 0.5}),
        ]
        for key, value in mutations:
            with self.subTest(key=key, value=value):
                config = copy.deepcopy(self.draft)
                target = config
                parts = key.split(".")
                for part in parts[:-1]:
                    target = target[part]
                target[parts[-1]] = value
                self.write(config)
                with self.assertRaises(ConfigError):
                    self.load()

    def test_search_duplicate_ids_and_parameters(self):
        for key in ("id", "parameters"):
            config = copy.deepcopy(self.draft)
            if key == "id":
                config["search"]["candidates"][1]["id"] = config["search"]["candidates"][0]["id"]
            else:
                config["search"]["candidates"][1].update(learning_rate=0.0001, weight_decay=0.0)
            self.write(config)
            with self.assertRaisesRegex(ConfigError, "duplicate"):
                self.load()

    def test_preflight_requires_concrete_values_but_permits_planning(self):
        with self.assertRaisesRegex(ConfigError, "preflight requires model.weights_id"):
            self.load("preflight")
        concrete = self.concrete()
        self.write(concrete)
        config = self.load("preflight")
        self.assertTrue(config["planning_only"])
        self.assertFalse(config["execution_enabled"])
        self.assertTrue(config["pending_before_experiments"])
        self.assertIsNone(config["runtime"]["software_versions"])
        for key in ("num_workers", "mixed_precision"):
            with self.subTest(key=key):
                incomplete = copy.deepcopy(concrete)
                incomplete["runtime"][key] = None
                self.write(incomplete)
                with self.assertRaisesRegex(ConfigError, f"preflight requires runtime.{key}"):
                    self.load("preflight")

    def test_experiment_readiness_and_aliases(self):
        config = self.concrete()
        self.write(config)
        with self.assertRaisesRegex(ConfigError, "planning_only=false"):
            self.load("experiment")
        config.update(planning_only=False, execution_enabled=True)
        self.write(config)
        with self.assertRaisesRegex(ConfigError, "pending_before_experiments"):
            self.load("experiment")
        config["pending_before_experiments"] = []
        config["gradcam"].update(target_layer="features.8", map_interpolation="bilinear",
                                  normalization="per_image_minmax", colormap="jet", overlay_alpha=0.5)
        self.write(config)
        with self.assertRaisesRegex(ConfigError, "software_versions"):
            self.load("experiment")
        config["runtime"]["software_versions"] = {"python": "3.11", "torch": "2.5.1+cpu"}
        self.write(config)
        for stage in ("experiment", "search", "train-final", "evaluate", "gradcam", "aggregate"):
            self.assertEqual(self.load(stage)["_stage"], stage)
        with self.assertRaisesRegex(ConfigError, "unknown stage"):
            self.load("train")

    def test_extends_deep_merge_and_effective_digest(self):
        parent = self.root / "parent.yaml"
        self.write(self.concrete(), parent)
        subdir = self.root / "children"
        subdir.mkdir()
        child = subdir / "child.yaml"
        self.write({"extends": "../parent.yaml", "runtime": {"num_workers": 2},
                    "pending_before_experiments": ["one_pending_item"]}, child)
        grandchild = self.root / "grandchild.yaml"
        self.write({"extends": "children/child.yaml", "runtime": {"num_workers": 0}}, grandchild)
        actual = load_config(grandchild, self.root, "preflight")
        expected = self.concrete()
        expected["pending_before_experiments"] = ["one_pending_item"]
        self.assertEqual(config_digest(actual), config_digest(expected))
        self.assertNotIn("extends", actual)
        self.assertEqual(actual["runtime"]["device"], "cuda")
        self.assertEqual(actual["runtime"]["num_workers"], 0)

    def test_extends_cycles_missing_invalid_and_parent_duplicates(self):
        second = self.root / "second.yaml"
        self.write({"extends": "second.yaml"})
        self.write({"extends": "draft.yaml"}, second)
        with self.assertRaisesRegex(ConfigError, "extends cycle"):
            self.load()
        for parent in (None, [], str(self.root / "absolute.yaml")):
            self.write({"extends": parent})
            with self.assertRaisesRegex(ConfigError, "extends"):
                self.load()
        self.write({"extends": "missing.yaml"})
        with self.assertRaisesRegex(ConfigError, "cannot read YAML"):
            self.load()
        second.write_text("model:\n  weights_id: null\n  weights_id: null\n", encoding="utf-8")
        self.write({"extends": "second.yaml"})
        with self.assertRaisesRegex(ConfigError, "duplicate YAML key"):
            self.load()

    def test_digest_ignores_internal_keys_at_all_depths(self):
        config = self.load()
        original = config_digest(config)
        config["_repo_root"] = "/elsewhere"
        config["runtime"]["_observed"] = {"ignored": True}
        self.assertEqual(config_digest(config), original)
        config["training"]["batch_size"] += 1
        self.assertNotEqual(config_digest(config), original)
        self.assertEqual(len(original), 64)

    def test_paths_reject_escapes_absolute_and_symlink(self):
        for value in ("../outside", str(self.root / "absolute")):
            config = copy.deepcopy(self.draft)
            config["paths"]["output_root"] = value
            self.write(config)
            with self.assertRaisesRegex(ConfigError, "output_root"):
                self.load()
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        config = copy.deepcopy(self.draft)
        config["paths"]["output_root"] = "escape/report"
        self.write(config)
        with self.assertRaisesRegex(ConfigError, "escapes repository"):
            self.load()

    def test_core_import_does_not_load_torch_or_numpy(self):
        # A fresh interpreter prevents other agents' ML tests affecting this test.
        script = ("import sys; import opg.config; import opg.manifests; "
                  "assert not any(n.split('.')[0] in {'torch', 'torchvision', 'numpy'} "
                  "for n in sys.modules), sorted(sys.modules)")
        env = dict(os.environ, PYTHONPATH=str(REPO / "implementation/src"))
        result = subprocess.run([sys.executable, "-B", "-c", script], env=env,
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = load_config(DRAFT, self.root)
        # Unit fixtures deliberately use tiny inventories after validating the
        # production schema. load_config itself enforces the actual 1573/1505.
        self.config["paths"].update(dataset_root="data", inclusion_manifest="inclusion.csv",
            split_manifest="split.csv", split_summary="summary.json", gradcam_examples="gradcam.csv")
        self.inclusion, self.split, self.metadata, self.selected = [], [], {s: [] for s in SOURCES}, []
        for source in SOURCES:
            image_dir = self.root / "data" / source / "images"
            image_dir.mkdir(parents=True)
            for label in LABELS:
                for part in SPLITS:
                    for index in range(3 if part == "test" else 1):
                        sample_id = f"{source}_{label}_{part}_{index}"
                        content = sample_id.encode()
                        filename = f"images/{sample_id}.jpg"
                        (self.root / "data" / source / filename).write_bytes(content)
                        common = dict(sample_id=sample_id, source=source, label=label,
                                      split_group_id=f"g_{sample_id}", sha256=sha(content))
                        self.inclusion.append(dict(common, file_name=filename, age_years="18.0"))
                        self.metadata[source].append(dict(common, file_name=filename, age_years="18.0"))
                        self.split.append(dict(common, split=part))
        counts = {s: {p: {label: 0 for label in LABELS} for p in SPLITS} for s in SOURCES}
        for row in self.split:
            counts[row["source"]][row["split"]][row["label"]] += 1
        for source in SOURCES:
            for label in LABELS:
                candidates = [r for r in self.split if (r["source"], r["label"], r["split"]) == (source, label, "test")]
                candidates.sort(key=lambda r: (sha(f"{source}|{r['sample_id']}".encode()), r["sample_id"]))
                for row in candidates[:2]:
                    self.selected.append(dict(source=source, label=label, sample_id=row["sample_id"],
                        image_sha256=row["sha256"], selection_sha256=sha(f"{source}|{row['sample_id']}".encode())))
        self.config["data"].update(expected_images=20, expected_groups=20, expected_counts=counts)
        self.write_tables()
        self.summary = dict(total_images=20, total_groups=20, image_counts=counts,
            group_counts={s: {"train": 2, "val": 2, "test": 6} for s in SOURCES},
            group_overlap_count=0, mixed_group_count=0,
            source_manifest_sha256=self.config["data"]["inclusion_sha256"],
            split_manifest_sha256=self.config["data"]["split_sha256"],
            split_seed=20260929, search_seed=8128, final_training_seeds=[1103, 2207, 3301],
            fractions={"train": 0.7, "val": 0.15, "test": 0.15},
            source_label_targets={f"{s}_{label}": {p: counts[s][p][label] for p in SPLITS}
                                  for s in SOURCES for label in LABELS}, test_label_used_for_tuning=False)
        self.write_summary()

    def write_csv(self, path, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def write_tables(self):
        for filename, rows, key in (("inclusion.csv", self.inclusion, "inclusion_sha256"),
                ("split.csv", self.split, "split_sha256"),
                ("gradcam.csv", self.selected, "gradcam_examples_sha256")):
            path = self.root / filename
            self.write_csv(path, rows)
            self.config["data"][key] = sha(path.read_bytes())
        for source in SOURCES:
            self.write_csv(self.root / "data" / source / "metadata.csv", self.metadata[source])

    def write_summary(self):
        (self.root / "summary.json").write_text(json.dumps(self.summary), encoding="utf-8")

    def change_identity(self, sample_id, key, value):
        for rows in (self.inclusion, self.split, *self.metadata.values()):
            for row in rows:
                if row["sample_id"] == sample_id and key in row:
                    row[key] = value

    def test_valid_audit_streaming_and_immutable_filtered_records(self):
        report = audit_manifests(self.config, verify_images=True)
        self.assertEqual((report["total_images"], report["total_groups"]), (20, 20))
        self.assertEqual(report["verified_image_count"], 20)
        self.assertEqual(report["gradcam_unique_images"], 8)
        self.assertFalse(report["proposal_pdf_verified"])
        json.dumps(report)  # Report is suitable for CLI JSON without custom encoders.
        records = load_records(self.config, source="fkg_ub", split="test")
        self.assertEqual(len(records), 6)
        self.assertIsInstance(records[0], ImageRecord)
        self.assertEqual(records[0].label, 0)
        self.assertEqual(records[0].age_years, 18.0)
        self.assertIsInstance(records[0].path, Path)
        with self.assertRaises(FrozenInstanceError):
            records[0].label = 1
        for kwargs in ({"source": "combined"}, {"split": "validation"}):
            with self.assertRaises(ConfigError):
                load_records(self.config, **kwargs)

    def test_input_hash_mismatches(self):
        for filename in ("inclusion.csv", "split.csv", "gradcam.csv"):
            path = self.root / filename
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.subTest(filename=filename), self.assertRaisesRegex(ConfigError, "SHA-256 mismatch"):
                audit_manifests(self.config)
            path.write_bytes(original)

    def test_pdf_optional_but_checked_when_present(self):
        path = resolve_path(self.config, "reference.proposal_pdf")
        path.write_bytes(b"proposal fixture")
        with self.assertRaisesRegex(ConfigError, "proposal_pdf SHA-256 mismatch"):
            audit_manifests(self.config)
        self.config["reference"]["proposal_sha256"] = sha(path.read_bytes())
        self.assertTrue(audit_manifests(self.config)["proposal_pdf_verified"])

    def test_metadata_and_split_identity_mismatch(self):
        for rows in (self.split, self.metadata["fkg_ub"]):
            for key, value in (("label", "male"), ("source", "iium"),
                               ("sha256", "0" * 64), ("split_group_id", "wrong_group")):
                original = rows[0][key]
                rows[0][key] = value
                self.write_tables()
                with self.subTest(key=key), self.assertRaisesRegex(ConfigError, f"{key} mismatch"):
                    audit_manifests(self.config)
                rows[0][key] = original
        self.write_tables()

    def test_duplicate_and_missing_ids(self):
        self.split.append(dict(self.split[0]))
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "duplicate sample_id"):
            audit_manifests(self.config)
        self.split.pop()
        self.split.pop()
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "sample_id set mismatch"):
            audit_manifests(self.config)

    def test_duplicate_metadata_id_across_sources(self):
        self.metadata["iium"][0]["sample_id"] = self.metadata["fkg_ub"][0]["sample_id"]
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "duplicate sample_id across sources"):
            audit_manifests(self.config)

    def test_unknown_split_and_label(self):
        original = self.split[0]["split"]
        self.split[0]["split"] = "validation"
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "unknown split"):
            audit_manifests(self.config)
        self.split[0]["split"] = original
        self.change_identity(self.inclusion[0]["sample_id"], "label", "unknown")
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "unknown label"):
            audit_manifests(self.config)

    def test_age_floor_nonfinite_and_metadata_disagreement(self):
        for value in ("17.99", "nan", "inf", "bad"):
            self.inclusion[0]["age_years"] = value
            self.write_tables()
            with self.subTest(age=value), self.assertRaisesRegex(ConfigError, "age_years"):
                audit_manifests(self.config)
        self.inclusion[0]["age_years"] = "18.0"
        self.metadata["fkg_ub"][0]["age_years"] = "19.0"
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "age_years mismatch"):
            audit_manifests(self.config)

    def test_exact_duplicate_hashes(self):
        self.change_identity(self.inclusion[1]["sample_id"], "sha256", self.inclusion[0]["sha256"])
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "exact duplicate image SHA-256"):
            audit_manifests(self.config)

    def test_global_cross_source_group_leakage(self):
        train = next(r for r in self.split if r["source"] == "fkg_ub" and r["split"] == "train")
        test = next(r for r in self.split if r["source"] == "iium" and r["split"] == "test")
        self.change_identity(test["sample_id"], "split_group_id", train["split_group_id"])
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "group split leakage"):
            audit_manifests(self.config)

    def test_unsafe_image_names_and_missing_image(self):
        sample_id = self.inclusion[0]["sample_id"]
        for value in ("../outside.jpg", "/tmp/outside.jpg", "C:\\outside.jpg", "images/missing.jpg"):
            self.change_identity(sample_id, "file_name", value)
            self.write_tables()
            with self.subTest(path=value), self.assertRaisesRegex(ConfigError, "unsafe file_name|does not exist"):
                audit_manifests(self.config)

    def test_image_symlink_cannot_escape_source(self):
        outside = self.root / "outside.jpg"
        outside.write_bytes(b"outside")
        link = self.root / "data/fkg_ub/images/link.jpg"
        link.symlink_to(outside)
        self.change_identity(self.inclusion[0]["sample_id"], "file_name", "images/link.jpg")
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "escapes source"):
            audit_manifests(self.config)

    def test_optional_image_byte_verification(self):
        image = self.root / "data/fkg_ub" / self.inclusion[0]["file_name"]
        image.write_bytes(b"corrupt image bytes")
        self.assertFalse(audit_manifests(self.config)["images_verified"])
        with self.assertRaisesRegex(ConfigError, "image/.*SHA-256 mismatch"):
            audit_manifests(self.config, verify_images=True)

    def test_counts_and_summary_consistency(self):
        original = self.config["data"]["expected_images"]
        self.config["data"]["expected_images"] += 1
        with self.assertRaisesRegex(ConfigError, "data.expected_images mismatch"):
            audit_manifests(self.config)
        self.config["data"]["expected_images"] = original
        self.config["data"]["expected_groups"] = 19
        with self.assertRaisesRegex(ConfigError, "data.expected_groups mismatch"):
            audit_manifests(self.config)
        self.config["data"]["expected_groups"] = 20
        self.config["data"]["expected_counts"]["fkg_ub"]["train"]["female"] = 2
        with self.assertRaisesRegex(ConfigError, "data.expected_counts mismatch"):
            audit_manifests(self.config)
        self.config["data"]["expected_counts"]["fkg_ub"]["train"]["female"] = 1
        for key, value in (("total_groups", 19), ("group_overlap_count", 1),
                ("image_counts", {}), ("group_counts", {}), ("split_seed", 1),
                ("source_manifest_sha256", "0" * 64), ("source_label_targets", {}),
                ("test_label_used_for_tuning", True)):
            original = self.summary[key]
            self.summary[key] = value
            self.write_summary()
            with self.subTest(key=key), self.assertRaisesRegex(ConfigError, f"split_summary.{key}"):
                audit_manifests(self.config)
            self.summary[key] = original

    def test_malformed_summary_and_csv(self):
        path = self.root / "summary.json"
        for content in ("{", "[]", '{"total_images":20,"total_images":20}'):
            path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaisesRegex(ConfigError, "split_summary"):
                audit_manifests(self.config)
        self.write_summary()
        path = self.root / "inclusion.csv"
        path.write_text("sample_id,sample_id\na,a\n", encoding="utf-8")
        self.config["data"]["inclusion_sha256"] = sha(path.read_bytes())
        with self.assertRaisesRegex(ConfigError, "duplicate CSV column"):
            audit_manifests(self.config)

    def test_gradcam_hash_test_membership_and_exact_selection(self):
        original = dict(self.selected[0])
        self.selected[0]["selection_sha256"] = "0" * 64
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "selection_sha256 mismatch"):
            audit_manifests(self.config)
        self.selected[0] = dict(original)
        train = next(r for r in self.split if r["source"] == original["source"] and r["label"] == original["label"] and r["split"] == "train")
        self.selected[0].update(sample_id=train["sample_id"], image_sha256=train["sha256"],
            selection_sha256=sha(f"{train['source']}|{train['sample_id']}".encode()))
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "must belong to test"):
            audit_manifests(self.config)
        self.selected[0] = dict(original)
        remaining = next(r for r in self.split if r["source"] == original["source"] and r["label"] == original["label"] and r["split"] == "test" and r["sample_id"] not in {v["sample_id"] for v in self.selected})
        self.selected[0].update(sample_id=remaining["sample_id"], image_sha256=remaining["sha256"],
            selection_sha256=sha(f"{remaining['source']}|{remaining['sample_id']}".encode()))
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "SHA-256-ranked test selection"):
            audit_manifests(self.config)

    def test_filters_do_not_hide_invalid_records(self):
        self.metadata["iium"][0]["label"] = "wrong"
        self.write_tables()
        with self.assertRaisesRegex(ConfigError, "label mismatch"):
            load_records(self.config, source="fkg_ub")


@unittest.skipUnless(os.environ.get("OPG_REAL_AUDIT") == "1", "opt-in read-only real release audit")
class RealAuditTests(unittest.TestCase):
    def test_frozen_release(self):
        report = audit_manifests(load_config(DRAFT))
        self.assertEqual((report["total_images"], report["total_groups"]), (1573, 1505))
        self.assertEqual(report["gradcam_unique_images"], 8)


if __name__ == "__main__":
    unittest.main()
