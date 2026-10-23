"""Read-only joins and integrity checks for the frozen adult OPG release.

No tensor/image library is imported. Image bytes are read in bounded chunks only
when requested; the default audit checks paths, provenance and metadata instead.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from .config import ConfigError, LABELS, SOURCES, SPLITS, config_digest, resolve_path


@dataclass(frozen=True)
class ImageRecord:
    sample_id: str
    source: str
    label: int
    label_name: str
    split: str
    split_group_id: str
    sha256: str
    path: Path
    age_years: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ConfigError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _check_hash(path: Path, expected: str, name: str) -> str:
    actual = _sha256(path)
    if actual != expected:
        raise ConfigError(f"{name} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def _csv(path: Path, columns: set[str], name: str) -> dict[str, dict[str, str]]:
    result = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            header = reader.fieldnames
            if not header or len(header) != len(set(header)):
                raise ConfigError(f"{name}: missing or duplicate CSV column names")
            if not columns.issubset(header):
                raise ConfigError(f"{name}: missing CSV columns {sorted(columns - set(header))}")
            for line, row in enumerate(reader, 2):
                if None in row or any(value is None or not value.strip() for value in row.values()):
                    raise ConfigError(f"{name} line {line}: empty field or malformed CSV row")
                sample_id = row["sample_id"]
                if sample_id in result:
                    raise ConfigError(f"{name}: duplicate sample_id {sample_id}")
                result[sample_id] = row
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ConfigError(f"cannot read {name} {path}: {exc}") from exc
    if not result:
        raise ConfigError(f"{name} is empty")
    return result


def _same_ids(left: dict, right: dict, name: str) -> None:
    if left.keys() != right.keys():
        missing = sorted(left.keys() - right.keys())[:5]
        extra = sorted(right.keys() - left.keys())[:5]
        raise ConfigError(f"{name}: sample_id set mismatch; missing={missing}, extra={extra}")


def _equal(actual: object, expected: object, name: str) -> None:
    # Avoid Python's bool == int shortcut in untrusted summary JSON.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ConfigError(f"{name} mismatch: expected {expected!r}, got {actual!r}")


def _age(row: dict, name: str, minimum: float) -> float:
    try:
        age = float(row["age_years"])
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"{name}/{row['sample_id']}: invalid age_years") from exc
    if not math.isfinite(age) or age < minimum:
        raise ConfigError(f"{name}/{row['sample_id']}: age_years must be finite and >= {minimum}")
    return age


def _image_path(source_root: Path, filename: str, sample_id: str) -> Path:
    relative = Path(filename)
    # Reject traversal lexically as well as after symlink resolution.
    if (relative.is_absolute() or ".." in relative.parts or "\\" in filename
            or PureWindowsPath(filename).drive):
        raise ConfigError(f"metadata/{sample_id}: unsafe file_name {filename!r}")
    path = (source_root / relative).resolve()
    if not path.is_relative_to(source_root) or path == source_root:
        raise ConfigError(f"metadata/{sample_id}: file_name escapes source directory")
    if not path.is_file():
        raise ConfigError(f"metadata/{sample_id}: image file does not exist: {path}")
    return path


def _json(path: Path) -> dict:
    def unique(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ConfigError(f"split_summary: duplicate JSON key {key!r}")
            result[key] = value
        return result
    try:
        with path.open(encoding="utf-8") as stream:
            summary = json.load(stream, object_pairs_hook=unique)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigError(f"cannot read split_summary {path}: {exc}") from exc
    if not isinstance(summary, dict):
        raise ConfigError("split_summary must be a JSON object")
    return summary


def _inspect(config: dict, verify_images: bool) -> tuple[list[ImageRecord], dict]:
    if type(verify_images) is not bool:
        raise ConfigError("verify_images must be a boolean")
    data, reproducibility = config["data"], config["reproducibility"]
    _equal(data["sources"], list(SOURCES), "data.sources")
    _equal(data["label_encoding"], LABELS, "data.label_encoding")
    inputs = {key: resolve_path(config, key) for key in
              ("inclusion_manifest", "split_manifest", "split_summary", "gradcam_examples")}
    hashes = {}
    for key, hash_key in (("inclusion_manifest", "inclusion_sha256"),
                          ("split_manifest", "split_sha256"),
                          ("gradcam_examples", "gradcam_examples_sha256")):
        hashes[key] = _check_hash(inputs[key], data[hash_key], key)
    # No configured hash exists for the summary, but record its bytes and verify
    # its scientific contents against the config and joined records below.
    hashes["split_summary"] = _sha256(inputs["split_summary"])
    pdf = resolve_path(config, "reference.proposal_pdf")
    if pdf.exists():
        hashes["proposal_pdf"] = _check_hash(pdf, config["reference"]["proposal_sha256"], "proposal_pdf")

    common = {"sample_id", "source", "label", "split_group_id", "sha256"}
    inclusion = _csv(inputs["inclusion_manifest"], common | {"age_years", "file_name"}, "inclusion_manifest")
    split = _csv(inputs["split_manifest"], common | {"split"}, "split_manifest")
    _same_ids(inclusion, split, "inclusion/split")
    dataset_root = resolve_path(config, "dataset_root")
    metadata = {}
    source_roots = {}
    for source in SOURCES:
        source_root = (dataset_root / source).resolve()
        if not source_root.is_relative_to(dataset_root):
            raise ConfigError(f"metadata/{source}: source directory escapes dataset_root")
        source_roots[source] = source_root
        metadata_path = source_root / "metadata.csv"
        if not metadata_path.resolve().is_relative_to(source_root):
            raise ConfigError(f"metadata/{source}: metadata.csv escapes source directory")
        rows = _csv(metadata_path, common | {"file_name", "age_years"}, f"metadata/{source}")
        for sample_id, row in rows.items():
            if row["source"] != source:
                raise ConfigError(f"metadata/{sample_id}: source mismatch in {source}/metadata.csv")
            if sample_id in metadata:
                raise ConfigError(f"metadata: duplicate sample_id across sources: {sample_id}")
            metadata[sample_id] = row
    _same_ids(inclusion, metadata, "inclusion/metadata")
    counts = {source: {part: {label: 0 for label in LABELS} for part in SPLITS} for source in SOURCES}
    groups = {source: {part: set() for part in SPLITS} for source in SOURCES}
    group_splits, group_strata, seen_hashes, seen_paths = {}, {}, {}, {}
    records = []
    for sample_id, row in inclusion.items():
        source, label, group, image_hash = (row[key] for key in ("source", "label", "split_group_id", "sha256"))
        if source not in SOURCES:
            raise ConfigError(f"inclusion/{sample_id}: unknown source {source!r}")
        if label not in LABELS:
            raise ConfigError(f"inclusion/{sample_id}: unknown label {label!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", image_hash):
            raise ConfigError(f"inclusion/{sample_id}: invalid SHA-256")
        for name, other in (("split", split[sample_id]), ("metadata", metadata[sample_id])):
            for key in ("source", "label", "split_group_id", "sha256"):
                if row[key] != other[key]:
                    raise ConfigError(f"{name}/{sample_id}: {key} mismatch with inclusion_manifest")
        part = split[sample_id]["split"]
        if part not in SPLITS:
            raise ConfigError(f"split/{sample_id}: unknown split {part!r}")
        if image_hash in seen_hashes:
            raise ConfigError(f"exact duplicate image SHA-256: {sample_id} and {seen_hashes[image_hash]}")
        seen_hashes[image_hash] = sample_id
        if group in group_splits and group_splits[group] != part:
            raise ConfigError(f"group split leakage: {group} spans {group_splits[group]} and {part}")
        group_splits[group] = part
        group_strata.setdefault(group, set()).add((source, label))
        age = _age(row, "inclusion", data["minimum_age_years"])
        metadata_age = _age(metadata[sample_id], "metadata", data["minimum_age_years"])
        if age != metadata_age:
            raise ConfigError(f"metadata/{sample_id}: age_years mismatch with inclusion_manifest")
        if metadata[sample_id]["file_name"] != row["file_name"]:
            raise ConfigError(f"metadata/{sample_id}: file_name mismatch with inclusion_manifest")
        path = _image_path(source_roots[source], metadata[sample_id]["file_name"], sample_id)
        if path in seen_paths:
            raise ConfigError(f"duplicate image path: {sample_id} and {seen_paths[path]}")
        seen_paths[path] = sample_id
        if verify_images:
            _check_hash(path, image_hash, f"image/{sample_id}")
        counts[source][part][label] += 1
        groups[source][part].add(group)
        records.append(ImageRecord(sample_id, source, LABELS[label], label, part,
                                   group, image_hash, path, age))
    group_counts = {source: {part: len(ids) for part, ids in partitions.items()}
                    for source, partitions in groups.items()}
    _equal(len(records), data["expected_images"], "data.expected_images")
    _equal(len(group_splits), data["expected_groups"], "data.expected_groups")
    _equal(counts, data["expected_counts"], "data.expected_counts")
    mixed_groups = sum(len(strata) > 1 for strata in group_strata.values())
    summary = _json(inputs["split_summary"])
    expected_summary = {
        "total_images": len(records), "total_groups": len(group_splits),
        "image_counts": counts, "group_counts": group_counts,
        "group_overlap_count": 0, "mixed_group_count": mixed_groups,
        "source_manifest_sha256": hashes["inclusion_manifest"],
        "split_manifest_sha256": hashes["split_manifest"],
        "split_seed": reproducibility["split_seed"], "search_seed": reproducibility["search_seed"],
        "final_training_seeds": reproducibility["final_seeds"],
        "fractions": {"train": 0.7, "val": 0.15, "test": 0.15},
        "source_label_targets": {f"{source}_{label}": {part: counts[source][part][label] for part in SPLITS}
                                 for source in SOURCES for label in LABELS},
        "test_label_used_for_tuning": False,
    }
    for key, expected in expected_summary.items():
        if key not in summary:
            raise ConfigError(f"split_summary: missing key {key}")
        _equal(summary[key], expected, f"split_summary.{key}")
    if mixed_groups:
        raise ConfigError("mixed source/label groups are not allowed in the frozen release")

    selected = _csv(inputs["gradcam_examples"],
                    {"source", "label", "sample_id", "image_sha256", "selection_sha256"},
                    "gradcam_examples")
    _equal(len(selected), config["gradcam"]["expected_unique_images"], "gradcam.expected_unique_images")
    selection_counts = Counter()
    by_id = {record.sample_id: record for record in records}
    for sample_id, row in selected.items():
        if sample_id not in by_id:
            raise ConfigError(f"gradcam/{sample_id}: unknown sample_id")
        record = by_id[sample_id]
        if record.split != "test":
            raise ConfigError(f"gradcam/{sample_id}: selected image must belong to test")
        for key, expected in (("source", record.source), ("label", record.label_name),
                              ("image_sha256", record.sha256)):
            if row[key] != expected:
                raise ConfigError(f"gradcam/{sample_id}: {key} mismatch")
        selection_hash = hashlib.sha256(f"{record.source}|{sample_id}".encode()).hexdigest()
        if row["selection_sha256"] != selection_hash:
            raise ConfigError(f"gradcam/{sample_id}: selection_sha256 mismatch")
        selection_counts[(record.source, record.label_name)] += 1
    expected_ids = set()
    for source in SOURCES:
        for label in LABELS:
            if selection_counts[(source, label)] != 2:
                raise ConfigError(f"gradcam: exactly two selected images required for {source}/{label}")
            # Same deterministic selection rule as scripts/freeze_gradcam_examples.py;
            # never import/run that script because it can write the frozen file.
            candidates = [record for record in records if
                          (record.source, record.label_name, record.split) == (source, label, "test")]
            candidates.sort(key=lambda record: (
                hashlib.sha256(f"{source}|{record.sample_id}".encode()).hexdigest(), record.sample_id))
            expected_ids.update(record.sample_id for record in candidates[:2])
    if set(selected) != expected_ids:
        raise ConfigError("gradcam: selected IDs differ from frozen SHA-256-ranked test selection")
    report = {
        "status": "ok", "total_images": len(records), "total_groups": len(group_splits),
        "image_counts": counts, "group_counts": group_counts,
        "group_overlap_count": 0, "mixed_group_count": mixed_groups,
        "gradcam_unique_images": len(selected), "gradcam_sample_ids": list(selected),
        "hashes": hashes, "proposal_pdf_verified": "proposal_pdf" in hashes,
        "images_verified": verify_images,
        "verified_image_count": len(records) if verify_images else 0,
        "config_digest": config_digest(config),
    }
    return records, report


def audit_manifests(config: dict, verify_images: bool = False) -> dict:
    """Audit every joined record and return a JSON-serializable integrity report.

    Raises ConfigError on any inconsistency. Image paths must always exist;
    verify_images additionally streams every image through SHA-256. The proposal
    PDF is optional provenance, but its configured hash is enforced when present.
    """
    return _inspect(config, verify_images)[1]


def load_records(config: dict, source: str | None = None,
                 split: str | None = None) -> list[ImageRecord]:
    """Audit all inputs, then filter immutable records in inclusion-manifest order."""
    if source is not None and source not in SOURCES:
        raise ConfigError(f"unknown source filter {source!r}")
    if split is not None and split not in SPLITS:
        raise ConfigError(f"unknown split filter {split!r}")
    records, _ = _inspect(config, False)
    return [record for record in records if
            (source is None or record.source == source) and (split is None or record.split == split)]
