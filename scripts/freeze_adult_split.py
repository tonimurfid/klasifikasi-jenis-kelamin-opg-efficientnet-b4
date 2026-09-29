"""Freeze one source/label-stratified, group-preserving adult OPG split.

No source images are read or modified. Existing outputs are never overwritten
unless their bytes exactly match the deterministic regeneration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "dataset_filtered_final/freeze_manifest.csv"
OUTPUT = ROOT / "docs/project/assets/adult_split_20260929"
EXPECTED_MANIFEST_SHA256 = "d0cdadf3f8ff3c9d316f362a3048f81fc0ae44ee3b6d3b43dc401c1da9796ad3"
SPLIT_SEED = 20260929
SEARCH_SEED = 8128
FINAL_SEEDS = (1103, 2207, 3301)
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = ("train", "val", "test")
FIELDS = ("sample_id", "source", "label", "split_group_id", "split", "sha256")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def quotas(total: int) -> dict[str, int]:
    """Largest-remainder rounding; ties break train, val, test in that order."""
    raw = {name: total * FRACTIONS[name] for name in SPLITS}
    result = {name: int(raw[name]) for name in SPLITS}
    missing = total - sum(result.values())
    order = sorted(SPLITS, key=lambda name: (-(raw[name] - result[name]), SPLITS.index(name)))
    for name in order[:missing]:
        result[name] += 1
    assert sum(result.values()) == total
    return result


def select_groups(groups: list[tuple[str, int]], target: int) -> set[str]:
    """Deterministic exact subset sum; never separates one split_group_id."""
    parents: dict[int, tuple[int, str] | None] = {0: None}
    for group_id, size in groups:
        for subtotal in sorted(tuple(parents), reverse=True):
            candidate = subtotal + size
            if candidate <= target and candidate not in parents:
                parents[candidate] = (subtotal, group_id)
    if target not in parents:
        raise ValueError(f"Unable to meet exact group quota of {target} images")
    chosen: set[str] = set()
    current = target
    while current:
        previous, group_id = parents[current]  # type: ignore[misc]
        chosen.add(group_id)
        current = previous
    assert sum(size for group_id, size in groups if group_id in chosen) == target
    return chosen


def freeze(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict]:
    required = set(FIELDS) - {"split"}
    if not rows or not required <= rows[0].keys():
        raise ValueError("Freeze manifest lacks required fields")
    if len(rows) != 1573 or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Expected 1,573 unique adult sample IDs")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Exact duplicate found in input manifest")
    if any(r["source"] not in {"fkg_ub", "iium"} or
           r["label"] not in {"female", "male"} or
           float(r["age_years"]) < 18.0 or
           not r["split_group_id"] for r in rows):
        raise ValueError("Invalid source, label, age, or group ID")

    members: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        members[row["split_group_id"]].append(row)
    for group_id, group_rows in members.items():
        if len({r["source"] for r in group_rows}) != 1 or len({r["label"] for r in group_rows}) != 1:
            raise ValueError(f"Mixed source or label within group: {group_id}")

    by_stratum: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for group_id, group_rows in members.items():
        by_stratum[(group_rows[0]["source"], group_rows[0]["label"])].append(
            (group_id, len(group_rows)))

    assigned: dict[str, str] = {}
    target_by_stratum: dict[str, dict[str, int]] = {}
    for source, label in sorted(by_stratum):
        groups = by_stratum[(source, label)]
        groups.sort(key=lambda item: (sha256_bytes(
            f"{SPLIT_SEED}|{source}|{label}|{item[0]}".encode()), item[0]))
        target = quotas(sum(size for _, size in groups))
        test = select_groups(groups, target["test"])
        remaining = [g for g in groups if g[0] not in test]
        val = select_groups(remaining, target["val"])
        for group_id, _ in groups:
            assigned[group_id] = "test" if group_id in test else "val" if group_id in val else "train"
        target_by_stratum[f"{source}_{label}"] = target

    output_rows = [
        {"sample_id": row["sample_id"], "source": row["source"],
         "label": row["label"], "split_group_id": row["split_group_id"],
         "split": assigned[row["split_group_id"]], "sha256": row["sha256"]}
        for row in sorted(rows, key=lambda r: (r["source"], r["sample_id"]))
    ]
    assert len({(r["split_group_id"], r["split"]) for r in output_rows}) == len(members)
    counts = Counter((r["source"], r["label"], r["split"]) for r in output_rows)
    for stratum, target in target_by_stratum.items():
        source, label = stratum.rsplit("_", 1)
        for name, count in target.items():
            assert counts[(source, label, name)] == count
            assert count > 0
    group_counts = Counter((members[group_id][0]["source"], assigned[group_id]) for group_id in members)
    report = {
        "status": "FROZEN_SPLIT_NOT_TRAINED",
        "source_dataset_version": "adult_age18plus v1.1.0-20260923",
        "source_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "algorithm": "SHA256-seeded group order; exact subset-sum test then val per source+label; largest-remainder 70/15/15 quotas",
        "split_seed": SPLIT_SEED,
        "search_seed": SEARCH_SEED,
        "final_training_seeds": list(FINAL_SEEDS),
        "fractions": FRACTIONS,
        "image_counts": {
            source: {name: {
                label: counts[(source, label, name)] for label in ("female", "male")}
                for name in SPLITS} for source in ("fkg_ub", "iium")},
        "group_counts": {source: {name: group_counts[(source, name)] for name in SPLITS}
                         for source in ("fkg_ub", "iium")},
        "source_label_targets": target_by_stratum,
        "total_images": len(output_rows),
        "total_groups": len(members),
        "mixed_group_count": 0,
        "group_overlap_count": 0,
        "test_label_used_for_tuning": False,
        "no_training_or_evaluation_run": True,
    }
    return output_rows, report


def protected_write(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Locked file differs; refusing to overwrite {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest_bytes = args.input.read_bytes()
    if sha256_bytes(manifest_bytes) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Input manifest hash differs from the frozen adult dataset")
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8-sig"))))
    split_rows, report = freeze(rows)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(split_rows)
    csv_bytes = buffer.getvalue().encode("utf-8")
    report["split_manifest_sha256"] = sha256_bytes(csv_bytes)
    json_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    protected_write(args.output_dir / "split_manifest.csv", csv_bytes)
    protected_write(args.output_dir / "split_summary.json", json_bytes)
    print(json.dumps({"output_dir": str(args.output_dir),
                      "split_manifest_sha256": report["split_manifest_sha256"],
                      "image_counts": report["image_counts"]}, indent=2))


if __name__ == "__main__":
    main()
