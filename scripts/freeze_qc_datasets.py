#!/usr/bin/env python3
"""Build immutable-style adult and age-4-plus QC dataset releases.

The source datasets are never modified. Release images are hard-linked when
possible (copied as a fallback), while pre-freeze metadata and QC decisions are
copied into a local backup directory for auditability.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
VERSION = "v1.0.0-20260923"
RELEASE_ROOT = ROOT / "dataset_frozen" / "releases" / VERSION
BACKUP_ROOT = ROOT / "dataset_frozen" / "backups" / f"pre_freeze_{VERSION}"
QUEUE = ROOT / "dataset_full" / "flagged_images_ai_and_student_qc_age4plus.csv"
VARIANTS = ("fkg_ub", "iium", "combined")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != sha256(source):
            raise RuntimeError(f"Existing target differs: {target}")
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def backup_inputs() -> None:
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    paths = [
        QUEUE,
        ROOT / "dataset_full" / "flagged_images_ai_and_student_qc_age4plus.md",
        ROOT / "dataset_full" / "flagged_images_ai_and_student_qc_age4plus_summary.json",
    ]
    for dataset in ("dataset_full", "dataset_filtered"):
        for variant in VARIANTS:
            paths.append(ROOT / dataset / variant / "metadata.csv")

    manifest = []
    for source in paths:
        if not source.is_file():
            raise FileNotFoundError(source)
        relative = source.relative_to(ROOT)
        target = BACKUP_ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest.append({
            "path": relative.as_posix(),
            "size_bytes": source.stat().st_size,
            "sha256": sha256(source),
        })
    (BACKUP_ROOT / "backup_manifest.json").write_text(
        json.dumps({"version": VERSION, "files": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    (BACKUP_ROOT / "README.md").write_text(
        "# Pre-freeze backup\n\n"
        "This directory preserves metadata and QC decision inputs before the "
        f"{VERSION} freeze. Source image directories were not modified and remain "
        "the authoritative pixel backup. `backup_manifest.json` records file hashes.\n",
        encoding="utf-8",
    )


def decision_sets() -> tuple[dict[str, dict[str, str]], set[str]]:
    queue = read_csv(QUEUE)
    selected: dict[str, dict[str, str]] = {}
    for row in queue:
        student = row["comparison"] in {"MAHASISWA_SAJA", "OVERLAP_MAHASISWA_DAN_AI"}
        ai_hard = row["ai_status_before_student_supervision"] == "LIKELY_EXCLUDE"
        if student or ai_hard:
            row = dict(row)
            row["freeze_decision"] = "EXCLUDE"
            row["freeze_basis"] = (
                "STUDENT_QC" if student and not ai_hard else
                "AI_LIKELY_EXCLUDE" if ai_hard and not student else
                "STUDENT_QC;AI_LIKELY_EXCLUDE"
            )
            selected[row["sample_id"]] = row
    if len(selected) != 63:
        raise RuntimeError(f"Expected 63 selected QC rows, found {len(selected)}")

    full_rows = read_csv(ROOT / "dataset_full" / "combined" / "metadata.csv")
    full_by_id = {row["sample_id"]: row for row in full_rows}
    missing = set(selected) - set(full_by_id)
    if missing:
        raise RuntimeError(f"QC IDs missing from full metadata: {sorted(missing)}")
    excluded_hashes = {full_by_id[sample_id]["sha256"] for sample_id in selected}
    return selected, excluded_hashes


def make_release(
    release_name: str,
    source_name: str,
    min_age: float,
    selected: dict[str, dict[str, str]],
    excluded_hashes: set[str],
) -> dict[str, object]:
    source_root = ROOT / source_name
    release = RELEASE_ROOT / release_name
    release.mkdir(parents=True, exist_ok=True)
    combined_source = read_csv(source_root / "combined" / "metadata.csv")
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    included_combined: list[dict[str, str]] = []
    excluded_scope: list[dict[str, str]] = []
    excluded_qc: list[dict[str, str]] = []

    full_metadata = read_csv(ROOT / "dataset_full" / "combined" / "metadata.csv")
    full_by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in full_metadata:
        full_by_hash[row["sha256"]].append(row)
    queue_by_id = selected

    for row in combined_source:
        age = float(row["age_years"])
        if age < min_age:
            excluded_scope.append(dict(row, freeze_decision="OUT_OF_SCOPE_AGE"))
            continue
        if row["sha256"] in excluded_hashes:
            qc_matches = [queue_by_id[x["sample_id"]] for x in full_by_hash[row["sha256"]]
                          if x["sample_id"] in queue_by_id]
            bases = sorted({q["freeze_basis"] for q in qc_matches})
            flags = sorted({f for q in qc_matches for f in q["combined_flags"].split(";") if f})
            reasons = sorted({q["combined_reason"] for q in qc_matches if q["combined_reason"]})
            excluded_qc.append(dict(
                row,
                freeze_decision="EXCLUDE",
                freeze_basis=";".join(bases),
                qc_source_sample_ids=";".join(sorted(q["sample_id"] for q in qc_matches)),
                qc_flags=";".join(flags),
                qc_reason=" | ".join(reasons),
            ))
            continue
        included_combined.append(row)
        by_source[row["source"]].append(row)

    expected = {"full_age4plus": (2112, 2049, 63), "adult_age18plus": (1613, 1573, 40)}
    input_expected, included_expected, qc_expected = expected[release_name]
    in_scope = len(combined_source) - len(excluded_scope)
    if (in_scope, len(included_combined), len(excluded_qc)) != (
        input_expected, included_expected, qc_expected
    ):
        raise RuntimeError(
            f"Unexpected {release_name} counts: in_scope={in_scope}, "
            f"included={len(included_combined)}, qc={len(excluded_qc)}"
        )

    metadata_fields = list(combined_source[0])
    for variant in VARIANTS:
        rows = included_combined if variant == "combined" else by_source[variant]
        out = release / variant
        write_csv(out / "metadata.csv", rows, metadata_fields)
        for row in rows:
            source_file = source_root / variant / row["file_name"]
            if not source_file.is_file():
                raise FileNotFoundError(source_file)
            link_or_copy(source_file, out / row["file_name"])
        counts = Counter(row["label"] for row in rows)
        (out / "README.md").write_text(
            f"# {release_name}: {variant}\n\n"
            f"Frozen release: `{VERSION}`  \n"
            f"Minimum age: `{min_age:.1f}` years  \n"
            f"Images: `{len(rows)}`  \n"
            f"Female: `{counts.get('female', 0)}`  \n"
            f"Male: `{counts.get('male', 0)}`\n",
            encoding="utf-8",
        )

    exclusion_fields = list(excluded_qc[0])
    write_csv(release / "excluded_by_qc.csv", excluded_qc, exclusion_fields)
    if excluded_scope:
        write_csv(
            release / "excluded_out_of_scope_age.csv",
            excluded_scope,
            list(excluded_scope[0]),
        )

    manifest_rows = []
    for row in included_combined:
        image_path = release / "combined" / row["file_name"]
        actual = sha256(image_path)
        if actual != row["sha256"]:
            raise RuntimeError(f"Hash mismatch: {image_path}")
        manifest_rows.append({
            "sample_id": row["sample_id"],
            "source": row["source"],
            "label": row["label"],
            "age_years": row["age_years"],
            "file_name": row["file_name"],
            "sha256": actual,
        })
    write_csv(release / "freeze_manifest.csv", manifest_rows, list(manifest_rows[0]))
    manifest_digest = sha256(release / "freeze_manifest.csv")
    counts = Counter((row["source"], row["label"]) for row in included_combined)
    summary = {
        "version": VERSION,
        "created_on": date.today().isoformat(),
        "release": release_name,
        "source_dataset": source_name,
        "minimum_age_years": min_age,
        "source_rows": len(combined_source),
        "in_scope_before_qc": in_scope,
        "excluded_out_of_scope_age": len(excluded_scope),
        "excluded_by_qc": len(excluded_qc),
        "included": len(included_combined),
        "counts": {f"{s}_{l}": counts[(s, l)] for s in ("fkg_ub", "iium") for l in ("female", "male")},
        "policy": {
            "student_qc": "exclude all 59 student QC candidates",
            "ai": "exclude only 4 AI LIKELY_EXCLUDE cases; retain AI-only FLAG_REVIEW",
            "mapping": "SHA-256 mapping between full and adult datasets",
        },
        "freeze_manifest_sha256": manifest_digest,
    }
    (release / "freeze_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (release / "README.md").write_text(
        f"# Frozen dataset release: {release_name}\n\n"
        f"Version: `{VERSION}`  \nMinimum age: `{min_age:.1f}` years  \n"
        f"Included images: `{len(included_combined)}`  \n"
        f"QC exclusions: `{len(excluded_qc)}`\n\n"
        "## Freeze policy\n\n"
        "All 59 student-QC candidates are excluded. Four additional AI cases marked "
        "`LIKELY_EXCLUDE` are excluded. AI-only `FLAG_REVIEW` cases are retained. "
        "Adult exclusions are mapped from the full audit using image SHA-256, not sample ID.\n\n"
        "`freeze_manifest.csv` is the canonical included-image manifest. "
        "`excluded_by_qc.csv` records every QC exclusion and its reason.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    backup_inputs()
    selected, excluded_hashes = decision_sets()
    summaries = [
        make_release("full_age4plus", "dataset_full", 4.0, selected, excluded_hashes),
        make_release("adult_age18plus", "dataset_filtered", 18.0, selected, excluded_hashes),
    ]
    RELEASE_ROOT.mkdir(parents=True, exist_ok=True)
    (RELEASE_ROOT / "release_index.json").write_text(
        json.dumps({"version": VERSION, "releases": summaries}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
