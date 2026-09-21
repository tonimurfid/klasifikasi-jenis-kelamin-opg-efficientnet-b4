#!/usr/bin/env python3
"""Build anonymized, audited UB/IIUM radiograph datasets for private HF upload.

The raw files are never modified. The generated images are hard-linked when
possible (and copied as a fallback), so the local build does not unnecessarily
duplicate several gigabytes of image data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = PROJECT_ROOT / "dataset"
RAW_METADATA = RAW_ROOT / "combined" / "metadata.csv"
PRIVATE_SOURCE_METADATA = RAW_ROOT / "dataset_combined.csv"
OUTPUT_ROOT = PROJECT_ROOT / "dataset_cleaned"
STAGING_ROOT = PROJECT_ROOT / "dataset_cleaned.building"
PRIVATE_AUDIT_ROOT = RAW_ROOT / "private_cleaning_audit"

EXPECTED_RAW_COUNTS = {
    "fkg_ub": {"total": 319, "female": 198, "male": 121},
    "iium": {"total": 1421, "female": 923, "male": 498},
    "combined": {"total": 1740, "female": 1121, "male": 619},
}

# These decisions were made after a full decode/statistical audit and visual
# review. IDs remain only in this local script/private logs and are not exported
# in the upload-safe metadata.
MANUAL_EXCLUSIONS = {
    "anon5feb (131)": (
        "non_panoramic_cephalometric",
        "Lateral cephalometric radiograph, not a panoramic radiograph.",
    ),
    "anon5feb (294)": (
        "non_panoramic_cephalometric",
        "Lateral cephalometric radiograph, not a panoramic radiograph.",
    ),
    "anon5feb (739)": (
        "non_panoramic_cephalometric",
        "Lateral cephalometric radiograph, not a panoramic radiograph.",
    ),
    "anon5feb (744)": (
        "non_panoramic_cephalometric",
        "Lateral cephalometric radiograph, not a panoramic radiograph.",
    ),
    "anon5feb (544)": (
        "non_panoramic_cbct",
        "CBCT multiplanar reconstruction, not a panoramic radiograph.",
    ),
    "_anon_p@ (346)": (
        "near_empty_frame",
        "Near-empty dark frame without usable panoramic anatomy.",
    ),
    "_anon_p@ (455)": (
        "near_empty_frame",
        "Near-empty dark frame without usable panoramic anatomy.",
    ),
    "anon5feb (97)": (
        "near_empty_frame",
        "Near-empty dark frame without usable panoramic anatomy.",
    ),
    "anon5feb (1029)": (
        "near_empty_frame",
        "Near-empty dark frame without usable panoramic anatomy.",
    ),
    "anon5feb (12)": (
        "severe_acquisition_artifact",
        "Severe scanner/positioning hardware artifact obscures the anatomy.",
    ),
    "anon5feb (13)": (
        "severe_acquisition_artifact",
        "Severe scanner/positioning hardware artifact obscures the anatomy.",
    ),
    "anon5feb (14)": (
        "severe_acquisition_artifact",
        "Severe scanner/positioning hardware artifact obscures the anatomy.",
    ),
    "anon5feb (15)": (
        "severe_acquisition_artifact",
        "Severe scanner/positioning hardware artifact obscures the anatomy.",
    ),
    "anon5feb (16)": (
        "severe_acquisition_artifact",
        "Severe scanner/positioning hardware artifact obscures the anatomy.",
    ),
}

SAFE_FIELDS = [
    "file_name",
    "sample_id",
    "label",
    "source",
    "subject_group_id",
    "age_years",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
]


@dataclass(frozen=True)
class Record:
    source_id: str
    source_path: Path
    source: str
    label: str
    age_years: str
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    birth_date: str
    photo_date: str


def natural_key(value: str) -> tuple[tuple[int, object], ...]:
    """Return a deterministic human-style key for mixed text/numeric IDs."""
    parts = re.split(r"(\d+)", value.casefold())
    return tuple((1, int(part)) if part.isdigit() else (0, part) for part in parts)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def jpeg_dimensions(path: Path) -> tuple[int, int]:
    """Read JPEG dimensions and reject structurally incomplete files."""
    data = path.read_bytes()
    if not data.startswith(b"\xff\xd8") or b"\xff\xd9" not in data[-32:]:
        raise ValueError(f"Invalid or incomplete JPEG: {path}")
    if b"Exif\x00\x00" in data:
        raise ValueError(f"EXIF data must be stripped before export: {path}")

    index = 2
    start_of_frame = (
        set(range(0xC0, 0xC4))
        | set(range(0xC5, 0xC8))
        | set(range(0xC9, 0xCC))
        | set(range(0xCD, 0xD0))
    )
    while index + 9 < len(data):
        while index < len(data) and data[index] != 0xFF:
            index += 1
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in {0x00, 0x01, 0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > len(data):
            break
        segment_length = int.from_bytes(data[index : index + 2], "big")
        if segment_length < 2:
            break
        if marker in start_of_frame and index + 7 <= len(data):
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            return width, height
        index += segment_length
    raise ValueError(f"Could not read JPEG dimensions: {path}")


def count_summary(records: Iterable[Record]) -> dict[str, int]:
    rows = list(records)
    labels = Counter(record.label for record in rows)
    return {
        "total": len(rows),
        "female": labels["female"],
        "male": labels["male"],
    }


def validate_raw_counts(records: list[Record]) -> None:
    by_source = {
        source: count_summary(record for record in records if record.source == source)
        for source in ("fkg_ub", "iium")
    }
    by_source["combined"] = count_summary(records)
    if by_source != EXPECTED_RAW_COUNTS:
        raise ValueError(
            "Raw dataset distribution changed; review before rebuilding. "
            f"Expected {EXPECTED_RAW_COUNTS}, found {by_source}"
        )


def load_records() -> list[Record]:
    public_rows = read_csv(RAW_METADATA)
    private_rows = read_csv(PRIVATE_SOURCE_METADATA)
    private_by_id = {row["ID"].strip(): row for row in private_rows}
    if len(private_by_id) != len(private_rows):
        raise ValueError("Private source metadata contains duplicate or empty IDs")

    records: list[Record] = []
    seen_ids: set[str] = set()
    for row in public_rows:
        source_id = row["source_id"].strip()
        if not source_id or source_id in seen_ids:
            raise ValueError(f"Duplicate or empty source ID: {source_id!r}")
        seen_ids.add(source_id)
        if source_id not in private_by_id:
            raise ValueError(f"Missing private metadata for {source_id}")

        source = row["source"].strip()
        label = row["label"].strip()
        if source not in {"fkg_ub", "iium"} or label not in {"female", "male"}:
            raise ValueError(f"Invalid source/label for {source_id}: {source}/{label}")

        age = float(row["age_years"])
        if age < 18.0:
            raise ValueError(f"Under-18 record is outside scope: {source_id} ({age})")

        source_path = RAW_ROOT / "combined" / row["file_name"]
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        width, height = jpeg_dimensions(source_path)
        if (width, height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Dimension mismatch for {source_id}")
        size = source_path.stat().st_size
        if size != int(row["file_size_bytes"]):
            raise ValueError(f"File-size mismatch for {source_id}")

        private = private_by_id[source_id]
        records.append(
            Record(
                source_id=source_id,
                source_path=source_path,
                source=source,
                label=label,
                age_years=row["age_years"].strip(),
                width=width,
                height=height,
                file_size_bytes=size,
                sha256=sha256_file(source_path),
                birth_date=private["Tanggal_Lahir"].strip(),
                photo_date=private["Tanggal_Foto"].strip(),
            )
        )

    if set(private_by_id) != seen_ids:
        missing = sorted(set(private_by_id) - seen_ids, key=natural_key)
        raise ValueError(f"Private metadata IDs missing from image metadata: {missing[:5]}")
    if set(MANUAL_EXCLUSIONS) - seen_ids:
        raise ValueError("One or more audited exclusion IDs are absent from the raw dataset")
    validate_raw_counts(records)
    return records


def exclusion_row(
    record: Record,
    stage: str,
    reason_code: str,
    reason_detail: str,
    kept_source_id: str = "",
) -> dict[str, str]:
    return {
        "source_id": record.source_id,
        "source": record.source,
        "label": record.label,
        "stage": stage,
        "reason_code": reason_code,
        "reason_detail": reason_detail,
        "kept_source_id": kept_source_id,
        "sha256": record.sha256,
    }


def clean_records(
    records: list[Record],
) -> tuple[list[Record], list[dict[str, str]], dict[str, int]]:
    exclusions: list[dict[str, str]] = []

    after_manual: list[Record] = []
    for record in records:
        decision = MANUAL_EXCLUSIONS.get(record.source_id)
        if decision:
            code, detail = decision
            exclusions.append(exclusion_row(record, "content_quality", code, detail))
        else:
            after_manual.append(record)

    by_hash: dict[str, list[Record]] = defaultdict(list)
    for record in after_manual:
        by_hash[record.sha256].append(record)
    after_exact: list[Record] = []
    exact_duplicate_groups = 0
    for group in by_hash.values():
        ordered = sorted(group, key=lambda record: natural_key(record.source_id))
        kept = ordered[0]
        consistency = {
            (
                item.source,
                item.label,
                item.age_years,
                item.birth_date,
                item.photo_date,
            )
            for item in ordered
        }
        if len(consistency) != 1:
            raise ValueError(
                "Exact duplicate has conflicting metadata: "
                + ", ".join(item.source_id for item in ordered)
            )
        after_exact.append(kept)
        if len(ordered) > 1:
            exact_duplicate_groups += 1
        for duplicate in ordered[1:]:
            exclusions.append(
                exclusion_row(
                    duplicate,
                    "exact_deduplication",
                    "exact_file_duplicate",
                    "Byte-identical JPEG; one canonical copy was retained.",
                    kept.source_id,
                )
            )

    # Private source metadata has no authoritative patient ID. A conservative
    # source-local subject key is therefore formed from source, birth date, and
    # sex. For the same key and photo date, multiple non-identical captures are
    # treated as repeat acquisitions from one visit. The largest valid JPEG is
    # retained as a deterministic proxy for preserved image detail.
    by_visit: dict[tuple[str, str, str, str], list[Record]] = defaultdict(list)
    for record in after_exact:
        by_visit[
            (record.source, record.birth_date, record.photo_date, record.label)
        ].append(record)

    final: list[Record] = []
    repeat_visit_groups = 0
    for group in by_visit.values():
        ordered = sorted(
            group,
            key=lambda record: (-record.file_size_bytes, natural_key(record.source_id)),
        )
        kept = ordered[0]
        final.append(kept)
        if len(ordered) > 1:
            repeat_visit_groups += 1
        for repeat in ordered[1:]:
            exclusions.append(
                exclusion_row(
                    repeat,
                    "visit_deduplication",
                    "repeat_capture_same_subject_visit",
                    "Non-identical repeat capture for the same inferred subject and visit.",
                    kept.source_id,
                )
            )

    stats = {
        "content_quality_exclusions": sum(
            row["stage"] == "content_quality" for row in exclusions
        ),
        "exact_duplicate_exclusions": sum(
            row["stage"] == "exact_deduplication" for row in exclusions
        ),
        "exact_duplicate_groups": exact_duplicate_groups,
        "same_visit_repeat_exclusions": sum(
            row["stage"] == "visit_deduplication" for row in exclusions
        ),
        "same_visit_repeat_groups": repeat_visit_groups,
    }
    final.sort(key=lambda record: (record.source, natural_key(record.source_id)))
    exclusions.sort(key=lambda row: natural_key(row["source_id"]))
    return final, exclusions, stats


def assign_safe_identifiers(
    records: list[Record],
) -> tuple[dict[str, str], dict[str, str]]:
    subject_members: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for record in records:
        subject_members[(record.source, record.birth_date, record.label)].append(record)

    subject_ids: dict[str, str] = {}
    for source in ("fkg_ub", "iium"):
        groups = [
            members
            for key, members in subject_members.items()
            if key[0] == source
        ]
        groups.sort(key=lambda members: min(natural_key(r.source_id) for r in members))
        for number, members in enumerate(groups, 1):
            safe_subject = f"{source}_subject_{number:06d}"
            for record in members:
                subject_ids[record.source_id] = safe_subject

    sample_ids: dict[str, str] = {}
    for source in ("fkg_ub", "iium"):
        source_records = sorted(
            (record for record in records if record.source == source),
            key=lambda record: natural_key(record.source_id),
        )
        for number, record in enumerate(source_records, 1):
            sample_ids[record.source_id] = f"{source}_{number:06d}"
    return sample_ids, subject_ids


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def safe_row(
    record: Record,
    sample_ids: dict[str, str],
    subject_ids: dict[str, str],
) -> dict[str, str]:
    sample_id = sample_ids[record.source_id]
    return {
        "file_name": f"images/{sample_id}.jpg",
        "sample_id": sample_id,
        "label": record.label,
        "source": record.source,
        "subject_group_id": subject_ids[record.source_id],
        "age_years": record.age_years,
        "width": str(record.width),
        "height": str(record.height),
        "file_size_bytes": str(record.file_size_bytes),
        "sha256": record.sha256,
    }


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def distribution_table(title: str, counts: Counter[str]) -> str:
    lines = [f"| {title} | Images |", "|---|---:|"]
    lines.extend(f"| {key} | {value} |" for key, value in sorted(counts.items()))
    return "\n".join(lines)


def dataset_card(
    variant: str,
    records: list[Record],
    safe_rows: list[dict[str, str]],
    cleaning_stats: dict[str, int],
) -> str:
    title = {
        "fkg_ub": "FKG UB Adult Panoramic Dental Radiographs (Clean)",
        "iium": "IIUM Adult Panoramic Dental Radiographs (Clean)",
        "combined": "FKG UB + IIUM Adult Panoramic Dental Radiographs (Clean)",
    }[variant]
    labels = Counter(record.label for record in records)
    sources = Counter(record.source for record in records)
    ages = [float(record.age_years) for record in records]
    subject_count = len({row["subject_group_id"] for row in safe_rows})
    age_18_count = sum(float(record.age_years) == 18.0 for record in records)
    source_table = distribution_table("Source", sources)
    label_table = distribution_table("Sex label", labels)

    if variant == "fkg_ub":
        cleaning_text = (
            "No FKG UB image was removed by the current rules; all audited "
            "content-quality failures and duplicates were in IIUM."
        )
    else:
        cleaning_text = (
            f"Across the raw collection, {cleaning_stats['content_quality_exclusions']} "
            "content-quality/non-panoramic records, "
            f"{cleaning_stats['exact_duplicate_exclusions']} redundant exact copies, "
            f"and {cleaning_stats['same_visit_repeat_exclusions']} repeat captures "
            "from the same inferred subject visit were excluded."
        )

    return f"""---
pretty_name: {title}
task_categories:
- image-classification
tags:
- medical-imaging
- dental-radiograph
- panoramic-radiograph
- adult
- sex-classification
---

# {title}

This is an anonymized, cleaned dataset prepared for **private research use**.
It supports research on sex classification from adult panoramic dental
radiographs. It is not licensed for public redistribution, clinical use, or
operational forensic identification unless the data owner separately grants
those rights.

## Summary

- Images: **{len(records)}**
- Conservative subject groups: **{subject_count}**
- Age range: **{min(ages):g}-{max(ages):g} years**
- Records aged exactly 18.0: **{age_18_count}**
- Inclusion rule: **age >= 18.0 years** (18.0 is included)

{label_table}

{source_table}

## Files

- `images/`: anonymized JPEG files.
- `metadata.csv`: one row per retained image.
- `cleaning_summary.json`: aggregate, upload-safe audit counts.

Metadata columns are `file_name`, `sample_id`, `label`, `source`,
`subject_group_id`, `age_years`, `width`, `height`, `file_size_bytes`, and
`sha256`. Original filenames/IDs, birth dates, and acquisition dates are not
included.

## Cleaning and grouping

{cleaning_text}

Exact duplicates were detected by SHA-256. Repeat visits were identified with
private source metadata and deduplicated within the same inferred subject and
acquisition date. Additional valid scans from an inferred subject on different
dates were retained and share one `subject_group_id`.

The source data did not provide an authoritative patient identifier. Therefore,
`subject_group_id` is a conservative source-local grouping inferred from
private metadata and is not independently verified. Any train/validation/test
split must be group-aware using this field; never split individual images at
random across groups.

## Labels and limitations

`label` is the binary sex value supplied by the source (`female` or `male`); it
does not represent gender identity. The source cohorts differ in scanner,
framing, contrast, markers, class balance, and age distribution. These can
create shortcut learning and domain shift. Report source-stratified and
cross-population performance, and do not treat this dataset as representative
of all populations.

Images were checked for JPEG integrity and reviewed for obvious non-panoramic,
empty, and severe-artifact failures. This audit is not a substitute for final
clinical review, ethics approval, institutional permission, or a formal data
protection assessment.
"""


def build_outputs(
    records: list[Record],
    exclusions: list[dict[str, str]],
    cleaning_stats: dict[str, int],
) -> dict[str, object]:
    if OUTPUT_ROOT.exists() or STAGING_ROOT.exists():
        raise SystemExit(
            "Refusing to overwrite an existing build: "
            f"{OUTPUT_ROOT} or {STAGING_ROOT}"
        )

    sample_ids, subject_ids = assign_safe_identifiers(records)
    variants = {
        "fkg_ub": [r for r in records if r.source == "fkg_ub"],
        "iium": [r for r in records if r.source == "iium"],
        "combined": records,
    }
    summary: dict[str, object] = {
        "schema_version": "1.0",
        "generated_on": date.today().isoformat(),
        "age_inclusion": "age_years >= 18.0 (inclusive)",
        "raw_counts": EXPECTED_RAW_COUNTS,
        "cleaning": cleaning_stats,
        "final_variants": {},
    }

    for variant, variant_records in variants.items():
        rows = [safe_row(r, sample_ids, subject_ids) for r in variant_records]
        variant_root = STAGING_ROOT / variant
        for record, row in zip(variant_records, rows):
            link_or_copy(record.source_path, variant_root / row["file_name"])
        write_csv(variant_root / "metadata.csv", rows, SAFE_FIELDS)

        variant_summary = {
            "images": len(rows),
            "sex_labels": dict(sorted(Counter(r.label for r in variant_records).items())),
            "sources": dict(sorted(Counter(r.source for r in variant_records).items())),
            "subject_groups": len({row["subject_group_id"] for row in rows}),
            "age_min": min(float(r.age_years) for r in variant_records),
            "age_max": max(float(r.age_years) for r in variant_records),
            "age_exactly_18_0": sum(float(r.age_years) == 18.0 for r in variant_records),
        }
        summary["final_variants"][variant] = variant_summary
        (variant_root / "README.md").write_text(
            dataset_card(variant, variant_records, rows, cleaning_stats),
            encoding="utf-8",
        )
        (variant_root / "cleaning_summary.json").write_text(
            json.dumps(
                {
                    "schema_version": summary["schema_version"],
                    "generated_on": summary["generated_on"],
                    "age_inclusion": summary["age_inclusion"],
                    "variant": variant,
                    "summary": variant_summary,
                    "collection_cleaning": cleaning_stats,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    parent_lines = [
        "# Final Cleaned Adult Panoramic Radiograph Collection",
        "",
        "Upload-safe parent directory containing three self-contained variants:",
        "",
        "| Variant | Images | Female | Male | Subject groups |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in ("fkg_ub", "iium", "combined"):
        item = summary["final_variants"][variant]
        parent_lines.append(
            f"| `{variant}` | {item['images']} | "
            f"{item['sex_labels'].get('female', 0)} | "
            f"{item['sex_labels'].get('male', 0)} | {item['subject_groups']} |"
        )
    parent_lines.extend(
        [
            "",
            "Each child contains `images/`, `metadata.csv`, `README.md`, and ",
            "`cleaning_summary.json`. The raw ZIP, original identifiers, birth ",
            "dates, acquisition dates, and private audit mappings are intentionally ",
            "outside this directory and must not be uploaded.",
            "",
        ]
    )
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    (STAGING_ROOT / "README.md").write_text("\n".join(parent_lines), encoding="utf-8")
    (STAGING_ROOT / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    PRIVATE_AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    mapping_rows = [
        {
            "source_id": record.source_id,
            "sample_id": sample_ids[record.source_id],
            "subject_group_id": subject_ids[record.source_id],
            "source": record.source,
            "label": record.label,
            "sha256": record.sha256,
        }
        for record in records
    ]
    write_csv(
        PRIVATE_AUDIT_ROOT / "clean_id_mapping_private.csv",
        mapping_rows,
        ["source_id", "sample_id", "subject_group_id", "source", "label", "sha256"],
    )
    write_csv(
        PRIVATE_AUDIT_ROOT / "cleaning_exclusions_private.csv",
        exclusions,
        [
            "source_id",
            "source",
            "label",
            "stage",
            "reason_code",
            "reason_detail",
            "kept_source_id",
            "sha256",
        ],
    )
    (PRIVATE_AUDIT_ROOT / "cleaning_summary_private.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    STAGING_ROOT.rename(OUTPUT_ROOT)
    return summary


def validate_outputs(summary: dict[str, object]) -> None:
    expected = {
        "fkg_ub": {"images": 319, "female": 198, "male": 121},
        "iium": {"images": 1294, "female": 832, "male": 462},
        "combined": {"images": 1613, "female": 1030, "male": 583},
    }
    for variant, counts in expected.items():
        root = OUTPUT_ROOT / variant
        rows = read_csv(root / "metadata.csv")
        images = sorted((root / "images").glob("*.jpg"))
        labels = Counter(row["label"] for row in rows)
        actual = {
            "images": len(images),
            "female": labels["female"],
            "male": labels["male"],
        }
        if actual != counts or len(rows) != len(images):
            raise ValueError(f"Unexpected final distribution for {variant}: {actual}")
        if set(rows[0]) != set(SAFE_FIELDS):
            raise ValueError(f"Unsafe or missing metadata fields in {variant}")
        filenames = {row["file_name"] for row in rows}
        if len(filenames) != len(rows):
            raise ValueError(f"Duplicate clean filenames in {variant}")
        for row in rows:
            path = root / row["file_name"]
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.stat().st_size != int(row["file_size_bytes"]):
                raise ValueError(f"Output size mismatch: {path}")
            if float(row["age_years"]) < 18.0:
                raise ValueError(f"Under-18 output row: {row['sample_id']}")

    combined = read_csv(OUTPUT_ROOT / "combined" / "metadata.csv")
    if len({row["sha256"] for row in combined}) != len(combined):
        raise ValueError("Exact duplicate remained in combined output")
    if any(
        forbidden in path.name
        for path in OUTPUT_ROOT.rglob("*")
        for forbidden in ("dataset_combined", ".zip")
    ):
        raise ValueError("Sensitive/raw file leaked into upload-safe output")
    if summary["final_variants"]["combined"]["images"] != len(combined):
        raise ValueError("Summary and combined metadata disagree")


def main() -> None:
    records = load_records()
    final, exclusions, cleaning_stats = clean_records(records)
    if len(final) != 1613 or len(exclusions) != 127:
        raise ValueError(
            f"Cleaning decisions changed: final={len(final)}, exclusions={len(exclusions)}"
        )
    summary = build_outputs(final, exclusions, cleaning_stats)
    validate_outputs(summary)

    print("Built and validated upload-safe datasets:")
    for variant in ("fkg_ub", "iium", "combined"):
        item = summary["final_variants"][variant]
        print(
            f"  {variant}: {item['images']} images; "
            f"female={item['sex_labels'].get('female', 0)}, "
            f"male={item['sex_labels'].get('male', 0)}, "
            f"subject_groups={item['subject_groups']}"
        )
    print(f"Private mapping/logs: {PRIVATE_AUDIT_ROOT}")


if __name__ == "__main__":
    main()
