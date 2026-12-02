#!/usr/bin/env python3
"""Build one human-readable exclusion ledger for the frozen full dataset."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "dataset_frozen/releases/v1.1.0-20260923/full_age4plus"
OUTPUT = ROOT / "dataset_full/excluded_final_readable.csv"
ARCHIVE = ROOT / "dataset_full.zip"
ALL_METADATA = ROOT / "dataset_full/combined/metadata.csv"
FIELDS = (
    "sample_id",
    "original_filename",
    "source",
    "file_name",
    "label",
    "age_years",
    "exclusion_category",
    "qc_flags",
    "reason",
    "kept_sample_id",
    "sha256",
)


def read_csv(filename: str) -> list[dict[str, str]]:
    with (SOURCE / filename).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def standard_columns(row: dict[str, str]) -> dict[str, str]:
    return {name: row.get(name, "") for name in FIELDS}


def original_filename_by_sample_id() -> dict[str, str]:
    """Rebuild and verify the original-to-standardized filename linkage."""
    with ALL_METADATA.open(newline="", encoding="utf-8-sig") as handle:
        metadata = list(csv.DictReader(handle))
    by_source = {
        source: [row for row in metadata if row["source"] == source]
        for source in ("fkg_ub", "iium")
    }
    result: dict[str, str] = {}
    with ZipFile(ARCHIVE) as archive:
        names = sorted(
            (name for name in archive.namelist() if name.lower().endswith(".jpg")),
            key=lambda name: Path(name).name,
        )
        source_names = {
            "fkg_ub": [name for name in names if Path(name).name.startswith("IMG")],
            "iium": [name for name in names if not Path(name).name.startswith("IMG")],
        }
        for source, rows in by_source.items():
            if len(rows) != len(source_names[source]):
                raise RuntimeError(f"Original image count differs for {source}")
            for row, name in zip(rows, source_names[source]):
                digest = hashlib.sha256()
                with archive.open(name) as image:
                    for chunk in iter(lambda: image.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != row["sha256"]:
                    raise RuntimeError(f"Original filename linkage failed: {row['sample_id']}")
                original = Path(name).name
                if not re.fullmatch(r"(?:IMG_\d+|_anon_p@ \(\d+\)|anon\d+feb \(\d+\))\.jpg", original):
                    raise RuntimeError(f"Unexpected original filename format: {row['sample_id']}")
                if row["sample_id"] in result:
                    raise RuntimeError(f"Duplicate sample ID: {row['sample_id']}")
                result[row["sample_id"]] = original
    if len(result) != len(metadata):
        raise RuntimeError("Original filename linkage is incomplete")
    return result


def qc_reason(row: dict[str, str]) -> str:
    if row["freeze_basis"] == "AI_LIKELY_EXCLUDE":
        if row["qc_flags"] == "TOTAL_EDENTULOUS":
            return (
                "Tidak tampak gigi alami pada kedua lengkung gigi; beberapa "
                "implan tampak pada bagian depan rahang bawah."
            )
        if row["qc_flags"] == (
            "EXTENSIVE_ARTIFACT_OBSTRUCTION;SEVERE_EXPOSURE_CONTRAST"
        ):
            return (
                "Artefak pemrosesan dan kontras yang sangat berat membuat "
                "sebagian besar area rahang dan gigi gelap serta tidak terbaca."
            )
        raise RuntimeError(f"Unmapped AI QC reason: {row['sample_id']}")
    if row["freeze_basis"] == "VISUAL_QC_NON_OPG":
        return (
            "Citra memperlihatkan empat panel sendi rahang, bukan satu "
            "radiograf panoramik yang mencakup kedua lengkung gigi."
        )
    if row["freeze_basis"] != "STUDENT_QC":
        raise RuntimeError(f"Unknown QC basis: {row['freeze_basis']}")
    reason = row["qc_reason"].replace(
        "Student supervision note:", "Catatan penelaah mahasiswa:"
    )
    return re.sub(r"\s+", " ", reason).strip()


def main() -> None:
    originals = original_filename_by_sample_id()
    qc = read_csv("excluded_by_qc.csv")
    dedup = read_csv("excluded_by_dedup.csv")
    age = read_csv("excluded_out_of_scope_age.csv")
    included_ids = {r["sample_id"] for r in read_csv("freeze_manifest.csv")}
    if (len(qc), len(dedup), len(age), len(included_ids)) != (64, 83, 11, 1965):
        raise RuntimeError("Source release has changed; audit counts before rebuilding")

    output: list[dict[str, str]] = []
    for row in qc:
        category = {
            "STUDENT_QC": "QC_MAHASISWA",
            "AI_LIKELY_EXCLUDE": "QC_AI_LIKELY_EXCLUDE",
            "VISUAL_QC_NON_OPG": "QC_NON_OPG",
        }[row["freeze_basis"]]
        output.append(standard_columns(dict(
            row,
            exclusion_category=category,
            reason=qc_reason(row),
            kept_sample_id="",
        )))

    for row in dedup:
        if row["dedup_reason"] != "EXACT_SHA256":
            raise RuntimeError(f"Unexpected dedup reason: {row['sample_id']}")
        if row["kept_sample_id"] not in included_ids:
            raise RuntimeError(f"Kept image absent from final release: {row['sample_id']}")
        output.append(standard_columns(dict(
            row,
            exclusion_category="DUPLIKAT_IDENTIK",
            qc_flags="",
            reason=(
                "Berkas sama persis berdasarkan SHA-256 dengan citra "
                f"{row['kept_sample_id']}; satu citra dipertahankan."
            ),
        )))

    for row in age:
        if row["freeze_decision"] != "OUT_OF_SCOPE_AGE":
            raise RuntimeError(f"Unexpected age decision: {row['sample_id']}")
        if float(row["age_years"]) >= 4:
            raise RuntimeError(f"Out-of-scope row is not below age 4: {row['sample_id']}")
        output.append(standard_columns(dict(
            row,
            exclusion_category="USIA_DI_BAWAH_4",
            qc_flags="",
            reason=(
                f"Usia tercatat {row['age_years']} tahun, di bawah batas "
                "inklusi 4,0 tahun untuk arsip lintas usia."
            ),
            kept_sample_id="",
        )))

    ids = [row["sample_id"] for row in output]
    if len(output) != 158 or len(set(ids)) != len(ids):
        raise RuntimeError("Exclusion rows are missing or duplicated")
    if set(ids) & included_ids:
        raise RuntimeError("Excluded and included image IDs overlap")
    if any(not row["reason"] or not row["sha256"] for row in output):
        raise RuntimeError("Missing exclusion reason or SHA-256")
    for row in output:
        row["original_filename"] = originals[row["sample_id"]]
    if any(re.search(r"\b\d{4}-\d{2}-\d{2}\b", row["reason"]) for row in output):
        raise RuntimeError("Possible private date found in a reason")

    order = {
        "QC_MAHASISWA": 0,
        "QC_AI_LIKELY_EXCLUDE": 1,
        "QC_NON_OPG": 2,
        "DUPLIKAT_IDENTIK": 3,
        "USIA_DI_BAWAH_4": 4,
    }
    output.sort(key=lambda row: (
        order[row["exclusion_category"]], row["source"], row["sample_id"]
    ))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} exclusion rows to {OUTPUT}")
    print(dict(Counter(row["exclusion_category"] for row in output)))


if __name__ == "__main__":
    main()
