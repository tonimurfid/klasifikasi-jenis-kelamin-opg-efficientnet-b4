#!/usr/bin/env python3
"""Add traceable QC fields to the internal chronological-age CSV.

The input contains date of birth and imaging dates.  The output is therefore
strictly an internal file and must never be included in a public/Hugging Face
release.  Image IDs are linked to de-identified dataset records by SHA-256 of
the original image bytes, not by row order or filename sequence.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent.parent
SOURCE_CSV = ROOT / "dataset_full/cleaned_data_final.csv"
QC_CSV = ROOT / "dataset_full/quality_control_registry_age4plus.csv"
FULL_METADATA = ROOT / "dataset_full/combined/metadata.csv"
SOURCE_ZIP = ROOT / "dataset_full.zip"
OUT = ROOT / "dataset_full/cleaned_data_age4plus_with_qc_PRIVATE.csv"
SUMMARY = ROOT / "dataset_full/cleaned_data_age4plus_with_qc_PRIVATE_summary.json"


def member_sha256(archive: ZipFile, member: str) -> str:
    digest = hashlib.sha256()
    with archive.open(member) as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    full_rows = list(csv.DictReader(FULL_METADATA.open(encoding="utf-8-sig", newline="")))
    full_by_hash = defaultdict(list)
    for row in full_rows:
        full_by_hash[row["sha256"]].append(row)
    qc_by_filename = {
        row["filename"]: row
        for row in csv.DictReader(QC_CSV.open(encoding="utf-8-sig", newline=""))
    }

    # Build a source-ID -> exact content hash map straight from the archived
    # original files.  Basenames are unambiguous within this supplied archive.
    hash_by_source_id: dict[str, str] = {}
    with ZipFile(SOURCE_ZIP) as archive:
        for member in archive.namelist():
            if not member.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            source_id = Path(member).stem
            if source_id in hash_by_source_id:
                raise ValueError(f"Duplicate source ID in archive: {source_id}")
            hash_by_source_id[source_id] = member_sha256(archive, member)

    all_source_rows = list(csv.DictReader(SOURCE_CSV.open(encoding="utf-8-sig", newline="")))
    # The agreed scope starts at exactly 4.0 years; no lower-age row is kept.
    source_rows = [row for row in all_source_rows if float(row["Usia_Kronologis"]) >= 4.0]
    output_rows = []
    unmatched = []
    unresolved_duplicate_content = []
    equivalent_duplicate_content = []
    added_fields = [
        "Dataset_Sample_ID", "Dataset_Filename", "Sumber_Dataset",
        "Label_Ternormalisasi", "QC_Status", "QC_Flag", "QC_Severity",
        "Alasan_Flag_Spesifik", "Tindakan_Direkomendasikan", "Catatan_QC",
        "Status_Audit", "Status_Pencocokan",
    ]
    for row in source_rows:
        source_id = row["ID"]
        digest = hash_by_source_id.get(source_id)
        candidates = full_by_hash.get(digest, []) if digest else []
        if not candidates:
            unmatched.append(source_id)
            linked = {}
            qc = {}
            linkage_status = "TIDAK_TERHUBUNG"
        elif len(candidates) == 1:
            linked = candidates[0]
            filename = Path(linked["file_name"]).name
            qc = qc_by_filename.get(filename, {})
            linkage_status = "SHA256_EKSAK"
        else:
            # Multiple de-identified rows can legitimately have identical image
            # bytes.  Use them only when their final QC decision is identical;
            # retain every linked dataset ID in the output for traceability.
            candidate_qcs = [qc_by_filename.get(Path(item["file_name"]).name, {}) for item in candidates]
            qc_keys = ("qc_status", "flags", "severity", "flag_reason_specific", "recommended_action", "audit_state")
            decisions = {tuple(item.get(key, "") for key in qc_keys) for item in candidate_qcs}
            if len(decisions) == 1:
                linked = candidates[0]
                qc = candidate_qcs[0]
                linkage_status = "SHA256_EKSAK__KONTEN_DUPLIKAT_SETARA"
                equivalent_duplicate_content.append(source_id)
            else:
                unresolved_duplicate_content.append(source_id)
                linked = {}
                qc = {}
                linkage_status = "KONTEN_DUPLIKAT_DENGAN_QC_BERBEDA"
        output = dict(row)
        output.update(
            {
                "Dataset_Sample_ID": ";".join(item["sample_id"] for item in candidates) if candidates else "NOT_LINKED",
                "Dataset_Filename": ";".join(Path(item["file_name"]).name for item in candidates) if candidates else "NOT_LINKED",
                "Sumber_Dataset": ";".join(sorted({item["source"] for item in candidates})) if candidates else "NOT_LINKED",
                "Label_Ternormalisasi": ";".join(sorted({item["label"] for item in candidates})) if candidates else "NOT_LINKED",
                "QC_Status": qc.get("qc_status", "NOT_AUDITED_OR_OUT_OF_SCOPE"),
                "QC_Flag": qc.get("flags", ""),
                "QC_Severity": qc.get("severity", ""),
                "Alasan_Flag_Spesifik": qc.get("flag_reason_specific", ""),
                "Tindakan_Direkomendasikan": qc.get("recommended_action", ""),
                "Catatan_QC": qc.get("notes", ""),
                "Status_Audit": qc.get("audit_state", "NOT_AUDITED_OR_OUT_OF_SCOPE"),
                "Status_Pencocokan": linkage_status,
            }
        )
        output_rows.append(output)

    fieldnames = list(source_rows[0]) + added_fields
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    summary = {
        "privacy": "PRIVATE: contains date of birth and imaging date; never upload or publish.",
        "input_rows_before_age_filter": len(all_source_rows),
        "rows_excluded_age_under_4": len(all_source_rows) - len(source_rows),
        "input_rows_age_4_and_over": len(source_rows),
        "linked_by_sha256": len(source_rows) - len(unmatched) - len(unresolved_duplicate_content),
        "unmatched_source_ids": len(unmatched),
        "equivalent_duplicate_content_source_ids": len(equivalent_duplicate_content),
        "unresolved_duplicate_content_source_ids": len(unresolved_duplicate_content),
        "unmatched_examples": unmatched[:20],
        "unresolved_duplicate_content_examples": unresolved_duplicate_content[:20],
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
