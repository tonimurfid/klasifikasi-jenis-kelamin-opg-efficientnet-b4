#!/usr/bin/env python3
"""Build an auditable QC registry for dataset_full participants aged >= 4.

This script deliberately does not fabricate date of birth or acquisition dates.
Those values are only populated when they exist in the de-identified source
metadata.  The current source provides a reported age in years only.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "dataset_full" / "combined" / "metadata.csv"
ADULT_BASE = ROOT / "dataset_filtered" / "visual_quality_audit.json"
ADULT_REAUDIT = ROOT / "dataset_filtered" / "visual_quality_reaudit_sol.json"
ADULT_METADATA = ROOT / "dataset_filtered" / "combined" / "metadata.csv"
PEDIATRIC = ROOT / "dataset_under18" / "primary_audit_draft.json"
PEDIATRIC_METADATA = ROOT / "dataset_under18" / "combined" / "metadata.csv"
# A small, full-dataset overlay used only after a targeted visual adjudication.
# It uses the de-identified filename and takes precedence over a hash-linked
# prior audit from the adult/pediatric derivatives.
SUPERVISION_ADJUDICATION = ROOT / "dataset_full" / "visual_quality_audit_supervision_adjudication.json"
OUT = ROOT / "dataset_full"


def read_json_records(path):
    return {r["filename"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


def source_filename(record):
    return Path(record["file_name"]).name


def audit_by_sha(metadata_path, audit_records):
    """Index an existing audit by immutable content hash, where available.

    Dataset variants use different de-identified sequential filenames.  Matching
    by filename alone would falsely mark identical radiographs as unreviewed.
    """
    by_hash = {}
    with metadata_path.open(newline="", encoding="utf-8-sig") as fh:
        for item in csv.DictReader(fh):
            filename = source_filename(item)
            digest = item.get("sha256", "")
            if digest and filename in audit_records:
                by_hash[digest] = audit_records[filename]
    return by_hash


def main():
    adult_base = read_json_records(ADULT_BASE)
    # A re-audit is a later decision and therefore takes precedence.
    adult_base.update(read_json_records(ADULT_REAUDIT))
    pediatric = read_json_records(PEDIATRIC)
    adult_by_sha = audit_by_sha(ADULT_METADATA, adult_base)
    pediatric_by_sha = audit_by_sha(PEDIATRIC_METADATA, pediatric)
    supervision = (
        read_json_records(SUPERVISION_ADJUDICATION)
        if SUPERVISION_ADJUDICATION.exists()
        else {}
    )

    with FULL.open(newline="", encoding="utf-8-sig") as fh:
        metadata = list(csv.DictReader(fh))

    fieldnames = [
        "sample_id", "filename", "source", "label", "reported_age_years",
        "date_of_birth", "radiograph_acquisition_date", "chronological_age_years",
        "chronological_age_provenance", "age_band", "qc_status", "flags",
        "severity", "flag_reason_specific", "recommended_action", "notes",
        "audit_source", "audit_state",
    ]
    registry_with_hash = []
    for item in metadata:
        try:
            age = float(item["age_years"])
        except (TypeError, ValueError):
            continue
        if age < 4:
            continue

        filename = source_filename(item)
        audits = pediatric if age < 18 else adult_base
        hash_index = pediatric_by_sha if age < 18 else adult_by_sha
        audit = supervision.get(filename)
        if audit is not None:
            audit_source = "dataset_full/visual_quality_audit_supervision_adjudication.json"
        else:
            audit = audits.get(filename) or hash_index.get(item.get("sha256", ""))
            audit_source = (
                "dataset_under18/primary_audit_draft.json (hash-linked where needed)"
                if age < 18
                else "dataset_filtered/visual_quality_audit.json (+ reaudit override; hash-linked where needed)"
            )
        if audit is None:
            qc_status = "PENDING_VISUAL_AUDIT"
            flags = severity = evidence = action = notes = ""
            audit_source = ""
            audit_state = "NOT_YET_AUDITED"
        else:
            qc_status = audit["status"]
            flags = ";".join(audit.get("flags", []))
            severity = audit.get("severity") or ""
            evidence = audit.get("visual_evidence") or ""
            action = audit.get("recommended_action") or ""
            notes = audit.get("notes") or ""
            audit_state = "COMPLETE"

        row = {
            "sample_id": item["sample_id"], "filename": filename,
            "source": item["source"], "label": item["label"],
            "reported_age_years": item["age_years"],
            "date_of_birth": "NOT_AVAILABLE_IN_DEIDENTIFIED_SOURCE",
            "radiograph_acquisition_date": "NOT_AVAILABLE_IN_DEIDENTIFIED_SOURCE",
            "chronological_age_years": item["age_years"],
            "chronological_age_provenance": "reported age; cannot independently verify without DOB and acquisition date",
            "age_band": "4_to_under18" if age < 18 else "18_and_over",
            "qc_status": qc_status, "flags": flags, "severity": severity,
            "flag_reason_specific": evidence, "recommended_action": action,
            "notes": notes, "audit_source": audit_source, "audit_state": audit_state,
        }
        registry_with_hash.append((row, item.get("sha256", "")))

    # Byte-identical images must not receive contradictory QC outcomes merely
    # because differently named copies were encountered in separate audit
    # derivatives.  Propagate the most conservative completed decision to all
    # copies.  This does not create a new exclusion; it only harmonises the
    # decision already recorded for the exact same visual content.
    rank = {"PENDING_VISUAL_AUDIT": -1, "PASS": 0, "FLAG_REVIEW": 1, "LIKELY_EXCLUDE": 2}
    by_hash = {}
    for row, digest in registry_with_hash:
        if digest:
            by_hash.setdefault(digest, []).append(row)
    for copies in by_hash.values():
        if len(copies) < 2:
            continue
        winner = max(copies, key=lambda row: rank.get(row["qc_status"], -1))
        for row in copies:
            if row["qc_status"] == winner["qc_status"]:
                continue
            old_state = row["qc_status"]
            for key in ("qc_status", "flags", "severity", "flag_reason_specific", "recommended_action"):
                row[key] = winner[key]
            prefix = row["notes"] + (" | " if row["notes"] else "")
            row["notes"] = prefix + f"QC harmonized from an exact duplicate-content record (prior status: {old_state})."
            row["audit_source"] = winner["audit_source"] + " + exact-duplicate-content harmonization"
            row["audit_state"] = "COMPLETE"

    registry = [row for row, _ in registry_with_hash]
    flagged = [row for row in registry if row["qc_status"] in {"FLAG_REVIEW", "LIKELY_EXCLUDE"}]

    for filename, rows in [("quality_control_registry_age4plus.csv", registry),
                           ("flagged_images_age4plus.csv", flagged)]:
        with (OUT / filename).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "scope": "dataset_full entries with reported age >= 4 years",
        "total_in_scope": len(registry),
        "flagged_or_likely_exclude": len(flagged),
        "pending_visual_audit": sum(r["audit_state"] == "NOT_YET_AUDITED" for r in registry),
        "date_fields": "DOB and radiograph acquisition date are unavailable in the de-identified source; chronological age is the source-reported age and cannot be independently verified.",
    }
    (OUT / "quality_control_registry_age4plus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
