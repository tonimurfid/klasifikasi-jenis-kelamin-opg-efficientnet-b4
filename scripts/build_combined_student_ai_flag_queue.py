#!/usr/bin/env python3
"""Create an age-4-plus review queue combining student notes and AI QC.

The spreadsheet annotations are supporting review evidence, not automatic
exclusions.  No images are changed by this script.  It links original source
names to de-identified records by SHA-256 content identity.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent.parent
FULL_META = ROOT / "dataset_full/combined/metadata.csv"
CURRENT_QC = ROOT / "dataset_full/quality_control_registry_age4plus.csv"
ANNOTATIONS = ROOT / "dataset_full/catatan anotator.xlsx"
SOURCE_ZIP = ROOT / "dataset_full.zip"
ADULT_AUDIT = ROOT / "dataset_filtered/visual_quality_audit.json"
ADULT_REAUDIT = ROOT / "dataset_filtered/visual_quality_reaudit_sol.json"
ADULT_META = ROOT / "dataset_filtered/combined/metadata.csv"
PED_AUDIT = ROOT / "dataset_under18/primary_audit_draft.json"
PED_META = ROOT / "dataset_under18/combined/metadata.csv"
OUT_CSV = ROOT / "dataset_full/flagged_images_ai_and_student_qc_age4plus.csv"
OUT_MD = ROOT / "dataset_full/flagged_images_ai_and_student_qc_age4plus.md"
OUT_SUMMARY = ROOT / "dataset_full/flagged_images_ai_and_student_qc_age4plus_summary.json"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
STATUS_RANK = {"PENDING_VISUAL_AUDIT": -1, "PASS": 0, "FLAG_REVIEW": 1, "LIKELY_EXCLUDE": 2}


def filename(record: dict[str, str]) -> str:
    return Path(record["file_name"]).name


def column_index(reference: str) -> int:
    value = 0
    for character in "".join(c for c in reference if c.isalpha()):
        value = value * 26 + ord(character) - 64
    return value - 1


def read_annotation_rows() -> list[dict[str, str]]:
    with ZipFile(ANNOTATIONS) as archive:
        strings = [
            "".join(node.text or "" for node in item.iterfind(".//x:t", NS))
            for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("x:si", NS)
        ]
        worksheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = []
    for xml_row in worksheet.findall(".//x:sheetData/x:row", NS):
        values: dict[int, str] = {}
        for cell in xml_row.findall("x:c", NS):
            raw = cell.find("x:v", NS)
            value = "" if raw is None else (raw.text or "")
            if cell.attrib.get("t") == "s" and value:
                value = strings[int(value)]
            values[column_index(cell.attrib["r"])] = value.strip()
        if values.get(1) and values[1].casefold() != "kode foto":
            rows.append({
                "photo_code": values.get(1, ""),
                "tooth_element": values.get(2, ""),
                "annotation_text": values.get(3, ""),
            })
    return rows


def possible_source_ids(photo_code: str) -> list[str]:
    candidates = []
    image_match = re.search(r"(IMG[_ -]?\d+)", photo_code, flags=re.I)
    if image_match:
        candidates.append(re.sub(r"[_ -]", "_", image_match.group(1)).upper())
    iium_match = re.search(r"((?:_?anon_p@|anon5feb)\s*\(\d+\))", photo_code, flags=re.I)
    if iium_match:
        candidates.append(re.sub(r"\s+", " ", iium_match.group(1)).casefold())
    return candidates


def student_category(text: str) -> str | None:
    normalized = text.casefold()
    if "sefalometri" in normalized:
        return "POTENTIAL_NON_OPG"
    if any(term in normalized for term in ("tidak dapat diinterpretasi", "kontras", "ketajaman buruk", "detail buruk")):
        return "POTENTIAL_TECHNICAL_QUALITY"
    if "bracket" in normalized:
        return "ORTHODONTIC_APPLIANCE"
    if "supernumer" in normalized:
        return "SEVERE_TOOTH_DISPLACEMENT_OR_UNUSUAL_DENTITION"
    return None


def read_audits(path: Path) -> dict[str, dict]:
    return {item["filename"]: item for item in json.loads(path.read_text(encoding="utf-8"))}


def audit_by_hash(metadata_path: Path, audit: dict[str, dict]) -> dict[str, dict]:
    result = {}
    for row in csv.DictReader(metadata_path.open(encoding="utf-8-sig", newline="")):
        if row.get("sha256") and filename(row) in audit:
            result[row["sha256"]] = audit[filename(row)]
    return result


def ai_qc_before_student_supervision(full_rows: list[dict[str, str]]) -> dict[str, dict]:
    adult = read_audits(ADULT_AUDIT)
    adult.update(read_audits(ADULT_REAUDIT))
    pediatric = read_audits(PED_AUDIT)
    adult_hash = audit_by_hash(ADULT_META, adult)
    pediatric_hash = audit_by_hash(PED_META, pediatric)
    decision = {}
    for row in full_rows:
        age = float(row["age_years"])
        audit = (pediatric if age < 18 else adult).get(filename(row))
        if audit is None:
            audit = (pediatric_hash if age < 18 else adult_hash).get(row.get("sha256", ""))
        if audit:
            decision[row["sample_id"]] = {
                "status": audit["status"],
                "flags": ";".join(audit.get("flags", [])),
                "severity": audit.get("severity") or "",
                "reason": audit.get("visual_evidence") or "",
                "action": audit.get("recommended_action") or "",
                "notes": audit.get("notes") or "",
            }
        else:
            decision[row["sample_id"]] = {"status": "PENDING_VISUAL_AUDIT", "flags": "", "severity": "", "reason": "", "action": "", "notes": ""}

    # Harmonise exact duplicate content with the most conservative completed AI
    # decision, matching the logic used in the full QC registry.
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in full_rows:
        grouped[row["sha256"]].append(row["sample_id"])
    for sample_ids in grouped.values():
        winner_id = max(sample_ids, key=lambda sample_id: STATUS_RANK[decision[sample_id]["status"]])
        winner = decision[winner_id]
        for sample_id in sample_ids:
            decision[sample_id] = dict(winner)
    return decision


def main() -> None:
    full = [
        row for row in csv.DictReader(FULL_META.open(encoding="utf-8-sig", newline=""))
        if float(row["age_years"]) >= 4.0
    ]
    full_by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in full:
        full_by_hash[row["sha256"]].append(row)
    current_qc = {row["filename"]: row for row in csv.DictReader(CURRENT_QC.open(encoding="utf-8", newline=""))}
    ai = ai_qc_before_student_supervision(full)

    # Source original ID -> content hash.  This reads no patient metadata.
    source_hash: dict[str, str] = {}
    with ZipFile(SOURCE_ZIP) as archive:
        for member in archive.namelist():
            if not member.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            digest = hashlib.sha256(archive.read(member)).hexdigest()
            stem = Path(member).stem
            source_hash[stem.casefold()] = digest
            if stem.upper().startswith("IMG_"):
                source_hash[stem.upper()] = digest

    student: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"categories": set(), "evidence": set(), "elements": set()})
    for annotation in read_annotation_rows():
        category = student_category(annotation["annotation_text"])
        if category is None:
            continue
        digests = {source_hash[candidate] for candidate in possible_source_ids(annotation["photo_code"]) if candidate in source_hash}
        for digest in digests:
            for row in full_by_hash.get(digest, []):
                entry = student[row["sample_id"]]
                entry["categories"].add(category)
                if annotation["annotation_text"]:
                    entry["evidence"].add(annotation["annotation_text"])
                if annotation["tooth_element"]:
                    entry["elements"].add(annotation["tooth_element"])

    records = {row["sample_id"]: row for row in full}
    ai_flagged = {sample_id for sample_id, decision in ai.items() if decision["status"] in {"FLAG_REVIEW", "LIKELY_EXCLUDE"}}
    union = sorted(set(student) | ai_flagged, key=lambda sample_id: records[sample_id]["file_name"])
    output = []
    for sample_id in union:
        row = records[sample_id]
        student_info = student.get(sample_id)
        ai_info = ai[sample_id]
        has_ai = sample_id in ai_flagged
        if student_info and has_ai:
            comparison = "OVERLAP_MAHASISWA_DAN_AI"
        elif student_info:
            comparison = "MAHASISWA_SAJA"
        else:
            comparison = "AI_SAJA"

        current = current_qc[filename(row)]
        if has_ai:
            final_status = ai_info["status"]
            final_flags = ai_info["flags"]
            final_reason = ai_info["reason"]
            final_action = ai_info["action"]
        else:
            final_status = "FLAG_REVIEW"
            final_flags = ";".join(sorted(student_info["categories"]))
            final_reason = "Student supervision note: " + " | ".join(sorted(student_info["evidence"]))
            final_action = "HUMAN_REVIEW"

        if student_info and has_ai:
            evidence = " | ".join(sorted(student_info["evidence"]))
            final_reason = (final_reason + " | Student supervision note: " + evidence).strip(" |")
            final_flags = ";".join(sorted(set(filter(None, final_flags.split(";"))) | student_info["categories"]))

        output.append({
            "sample_id": sample_id,
            "filename": filename(row),
            "source": row["source"],
            "reported_age_years": row["age_years"],
            "comparison": comparison,
            "student_flag_categories": ";".join(sorted(student_info["categories"])) if student_info else "",
            "student_annotation_evidence": " | ".join(sorted(student_info["evidence"])) if student_info else "",
            "student_tooth_elements": " | ".join(sorted(student_info["elements"])) if student_info else "",
            "ai_status_before_student_supervision": ai_info["status"],
            "ai_flags_before_student_supervision": ai_info["flags"],
            "ai_severity_before_student_supervision": ai_info["severity"],
            "ai_reason_before_student_supervision": ai_info["reason"],
            "ai_recommended_action_before_student_supervision": ai_info["action"],
            "final_recommended_status": final_status,
            "combined_flags": final_flags,
            "combined_reason": final_reason,
            "recommended_action": final_action,
            "current_registry_status": current["qc_status"],
            "current_registry_flags": current["flags"],
        })

    fields = list(output[0])
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    comparison_counts = Counter(row["comparison"] for row in output)
    student_category_counts = Counter(category for item in student.values() for category in item["categories"])
    ai_status_counts = Counter(ai[sample_id]["status"] for sample_id in ai_flagged)
    summary = {
        "scope": "All dataset_full records with reported age >= 4.0 years.",
        "total_images_in_scope": len(full),
        "student_review_candidates": len(student),
        "independent_ai_flagged_or_likely_exclude": len(ai_flagged),
        "combined_unique_review_queue": len(output),
        "comparison_counts": dict(comparison_counts),
        "student_category_counts": dict(student_category_counts),
        "ai_status_counts": dict(ai_status_counts),
        "rule": "Student notes create FLAG_REVIEW candidates only; they never create automatic exclusions.",
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Combined Student-Supervision and AI QC Review Queue (Age >=4)",
        "",
        "## Scope",
        "",
        f"This queue covers {len(full):,} de-identified dataset records with reported age at least 4.0 years.",
        "Original images and source metadata were not modified.",
        "",
        "## Why an image appears in this queue",
        "",
        "An image is listed if it was flagged by the independent AI visual-QC audit, by a student annotation that could be relevant to the QC protocol, or by both.",
        "Student observations of ordinary dental findings are deliberately excluded from this queue because they are not dataset-quality exclusion criteria.",
        "",
        "## Counts",
        "",
        f"- Student-supervision candidates: {len(student):,}",
        f"- Independent AI non-PASS records: {len(ai_flagged):,}",
        f"- Overlap between student supervision and AI: {comparison_counts['OVERLAP_MAHASISWA_DAN_AI']:,}",
        f"- Student-only candidates: {comparison_counts['MAHASISWA_SAJA']:,}",
        f"- AI-only candidates: {comparison_counts['AI_SAJA']:,}",
        f"- Unique combined queue: {len(output):,}",
        "",
        "## Student-note categories",
        "",
    ]
    for category, count in sorted(student_category_counts.items()):
        lines.append(f"- `{category}`: {count:,} images")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "`LIKELY_EXCLUDE` is retained only when the independent visual-QC audit already found a clear restricted exclusion condition. A student note alone produces `FLAG_REVIEW` and requires human confirmation. The per-image explanation is in `combined_reason`, while the independent AI rationale is retained in `ai_reason_before_student_supervision`.",
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
