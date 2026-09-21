#!/usr/bin/env python3
"""Link FKG teaching annotations to the de-identified full QC registry.

This is an internal audit utility.  It never touches source radiographs.  The
linkage contains original IMG identifiers and is therefore written only under
``dataset_full/private_cleaning_audit``; it must not be published with a
public dataset release.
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
XLSX = ROOT / "dataset_full/catatan anotator.xlsx"
RAW_FKG_IMAGES = ROOT / "dataset/fkg_ub/images"
FULL_FKG_METADATA = ROOT / "dataset_full/fkg_ub/metadata.csv"
QC_REGISTRY = ROOT / "dataset_full/quality_control_registry_age4plus.csv"
OUTDIR = ROOT / "dataset_full/private_cleaning_audit"
NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def column_index(cell_reference: str) -> int:
    value = 0
    for letter in "".join(char for char in cell_reference if char.isalpha()):
        value = value * 26 + ord(letter) - 64
    return value - 1


def read_annotations(path: Path) -> list[dict[str, str]]:
    """Read the sole worksheet with only the Python standard library."""
    with ZipFile(path) as archive:
        strings_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        shared_strings = [
            "".join(node.text or "" for node in item.iterfind(".//x:t", NS))
            for item in strings_root.findall("x:si", NS)
        ]
        worksheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    annotations: list[dict[str, str]] = []
    for row in worksheet.findall(".//x:sheetData/x:row", NS):
        values: dict[int, str] = {}
        for cell in row.findall("x:c", NS):
            raw_value = cell.find("x:v", NS)
            value = "" if raw_value is None else (raw_value.text or "")
            if cell.attrib.get("t") == "s" and value:
                value = shared_strings[int(value)]
            elif cell.attrib.get("t") == "inlineStr":
                value = "".join(node.text or "" for node in cell.iterfind(".//x:t", NS))
            values[column_index(cell.attrib["r"])] = value.strip()

        # The first worksheet row is the header.  Blank separator rows and
        # section-title rows have no photo code and are deliberately ignored.
        photo_code = values.get(1, "")
        if photo_code and photo_code.lower() != "kode foto":
            annotations.append(
                {
                    "annotator": values.get(0, ""),
                    "annotator_photo_code": photo_code,
                    "tooth_element": values.get(2, ""),
                    "annotation_text": values.get(3, ""),
                }
            )
    return annotations


def normalise_img_code(value: str) -> str | None:
    match = re.search(r"(?<![a-z0-9])IMG[_ -]?(\d+)(?!\d)", value, flags=re.I)
    if not match:
        return None
    return f"IMG_{int(match.group(1))}.jpg"


def qc_relevance(annotation_text: str) -> str:
    text = annotation_text.casefold()
    if "sefalometri" in text:
        return "POTENTIAL_NON_OPG"
    if any(term in text for term in ("tidak dapat diinterpretasi", "kontras", "ketajaman buruk", "detail buruk")):
        return "POTENTIAL_TECHNICAL_QUALITY"
    if "bracket" in text:
        return "POTENTIAL_ORTHODONTIC_APPLIANCE"
    if "supernumer" in text:
        return "POTENTIAL_UNUSUAL_DENTITION"
    if "gambar sama dengan" in text:
        return "POTENTIAL_DUPLICATE_RECORD"
    return "PROTOCOL_NON_QC_DENTAL_FINDING"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    raw_by_hash = {sha256(path): path.name for path in RAW_FKG_IMAGES.iterdir() if path.is_file()}
    full_rows = list(csv.DictReader(FULL_FKG_METADATA.open(encoding="utf-8", newline="")))
    full_by_original = {
        raw_by_hash[row["sha256"]]: row
        for row in full_rows
        if row["sha256"] in raw_by_hash
    }
    qc_by_filename = {
        row["filename"]: row
        for row in csv.DictReader(QC_REGISTRY.open(encoding="utf-8", newline=""))
        if row["source"] == "fkg_ub"
    }

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    unmapped: list[dict[str, str]] = []
    for annotation in read_annotations(XLSX):
        original_name = normalise_img_code(annotation["annotator_photo_code"])
        if original_name and original_name in full_by_original:
            grouped[original_name].append(annotation)
        else:
            unmapped.append(annotation)

    linkage_rows: list[dict[str, str]] = []
    candidate_rows: list[dict[str, str]] = []
    for original_name, annotations in sorted(grouped.items()):
        full_row = full_by_original[original_name]
        dataset_filename = Path(full_row["file_name"]).name
        qc = qc_by_filename.get(dataset_filename, {})
        relevance = sorted({qc_relevance(item["annotation_text"]) for item in annotations})
        row = {
            "sample_id": full_row["sample_id"],
            "dataset_filename": dataset_filename,
            "original_fkg_filename_PRIVATE": original_name,
            "reported_age_years": full_row["age_years"],
            "annotation_record_count": str(len(annotations)),
            "annotators": " | ".join(sorted({item["annotator"] for item in annotations if item["annotator"]})),
            "tooth_elements": " | ".join(sorted({item["tooth_element"] for item in annotations if item["tooth_element"]})),
            "annotator_findings": " | ".join(sorted({item["annotation_text"] for item in annotations if item["annotation_text"]})),
            "qc_relevance": ";".join(relevance),
            "current_qc_status": qc.get("qc_status", "NOT_IN_AGE4PLUS_REGISTRY"),
            "current_qc_flags": qc.get("flags", ""),
            "current_qc_reason": qc.get("flag_reason_specific", ""),
            "current_qc_audit_state": qc.get("audit_state", ""),
        }
        linkage_rows.append(row)
        if any(item != "PROTOCOL_NON_QC_DENTAL_FINDING" for item in relevance):
            candidate_rows.append(row)

    linkage_fields = list(linkage_rows[0]) if linkage_rows else []
    with (OUTDIR / "annotator_supervision_linkage_PRIVATE.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=linkage_fields)
        writer.writeheader()
        writer.writerows(linkage_rows)
    with (OUTDIR / "annotator_supervision_qc_candidates_PRIVATE.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=linkage_fields)
        writer.writeheader()
        writer.writerows(candidate_rows)

    summary = {
        "purpose": "Internal linkage of teaching annotations to de-identified FKG QC records; not for public release.",
        "workbook_annotation_rows_with_photo_code": sum(len(items) for items in grouped.values()) + len(unmapped),
        "mapped_annotation_rows": sum(len(items) for items in grouped.values()),
        "mapped_unique_fkg_images": len(grouped),
        "unmapped_annotation_rows": len(unmapped),
        "unmapped_reason": "No exact hash-linked original IMG file in the current full FKG set, or annotation photo code was not IMG-formatted.",
        "candidate_images_for_targeted_visual_reaudit": len(candidate_rows),
        "candidate_relevance_counts": Counter(
            value for row in candidate_rows for value in row["qc_relevance"].split(";")
        ),
        "protocol_note": "Dental findings such as caries, ordinary restorations, missing teeth, rotation, and root remnants are preserved and are not automatic QC exclusions.",
    }
    (OUTDIR / "annotator_supervision_linkage_summary_PRIVATE.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=dict))


if __name__ == "__main__":
    main()
