#!/usr/bin/env python3
"""Prepare the UB, IIUM, and combined image datasets for Hugging Face."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


ROOT = Path("/home/ubuntu/skripsi/dataset")
ARCHIVE = ROOT / "training-20260820T133222Z-1-001.zip"
SOURCE_CSV = ROOT / "dataset_combined.csv"
OUTPUTS = {
    "fkg_ub": ROOT / "fkg_ub",
    "iium": ROOT / "iium",
    "combined": ROOT / "combined",
}


def source_for(filename: str) -> str:
    lower = filename.lower()
    if filename.startswith("IMG"):
        return "fkg_ub"
    # The archive contains both *_anon* and anon5feb* names.
    if "_anon" in lower or "anonfeb" in lower or "anon5feb" in lower:
        return "iium"
    raise ValueError(f"Unclassified image filename: {filename}")


def normalized_label(source: str, original: str) -> str:
    mapping = {
        "fkg_ub": {"L": "male", "P": "female"},
        "iium": {"M": "male", "F": "female"},
    }
    try:
        return mapping[source][original]
    except KeyError as exc:
        raise ValueError(f"Unexpected label {original!r} for {source}") from exc


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read JPEG width/height without Pillow."""
    index = 2
    sof = (
        set(range(0xC0, 0xC4))
        | set(range(0xC5, 0xC8))
        | set(range(0xC9, 0xCC))
        | set(range(0xCD, 0xD0))
    )
    while index + 9 < len(data):
        while index < len(data) and data[index] != 0xFF:
            index += 1
        if index >= len(data):
            break
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in {0xD8, 0xD9}:
            continue
        if index + 2 > len(data):
            break
        segment_length = int.from_bytes(data[index:index + 2], "big")
        if marker in sof and index + 7 <= len(data):
            height = int.from_bytes(data[index + 3:index + 5], "big")
            width = int.from_bytes(data[index + 5:index + 7], "big")
            return width, height
        index += segment_length
    raise ValueError("Could not read JPEG dimensions")


def read_source_rows() -> dict[str, dict[str, str]]:
    with SOURCE_CSV.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    expected = {
        "ID",
        "Tanggal_Lahir",
        "Tanggal_Foto",
        "Usia_Kronologis",
        "Jenis_Kelamin",
    }
    if not rows or set(rows[0]) != expected:
        raise ValueError(f"Unexpected source CSV columns: {list(rows[0]) if rows else []}")
    result = {}
    for row in rows:
        image_id = row["ID"].strip()
        if not image_id or image_id in result:
            raise ValueError(f"Missing or duplicate source ID: {image_id!r}")
        result[image_id] = row
    return result


def write_readme(path: Path, name: str, rows: list[dict[str, str]]) -> None:
    labels = Counter(row["label"] for row in rows)
    sources = Counter(row["source"] for row in rows)
    ages = [float(row["age_years"]) for row in rows]
    label_lines = "\n".join(f"- '{key}': {value}" for key, value in sorted(labels.items()))
    source_lines = "\n".join(f"- '{key}': {value}" for key, value in sorted(sources.items()))
    title = {
        "fkg_ub": "FKG UB Panoramic Dental Radiographs",
        "iium": "IIUM Panoramic Dental Radiographs",
        "combined": "Combined UB-IIUM Panoramic Dental Radiographs",
    }[name]
    text = f"""---
pretty_name: {title}
task_categories:
- image-classification
tags:
- medical-imaging
- dental-radiograph
- panoramic-radiograph
---

# {title}

This folder is a self-contained image dataset prepared for private
Hugging Face upload.

## Contents

- 'images/': JPEG panoramic dental radiographs.
- 'metadata.csv': one row per image; 'file_name' points to the image and
  'label' is the normalized classification label.

## Summary

- Number of images: **{len(rows)}**
- Age range in source metadata: **{min(ages):g}-{max(ages):g} years**
- Labels:
{label_lines}
- Sources:
{source_lines}

## Metadata columns

- 'file_name': relative image path.
- 'source_id': source image identifier, equal to the filename stem.
- 'label': normalized 'male' or 'female'.
- 'label_original': original source label.
- 'source': 'fkg_ub' or 'iium'.
- 'age_years': chronological age supplied in the source CSV.
- 'width', 'height': JPEG dimensions in pixels.
- 'file_size_bytes': image file size.

Birth dates and photo dates from the source CSV are intentionally omitted.
Before sharing the images, confirm de-identification, institutional
permission, ethics approval, and applicable data-use terms.

Research use only. This dataset is not a clinical diagnostic tool or an
operational forensic identification system.
"""
    (path / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    source_rows = read_source_rows()
    existing = [str(path) for path in OUTPUTS.values() if path.exists()]
    if existing:
        raise SystemExit("Refusing to overwrite existing output directories: " + ", ".join(existing))

    records: dict[str, list[dict[str, str]]] = {key: [] for key in OUTPUTS}
    with ZipFile(ARCHIVE) as archive:
        entries = {
            Path(name).name: name
            for name in archive.namelist()
            if not name.endswith("/") and name.lower().endswith(".jpg")
        }
        if len(entries) != len(source_rows):
            raise ValueError(f"Archive image count {len(entries)} != CSV rows {len(source_rows)}")

        for image_id in sorted(source_rows):
            row = source_rows[image_id]
            filename = image_id + ".jpg"
            if filename not in entries:
                raise ValueError(f"CSV ID has no archive image: {filename}")
            source = source_for(filename)
            original_label = row["Jenis_Kelamin"].strip()
            image_data = archive.read(entries[filename])
            width, height = jpeg_dimensions(image_data)
            record = {
                "file_name": f"images/{filename}",
                "source_id": image_id,
                "label": normalized_label(source, original_label),
                "label_original": original_label,
                "source": source,
                "age_years": row["Usia_Kronologis"].strip(),
                "width": str(width),
                "height": str(height),
                "file_size_bytes": str(len(image_data)),
            }
            records[source].append(record)
            records["combined"].append(record)
            for output_name in (source, "combined"):
                image_dir = OUTPUTS[output_name] / "images"
                image_dir.mkdir(parents=True, exist_ok=True)
                (image_dir / filename).write_bytes(image_data)

    expected_counts = {"fkg_ub": 319, "iium": 1421, "combined": 1740}
    fields = [
        "file_name",
        "source_id",
        "label",
        "label_original",
        "source",
        "age_years",
        "width",
        "height",
        "file_size_bytes",
    ]
    for output_name, output in OUTPUTS.items():
        rows = records[output_name]
        if len(rows) != expected_counts[output_name]:
            raise ValueError(f"Unexpected {output_name} count: {len(rows)}")
        output.mkdir(parents=True, exist_ok=True)
        with (output / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        write_readme(output, output_name, rows)

    (ROOT / "README.md").write_text(
        """# Prepared UB-IIUM Dataset Collection

This parent contains three self-contained dataset variants prepared for
private Hugging Face upload:

- 'fkg_ub/': FKG UB images ('IMG*').
- 'iium/': IIUM images ('*_anon*', 'anonfeb*', and the observed 'anon5feb*').
- 'combined/': physical copies of all images from both cohorts.

Each child folder contains 'images/', 'metadata.csv', and a dataset card.
The original ZIP and source CSV are retained locally and are excluded from
the prepared upload selection. Birth dates and photo dates are omitted from
the metadata export.
""",
        encoding="utf-8",
    )
    print("Prepared:")
    for name, rows in records.items():
        print(f"  {name}: {len(rows)} images; labels={dict(Counter(row['label'] for row in rows))}")


if __name__ == "__main__":
    main()
