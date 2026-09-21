#!/usr/bin/env python3
"""Create a traceable 4.0-to-under-18 panoramic radiograph dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import struct
from collections import Counter
from datetime import date
from pathlib import Path

MIN_AGE = 4.0
MAX_AGE_EXCLUSIVE = 18.0
METADATA_FIELDS = [
    "sample_id",
    "file_name",
    "label",
    "source",
    "age_years",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jpeg_dimensions(path: Path) -> tuple[int, int]:
    """Read JPEG dimensions without a third-party imaging dependency."""
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise ValueError(f"Not a JPEG file: {path}")
        while True:
            marker_prefix = handle.read(1)
            while marker_prefix == b"\xff":
                marker_prefix = handle.read(1)
            if not marker_prefix:
                break
            marker = marker_prefix[0]
            if marker in {0x01, 0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
                continue
            segment_length_raw = handle.read(2)
            if len(segment_length_raw) != 2:
                break
            segment_length = struct.unpack(">H", segment_length_raw)[0]
            if marker in {
                0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
            }:
                payload = handle.read(5)
                if len(payload) != 5:
                    break
                height, width = struct.unpack(">HH", payload[1:5])
                return width, height
            handle.seek(segment_length - 2, 1)
    raise ValueError(f"Could not read JPEG dimensions: {path}")


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def selected_rows(source_root: Path, source: str) -> list[dict[str, str]]:
    rows = read_metadata(source_root / source / "metadata.csv")
    return [
        row
        for row in rows
        if MIN_AGE <= float(row["age_years"]) < MAX_AGE_EXCLUSIVE
    ]


def materialize_subset(
    source_root: Path,
    destination: Path,
    rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    images_dir = destination / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, str]] = []

    for row in rows:
        filename = Path(row["file_name"]).name
        source_image = source_root / row["source"] / "images" / filename
        destination_image = images_dir / filename
        if not source_image.is_file():
            raise FileNotFoundError(source_image)
        if not destination_image.exists():
            shutil.copy2(source_image, destination_image)

        actual_hash = sha256(destination_image)
        if actual_hash != row["sha256"]:
            raise ValueError(f"Hash mismatch for {filename}")
        width, height = jpeg_dimensions(destination_image)

        output_rows.append(
            {
                "sample_id": row["sample_id"],
                "file_name": f"images/{filename}",
                "label": row["label"],
                "source": row["source"],
                "age_years": f"{float(row['age_years']):.1f}",
                "width": str(width),
                "height": str(height),
                "file_size_bytes": str(destination_image.stat().st_size),
                "sha256": actual_hash,
            }
        )

    output_rows.sort(key=lambda value: value["sample_id"])
    with (destination / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)
    with (destination / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "label"])
        writer.writeheader()
        writer.writerows(
            {"file_name": value["file_name"], "label": value["label"]}
            for value in output_rows
        )
    return output_rows


def summary(rows: list[dict[str, str]]) -> dict[str, object]:
    ages = [float(row["age_years"]) for row in rows]
    return {
        "selection_rule": "4.0 <= age_years < 18.0",
        "sample_count": len(rows),
        "age_years_min": min(ages),
        "age_years_max": max(ages),
        "by_source": dict(sorted(Counter(row["source"] for row in rows).items())),
        "by_label": dict(sorted(Counter(row["label"] for row in rows).items())),
        "by_source_and_label": {
            f"{source}:{label}": count
            for (source, label), count in sorted(
                Counter((row["source"], row["label"]) for row in rows).items()
            )
        },
        "by_integer_age": {
            str(age): count
            for age, count in sorted(Counter(int(float(row["age_years"])) for row in rows).items())
        },
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=project_root / "dataset_full")
    parser.add_argument("--output", type=Path, default=project_root / "dataset_under18")
    arguments = parser.parse_args()
    source_root = arguments.source.resolve()
    output = arguments.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    by_source = {
        source: selected_rows(source_root, source) for source in ("fkg_ub", "iium")
    }
    output.mkdir(parents=True)
    subset_rows = {
        source: materialize_subset(source_root, output / source, rows)
        for source, rows in by_source.items()
    }
    combined_rows = materialize_subset(
        source_root,
        output / "combined",
        subset_rows["fkg_ub"] + subset_rows["iium"],
    )

    summaries = {}
    for subset, rows in {**subset_rows, "combined": combined_rows}.items():
        summaries[subset] = summary(rows)
        write_json(output / subset / "dataset_summary.json", summaries[subset])
    write_json(output / "dataset_summary.json", summaries["combined"])

    (output / "DATASET_CARD.md").write_text(
        "# Dental Panoramic Radiographs, Ages 4.0 to <18.0\n\n"
        "This dataset is separated from the adult (>=18.0 years) thesis dataset. "
        "It contains panoramic radiographs selected with `4.0 <= age_years < 18.0`. "
        "It is pending visual quality-control and human adjudication; no image has been "
        "automatically excluded.\n\n"
        f"Created: {date.today().isoformat()}\n\n"
        "## Subsets\n\n"
        "- `fkg_ub`: FKG UB source images.\n"
        "- `iium`: IIUM source images.\n"
        "- `combined`: union of both sources for training-ready workflows after QC.\n\n"
        "## Planned quality control\n\n"
        "Mixed dentition, primary teeth, incomplete root development, and ordinary eruption "
        "variation are retained as expected pediatric characteristics. Technical failure, major "
        "obstruction, severe acquisition errors, and active orthodontic appliances are reviewed "
        "under a pediatric-specific protocol.\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries["combined"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
