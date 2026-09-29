"""Preselect Grad-CAM examples from the frozen test partitions, sight unseen."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/project/assets/adult_split_20260929"
EXPECTED_SPLIT_SHA256 = "a18862b353691d9353cda5e1f47117076045fba4e5937b783a7889362c5825f0"
FIELDS = ("source", "label", "sample_id", "image_sha256", "selection_sha256")


def main() -> None:
    content = (FOLDER / "split_manifest.csv").read_bytes()
    if hashlib.sha256(content).hexdigest() != EXPECTED_SPLIT_SHA256:
        raise ValueError("Split changed; refuse to select examples")
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(content.decode())):
        if row["split"] == "test":
            strata[(row["source"], row["label"])].append(row)
    if set(strata) != {(s, label) for s in ("fkg_ub", "iium")
                       for label in ("female", "male")}:
        raise ValueError("All four source/label test strata are required")
    selected = []
    for source, label in sorted(strata):
        rows = sorted(strata[(source, label)], key=lambda row: (
            hashlib.sha256(f'{source}|{row["sample_id"]}'.encode()).hexdigest(),
            row["sample_id"]))[:2]
        if len(rows) != 2:
            raise ValueError(f"Not enough test images for {source}/{label}")
        for row in rows:
            selected.append({"source": source, "label": label,
                             "sample_id": row["sample_id"],
                             "image_sha256": row["sha256"],
                             "selection_sha256": hashlib.sha256(
                                 f'{source}|{row["sample_id"]}'.encode()).hexdigest()})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(selected)
    destination = FOLDER / "gradcam_examples.csv"
    generated = buffer.getvalue().encode()
    if destination.exists() and destination.read_bytes() != generated:
        raise FileExistsError(f"Refusing to overwrite locked examples: {destination}")
    if not destination.exists():
        destination.write_bytes(generated)
    print(f"Frozen {len(selected)} unseen test examples; SHA-256 "
          f"{hashlib.sha256(generated).hexdigest()}")


if __name__ == "__main__":
    main()
