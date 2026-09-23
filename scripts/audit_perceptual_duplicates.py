#!/usr/bin/env python3
"""Audit exact and candidate near duplicates in a frozen full dataset.

Perceptual hashes shortlist candidates; they are not proof of identical patients.
The output CSV is an audit artifact, not an exclusion instruction.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
VERSION = "v1.0.0-20260923"
DATA = ROOT / "dataset_frozen" / "releases" / VERSION / "full_age4plus"
OUT = ROOT / "dataset_frozen" / "audits" / VERSION


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = read_rows(DATA / "combined" / "metadata.csv")
    hashes: list[tuple[int, int, int]] = []
    thumbs: list[np.ndarray] = []
    for row in rows:
        with Image.open(DATA / "combined" / row["file_name"]) as im:
            hashes.append((
                int(str(imagehash.phash(im, hash_size=8)), 16),
                int(str(imagehash.dhash(im, hash_size=8)), 16),
                int(str(imagehash.phash(im, hash_size=16)), 16),
            ))
            thumbs.append(np.asarray(
                im.convert("L").resize((128, 80), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ).reshape(-1))
    print(f"Decoded {len(rows)} images", flush=True)

    candidates: list[dict[str, object]] = []
    for i, left in enumerate(rows):
        for j in range(i + 1, len(rows)):
            p8 = (hashes[i][0] ^ hashes[j][0]).bit_count()
            if p8 > 8:
                continue
            d8 = (hashes[i][1] ^ hashes[j][1]).bit_count()
            if p8 > 5 and d8 > 6:
                continue
            right = rows[j]
            a, b = thumbs[i], thumbs[j]
            a0, b0 = a - a.mean(), b - b.mean()
            denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
            corr = float(np.dot(a0, b0) / denom) if denom else 0.0
            candidates.append({
                "left_id": left["sample_id"],
                "right_id": right["sample_id"],
                "left_source": left["source"],
                "right_source": right["source"],
                "left_label": left["label"],
                "right_label": right["label"],
                "left_age_years": left["age_years"],
                "right_age_years": right["age_years"],
                "left_sha256": left["sha256"],
                "right_sha256": right["sha256"],
                "exact_sha256": left["sha256"] == right["sha256"],
                "phash8_distance": p8,
                "dhash8_distance": d8,
                "phash16_distance": (hashes[i][2] ^ hashes[j][2]).bit_count(),
                "thumbnail_correlation": round(corr, 6),
            })

    candidates.sort(key=lambda item: (
        not item["exact_sha256"],
        -item["thumbnail_correlation"],
        item["phash8_distance"],
        item["left_id"],
        item["right_id"],
    ))
    path = OUT / "perceptual_duplicate_candidates.csv"
    write_rows(path, candidates, list(candidates[0]))
    nonexact = [r for r in candidates if not r["exact_sha256"]]
    summary = {
        "source_version": VERSION,
        "images": len(rows),
        "candidate_pairs": len(candidates),
        "nonexact_candidate_pairs": len(nonexact),
        "nonexact_by_corr": dict(Counter(
            ">=0.995" if r["thumbnail_correlation"] >= 0.995 else
            ">=0.99" if r["thumbnail_correlation"] >= 0.99 else
            ">=0.98" if r["thumbnail_correlation"] >= 0.98 else
            "<0.98" for r in nonexact
        )),
        "candidate_rule": "pHash8 <= 5 OR (pHash8 <= 8 AND dHash8 <= 6)",
        "note": "Candidates require visual or other independent verification.",
    }
    (OUT / "perceptual_duplicate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"CSV: {path}", flush=True)


if __name__ == "__main__":
    main()
