#!/usr/bin/env python3
"""Initialize a traceable, non-decisional visual-QC worklist."""

import csv
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "dataset_under18"
    metadata_path = root / "combined" / "metadata.csv"
    with metadata_path.open(newline="", encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))

    fields = [
        "filename", "sample_id", "source", "age_years", "label",
        "primary_review_state", "secondary_review_state", "human_adjudication_state",
    ]
    with (root / "audit_worklist.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in metadata:
            writer.writerow({
                "filename": Path(row["file_name"]).name,
                "sample_id": row["sample_id"],
                "source": row["source"],
                "age_years": row["age_years"],
                "label": row["label"],
                "primary_review_state": "PENDING",
                "secondary_review_state": "NOT_APPLICABLE",
                "human_adjudication_state": "PENDING_IF_FLAGGED",
            })
    print(f"Initialized {len(metadata)} QC worklist rows.")


if __name__ == "__main__":
    main()
