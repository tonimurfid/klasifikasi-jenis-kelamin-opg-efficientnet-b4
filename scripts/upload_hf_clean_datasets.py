#!/usr/bin/env python3
"""Upload the three validated clean variants to private Hugging Face repos.

Authentication is deliberately read only from the Hugging Face credential
cache/environment. Never place a token in this file or pass one on the command
line.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from huggingface_hub import HfApi, get_token


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "dataset_cleaned"
RECEIPT = PROJECT_ROOT / "dataset" / "private_cleaning_audit" / "hf_upload_receipt.json"

REPOSITORIES = {
    "fkg_ub": "fkg-ub-adult-panoramic-clean",
    "iium": "iium-adult-panoramic-clean",
    "combined": "fkg-ub-iium-adult-panoramic-clean",
}

EXPECTED_COUNTS = {
    "fkg_ub": 319,
    "iium": 1294,
    "combined": 1613,
}

ALLOWED_ROOT_FILES = {"README.md", "metadata.csv", "cleaning_summary.json"}
SAFE_METADATA_FIELDS = {
    "file_name",
    "sample_id",
    "label",
    "source",
    "subject_group_id",
    "age_years",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--namespace",
        help="Hugging Face user/organization namespace (defaults to authenticated user)",
    )
    return parser.parse_args()


def validate_local_variant(variant: str) -> set[str]:
    root = DATA_ROOT / variant
    if not root.is_dir():
        raise SystemExit(f"Missing local dataset variant: {root}")

    all_paths = [path for path in root.rglob("*") if path.is_file()]
    if any(path.is_symlink() for path in all_paths):
        raise SystemExit(f"Symlinks are not upload-safe: {root}")
    unexpected_root = {
        path.name for path in root.iterdir() if path.is_file()
    } - ALLOWED_ROOT_FILES
    if unexpected_root:
        raise SystemExit(f"Unexpected root files in {variant}: {sorted(unexpected_root)}")

    with (root / "metadata.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != SAFE_METADATA_FIELDS:
        raise SystemExit(f"Unsafe metadata schema in {variant}")
    if len(rows) != EXPECTED_COUNTS[variant]:
        raise SystemExit(
            f"Unexpected metadata count in {variant}: {len(rows)} "
            f"!= {EXPECTED_COUNTS[variant]}"
        )

    expected_files = set(ALLOWED_ROOT_FILES)
    seen_samples: set[str] = set()
    for row in rows:
        sample_id = row["sample_id"]
        if not re.fullmatch(r"(?:fkg_ub|iium)_\d{6}", sample_id):
            raise SystemExit(f"Unsafe sample ID in {variant}: {sample_id}")
        if sample_id in seen_samples:
            raise SystemExit(f"Duplicate sample ID in {variant}: {sample_id}")
        seen_samples.add(sample_id)
        expected_name = f"images/{sample_id}.jpg"
        if row["file_name"] != expected_name or not (root / expected_name).is_file():
            raise SystemExit(f"Missing/mismatched image in {variant}: {expected_name}")
        expected_files.add(expected_name)

    local_files = {path.relative_to(root).as_posix() for path in all_paths}
    if local_files != expected_files:
        extras = sorted(local_files - expected_files)[:10]
        missing = sorted(expected_files - local_files)[:10]
        raise SystemExit(
            f"Unsafe/incomplete upload tree in {variant}; extras={extras}, missing={missing}"
        )
    return expected_files


def main() -> None:
    args = parse_args()
    if not get_token():
        raise SystemExit(
            "Hugging Face is not authenticated. Run `hf auth login` interactively; "
            "do not paste the token into chat or source files."
        )

    api = HfApi()
    identity = api.whoami()
    namespace = args.namespace or identity["name"]
    expected_by_variant = {
        variant: validate_local_variant(variant) for variant in REPOSITORIES
    }

    receipt: dict[str, object] = {
        "namespace": namespace,
        "visibility": "private",
        "repositories": {},
    }
    for variant, repository_name in REPOSITORIES.items():
        repo_id = f"{namespace}/{repository_name}"
        print(f"Creating/verifying private dataset repo: {repo_id}", flush=True)
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        # create_repo(exist_ok=True) does not change an existing repo's settings.
        api.update_repo_settings(repo_id=repo_id, repo_type="dataset", private=True)

        print(f"Uploading {variant} ({EXPECTED_COUNTS[variant]} images)...", flush=True)
        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=DATA_ROOT / variant,
            allow_patterns=[
                "README.md",
                "metadata.csv",
                "cleaning_summary.json",
                "images/*.jpg",
            ],
            commit_message=f"Upload final cleaned {variant} dataset",
            commit_description=(
                "Anonymized adult panoramic radiographs with audited content "
                "exclusions, exact/visit deduplication, checksums, and grouped metadata."
            ),
        )

        info = api.dataset_info(repo_id)
        if not info.private:
            raise RuntimeError(f"Privacy verification failed for {repo_id}")
        remote_files = set(api.list_repo_files(repo_id, repo_type="dataset"))
        missing = expected_by_variant[variant] - remote_files
        unexpected = remote_files - expected_by_variant[variant] - {".gitattributes"}
        if missing or unexpected:
            raise RuntimeError(
                f"Remote verification failed for {repo_id}; "
                f"missing={sorted(missing)[:10]}, unexpected={sorted(unexpected)[:10]}"
            )

        url = f"https://huggingface.co/datasets/{repo_id}"
        receipt["repositories"][variant] = {
            "repo_id": repo_id,
            "url": url,
            "commit": commit.oid,
            "images": EXPECTED_COUNTS[variant],
            "files": len(remote_files),
            "private": True,
        }
        print(f"Verified private: {url}", flush=True)

    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Upload receipt written locally: {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
