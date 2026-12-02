#!/usr/bin/env python3
"""Publish a metadata-only readable exclusion ledger to the private HF repo."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "tonimurfid/dental-panoramic-full-age4plus-qc-frozen-v1"
PARENT_TAG = "v1.1.1"
NEW_TAG = "v1.1.2"
SOURCE = ROOT / "dataset_frozen/releases/v1.1.0-20260923/full_age4plus"
CSV = ROOT / "dataset_full/excluded_final_readable.csv"
README = ROOT / "dataset_full/EXCLUDED_FINAL_README.md"
PARENT_RECEIPT = ROOT / "dataset_frozen/hf_exclusion_upload_receipt_v1.1.1.json"
RECEIPT = ROOT / "dataset_frozen/hf_exclusion_upload_receipt_v1.1.2.json"
ADDED = {
    "excluded_final_readable.csv": CSV,
    "EXCLUDED_FINAL_README.md": README,
}
SOURCE_FILES = (
    "excluded_by_qc.csv",
    "excluded_by_dedup.csv",
    "excluded_out_of_scope_age.csv",
    "freeze_manifest.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_sha(filename: str, revision: str) -> str:
    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        revision=revision,
        force_download=True,
    )
    return sha256(Path(downloaded))


def refs(api: HfApi) -> dict[str, str]:
    return {
        tag.name: tag.target_commit
        for tag in api.list_repo_refs(REPO_ID, repo_type="dataset").tags
    }


def main() -> None:
    if not get_token():
        raise RuntimeError("Hugging Face login is required")
    with CSV.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 158 or len({row["sample_id"] for row in rows}) != 158:
        raise RuntimeError("Readable exclusion CSV failed row-count validation")
    if any(not row.get("original_filename") for row in rows):
        raise RuntimeError("An original filename is missing")
    if not README.is_file():
        raise RuntimeError("Readable exclusion README is missing")

    parent_receipt = json.loads(PARENT_RECEIPT.read_text(encoding="utf-8"))
    parent_commit = parent_receipt["commit"]
    api = HfApi()
    info = api.dataset_info(REPO_ID)
    if not info.private:
        raise RuntimeError("Refusing to publish exclusion data in a public repo")
    tags = refs(api)
    if tags.get(PARENT_TAG) != parent_commit:
        raise RuntimeError("The parent frozen tag no longer matches its receipt")
    if NEW_TAG not in tags and info.sha != parent_commit:
        raise RuntimeError("Remote main changed since the frozen parent release")
    if NEW_TAG in tags and info.sha != tags[NEW_TAG]:
        raise RuntimeError("Remote main is not at the existing supplement tag")

    for filename in SOURCE_FILES:
        if sha256(SOURCE / filename) != remote_sha(filename, parent_commit):
            raise RuntimeError(f"Frozen source file differs on HF: {filename}")

    before_files = set(api.list_repo_files(REPO_ID, repo_type="dataset"))
    if NEW_TAG in tags:
        revision = tags[NEW_TAG]
        print(f"Existing tag {NEW_TAG} found; verifying metadata", flush=True)
    else:
        commit = api.create_commit(
            repo_id=REPO_ID,
            repo_type="dataset",
            parent_commit=parent_commit,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
                for name, path in ADDED.items()
            ],
            commit_message="Add original source filenames to exclusion ledger",
            commit_description=(
                "Update the 158-row exclusion CSV with verified original filenames. "
                "No images or inclusion manifest changed; older tags remain preserved."
            ),
        )
        revision = commit.oid
        api.create_tag(
            repo_id=REPO_ID,
            repo_type="dataset",
            tag=NEW_TAG,
            revision=revision,
        )

    after_files = set(api.list_repo_files(REPO_ID, repo_type="dataset"))
    if after_files != before_files | set(ADDED):
        raise RuntimeError("Unexpected remote file-set change")
    for filename, path in ADDED.items():
        if sha256(path) != remote_sha(filename, revision):
            raise RuntimeError(f"Uploaded file failed SHA-256 verification: {filename}")
    if remote_sha("freeze_manifest.csv", revision) != sha256(SOURCE / "freeze_manifest.csv"):
        raise RuntimeError("The inclusion manifest changed unexpectedly")
    tags_after = refs(api)
    info_after = api.dataset_info(REPO_ID)
    if (
        not info_after.private
        or info_after.sha != revision
        or tags_after.get(PARENT_TAG) != parent_commit
        or tags_after.get(NEW_TAG) != revision
    ):
        raise RuntimeError("HF privacy or version-tag verification failed")

    receipt = {
        "repo_id": REPO_ID,
        "url": f"https://huggingface.co/datasets/{REPO_ID}",
        "private": True,
        "tag": NEW_TAG,
        "commit": revision,
        "parent_tag": PARENT_TAG,
        "parent_commit": parent_commit,
        "rows": len(rows),
        "csv_sha256": sha256(CSV),
        "manifest_sha256_unchanged": sha256(SOURCE / "freeze_manifest.csv"),
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified {REPO_ID} at {revision}; tag {NEW_TAG}", flush=True)
    print(f"Receipt: {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
