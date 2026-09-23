#!/usr/bin/env python3
"""Publish the v1.1.0 releases while preserving v1.0.0 HF tags."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
VERSION = "v1.1.0-20260923"
TAG = "v1.1.0"
PARENT_TAG = "v1.0.0"
RELEASE_ROOT = ROOT / "dataset_frozen" / "releases" / VERSION
PARENT_RECEIPT = ROOT / "dataset_frozen" / "hf_upload_receipt_v1.0.0.json"
RECEIPT = ROOT / "dataset_frozen" / "hf_upload_receipt_v1.1.0.json"
REPOSITORIES = {
    "adult_age18plus": "tonimurfid/dental-panoramic-adult-qc-frozen-v1",
    "full_age4plus": "tonimurfid/dental-panoramic-full-age4plus-qc-frozen-v1",
}
CHECK_FILES = (
    "freeze_manifest.csv", "freeze_summary.json", "excluded_by_qc.csv",
    "excluded_by_dedup.csv", "near_duplicate_pairs.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def refs_map(api: HfApi, repo_id: str) -> dict[str, str]:
    return {tag.name: tag.target_commit
            for tag in api.list_repo_refs(repo_id, repo_type="dataset").tags}


def remote_matches(api: HfApi, repo_id: str, folder: Path,
                   local_files: set[str]) -> bool:
    remote_files = set(api.list_repo_files(repo_id, repo_type="dataset"))
    if remote_files != local_files | {".gitattributes"}:
        return False
    for filename in CHECK_FILES:
        remote = Path(hf_hub_download(
            repo_id=repo_id, repo_type="dataset", filename=filename,
            force_download=True,
        ))
        if sha256(remote) != sha256(folder / filename):
            return False
    return True


def main() -> None:
    if not get_token():
        raise SystemExit("Hugging Face authentication not found; run `hf auth login`.")
    api = HfApi()
    parent_receipt = json.loads(PARENT_RECEIPT.read_text(encoding="utf-8"))
    receipt: dict[str, object] = {
        "version": VERSION,
        "parent_version": parent_receipt["version"],
        "visibility": "private",
        "repositories": {},
    }

    for release_name, repo_id in REPOSITORIES.items():
        folder = RELEASE_ROOT / release_name
        summary = json.loads((folder / "freeze_summary.json").read_text(encoding="utf-8"))
        info = api.dataset_info(repo_id)
        if not info.private:
            raise RuntimeError(f"Refusing to upload to a public repo: {repo_id}")
        tags_before = refs_map(api, repo_id)
        expected_parent = parent_receipt["repositories"][release_name]["commit"]
        if tags_before.get(PARENT_TAG) != expected_parent:
            raise RuntimeError(f"Parent tag is not at the backed-up commit: {repo_id}")
        if TAG not in tags_before and info.sha != expected_parent:
            raise RuntimeError(f"Remote main changed since the parent freeze: {repo_id}")
        if TAG in tags_before and info.sha != tags_before[TAG]:
            raise RuntimeError(f"Remote main differs from the existing new tag: {repo_id}")

        local_files = {path.relative_to(folder).as_posix()
                       for path in folder.rglob("*") if path.is_file()}
        if remote_matches(api, repo_id, folder, local_files):
            revision = info.sha
            print(f"Already synchronized: {repo_id} at {revision}", flush=True)
        else:
            remote_files = set(api.list_repo_files(repo_id, repo_type="dataset"))
            stale = sorted(remote_files - local_files - {".gitattributes"})
            print(f"Uploading {release_name}: {len(local_files)} files, "
                  f"removing {len(stale)} superseded paths", flush=True)
            commit = api.upload_folder(
                repo_id=repo_id, repo_type="dataset", folder_path=folder,
                delete_patterns=stale,
                commit_message=f"Publish grouped exact-deduplicated release {VERSION}",
                commit_description=(
                    "Exact SHA-256 copies removed. Reviewed near duplicates "
                    "retained with shared split group IDs. Previous v1.0.0 "
                    "tag remains available for rollback."
                ),
            )
            revision = commit.oid

        if not remote_matches(api, repo_id, folder, local_files):
            raise RuntimeError(f"Remote content verification failed: {repo_id}")
        manifest_remote = Path(hf_hub_download(
            repo_id=repo_id, repo_type="dataset", filename="freeze_manifest.csv",
            revision=revision, force_download=True,
        ))
        if csv_rows(manifest_remote) != summary["included"]:
            raise RuntimeError(f"Remote manifest row count differs: {repo_id}")
        api.create_tag(repo_id=repo_id, repo_type="dataset", tag=TAG,
                       revision=revision, exist_ok=True)
        tags_after = refs_map(api, repo_id)
        if tags_after.get(TAG) != revision or tags_after.get(PARENT_TAG) != expected_parent:
            raise RuntimeError(f"Version tag verification failed: {repo_id}")
        receipt["repositories"][release_name] = {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "commit": revision,
            "tag": TAG,
            "parent_tag": PARENT_TAG,
            "parent_commit": expected_parent,
            "included_images": summary["included"],
            "manifest_sha256": sha256(folder / "freeze_manifest.csv"),
            "remote_files": len(local_files) + 1,
            "private": True,
        }
        print(f"Verified {repo_id} at {revision}", flush=True)

    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    print(f"Receipt: {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
