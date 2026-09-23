#!/usr/bin/env python3
"""Upload frozen QC releases to new private Hugging Face dataset repos."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
VERSION = "v1.0.0-20260923"
RELEASE_ROOT = ROOT / "dataset_frozen" / "releases" / VERSION
RECEIPT = ROOT / "dataset_frozen" / "hf_upload_receipt_v1.0.0.json"
REPOSITORIES = {
    "adult_age18plus": "dental-panoramic-adult-qc-frozen-v1",
    "full_age4plus": "dental-panoramic-full-age4plus-qc-frozen-v1",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> None:
    if not get_token():
        raise SystemExit("Hugging Face authentication not found; run `hf auth login`.")
    api = HfApi()
    identity = api.whoami()
    namespace = identity["name"]
    receipt: dict[str, object] = {
        "namespace": namespace,
        "version": VERSION,
        "visibility": "private",
        "repositories": {},
    }

    for release_name, repo_name in REPOSITORIES.items():
        folder = RELEASE_ROOT / release_name
        summary = json.loads((folder / "freeze_summary.json").read_text(encoding="utf-8"))
        repo_id = f"{namespace}/{repo_name}"
        print(f"Creating/verifying private repo: {repo_id}", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.update_repo_settings(repo_id=repo_id, repo_type="dataset", private=True)
        if not api.dataset_info(repo_id).private:
            raise RuntimeError(f"Refusing upload because repo is public: {repo_id}")

        local_files = {
            path.relative_to(folder).as_posix()
            for path in folder.rglob("*") if path.is_file()
        }
        print(
            f"Uploading {release_name}: {summary['included']} combined images, "
            f"{len(local_files)} total files...",
            flush=True,
        )
        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=folder,
            commit_message=f"Publish frozen QC dataset {VERSION}",
            commit_description=(
                "Student QC candidates and AI LIKELY_EXCLUDE cases are removed. "
                "AI-only FLAG_REVIEW cases are retained. The freeze manifest records "
                "the exact included image hashes."
            ),
        )
        remote_files = set(api.list_repo_files(repo_id, repo_type="dataset"))
        missing = local_files - remote_files
        unexpected = remote_files - local_files - {".gitattributes"}
        if missing or unexpected:
            raise RuntimeError(
                f"Remote file mismatch for {repo_id}: "
                f"missing={sorted(missing)[:10]}, unexpected={sorted(unexpected)[:10]}"
            )

        remote_manifest = Path(hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="freeze_manifest.csv",
            revision=commit.oid,
            force_download=True,
        ))
        local_manifest = folder / "freeze_manifest.csv"
        if sha256(remote_manifest) != sha256(local_manifest):
            raise RuntimeError(f"Remote manifest hash mismatch: {repo_id}")
        if csv_rows(remote_manifest) != summary["included"]:
            raise RuntimeError(f"Remote manifest row mismatch: {repo_id}")

        try:
            api.create_tag(
                repo_id=repo_id,
                repo_type="dataset",
                tag="v1.0.0",
                revision=commit.oid,
                exist_ok=True,
            )
        except TypeError:
            # Compatibility with older huggingface_hub releases lacking exist_ok.
            tags = {tag.name for tag in api.list_repo_refs(repo_id, repo_type="dataset").tags}
            if "v1.0.0" not in tags:
                api.create_tag(
                    repo_id=repo_id,
                    repo_type="dataset",
                    tag="v1.0.0",
                    revision=commit.oid,
                )

        receipt["repositories"][release_name] = {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "commit": commit.oid,
            "tag": "v1.0.0",
            "included_images": summary["included"],
            "excluded_by_qc": summary["excluded_by_qc"],
            "manifest_sha256": sha256(local_manifest),
            "remote_files": len(remote_files),
            "private": True,
        }
        print(f"Verified {repo_id} at {commit.oid}", flush=True)

    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Receipt: {RECEIPT}", flush=True)


if __name__ == "__main__":
    main()
