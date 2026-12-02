#!/usr/bin/env python3
"""Materialize and reverify the existing frozen adult release without changing it.

This does not perform new visual QC, assign splits, or change HF version tags.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "dataset_frozen/releases/v1.1.0-20260923/adult_age18plus"
DEST = ROOT / "dataset_filtered_final"
REPO = "tonimurfid/dental-panoramic-adult-qc-frozen-v1"
TAG = "v1.1.0"
EXPECTED = {("fkg_ub", "female"): 195, ("fkg_ub", "male"): 118,
            ("iium", "female"): 802, ("iium", "male"): 458}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paths(folder: Path) -> dict[str, Path]:
    return {p.relative_to(folder).as_posix(): p
            for p in folder.rglob("*") if p.is_file()}


def validate(folder: Path) -> dict[str, object]:
    manifest = rows(folder / "freeze_manifest.csv")
    metadata = rows(folder / "combined/metadata.csv")
    ids = {r["sample_id"] for r in manifest}
    hashes = {r["sha256"] for r in manifest}
    assert len(manifest) == len(ids) == len(hashes) == 1573
    assert Counter((r["source"], r["label"]) for r in manifest) == EXPECTED
    assert all(float(r["age_years"]) >= 18.0 for r in manifest)
    assert all(r["split_group_id"] for r in manifest)
    assert {r["sample_id"] for r in metadata} == ids
    assert len(metadata) == 1573
    by_id = {r["sample_id"]: r for r in manifest}
    for r in metadata:
        assert all(r[k] == by_id[r["sample_id"]][k] for k in by_id[r["sample_id"]])
    qc = rows(folder / "excluded_by_qc.csv")
    assert len(qc) == 40
    assert not hashes.intersection(r["sha256"] for r in qc)
    full_qc = rows(ROOT / "dataset_frozen/releases/v1.1.0-20260923/full_age4plus/excluded_by_qc.csv")
    assert not hashes.intersection(r["sha256"] for r in full_qc)
    assert not ids.intersection(r["sample_id"] for r in rows(folder / "excluded_by_dedup.csv"))
    subject_groups: dict[str, set[str]] = defaultdict(set)
    for r in metadata:
        subject_groups[r["subject_group_id"]].add(r["split_group_id"])
    assert all(len(v) == 1 for v in subject_groups.values())
    verified_images = 0
    for variant in ("fkg_ub", "iium", "combined"):
        expected = metadata if variant == "combined" else [r for r in metadata if r["source"] == variant]
        subrows = rows(folder / variant / "metadata.csv")
        assert subrows == expected
        assert rows(folder / variant / "labels.csv") == [
            {"file_name": r["file_name"], "label": r["label"]} for r in expected]
        expected_paths = {r["file_name"] for r in expected}
        assert {p.relative_to(folder / variant).as_posix()
                for p in (folder / variant / "images").iterdir() if p.is_file()} == expected_paths
        for r in expected:
            assert sha256(folder / variant / r["file_name"]) == r["sha256"], r["sample_id"]
            verified_images += 1
    assert all(by_id[r["left_sample_id"]]["split_group_id"] ==
               by_id[r["right_sample_id"]]["split_group_id"]
               for r in rows(folder / "near_duplicate_pairs.csv"))
    summary = json.loads((folder / "freeze_summary.json").read_text())
    assert summary["freeze_manifest_sha256"] == sha256(folder / "freeze_manifest.csv")
    assert summary["included"] == 1573
    return {"included": 1573, "qc_excluded": 40, "exact_duplicate_hashes": 0,
            "verified_local_image_copies": verified_images,
            "split_groups": len({r["split_group_id"] for r in manifest}),
            "age_min": min(float(r["age_years"]) for r in manifest),
            "age_max": max(float(r["age_years"]) for r in manifest),
            "counts": {f"{s}_{l}": n for (s, l), n in EXPECTED.items()},
            "manifest_sha256": sha256(folder / "freeze_manifest.csv")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-hf", action="store_true")
    args = parser.parse_args()
    summary = validate(SOURCE)
    print("Canonical frozen release passed full local image-hash validation", flush=True)
    if not DEST.exists():
        shutil.copytree(SOURCE, DEST)
        print(f"Created independent clean adult copy: {DEST}", flush=True)
    source_files, dest_files = paths(SOURCE), paths(DEST)
    assert source_files.keys() == dest_files.keys()
    assert all(sha256(p) == sha256(dest_files[name]) for name, p in source_files.items())
    assert validate(DEST) == summary
    audit: dict[str, object] = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v1.1.0-20260923", "local_folder": str(DEST),
        "source_folder_preserved": str(ROOT / "dataset_filtered"),
        "new_qc_decisions": False, "split_assigned": False, **summary,
    }
    if args.verify_hf:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        info = api.dataset_info(REPO)
        assert info.private, "Refusing a public medical-image repository"
        receipt = json.loads((ROOT / "dataset_frozen/hf_upload_receipt_v1.1.0.json").read_text())
        expected_commit = receipt["repositories"]["adult_age18plus"]["commit"]
        tags = {t.name: t.target_commit for t in api.list_repo_refs(REPO, repo_type="dataset").tags}
        assert tags[TAG] == expected_commit == info.sha
        remote = {f.path: f for f in api.list_repo_tree(
            REPO, repo_type="dataset", revision=expected_commit, recursive=True)
            if hasattr(f, "blob_id")}
        assert remote.keys() == source_files.keys() | {".gitattributes"}
        lfs_images = 0
        for name, path in source_files.items():
            f = remote[name]
            assert f.size == path.stat().st_size, name
            if f.lfs:
                assert f.lfs.sha256 == sha256(path), name
                lfs_images += name.endswith(".jpg")
            else:
                data = path.read_bytes()
                git_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                assert f.blob_id == git_hash, name
        remote_manifest = Path(hf_hub_download(
            REPO, "freeze_manifest.csv", repo_type="dataset", revision=expected_commit))
        assert sha256(remote_manifest) == summary["manifest_sha256"]
        audit.update(repo_id=REPO, private=True, tag=TAG, commit=expected_commit,
                     remote_file_hashes_verified=len(source_files),
                     remote_image_lfs_hashes_verified=lfs_images,
                     remote_action="Existing complete frozen upload verified; no new version needed")
        print(f"HF private {TAG}: {len(source_files)} files verified at {expected_commit}", flush=True)
    output = ROOT / "dataset_frozen/audits/adult_final_reverification_20260926.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
