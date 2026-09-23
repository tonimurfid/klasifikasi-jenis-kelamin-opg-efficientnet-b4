#!/usr/bin/env python3
"""Create v1.1.0 from the preserved v1.0.0 QC freeze.

Byte-identical copies are removed. Reviewed near duplicates remain and receive
the same split group. Source files and the previous release are unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BASE_VERSION = "v1.0.0-20260923"
VERSION = "v1.1.0-20260923"
BASE = ROOT / "dataset_frozen" / "releases" / BASE_VERSION
DEST = ROOT / "dataset_frozen" / "releases" / VERSION
VARIANTS = ("fkg_ub", "iium", "combined")

# Matching private acquisition date and source, followed by pairwise visual
# review of both OPGs. No private dates are copied to the release.
SAME_VISIT_OPG_PAIRS = (
    ("iium_000015", "iium_000016"),
    ("iium_000199", "iium_000210"),
    ("iium_000232", "iium_000233"),
    ("iium_000253", "iium_000254"),
    ("iium_000261", "iium_000262"),
    ("iium_000271", "iium_000272"),
    ("iium_000355", "iium_000356"),
    ("iium_000504", "iium_000505"),
    ("iium_000740", "iium_000741"),
    ("iium_000769", "iium_000770"),
    ("iium_000781", "iium_000782"),
    ("iium_000989", "iium_000990"),
    ("iium_000997", "iium_000998"),
    ("iium_001006", "iium_001007"),
    ("iium_001013", "iium_001014"),
    ("iium_001019", "iium_001020"),
    ("iium_001068", "iium_001069"),
    ("iium_001311", "iium_001312"),
    ("iium_001336", "iium_001337"),
    ("iium_001379", "iium_001380"),
    ("iium_001384", "iium_001385"),
    ("iium_001402", "iium_001404"),
    ("iium_001414", "iium_001415"),
    ("iium_001516", "iium_001525"),
    ("iium_001520", "iium_001521"),
    ("iium_001579", "iium_001580"),
    ("iium_001655", "iium_001656"),
)

# Additional same-image repeat acquisitions confirmed by side-by-side viewing.
# They were absent or incomplete in the private acquisition-date linkage.
VISUALLY_CONFIRMED_PAIRS = (
    ("iium_000296", "iium_000297"),
    ("iium_000733", "iium_000734"),
    ("iium_001160", "iium_001161"),
    ("iium_001201", "iium_001202"),
    ("iium_001227", "iium_001228"),
    ("iium_001266", "iium_001267"),
    ("iium_001392", "iium_001393"),
    ("iium_001481", "iium_001482"),
)

# A four-panel temporomandibular image, not a dental panoramic radiograph.
# It was discovered while reviewing a same-visit candidate pair.
ADDITIONAL_NON_OPG = "iium_001348"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != sha256(source):
            raise RuntimeError(f"Existing release target differs: {target}")
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


class UnionFind:
    def __init__(self, keys: list[str]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, left: str, right: str) -> None:
        self.parent[self.find(left)] = self.find(right)


def select_full_rows(
    adult_hashes: set[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    source = read_csv(BASE / "full_age4plus" / "combined" / "metadata.csv")
    by_id = {row["sample_id"]: row for row in source}
    if len(by_id) != len(source) or ADDITIONAL_NON_OPG not in by_id:
        raise RuntimeError("Base full metadata or additional QC ID changed")
    source = [row for row in source if row["sample_id"] != ADDITIONAL_NON_OPG]
    by_id = {row["sample_id"]: row for row in source}

    # Byte-identical files: retain the stable smallest ID per hash.
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in source:
        by_hash[row["sha256"]].append(row)
    exact_keep: dict[str, dict[str, str]] = {}
    exact_removed: list[dict[str, str]] = []
    for group in by_hash.values():
        if len({(r["source"], r["label"], r["age_years"]) for r in group}) != 1:
            raise RuntimeError("Exact duplicate has conflicting source, label, or age")
        group.sort(key=lambda row: row["sample_id"])
        keep = group[0]
        exact_keep[keep["sample_id"]] = keep
        exact_removed.extend(dict(
            row, dedup_reason="EXACT_SHA256",
            kept_sample_id=keep["sample_id"],
            evidence="Byte-identical SHA-256; one canonical image retained.",
        ) for row in group[1:])
    if len(exact_removed) != 83:
        raise RuntimeError(f"Expected 83 exact extra copies, got {len(exact_removed)}")
    exact_representative = {
        row["sample_id"]: group[0]["sample_id"]
        for group in by_hash.values() for row in group
    }

    # Near duplicates are audit links for future split grouping, not exclusions.
    near_pairs: list[dict[str, str]] = []
    for basis, pairs in (
        ("PRIVATE_SAME_VISIT_AND_VISUAL_REVIEW", SAME_VISIT_OPG_PAIRS),
        ("VISUAL_REPEAT_ACQUISITION", VISUALLY_CONFIRMED_PAIRS),
    ):
        for left, right in pairs:
            if left not in exact_representative or right not in exact_representative:
                raise RuntimeError(f"Missing reviewed pair: {left}, {right}")
            a, b = exact_representative[left], exact_representative[right]
            if a == b:
                raise RuntimeError(f"Reviewed near pair became exact: {left}, {right}")
            if (exact_keep[a]["source"], exact_keep[a]["label"],
                    exact_keep[a]["age_years"]) != (
                    exact_keep[b]["source"], exact_keep[b]["label"],
                    exact_keep[b]["age_years"]):
                raise RuntimeError(f"Near pair has conflicting metadata: {a}, {b}")
            near_pairs.append({"left_sample_id": a, "right_sample_id": b,
                               "evidence": basis})

    included = [row for row in source if row["sample_id"] in exact_keep]
    if len(near_pairs) != 35 or len({
        frozenset((p["left_sample_id"], p["right_sample_id"])) for p in near_pairs
    }) != 35:
        raise RuntimeError("Reviewed near-pair list changed")
    if len(included) != 1965 or len(included) + len(exact_removed) + 1 != 2049:
        raise RuntimeError("Full release counts do not reconcile")
    if len({r["sha256"] for r in included}) != len(included):
        raise RuntimeError("Exact duplicate remained after deduplication")
    if adult_hashes - {r["sha256"] for r in included}:
        raise RuntimeError("Deduplication would remove an adult release image")
    return included, exact_removed, near_pairs


def split_group_maps(
    full: list[dict[str, str]],
    adult: list[dict[str, str]],
    near_pairs: list[dict[str, str]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Group inferred subjects and reviewed near pairs without publishing dates."""
    full_by_id = {row["sample_id"]: row for row in full}
    full_uf = UnionFind(list(full_by_id))
    private = read_csv(ROOT / "dataset_full" / "cleaned_data_age4plus_with_qc_PRIVATE.csv")
    by_subject: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for row in private:
        sample_id = row["Dataset_Sample_ID"]
        if sample_id in full_by_id:
            by_subject[(row["Sumber_Dataset"], row["Tanggal_Lahir"],
                        row["Label_Ternormalisasi"])].append(sample_id)
    for ids in by_subject.values():
        for sample_id in ids[1:]:
            full_uf.union(ids[0], sample_id)
    for pair in near_pairs:
        full_uf.union(pair["left_sample_id"], pair["right_sample_id"])
    full_roots = {sample_id: full_uf.find(sample_id) for sample_id in full_by_id}
    root_members: dict[str, list[str]] = defaultdict(list)
    for sample_id, root in full_roots.items():
        root_members[root].append(sample_id)
    root_names = {root: f"full_group_{i:06d}" for i, root in enumerate(
        sorted(root_members, key=lambda key: min(root_members[key])), start=1,
    )}
    full_groups = {sample_id: root_names[root] for sample_id, root in full_roots.items()}
    for pair in near_pairs:
        if full_groups[pair["left_sample_id"]] != full_groups[pair["right_sample_id"]]:
            raise RuntimeError("Reviewed near pair is not in one split group")

    # Adult metadata already contains conservative subject groups. Add any
    # linkage found in the full audit, using SHA-256 rather than unstable IDs.
    adult_by_id = {row["sample_id"]: row for row in adult}
    full_by_hash = {row["sha256"]: row for row in full}
    adult_uf = UnionFind(list(adult_by_id))
    adult_subjects: dict[str, list[str]] = defaultdict(list)
    adult_full_groups: dict[str, list[str]] = defaultdict(list)
    for row in adult:
        sample_id = row["sample_id"]
        adult_subjects[row["subject_group_id"]].append(sample_id)
        adult_full_groups[full_groups[full_by_hash[row["sha256"]]["sample_id"]]].append(sample_id)
    for groups in (adult_subjects, adult_full_groups):
        for ids in groups.values():
            for sample_id in ids[1:]:
                adult_uf.union(ids[0], sample_id)
    adult_roots = {sample_id: adult_uf.find(sample_id) for sample_id in adult_by_id}
    adult_root_members: dict[str, list[str]] = defaultdict(list)
    for sample_id, root in adult_roots.items():
        adult_root_members[root].append(sample_id)
    adult_root_names = {root: f"adult_group_{i:06d}" for i, root in enumerate(
        sorted(adult_root_members, key=lambda key: min(adult_root_members[key])), start=1,
    )}
    adult_groups = {sample_id: adult_root_names[root]
                    for sample_id, root in adult_roots.items()}
    return full_groups, adult_groups


def build_variant(
    name: str,
    source_rows: list[dict[str, str]],
    dedup_removed: list[dict[str, str]],
    split_groups: dict[str, str],
    near_pairs: list[dict[str, str]],
) -> dict[str, object]:
    base = BASE / name
    dest = DEST / name
    dest.mkdir(parents=True, exist_ok=True)
    included = [dict(row, split_group_id=split_groups[row["sample_id"]])
                for row in source_rows]
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in included:
        by_source[row["source"]].append(row)
    fields = list(included[0])
    for variant in VARIANTS:
        rows = included if variant == "combined" else by_source[variant]
        subdir = dest / variant
        write_csv(subdir / "metadata.csv", rows, fields)
        write_csv(subdir / "labels.csv", [
            {"file_name": r["file_name"], "label": r["label"]} for r in rows
        ], ["file_name", "label"])
        for row in rows:
            link_or_copy(base / variant / row["file_name"], subdir / row["file_name"])
        counts = Counter(r["label"] for r in rows)
        (subdir / "README.md").write_text(
            f"# {name}: {variant}\n\nVersion: `{VERSION}`  \n"
            f"Images: `{len(rows)}`  \nFemale: `{counts['female']}`  \n"
            f"Male: `{counts['male']}`\n\n"
            "`metadata.csv` is the image manifest; `labels.csv` contains "
            "image paths and class labels.\n", encoding="utf-8",
        )

    previous_qc = read_csv(base / "excluded_by_qc.csv")
    if name == "full_age4plus":
        non_opg = next(
            row for row in read_csv(base / "combined" / "metadata.csv")
            if row["sample_id"] == ADDITIONAL_NON_OPG
        )
        previous_qc.append(dict(
            non_opg, freeze_decision="EXCLUDE",
            freeze_basis="VISUAL_QC_NON_OPG",
            qc_source_sample_ids=ADDITIONAL_NON_OPG,
            qc_flags="NON_OPG",
            qc_reason=("Four separate jaw-joint views are visible; a continuous "
                       "panoramic view of both dental arches is absent."),
        ))
        shutil.copy2(base / "excluded_out_of_scope_age.csv",
                     dest / "excluded_out_of_scope_age.csv")
    write_csv(dest / "excluded_by_qc.csv", previous_qc, list(previous_qc[0]))
    write_csv(dest / "excluded_by_dedup.csv", dedup_removed,
              list(source_rows[0]) + ["dedup_reason", "kept_sample_id", "evidence"])
    pair_rows = [dict(pair, split_group_id=split_groups[pair["left_sample_id"]])
                 for pair in near_pairs]
    write_csv(dest / "near_duplicate_pairs.csv", pair_rows,
              ["left_sample_id", "right_sample_id", "evidence", "split_group_id"])

    manifest: list[dict[str, str]] = []
    for row in included:
        image = dest / "combined" / row["file_name"]
        if sha256(image) != row["sha256"]:
            raise RuntimeError(f"Image hash mismatch: {image}")
        manifest.append({key: row[key] for key in
                         ("sample_id", "source", "label", "age_years", "file_name",
                          "sha256", "split_group_id")})
    write_csv(dest / "freeze_manifest.csv", manifest, list(manifest[0]))

    counts = Counter((r["source"], r["label"]) for r in included)
    summary = {
        "version": VERSION,
        "parent_version": BASE_VERSION,
        "release": name,
        "minimum_age_years": 4.0 if name == "full_age4plus" else 18.0,
        "parent_included": len(read_csv(base / "combined" / "metadata.csv")),
        "additional_non_opg_exclusions": 1 if name == "full_age4plus" else 0,
        "additional_exact_duplicate_exclusions": sum(
            r["dedup_reason"] == "EXACT_SHA256" for r in dedup_removed),
        "reviewed_near_duplicate_pairs_retained": len(pair_rows),
        "qc_exclusions_total": len(previous_qc),
        "included": len(included),
        "split_groups": len(set(split_groups.values())),
        "counts": {f"{src}_{label}": counts[(src, label)]
                   for src in ("fkg_ub", "iium") for label in ("female", "male")},
        "freeze_manifest_sha256": sha256(dest / "freeze_manifest.csv"),
    }
    (dest / "freeze_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (dest / "README.md").write_text(
        f"# Frozen QC and deduplicated dataset: {name}\n\n"
        f"Version: `{VERSION}`. Parent release: `{BASE_VERSION}`.\n\n"
        f"Included images: **{len(included)}**. Additional exclusions: "
        f"{summary['additional_exact_duplicate_exclusions']} byte-identical "
        "copies and "
        f"{summary['additional_non_opg_exclusions']} non-OPG image. "
        f"Reviewed near-duplicate pairs **retained**: {len(pair_rows)}.\n\n"
        "Exact duplicates were identified by SHA-256. Reviewed near pairs "
        "remain in the dataset and share `split_group_id`; the group is a "
        "constraint for a future train/validation/test split, not an already "
        "assigned split. Private acquisition dates are not published. "
        "The inferred subject grouping is conservative and not an "
        "authoritative patient identifier.\n\n"
        "`freeze_manifest.csv` lists all included images and hashes. "
        "`excluded_by_qc.csv` and `excluded_by_dedup.csv` record exclusions; "
        "`near_duplicate_pairs.csv` records retained pair links. The parent "
        "release is preserved as the rollback copy.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    adult = read_csv(BASE / "adult_age18plus" / "combined" / "metadata.csv")
    adult_hashes = {r["sha256"] for r in adult}
    if len(adult) != 1573 or len(adult_hashes) != len(adult):
        raise RuntimeError("Adult parent release has unexpected exact duplicates")
    full, removed, near_pairs = select_full_rows(adult_hashes)
    full_groups, adult_groups = split_group_maps(full, adult, near_pairs)
    summaries = [
        build_variant("full_age4plus", full, removed, full_groups, near_pairs),
        build_variant("adult_age18plus", adult, [], adult_groups, []),
    ]
    (DEST / "release_index.json").write_text(
        json.dumps({"version": VERSION, "parent_version": BASE_VERSION,
                    "releases": summaries}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
