# Frozen Adult OPG Split

These are training inputs, not model results. The historical path is retained
so existing YAML and seed utilities continue to resolve it. CSV/JSON bytes
are unchanged from the full thesis backup.

- `split_manifest.csv`: pseudonymous sample ID, source, label, split group,
  train/validation/test assignment, and source image SHA-256.
- `split_summary.json`: counts, split algorithm, seeds, and manifest hashes.
- `gradcam_examples.csv`: eight test IDs fixed before inspecting predictions,
  two per source/class. SHA-256:
  `3a9fb73859187e5558fcf7b4998c6c33d3b046ee50991ed8843398372d98ee60`.

| Source | Train female/male | Validation female/male | Test female/male |
| --- | --- | --- | --- |
| FKG UB | 137/82 | 29/18 | 29/18 |
| IIUM | 562/320 | 120/69 | 120/69 |

The release contains 1,573 images and 1,505 intact `split_group_id` groups.
Splitting is group-constrained and source/label-stratified, not random per
image. Integer quotas follow the 70/15/15 target. No group crosses a split or
mixes sources/labels in this frozen manifest. A conservative split group does
not prove that every patient's identity is uniquely known.

All configurations/seeds reuse the split. FKG UB test images are shared by
E1/E4; IIUM test images by E2/E3. Each source model is developed using only
its source's training/validation data. Do not select another split after
seeing scores. Inclusion, label, group, or QC changes require a new version
and explanation rather than replacement of these files.

Seeds: split `20260929`, search `8128`, final `1103`, `2207`, `3301`.
The loader reads the existing split and never regenerates it. Historical data
preparation/split-generation scripts are on `backup/thesis-2026-12-02`.

See [the pipeline README](../../../../implementation/README.md) for downloading
the matching frozen dataset and running validation.
