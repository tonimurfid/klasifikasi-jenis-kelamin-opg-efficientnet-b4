# Training and Evaluation Pipeline

Run commands from the repository root. This folder contains the PyTorch
implementation for EfficientNet-B4 classification from adult dental panoramic
radiographs, including deterministic loading, search, training, evaluation,
aggregation, and Grad-CAM.

## 1. Fresh clone: download and smoke test

```bash
git clone --branch main git@github.com:tonimurfid/skripsi.git
cd skripsi
bash implementation/scripts/bootstrap_smoke.sh
```

Bootstrap installs `uv` if missing, prepares Python 3.12/CUDA 12.4 wheels,
prompts for Hugging Face authentication if needed, downloads the private dataset
at revision `06aef139164433fbb7b1005cab53bb1b126725c2`, verifies all 1,573
image hashes, and performs a train-only forward/backward/Adam step plus
checkpoint save/reload for each source. Tokens are not command-line arguments;
HF login may save authentication in the user's HF cache. Never commit tokens.

- `--cpu`: CPU diagnostics, default batch 1 instead of GPU batch 8.
- `--batch-size 4`: override the diagnostic batch size.
- `--skip-setup`: reuse an existing environment.
- `--skip-download`: use existing data; hash validation still runs.

Bootstrap refuses an existing frozen configuration or study. It does not tune,
train final models, open test predictions, or freeze settings. Downloads can
reuse the HF cache. It does not install NVIDIA drivers. Allow roughly 10 GB
free for dependencies, the approximately 2 GB dataset, weights, and temporary
files; actual storage needs vary.

Inspect `outputs/bootstrap/run_*/` logs and
`outputs/preflight/<run_id>/report.json` under this folder. A one-batch check
is not evidence of predictive performance or maximum GPU capacity.

## 2. Environment-only setup

Requires an existing `uv` installation:

```bash
bash implementation/scripts/setup_uv.sh --backend cu124
# CPU alternative:
# bash implementation/scripts/setup_uv.sh --backend cpu
```

This creates or reuses `implementation/.venv` without deleting it and rejects
an incompatible Python environment. Primary versions: PyTorch 2.5.1,
Torchvision 0.20.1, NumPy 2.5.2, Pillow 12.3.0, and PyYAML 6.0.3. This is not a
full transitive lock; freeze records actual versions. CUDA setup fails if CUDA
is unavailable, rather than silently using CPU. Setup does not train, download
data, configure SSH, or freeze settings. Do not rerun setup or update packages
during a frozen study; a detected study blocks setup.

## 3. Data and configuration

Restore/download the frozen release to `dataset_filtered_final/`, including
source subfolders, metadata, and `freeze_manifest.csv`. Committed manifests in
[adult_split_20260929](../docs/project/assets/adult_split_20260929/README.md)
fix the split and eight prespecified Grad-CAM examples. The loader never
generates a new split. Data paths resolve against the repository root.

- `configs/experiment_draft.yaml`: protocol/paths; `null` means unresolved.
- `configs/preflight.yaml`: concrete diagnostic preprocessing/model settings.
- `configs/server.example.yaml`: starting point for a GPU server.
- `configs/server.yaml`: local settings, ignored by Git.
- `configs/experiment_frozen.yaml`: generated resolved study configuration.

Relative `extends` and nested merging are supported. Duplicate/unknown keys,
protocol deviations, and invalid values are rejected. The optional archived
proposal PDF is absent on `main`; its verification field remains false.
Dataset and manifest checks remain mandatory.

Preflight uses ImageNet B4 weights, black square padding, bicubic resize to
380 × 380, three channels, and ImageNet normalization. Initial training-only
augmentation: rotation up to 5°, translation up to 3%, brightness/contrast
factors 0.9–1.1, each with probability 0.5. Review settings using training data
before freeze; do not adjust them in response to test results. Validation/test
transforms do not apply training augmentation.

## 4. Validate and check GPU capacity

```bash
# Create only for a new study; do not overwrite an existing server configuration.
cp implementation/configs/server.example.yaml implementation/configs/server.yaml
implementation/.venv/bin/python -m opg validate \
  --config implementation/configs/server.yaml --verify-images

implementation/.venv/bin/python -m opg preflight \
  --config implementation/configs/server.yaml \
  --source fkg_ub --device cuda --batch-size 8 --check-checkpoint
implementation/.venv/bin/python -m opg preflight \
  --config implementation/configs/server.yaml \
  --source iium --device cuda --batch-size 8 --check-checkpoint
```

Inspect both reports, then test larger batches if appropriate. Set one batch
size usable for both sources, workers, precision, and reviewed preprocessing
in `server.yaml`. `runtime.mixed_precision: false` uses float32; `true`
enables CUDA AMP.

Preflight reads only the requested source's training subset. The CLI restarts
when necessary to establish `PYTHONHASHSEED` and cuBLAS settings before
PyTorch import. `--random-init` is an explicit offline diagnostic, not a
pretrained-weight check. Temporary checkpoint files are removed after
verification; pretrained weights are cached in `outputs/weights_cache/`.

## 5. Freeze, search, and train

```bash
implementation/.venv/bin/python -m opg freeze \
  --config implementation/configs/server.yaml \
  --output implementation/configs/experiment_frozen.yaml
implementation/.venv/bin/python -m opg search \
  --config implementation/configs/experiment_frozen.yaml
implementation/.venv/bin/python -m opg train-final \
  --config implementation/configs/experiment_frozen.yaml
```

Freeze checks the reviewed settings, model/layer, manifests, and software
versions, then writes a new resolved YAML without overwriting a file. Study
identity binds configuration, data/split, and Python code. Changing code or
environment mid-study is rejected; a necessary revision requires a new output
root and a recorded explanation.

Initial settings are Adam, maximum 25 epochs, patience 5, baseline learning
rate `1e-4`, and weight decay `0`. Four LR/weight-decay candidates are
specified in YAML. Search runs them sequentially on each source with seed
`8128`, using only that source's train/validation data. Selection uses highest
validation balanced accuracy, then lowest BCE, then candidate order. Use
`--source fkg_ub` or `--source iium` to restrict search.

Final training starts from pretrained weights for baseline and selected
settings at seeds `1103`, `2207`, and `3301`. Best checkpoint: highest
validation BA, lowest BCE, then earliest epoch. Patience resets only for strict
BA improvement; a tied-BA/lower-BCE checkpoint may replace the best checkpoint
without resetting patience. The model uses one logit, `BCEWithLogitsLoss`,
female=0/male=1, and classification threshold `0.5`.

If selected settings equal baseline, `alias_of` points to that seed's baseline
run; it is not an independent replication. Completed runs are verified/reused.
Interrupted attempts need operator inspection; only explicitly retryable
infrastructure failures receive limited retries. OOM, model, and deterministic
operation errors stop for inspection. No mid-epoch resume is provided;
an approved retry starts from scratch.

`development_complete.json` is written after both selections and all 12
final reporting slots are complete. Evaluation/Grad-CAM verify this registry
and its checkpoint hashes before reading test images. Allow several GB for
checkpoints; one B4 checkpoint with Adam moments is approximately 210 MB.

## 6. Evaluate and aggregate

```bash
implementation/.venv/bin/python -m opg evaluate \
  --config implementation/configs/experiment_frozen.yaml
implementation/.venv/bin/python -m opg aggregate \
  --config implementation/configs/experiment_frozen.yaml
```

Evaluation has 24 slots: E1–E4 × baseline/selected × three seeds. E1/E2 reuse
each FKG UB checkpoint; E3/E4 reuse each IIUM checkpoint. FKG UB test contains
47 images, IIUM 189. Aliases explicitly reuse predictions; reporting slots are
not unique models.

Outputs: per-image predictions, BCE, confusion counts, BA, accuracy, precision,
sensitivity, specificity, F1, and AUC-ROC. Undefined metrics carry reasons and
are JSON `null` / CSV `NA`, not zero. Aggregation rechecks hashes,
identities/labels, checkpoints, and metrics. It produces per-run and
mean/sample-SD tables. Gaps E1−E2 and E3−E4 are calculated within seed before
aggregation. These are descriptive results; variation across three seeds is
not a patient-level confidence interval. The default is the latest complete
evaluation; use `--evaluation PATH/TO/results.json` to select another.

## 7. Grad-CAM

```bash
implementation/.venv/bin/python -m opg gradcam \
  --config implementation/configs/experiment_frozen.yaml
```

The core CLI uses eight locked example IDs, two source models, two configuration
slots, and seed `1103`: 32 visualization slots. Its target is the
**reference-label** score (`z` for male, `-z` for female), not automatically
the predicted class. The historical 16-case qualitative Google Form workflow
uses a separate predicted-class procedure and is archived on the backup branch.

Default settings: target layer `features.8`, bilinear map interpolation,
per-image maximum normalization, `jet`, overlay alpha `0.4`. Gradients are
enabled in evaluation mode with no optimizer step. An all-zero map stays zero.
Each slot records the processed image, heatmap, overlay, probability,
label/prediction, target class, checkpoint, and alias provenance. Heatmaps are
qualitative visualizations, not diagnoses or independently validated anatomy
localizations. Color intensity is not an absolute cross-image effect size.

## 8. Outputs and tests

```text
implementation/outputs/
  weights_cache/
  bootstrap/run_*/
  preflight/<run_id>/
  study_<config_hash>/
    frozen_config.yaml
    study.json
    search/<source>/<candidate>/seed_<seed>/
      attempt_001/{history.jsonl,effective_config.yaml,best.pt,status.json}
      result.json
    selected_fkg_ub.json
    selected_iium.json
    final/<source>/<configuration>/seed_<seed>/
    development_complete.json
    evaluation/<run_id>/{results.json,E1_baseline_1103.csv,...}
    reports/<run_id>/{summary.json,per_run.csv,per_scenario.csv,gaps.csv}
    gradcam/<run_id>/{metadata.csv,provenance.json,...}
```

Atomic checkpoints include model, Adam, RNG/loader generator, precision state,
configuration, epoch, and validation scores. Outputs, environments, datasets,
machine settings, and credentials stay outside Git.

```bash
implementation/.venv/bin/python -m unittest discover -s implementation/tests -v

# Optional real audit; requires the downloaded frozen dataset.
OPG_REAL_AUDIT=1 implementation/.venv/bin/python -m unittest discover \
  -s implementation/tests -p test_config_manifests.py -k test_frozen_release -v
```

Default tests use committed manifests and small synthetic networks/data to
exercise configuration, transforms, seeding, training, checkpoints, evaluation,
aggregation, and Grad-CAM. They are not a rerun of the actual B4 study or a
new clinical quality-control review.
