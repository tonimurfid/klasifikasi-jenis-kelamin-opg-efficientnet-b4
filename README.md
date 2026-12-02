# Adult Dental Panoramic Radiograph Classification

PyTorch training and evaluation pipeline for biological sex classification from
adult dental panoramic radiographs using EfficientNet-B4.

`main` contains code, YAML configurations, dependency specifications, tests,
and frozen split manifests. The complete pre-cleanup thesis tree is preserved on
[`backup/thesis-2026-12-02`](https://github.com/tonimurfid/skripsi/tree/backup/thesis-2026-12-02)
at commit `a18e5158665e659c2416c82c93e7f18802adadd0`. Markdown documentation
on `main` is limited to folder `README.md` files.

## Quick start

```bash
git clone --branch main git@github.com:tonimurfid/skripsi.git
cd skripsi
bash implementation/scripts/bootstrap_smoke.sh
```

Bootstrap installs `uv` if necessary, prepares the CUDA 12.4 environment,
downloads the private frozen dataset, verifies image hashes, and runs a
train-only smoke test for each source. A compatible NVIDIA driver and a
Hugging Face account with dataset access are required. Use `--cpu` for CPU
diagnostics. This does not launch tuning or final training.

See [implementation/README.md](implementation/README.md) for setup,
configuration freeze, training, evaluation, Grad-CAM, and output locations.

## Repository layout

```text
implementation/
  configs/                 YAML templates; local server settings are ignored
  scripts/                 uv setup and dataset-download/smoke-test entry points
  src/opg/                 Model, data loaders, training, evaluation, Grad-CAM
  tests/                   Configuration, component, synthetic pipeline tests
  pyproject.toml           Package metadata and opg CLI
  requirements-cpu-verified.txt
docs/project/assets/adult_split_20260929/
                           Frozen split and Grad-CAM selection manifests
```

The small manifest directory keeps its historical path because existing YAML
and seed utilities depend on it. It contains training inputs, not thesis
chapters. The Python model/training implementation, configuration values, and
CSV/JSON manifest bytes were not changed during this branch cleanup.

## Dataset and protocol

The frozen dataset contains **1,573 radiographs from adults aged ≥18.0 years**:
313 from FKG UB and 1,260 from IIUM. Images are downloaded separately into
`dataset_filtered_final/`, never committed. Bootstrap pins private dataset
`tonimurfid/dental-panoramic-adult-qc-frozen-v1` to revision
`06aef139164433fbb7b1005cab53bb1b126725c2`.

| Scenario | Training source | Test source |
| --- | --- | --- |
| E1 | FKG UB | FKG UB |
| E2 | FKG UB | IIUM |
| E3 | IIUM | IIUM |
| E4 | IIUM | FKG UB |

There is no combined-source training experiment. Each source uses only its own
training/validation subsets for development. The frozen group-constrained,
source/label-stratified split is shared across configurations and seeds; test
data are not used for tuning. Labels are `female=0`, `male=1`; the classification
threshold is `0.5`. Search uses seed `8128`; final seeds are `1103`, `2207`,
and `3301`. Baseline/selected slots can alias the same run when settings match.

## Tests

After environment setup, run from the repository root:

```bash
implementation/.venv/bin/python -m unittest discover -s implementation/tests -v
```

Default tests use synthetic data and committed manifests; no clinical images,
GPU training, or dataset download is needed. Real-release audits are opt-in.

## Archive and privacy

To access manuscripts, spreadsheets, research reports, dataset-preparation
scripts, and Google Form tools, use a separate checkout:

```bash
git clone --branch backup/thesis-2026-12-02 --single-branch \
  git@github.com:tonimurfid/skripsi.git skripsi-thesis-backup
```

The backup branch preserves tracked files and their history, not ignored local
datasets, checkpoints, or private reviewer exports. Existing ignored files in
the researcher's checkout were not deleted. Dataset archives are managed
separately. Credentials, clinical images, generated overlays, and identifiable
reviewer responses must remain outside Git.

The YAML retains the archived proposal's optional path/hash for provenance;
the PDF is intentionally absent on `main`. Its absence is reported as
`proposal_pdf_verified: false`, not successful PDF verification, and does not
bypass dataset checks. Do not upgrade packages, alter code, or change settings
during a frozen study. Use its matching historical revision when reproducing
archived runs.
