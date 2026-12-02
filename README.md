# Thesis — Sex Classification from Adult Dental Panoramic Radiographs Using EfficientNet-B4

Manuscript, implementation, and research analysis by Fatoni Murfid Syaafii.
The primary branch is **main**. Datasets, credentials, identifiable reviewer
responses, and private radiograph derivatives are excluded from Git.

## Latest Manuscript and Results

| Resource | Location |
|---|---|
| Markdown drafts, Chapters I–VII | [docs/skripsi/chapters/](docs/skripsi/chapters/) |
| Chapter VI: Results and Discussion | [bab6_hasil_dan_pembahasan_draft.md](docs/skripsi/chapters/bab6_hasil_dan_pembahasan_draft.md) |
| Chapter VII: Conclusions and Recommendations | [bab7_penutup_draft.md](docs/skripsi/chapters/bab7_penutup_draft.md) |
| Final PDF reference and research knowledge base | [BASE_PENGETAHUAN_BAB7_DARI_PDF_FINAL.md](docs/project/BASE_PENGETAHUAN_BAB7_DARI_PDF_FINAL.md) |
| Print-ready Chapter VI figures and training curves | [bab6_cetak_20261201/](docs/project/assets/bab6_cetak_20261201/README.md) |
| Experiment audit | [ANALISIS_HASIL_EKSPERIMEN_20261029.md](docs/project/ANALISIS_HASIL_EKSPERIMEN_20261029.md) |
| Draft clarifications and limitations | [CATATAN_DRAF_BAB6.md](docs/project/CATATAN_DRAF_BAB6.md) |
| Local file and archive directory | [PETA_PATH_PENTING.md](PETA_PATH_PENTING.md) |

The Markdown files are working drafts. Historical PDF and Word documents are
retained for traceability and are not necessarily identical to the latest drafts.
The November 28 final PDF is stored in the researcher's workspace, as documented
in the knowledge base; files outside this checkout are not automatically tracked.
The thesis and most supporting documents are written in Indonesian.

## Implementation

```bash
git clone --branch main git@github.com:tonimurfid/skripsi.git
cd skripsi
```

- uv setup, private dataset download, and smoke tests: [implementation/README.md](implementation/README.md).
- Model, training, and evaluation code: [implementation/src/opg/](implementation/src/opg/).
- YAML configuration: [implementation/configs/](implementation/configs/).
- GPU runbook: [implementation/RUNBOOK_GPU.md](implementation/RUNBOOK_GPU.md).
- Frozen data splits: [adult_split_20260929/](docs/project/assets/adult_split_20260929/).
- Data processing and audit scripts: [scripts/](scripts/).
- Grad-CAM asset generator and Google Apps Script: [qualitative_gradcam_form/](implementation/qualitative_gradcam_form/README.md).

Manuscript and figure revisions do not trigger new training runs. The selected
IIUM configuration is an alias of the baseline, not an independent replication.
Consult the audit report for verification limits.

## Dataset

The thesis dataset contains **1,573 radiographs from adults aged ≥18.0 years**:
313 from FKG UB and 1,260 from IIUM. Models are trained separately for each
source, not on a combined dataset.

Local VPS dataset copies were removed on November 21, 2026, at the researcher's
request, after **all 39,620 backup files on Google Drive were checked and matched**.
All dataset versions and splits are archived at
**My Drive → all about skripsi → data/**. The Drive copies were not deleted.
Frozen split manifests remain in the repository; do not regenerate the splits
without a new experimental protocol.

See [DATASET_SKRIPSI_FINAL.md](docs/project/DATASET_SKRIPSI_FINAL.md)
for the private release and final dataset provenance. Restore the dataset
before running stages that require images. The experiment archive received
from the server does not include trained model checkpoint binaries.

## Archives and Privacy

- Previous proposals, templates, and Word outputs: [docs/proposal/](docs/proposal/).
- References: [docs/references/](docs/references/).
- Plans and working notes: [docs/project/](docs/project/).
- Worked numerical examples and analysis assets: [docs/project/assets/](docs/project/assets/).
- Local reports: [docs/reports/](docs/reports/README.md).

Radiographs, private ZIP bundles, raw form responses, and sensitive metadata
remain in local or private storage and are excluded from commits. Some draft
image links require local assets; a GitHub checkout alone is not a complete
publication package. Never commit tokens, OAuth credentials, or personal
identifiers. Permission to use or publish data is separate from technical
dataset freezing.
