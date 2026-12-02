# Peta path penting skripsi

**Dataset diarsipkan ke Drive pada 21 November 2026:** seluruh sumber dataset telah dicadangkan dan diperiksa ulang, lalu salinan lokal dataset dihapus atas permintaan peneliti. Backup berada pada `gdrive:all about skripsi/data/`. Folder split beku `docs/project/assets/adult_split_20260929/`, naskah, kode, hasil eksperimen, formulir, dan aset Bab VI tetap di VPS. Rujukan dataset lokal dalam catatan historis memerlukan pemulihan dari backup sebelum dipakai kembali.

Diperbarui 28 November 2026. Root workspace lokal: `/home/ubuntu/skripsi/`.

**Bedakan lokasi:** file di workspace ini tidak otomatis berada di server eksperimen atau Google Drive. Path server di bawah berasal dari log yang pernah dikirim, bukan hasil pengecekan langsung ke server pada tanggal ini. Berkas di dalam arsip juga tidak otomatis sudah diekstrak menjadi folder lokal.

## 1. Naskah dan dokumen penulisan

| Yang dicari | Lokasi dari root repo | Keterangan |
|---|---|---|
| **PDF terbaru sampai Bab VI** | `/home/ubuntu/Skripsi_FatoniMurfidSyaafii_Final.pdf` — berada di luar root repo | 119 halaman; Bab VII yang sudah menempel masih bertopik NIDS dan perlu diganti |
| PDF lama Bab I–V | `Skripsi_FatoniMurfidSyaafii_Bab_I_V_Revisi_20261103.pdf` | Acuan historis; bukan naskah terbaru |
| PDF P1 lama Bab I–IV | `Skripsi_FatoniMurfidSyaafii_235150207111014_P1.pdf` | Acuan audit sebelumnya, bukan naskah terbaru |
| Skripsi referensi Dzaki | `docs/references/Skripsi_DzakiRafifMalik_215150207111004.pdf` | Acuan bentuk penyajian; metode penelitiannya berbeda |
| Markdown bab | `docs/skripsi/chapters/` | Draf kerja; jangan otomatis menganggap semua MD sudah identik dengan PDF terbaru |
| Draf Bab V terverifikasi | `docs/skripsi/chapters/bab5_implementasi_draft.md` | Titik awal penulisan sebelum PDF revisi Bab I–V |
| Catatan revisi PDF P1 Bab I–IV | `docs/project/CATATAN_REVISI_BAB1_4_SETELAH_EKSPERIMEN_20261029.md` | Catatan untuk P1; beberapa koreksi sudah diterapkan pada PDF terbaru |
| Prompt penulisan Bab V | `docs/project/PROMPT_PENULISAN_BAB5_UNTUK_GPT.md` | Prompt dan daftar lampiran |
| Perencanaan penulisan Bab V | `docs/project/PERENCANAAN_PENULISAN_BAB5_UNTUK_GPT.md` | Pedoman editorial berdasarkan pelaksanaan |
| Peta cuplikan kode Bab V | `docs/project/PETA_BUKTI_BAB5_20261029.md` | Hubungan cuplikan MD dengan kode aktual |
| Basis pengetahuan untuk Bab VII | `docs/project/BASE_PENGETAHUAN_BAB7_DARI_PDF_FINAL.md` | Isi Bab I–VI terbaru, hasil lengkap, sumber, dan konflik yang harus dikonfirmasi |
| Rencana draf Bab VII | `docs/project/RENCANA_DRAFT_BAB7.md` | Tiga kesimpulan sesuai rumusan dan lima saran; sudah diterapkan ke Markdown |
| **Draf Bab VII Penutup** | `docs/skripsi/chapters/bab7_penutup_draft.md` | Draf baru sesuai hasil EfficientNet-B4; belum diterapkan ke PDF |
| Ekstraksi dan bukti angka terbaru | `docs/project/assets/bab7_20261128/` | Teks Bab I–VI serta hasil terstruktur lokal; bukan publikasi otomatis |

## 2. Hasil eksperimen yang dikirim dari server

### Arsip yang ADA di workspace ini

`/home/ubuntu/skripsi/hasil_eksperimen_analisis.tar.gz`

SHA-256: `488924e77500ef737489c60f8ae8a664dfc5111ad1f677178414f06c3983e711`.

Arsip ini memang hasil dari server dan sudah dianalisis. Isinya 204 berkas, termasuk:

- Konfigurasi beku dan catatan study.
- Delapan hasil tuning, sembilan run final unik, serta catatan alias.
- History, registry, hasil 24 slot evaluasi dan tabel prediksi per citra.
- Ringkasan metrik/gap.
- **96 PNG untuk 32 slot Grad-CAM lama, dari delapan radiograf**: setiap slot mempunyai input, heatmap, dan overlay.
- **Tidak ada checkpoint `.pt` atau `.pth` model penelitian.** Catatan hash dan path checkpoint ada; berkas bobotnya tidak ikut diarsipkan.

Delapan radiograf Grad-CAM lama tidak beririsan dengan 16 radiograf terpilih pada manifest tambahan saat ini. Selain itu, target peta lama adalah **kelas acuan**, sedangkan permintaan Form tambahan memakai **kelas prediksi**. Karena itu, PNG lama tidak boleh sekadar diganti nama menjadi K01–K16.

### Path di DALAM arsip

Prefix study:

`implementation/outputs/study_beedb70b573b5a24/`

| Isi | Path relatif terhadap prefix study |
|---|---|
| Prediksi/metrik test | `evaluation/20261029T045246Z_0eacf8bb/` |
| Ringkasan hasil | `reports/20261029T050013Z_b9cf98ba/` |
| **Grad-CAM lama** | `gradcam/20261029T050028Z_1aca7330/` |
| Kandidat terpilih | `selected_fkg_ub.json`, `selected_iium.json` |
| Identitas dan registry | `study.json`, `development_complete.json` |
| Hasil tuning/final | `search/`, `final/` — bobot best.pt tidak disertakan |

Folder study lengkap tersebut **belum tersedia sebagai folder lokal di workspace ini** pada pemeriksaan 16 November; paket analisis membacanya dari arsip tanpa menimpa study lain.

### Path SERVER berdasarkan log peneliti

Root server yang tercatat:

`/mnt/nas-hpg9/fatonimurfids/skripsi/`

Terminal peneliti juga memakai `~/skripsi`. Jangan mengasumsikan root lokal `/home/ubuntu/skripsi/` sebagai lokasi server yang sama.

Study server:

`/mnt/nas-hpg9/fatonimurfids/skripsi/implementation/outputs/study_beedb70b573b5a24/`

Checkpoint yang dibutuhkan untuk 16 kasus (masing-masing seed 1103):

1. Model FKG UB selected:
   `final/fkg_ub/selected/seed_1103/attempt_001/best.pt`
   SHA-256 `d329841816bc17136a232a3093898fc08105114d816be717b782e43b3b2a4933`.
2. Model IIUM selected memakai alias baseline:
   `final/iium/baseline/seed_1103/attempt_001/best.pt`
   SHA-256 `7f11c6bba570bc04060143e6bf099bfca95503321968ab7802cf992d12487e64`.

Kedua path di atas relatif terhadap study server. Ketersediaan bobot saat ini harus dicek di server. Bobot ImageNet dalam weights_cache bukan pengganti model hasil pelatihan ini.

## 3. Laporan hasil yang bisa dibaca

| Dokumen | Path |
|---|---|
| **PDF analisis 21 halaman** | `docs/reports/LAPORAN_ANALISIS_EKSPERIMEN_20261103.pdf` |
| Audit dan bahan pembahasan | `docs/project/ANALISIS_HASIL_EKSPERIMEN_20261029.md` |
| Tabel/kurva/lembar Grad-CAM lama | `docs/project/assets/analisis_eksperimen_20261029/` |
| Receipt audit | `docs/project/assets/analisis_eksperimen_20261029/audit.json` |

Laporan PDF memuat turunan radiograf; untuk penggunaan internal. Status audit adalah `passed_with_warnings`, bukan jaminan tanpa kesalahan. Selisih probabilitas Grad-CAM/evaluator dan ketiadaan checkpoint dijelaskan dalam laporan.

## 4. Google Form dan 16 kasus tambahan

Root paket:

`/home/ubuntu/skripsi/implementation/qualitative_gradcam_form/`

| Yang dicari | Path relatif terhadap root paket |
|---|---|
| **Apps Script terbaru** | `Code.gs` |
| Panduan setup/pemulihan draf | `README.md` |
| Scope/runtime Apps Script | `appsscript.json` |
| Template manifest penilai | `manifest_cases_template.csv` |
| Manifest penilai yang mengikuti seleksi terkunci | `private_selection/manifest_cases.csv` — ID Drive dan persetujuan pemeriksaan masih kosong/false |
| **Pemetaan rahasia K01–K16** | `private_selection/researcher_mapping.csv` |
| Seed, aturan seleksi, dan pengecekan reuse | `private_selection/selection_receipt.json` |
| Pemilih kasus dari prediksi test | `select_cases.py` |
| Generator radiograf/heatmap/overlay dari checkpoint | `render_case_assets.py` |
| Paket transfer generator aktif untuk server | `PRIVATE_generator_gradcam16_padding_v2.zip` — **bukan hasil gambar** dan berisi pemetaan rahasia |
| Panduan versi padding utuh | `PADDING_V2.md` |
| Hasil server dan metadata v1 | `archive/v1_native_crop/` — arsip, belum disetujui untuk penilai |
| Ekspor redundan yang tidak dihapus | `trash/redundant_20261116/` |
| Pemetaan lokasi lama → baru | `RIWAYAT_PERAPIAN.md` |
| **Paket persiapan Drive: 32 PNG + CSV kosong** | `drive_upload/gradcam_form_16_padding_v2.zip` — belum disetujui untuk dibagikan |
| ZIP hasil server v2 | `received/padding_v2/qualitative_gradcam_16_padding_v2.zip` |
| Metadata kiriman yang ternyata versi v1 | `received/unmatched_metadata/` — bukan bukti v2 |

Seleksi tambahan telah mengisi 16 strata, dengan 16 citra dan 16 kelompok tercatat berbeda, tanpa strata kosong atau citra berulang. Ini bukan bukti 16 pasien unik terverifikasi. Konfigurasi selected, seed model 1103, threshold 0,5, seed seleksi 20261116, seed urutan Form 20261117. Target peta baru **kelas prediksi**. Protokol tambahan ini berbeda dari delapan contoh lama dan harus didokumentasikan terpisah.

### Yang sudah ada: hasil server v1 dan ekspor lama

- ZIP server v1: `archive/v1_native_crop/qualitative_gradcam_16.zip` — 48 PNG beserta README; padding dipotong saat ekspor.
- Metadata server v1: `archive/v1_native_crop/qualitative_gradcam_16_PRIVATE_generation_metadata.json`.
- Salinan tanpa heatmap: `trash/redundant_20261116/images_16_cases/` dan `images_16_cases.zip` pada folder trash yang sama.
- ZIP subset 32 gambar v1: `trash/redundant_20261116/gradcam_form_16_kasus.zip`.
- Receipt: `private_selection/originals_export_receipt.json`.

Nama anonim tidak menjamin teks identitas atau petunjuk sumber sudah bersih. Jangan langsung membagikan ekspor lama kepada penilai. Semua file dipertahankan; trash tidak menghemat ruang disk sampai penghapusan disetujui terpisah.

### Status padding v2: gambar diterima, metadata yang sesuai belum ada

ZIP v2 sudah diterima di `received/padding_v2/` dan mempertahankan seluruh bidang persegi. Akan tetapi, JSON yang dikirim bersama ZIP v2 identik dengan metadata v1; tersimpan terpisah di `received/unmatched_metadata/`. Metadata v2 yang sesuai dan peta NPZ masih diperlukan dari server. Jangan menyatakan provenance v2 terverifikasi atau membagikan form dahulu.

Paket persiapan unggahan Google Drive tersedia pada `drive_upload/gradcam_form_16_padding_v2.zip`. Ekstrak sebelum unggah; isi ID gambar pada CSV manifest. Baca `drive_upload/README.md`. Tidak ada upload otomatis atau perubahan status persetujuan.

Perintah berikut untuk reproduksi ekspor v2 di server dengan checkpoint asli, bukan kewajiban menjalankan ulang jika output dan bukti v2 sudah tersedia. Generator menolak menimpa output lama.

Upload `PRIVATE_generator_gradcam16_padding_v2.zip` ke root repo server. Jika folder `gradcam16_generator_padding_v2` belum ada, jalankan dari root repo:

```bash
implementation/.venv/bin/python -m zipfile -e PRIVATE_generator_gradcam16_padding_v2.zip .
implementation/.venv/bin/python gradcam16_generator_padding_v2/render_case_assets.py --repo-root "$PWD"
```

**Path output yang akan dibuat jika berhasil** (belum berarti sudah tersedia):

- `implementation/outputs/qualitative_gradcam_16_padding_v2/`
- Di dalamnya: `K01_radiograf.png`, `K01_heatmap.png`, `K01_overlay.png`, …, `K16_*` — 48 gambar.
- ZIP gambar: `implementation/outputs/qualitative_gradcam_16_padding_v2.zip`.
- Metadata rahasia: `implementation/outputs/qualitative_gradcam_16_padding_v2_PRIVATE_generation_metadata.json`, **di luar ZIP gambar**.
- Peta numerik ternormalisasi: `implementation/outputs/qualitative_gradcam_16_padding_v2_PRIVATE_maps/`, **di luar ZIP gambar**.

Jika hasil inferensi satu-citra berbeda kelas dari CSV beku, generator berhenti. Jangan memilih ulang kasus atau mengganti target diam-diam. Gambar hasil tetap memerlukan pemeriksaan anonimisasi/blinding sebelum Drive/Form.

Google Form berada di akun Google, bukan folder workspace. Link edit/responden dicetak pada Execution log Apps Script. Draf `INCOMPLETE_DRAFT` bukan Form lengkap; gunakan `Code.gs` terbaru pada proyek yang sama untuk pemulihan aman. `diagnoseGradcamDraft` hanya membaca status/error. Tidak ada publikasi atau penerimaan respons otomatis.

## 5. Kode penelitian dan konfigurasi

Root kode: `implementation/src/opg/`.

| Komponen | Berkas |
|---|---|
| **Pembuatan model B4/kepala satu logit** | `model.py` |
| Dataset/DataLoader | `data.py` |
| Praproses/augmentasi | `transforms.py` |
| Training, Adam, checkpoint, early stopping | `engine.py` |
| Tuning/final tiga seed/alias | `experiments.py` |
| Prediksi test, agregasi, orkestrasi Grad-CAM lama | `inference.py` |
| Perhitungan Grad-CAM/rendering | `gradcam.py` |
| Metrik dan ringkasan | `metrics.py`, `reporting.py` |
| Konfigurasi, manifest, integritas, seed | `config.py`, `manifests.py`, `study.py`, `artifacts.py`, `reproducibility.py` |

- Contoh config server: `implementation/configs/server.example.yaml`.
- Config beku aktual: terdapat dalam arsip sebagai `implementation/configs/experiment_frozen.yaml`; pada server digunakan di path yang sama. Jangan menggantinya dengan contoh config.
- Panduan eksekusi: `implementation/RUNBOOK_GPU.md`.
- Environment lokal: `implementation/.venv/`; tidak untuk dikirim sebagai dataset.
- Bootstrap: `implementation/scripts/bootstrap_smoke.sh`.

Jangan mengubah kode sumber/config/data di tengah study beku. Generator telaah tambahan berada terpisah dari paket `opg` agar hasil lama tetap dapat ditelusuri.

## 6. Dataset

| Penggunaan | Path lokal dari root repo |
|---|---|
| **Dataset skripsi final ≥18,0** | `dataset_filtered_final/` |
| Rilis dewasa kanonis | `dataset_frozen/releases/v1.1.0-20260923/adult_age18plus/` |
| Rilis semua usia cakupan ≥4 | `dataset_frozen/releases/v1.1.0-20260923/full_age4plus/` |
| Data full kerja/sumber | `dataset_full/` — bukan otomatis rilis bersih terakhir |
| Folder dewasa kerja lama | `dataset_filtered/` — jangan menggantikan dataset final |
| Split beku | `docs/project/assets/adult_split_20260929/split_manifest.csv` |
| Ringkasan split | `docs/project/assets/adult_split_20260929/split_summary.json` |
| Pilihan delapan citra lama | `docs/project/assets/adult_split_20260929/gradcam_examples.csv` |

Dataset, radiograf turunan, arsip hasil privat, dan checkpoint tidak perlu di-commit ke Git. Tidak ada token, password, atau kunci privat yang dicantumkan dalam peta ini. Pemindahan file ke Google Drive atau publikasi gambar tetap memerlukan pemeriksaan izin dan anonimisasi yang sesuai.
