# Skripsi — Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4

Repositori naskah, implementasi, dan analisis penelitian Fatoni Murfid Syaafii.
Branch utama adalah **main**. Dataset, kredensial, tanggapan penilai beridentitas
pribadi, dan turunan radiograf privat tidak disertakan dalam Git.

## Naskah dan hasil terbaru

| Yang dicari | Lokasi |
|---|---|
| Draf Markdown Bab I–VII | [docs/skripsi/chapters/](docs/skripsi/chapters/) |
| Bab VI Hasil dan Pembahasan | [bab6_hasil_dan_pembahasan_draft.md](docs/skripsi/chapters/bab6_hasil_dan_pembahasan_draft.md) |
| Bab VII Penutup | [bab7_penutup_draft.md](docs/skripsi/chapters/bab7_penutup_draft.md) |
| Acuan PDF final dan basis pengetahuan | [BASE_PENGETAHUAN_BAB7_DARI_PDF_FINAL.md](docs/project/BASE_PENGETAHUAN_BAB7_DARI_PDF_FINAL.md) |
| Grafik cetak Bab VI dan kurva pelatihan | [bab6_cetak_20261201/](docs/project/assets/bab6_cetak_20261201/README.md) |
| Audit eksperimen | [ANALISIS_HASIL_EKSPERIMEN_20261029.md](docs/project/ANALISIS_HASIL_EKSPERIMEN_20261029.md) |
| Klarifikasi dan batas draf | [CATATAN_DRAF_BAB6.md](docs/project/CATATAN_DRAF_BAB6.md) |
| Peta lengkap berkas lokal/arsip | [PETA_PATH_PENTING.md](PETA_PATH_PENTING.md) |

Markdown merupakan naskah kerja. PDF/Word historis dipertahankan untuk
keterlacakan, bukan dianggap otomatis identik dengan draf terbaru. PDF final
28 November berada di workspace peneliti sebagaimana dicatat pada basis
pengetahuan; berkas di luar checkout tidak otomatis ikut Git.

## Implementasi

```bash
git clone --branch main git@github.com:tonimurfid/skripsi.git
cd skripsi
```

- Instalasi uv, unduhan dataset privat, dan smoke test: [implementation/README.md](implementation/README.md).
- Model, pelatihan, dan evaluasi: [implementation/src/opg/](implementation/src/opg/).
- Konfigurasi YAML: [implementation/configs/](implementation/configs/).
- Panduan GPU: [implementation/RUNBOOK_GPU.md](implementation/RUNBOOK_GPU.md).
- Split beku: [adult_split_20260929/](docs/project/assets/adult_split_20260929/).
- Skrip pengolahan dan audit: [scripts/](scripts/).
- Generator dan Apps Script Grad-CAM: [qualitative_gradcam_form/](implementation/qualitative_gradcam_form/README.md).

Perbaikan naskah/gambar tidak menjalankan pelatihan baru. IIUM selected
merupakan alias baseline, bukan replikasi independen. Perhatikan batas
verifikasi dalam laporan audit.

## Dataset

Dataset skripsi adalah **1.573 citra usia ≥18,0 tahun**: 313 FKG UB dan 1.260
IIUM. Model dilatih terpisah per sumber, bukan menggunakan data gabungan.

Salinan dataset lokal VPS dihapus pada 21 November 2026 atas permintaan
peneliti setelah **39.620 berkas backup di Google Drive diperiksa dan cocok**.
Seluruh versi dataset dan split berada di
**My Drive → all about skripsi → data/**. Drive tidak dihapus.
Split beku tetap disimpan dalam repo; jangan membaginya ulang tanpa protokol baru.

Lihat [DATASET_SKRIPSI_FINAL.md](docs/project/DATASET_SKRIPSI_FINAL.md)
untuk rilis privat dan cara menelusuri dataset final. Data perlu dipulihkan
sebelum menjalankan tahap yang memerlukan citra. Arsip hasil server tidak
menyertakan checkpoint biner model penelitian.

## Arsip dan privasi

- Proposal lama, template, dan keluaran Word: [docs/proposal/](docs/proposal/).
- Referensi: [docs/references/](docs/references/).
- Rencana dan catatan kerja: [docs/project/](docs/project/).
- Aset manualisasi dan analisis: [docs/project/assets/](docs/project/assets/).
- Laporan lokal: [docs/reports/](docs/reports/README.md).

Radiograf, ZIP privat, respons formulir mentah, dan metadata sensitif tetap
tersedia lokal atau pada penyimpanan privat, tetapi tidak ikut commit.
Sebagian tautan gambar draf memerlukan aset lokal; checkout GitHub saja
bukan paket publikasi lengkap. Jangan unggah token, OAuth, atau identitas
pribadi. Izin penggunaan/publikasi data terpisah dari pembekuan teknis.
