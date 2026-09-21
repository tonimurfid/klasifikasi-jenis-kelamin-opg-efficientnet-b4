# Skripsi — Klasifikasi Jenis Kelamin dari Radiograf Panoramik Gigi Dewasa

Peta proyek ini dibuat agar setiap dokumen, dataset, dan keluaran QC mudah
ditemukan. Dataset asli tidak diubah atau dihapus; keluaran yang sudah
digantikan disimpan secara recoverable di `trash/`.

## Mulai dari sini

- Naskah Bab I–III terbaru yang diekstrak dari PDF dan direvisi:
  [`docs/skripsi/chapters/`](docs/skripsi/chapters/)
- Versi proposal dan riwayat revisi sebelumnya:
  [`docs/proposal/chapters/`](docs/proposal/chapters/)
- Draft Word dan Markdown: [`docs/proposal/drafts/`](docs/proposal/drafts/)
- Proposal Word yang sudah diselaraskan dengan template:
  [`docs/proposal/output/proposal_bab1-3_aligned_template.docx`](docs/proposal/output/proposal_bab1-3_aligned_template.docx)
- Template resmi proposal: [`docs/proposal/template/`](docs/proposal/template/)
- Referensi, PDF pembanding, dan daftar pustaka: [`docs/references/`](docs/references/)
- Catatan proses, rencana, dan review: [`docs/project/`](docs/project/)
- Draft Bab IV Perancangan: [`docs/skripsi/chapters/bab4_perancangan_draft.md`](docs/skripsi/chapters/bab4_perancangan_draft.md)

## Dataset

Seluruh lokasi dataset di bawah bersifat **lokal** dan dikecualikan dari Git
melalui `.gitignore`. Tabel ini merupakan peta kerja untuk anggota tim yang
memiliki salinan data dengan struktur yang sama; citra, metadata QC, ZIP, dan
catatan anotator tidak disimpan dalam repository GitHub.

| Lokasi | Isi dan kegunaan |
| --- | --- |
| [`dataset/`](dataset/) | Sumber awal dan arsip privat. Jangan unggah apa adanya. |
| [`dataset_cleaned/`](dataset_cleaned/) | Derivatif dewasa yang telah dibersihkan untuk rilis/Hugging Face sesuai README lokalnya. |
| [`dataset_filtered/`](dataset_filtered/) | Dataset penelitian dewasa (usia >=18.0) dan audit visual utama. Ini adalah dataset kerja model skripsi. |
| [`dataset_under18/`](dataset_under18/) | Derivatif usia 4 hingga <18 untuk audit terpisah; bukan dataset utama skripsi dewasa. |
| [`dataset_full/`](dataset_full/) | Koleksi lengkap seluruh usia, metadata, hasil QC usia >=4, dan catatan supervisi. |
| [`dataset_full.zip`](dataset_full.zip) | Arsip sumber lengkap yang dipakai untuk pencocokan hash. Jangan dihapus atau unggah publik. |

### File QC yang paling sering dipakai

- Registri seluruh foto usia >=4:
  [`dataset_full/quality_control_registry_age4plus.csv`](dataset_full/quality_control_registry_age4plus.csv)
- Daftar foto yang perlu review atau pertimbangan eksklusi:
  [`dataset_full/flagged_images_age4plus.csv`](dataset_full/flagged_images_age4plus.csv)
- Queue kanonis gabungan catatan mahasiswa dan QC AI:
  [`dataset_full/flagged_images_ai_and_student_qc_age4plus.csv`](dataset_full/flagged_images_ai_and_student_qc_age4plus.csv)
- Penjelasan queue gabungan:
  [`dataset_full/flagged_images_ai_and_student_qc_age4plus.md`](dataset_full/flagged_images_ai_and_student_qc_age4plus.md)
- CSV internal dengan usia kronologis >=4 dan kolom QC:
  [`dataset_full/cleaned_data_age4plus_with_qc_PRIVATE.csv`](dataset_full/cleaned_data_age4plus_with_qc_PRIVATE.csv)

> File bertanda `PRIVATE` memuat informasi sensitif (misalnya tanggal lahir
> atau tanggal foto). File tersebut hanya untuk kerja internal dan tidak boleh
> diunggah ke GitHub atau Hugging Face.

## Skrip

Semua skrip ada di [`scripts/`](scripts/). Jalankan dari root proyek, misalnya:

```bash
python3 scripts/build_full_qc_registry.py
```

Skrip pembangun QC, CSV usia >=4, dan queue gabungan telah menggunakan path
proyek yang baru. Mereka tidak memodifikasi citra sumber.

## Arsip lokal recoverable

Folder lokal `trash/` berisi keluaran yang sudah digantikan dan Python cache.
Folder tersebut juga dikecualikan dari Git. Tidak ada file yang dihapus
permanen pada proses perapian ini.
