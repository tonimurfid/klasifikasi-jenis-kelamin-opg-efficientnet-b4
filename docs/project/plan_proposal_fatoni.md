# Planning Proposal Skripsi Fatoni

Status: rancangan plan sebelum drafting
Template acuan: `Template-ProposalSkripsi-v3.0`
Panduan substansi: `Panduan Skripsi Filkom UB v3.0`

## 1. Keputusan desain yang dipakai untuk drafting awal

- Program studi/bidang: Teknik Informatika – Komputasi Cerdas.
- Tipe penelitian: nonimplementatif – analitik/eksperimen.
- Topik: estimasi jenis kelamin biologis dari radiograf panoramik gigi dewasa.
- Dataset: UB dan IIUM, dengan evaluasi lintas populasi.
- Model utama: EfficientNet-B4 berbasis transfer learning.
- Model pembanding sementara: ResNet-50 dengan pipeline dan split yang sama. Ini diperlukan agar proposal selaras dengan indikator khusus KC yang meminta minimal dua algoritme/metode pada eksperimen.
- Explainability: Grad-CAM sebagai analisis tambahan, bukan bukti kausal.
- Unit split: pasien, bukan citra, untuk mencegah leakage.
- Hasil yang direncanakan: analisis performa internal, eksternal/cross-population, analisis kinerja komputasi, dan analisis pola aktivasi Grad-CAM.

Judul kerja:

> Estimasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4 dengan Validasi Lintas Populasi dan Grad-CAM

Judul ini masih dapat diringkas setelah pembimbing mengunci apakah ResNet-50 dan Grad-CAM harus muncul di judul.

## 2. Struktur proposal sesuai template

### Bagian awal

1. Sampul proposal.
2. Daftar isi.
3. Daftar tabel.
4. Daftar gambar.
5. Daftar lampiran.

### Bab 1 Pendahuluan

1.1 Latar Belakang

- konteks identifikasi forensik dan kebutuhan estimasi jenis kelamin;
- relevansi gigi/rahang dan OPG;
- keterbatasan pendekatan manual dan variasi antar-pengamat;
- peluang CNN/deep learning;
- masalah generalisasi lintas populasi, institusi, perangkat, dan protokol;
- alasan memilih EfficientNet-B4;
- celah penelitian: evaluasi UB–IIUM, patient-level split, analisis performa komprehensif, komputasi, dan Grad-CAM;
- penegasan masalah dan arah penelitian.

1.2 Rumusan Masalah

Pertanyaan sementara:

1. Bagaimana penerapan EfficientNet-B4 dan model pembanding untuk mengestimasi jenis kelamin biologis berdasarkan OPG dewasa?
2. Bagaimana perbandingan performa kedua model pada validasi internal dan pengujian lintas populasi UB–IIUM?
3. Bagaimana karakteristik kinerja komputasi kedua model ditinjau dari waktu inferensi, penggunaan memori, dan kebutuhan sumber daya?
4. Bagaimana pola aktivasi Grad-CAM pada prediksi benar dan salah serta perbedaannya antar-populasi?

1.3 Tujuan

Tujuan harus berupa pernyataan yang paralel dengan empat rumusan masalah di atas.

1.4 Manfaat

- manfaat metodologis untuk evaluasi model computer vision pada domain radiograf;
- manfaat praktis sebagai bukti awal potensi alat bantu analisis forensik;
- manfaat akademik untuk kajian generalisasi lintas populasi dan interpretabilitas.

Tidak menulis “memenuhi syarat gelar” sebagai manfaat substansial.

1.5 Batasan Masalah

- subjek dewasa dan label jenis kelamin biologis biner sesuai metadata;
- objek hanya OPG dari sumber UB dan IIUM yang memenuhi kriteria kualitas;
- split berdasarkan pasien;
- EfficientNet-B4 sebagai model utama dan ResNet-50 sebagai pembanding sementara;
- tidak mengklaim diagnosis klinis atau identifikasi individu;
- Grad-CAM dibatasi sebagai visualisasi perhatian model;
- generalisasi dibatasi pada dua sumber data yang tersedia;
- detail etik, anonimisasi, dan izin mengikuti status aktual dataset.

1.6 Sistematika Pembahasan

Menjelaskan Bab 1–3 proposal dan rencana bab hasil/pembahasan pada laporan akhir.

### Bab 2 Landasan Kepustakaan

2.1 Radiograf panoramik gigi dan estimasi jenis kelamin biologis

2.2 Variasi biologis dan faktor yang dapat memengaruhi OPG

2.3 Deep learning dan convolutional neural network

2.4 Transfer learning untuk citra medis

2.5 EfficientNet dan EfficientNet-B4

2.6 ResNet-50 sebagai model pembanding

2.7 Preprocessing dan augmentasi citra radiograf

2.8 Evaluasi klasifikasi biner: confusion matrix, accuracy, precision, recall/sensitivity, specificity, F1, balanced accuracy, AUROC, AUPRC, dan confidence interval

2.9 Validasi eksternal, domain shift, dan cross-population evaluation

2.10 Grad-CAM dan batas interpretasi visual

2.11 Penelitian terdahulu

- tabel sintesis: penulis/tahun, populasi, dataset, metode, evaluasi, hasil, keterbatasan;
- penelitian deep learning pada OPG;
- penelitian estimasi sex/age dan interpretabilitas;
- posisi penelitian Fatoni.

2.12 Kerangka pemikiran dan hipotesis/dugaan analitik (bila diperlukan)

Hipotesis tidak boleh dibuat terlalu kuat. Bentuk awal yang aman: model dapat menunjukkan performa terukur pada validasi internal, tetapi performa eksternal dapat berubah karena domain shift.

### Bab 3 Metodologi

3.1 Tipe penelitian

Menetapkan nonimplementatif–analitik/eksperimen, artefak utama berupa hasil analisis, dan model sebagai instrumen analisis.

3.2 Strategi dan tahapan penelitian

Diagram alir:

1. studi literatur dan konstruksi kasus;
2. persiapan izin/etik dan audit dataset;
3. quality control dan definisi unit pasien;
4. patient-level split;
5. preprocessing dan augmentasi training;
6. pelatihan EfficientNet-B4 dan ResNet-50;
7. evaluasi internal;
8. evaluasi lintas populasi UB→IIUM dan IIUM→UB;
9. analisis metrik/statistik dan komputasi;
10. Grad-CAM dan analisis error;
11. sintesis hasil dan kesimpulan.

3.3 Objek, populasi, dan sumber data

- definisi OPG dan subjek dewasa;
- asal institusi, jumlah pasien/citra, distribusi kelas, dan metadata yang tersedia;
- kriteria inklusi/eksklusi;
- validitas label;
- duplikasi/serial image audit;
- etik, anonimisasi, dan keamanan data.

3.4 Rancangan eksperimen

- internal split pada masing-masing populasi;
- external test dua arah UB→IIUM dan IIUM→UB;
- stratifikasi level pasien;
- tidak menggunakan external test untuk tuning;
- seed, repeated runs atau bootstrap bila ukuran data memungkinkan;
- pencatatan perangkat/protokol sebagai potensi domain confounder.

3.5 Preprocessing dan augmentasi

- quality control;
- cropping/resizing dengan perhatian pada aspect ratio;
- grayscale handling;
- normalisasi pretrained backbone;
- augmentasi hanya pada training;
- transformasi realistis dan larangan transformasi yang merusak anatomi.

3.6 Model dan konfigurasi pelatihan

- EfficientNet-B4: bobot pretrained, input, classifier head, freezing/fine-tuning;
- ResNet-50: konfigurasi pembanding yang sepadan;
- loss, optimizer, learning rate, batch size, epoch, scheduler, early stopping, checkpoint;
- hardware, framework, versi library, seed;
- parameter yang disamakan dan parameter yang berbeda.

3.7 Teknik evaluasi

- confusion matrix;
- accuracy, precision, recall/sensitivity, specificity, F1, balanced accuracy;
- AUROC dan AUPRC bila imbalance relevan;
- confidence interval 95% dan unit resampling level pasien;
- perbandingan model dan domain;
- analisis error per kelas/populasi.

3.8 Analisis kinerja komputasi

- waktu training;
- waktu inferensi per citra/batch;
- penggunaan GPU/CPU dan memori;
- ukuran parameter/model bila relevan;
- prosedur pengukuran dan hardware yang digunakan.

3.9 Grad-CAM

- layer target;
- prediksi benar/salah;
- overlay pada OPG;
- kategori region secara deskriptif;
- perbandingan antar-populasi;
- batasan interpretasi dan opsi occlusion/ROI bila data memungkinkan.

3.10 Perangkat pendukung dan jadwal penelitian

- perangkat keras;
- framework/library;
- perangkat lunak analisis;
- jadwal maksimal satu semester sesuai panduan.

## 3. Output drafting

Draft pertama akan menghasilkan:

- isi proposal Bab 1–3 dalam bahasa Indonesia akademik;
- placeholder eksplisit untuk jumlah data, izin etik, perangkat, dan parameter yang belum tersedia;
- sitasi author-year yang konsisten dengan Harvard–Anglia;
- tabel penelitian terdahulu dan tabel desain eksperimen;
- diagram alir metodologi;
- daftar referensi awal yang metadata-nya akan diverifikasi sebelum final.

## 4. Gate sebelum drafting penuh

Hal yang perlu dikunci sebelum atau selama drafting:

1. Apakah ResNet-50 disetujui sebagai pembanding, atau pembimbing memiliki baseline lain?
2. Apakah jumlah pasien/citra UB dan IIUM sudah tersedia?
3. Apakah status etik dan izin penggunaan kedua dataset sudah jelas?
4. Apakah analisis Grad-CAM wajib atau hanya analisis tambahan?
5. Apakah judul tetap menyebut validasi lintas populasi dan Grad-CAM?

Jika belum ada jawaban, drafting tetap dapat dimulai dengan asumsi sementara yang ditandai `[PERLU DIKONFIRMASI]`.
