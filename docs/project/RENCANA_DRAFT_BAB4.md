# Rencana lengkap drafting Bab IV — Perancangan

**Status:** rencana kerja, bukan Bab IV yang sudah jadi; belum ada hasil eksperimen yang boleh diisi. **Acuan isi:** [`proposal PDF Fatoni`](../../Skripsi_FatoniMurfidSyaafii_235150207111014_Proposal.pdf), khususnya Bab III hlm. 30–36. **Acuan bentuk:** [`skripsi Dzaki`](../references/Skripsi_DzakiRafifMalik_215150207111004.pdf), Bab IV “Perancangan” mulai hlm. 44 (PDF hlm. 62). **Keputusan peneliti:** Bab IV Perancangan, tuning+beberapa seed, **tanpa model gabungan**. Review prasyarat: [`REVIEW_PROPOSAL_SEBELUM_BAB4.md`](REVIEW_PROPOSAL_SEBELUM_BAB4.md).

## 0. Keputusan struktur: apa sebenarnya Bab IV?

Pada skripsi Dzaki, Bab IV menjabarkan **rancangan teknis sebelum implementasi**: dataset, arsitektur, modul, aliran maju/mundur, pelatihan, inferensi, dan manualisasi. Bab V memuat implementasi, Bab VI hasil dan pembahasan. Untuk topik Fatoni, padanannya ialah rancangan pipeline OPG → praproses → EfficientNet-B4 → klasifikasi biner → evaluasi internal/lintas sumber → Grad-CAM. **Bab IV tidak boleh berisi akurasi hasil yang belum diukur atau saliency yang belum dihasilkan.**

Peneliti telah memilih pembagian seperti Dzaki: **Bab IV Perancangan, Bab V Implementasi, Bab VI Pengujian dan Pembahasan, Bab VII Penutup.** Struktur final tetap perlu sesuai panduan dan arahan pembimbing. Keputusan ini menjadi dasar semua outline di bawah.

## 1. Target dan batas pembahasan

Bab IV harus menjawab secara operasional: data versi mana yang masuk, bagaimana mutu/label/grupnya ditangani, apa bentuk input-output dan model, apa yang dilatih pada FKG UB dan IIUM, bagaimana baseline/tuning serta checkpoint dipilih tanpa melihat data uji, bagaimana **empat** evaluasi dilakukan, dan bagaimana Grad-CAM dihasilkan/dibaca. Pembaca yang mengimplementasikan rancangan harus dapat membangun pipeline yang sama tanpa menebak keputusan penting.

Bab IV **tidak mengulang Bab II** (teori umum CNN, rumus metrik panjang), **tidak mengulang Bab III** (ringkasan tahapan), **tidak berisi potongan kode panjang** (Bab V), dan **tidak memuat klaim hasil** (Bab VI). Derivasi matematis hanya digunakan untuk keputusan rancangan yang perlu diuji, bukan manualisasi seluruh lapisan MBConv EfficientNet-B4.

## 2. Peta Bab IV yang disarankan

| Bagian | Judul kerja | Fungsi utama | Syarat/kondisi |
| --- | --- | --- | --- |
| 4.1 | Karakteristik dan Pembekuan Dataset | Mendefinisikan data final, provenance, label, usia, QC, grup, serta jumlah per sumber | Angka final menunggu adjudikasi QC |
| 4.2 | Perancangan Alur Sistem | Diagram end-to-end dan antarmuka setiap tahap | Dapat didraft sekarang |
| 4.3 | Perancangan Praproses dan Pembagian Data | Transformasi, augmentasi, split per sumber, kontrol kebocoran | Aturan split dan QC dikunci |
| 4.4 | Perancangan Arsitektur EfficientNet-B4 | Backbone, classifier satu logit, tensor, bobot pralatih, loss, optimizer | Kepala/loss dikunci |
| 4.5 | Perancangan Pelatihan dan Pemilihan Model | Baseline vs tuning, checkpoint, beberapa seed, log, jadwal run | Ruang pencarian dan anggaran dikunci |
| 4.6 | Perancangan Skenario Pengujian | Empat skenario: dua internal dan dua lintas sumber | Tidak ada model gabungan |
| 4.7 | Perancangan Evaluasi Kuantitatif | Kelas positif, ambang, metrik, CI, transfer gap, error analysis | Metrik utama dikunci |
| 4.8 | Perancangan Grad-CAM | Target layer, cara memilih sampel, metadata visualisasi, batas interpretasi | Aturan sampel dikunci sebelum tes |
| 4.9 | Contoh Perhitungan dan Pemeriksaan Rancangan | Ilustrasi *toy example* serta uji konsistensi pipeline | Tidak mengandung data pasien/hasil nyata |

Nomor dan judul dapat disesuaikan panduan FILKOM/pembimbing; yang penting hubungan antarbagian tetap jelas.

### 4.1 Karakteristik dan Pembekuan Dataset

**4.1.1 Asal dan unit data.** Uraikan FKG UB (Fakultas Kedokteran Gigi Universitas Brawijaya) dan IIUM (Kulliyyah of Dentistry, International Islamic University Malaysia). Dua sumber institusional ini adalah dua cohort pengujian; folder “gabungan” hanya penyatuan administratif untuk metadata/arsip dan **tidak digunakan sebagai rezim pelatihan atau evaluasi**. Satu baris metadata = satu citra; beberapa citra dapat berasal dari grup subjek yang sama. Jelaskan bahwa `subject_group_id` bersifat konservatif dan tidak diverifikasi oleh pengenal pasien otoritatif.

**4.1.2 Alur seleksi.** Visualkan `semua umur → usia ≥18,0 → lolos integritas/OPG/duplikasi → adjudikasi QC manusia → manifest final`. Tabel 3.1 PDF memuat 1.740 citra dewasa sebelum pembersihan; dokumen dataset sekarang memuat 1.613 citra cleaned (FKG UB 319: 198 perempuan/121 laki-laki; IIUM 1.294: 832 perempuan/462 laki-laki). Tulis sebagai **angka versi saat ini**, bukan angka final setelah keputusan QC. Laporkan alasan eksklusi per tahap sebagai kategori yang saling eksklusif sehingga total dapat direkonsiliasi. Keputusan `FLAG_REVIEW` dan `LIKELY_EXCLUDE` adalah masukan review, bukan tindakan otomatis.

**4.1.3 Karakteristik data.** Rencanakan tabel jumlah citra, grup subjek, kelas, rentang usia, ukuran/resolusi, dan format per sumber, berdasarkan agregasi aman. Perlihatkan perbedaan distribusi kelas dan kualitas/acquisition secara deskriptif bila metadata memungkinkan. Jangan memakai institusi sebagai proxy etnis dan jangan menaruh tanggal lahir/tanggal foto individual di naskah publik. Catat versi manifest dan izin penggunaan privat.

**Bukti yang dibutuhkan:** manifest final, log adjudikasi QC, agregat metadata, checksum/versi dataset, dokumen izin/etik sesuai kewenangan. Bila suatu metadata tidak tersedia, tulis “tidak tersedia”, bukan perkiraan.

### 4.2 Perancangan Alur Sistem

**4.2.1 Diagram keseluruhan.** Gambar 4.1 disarankan memisahkan alur pelatihan dari inferensi: `manifest final → group-aware split → praproses train/val/test → EfficientNet-B4 → logit → loss/checkpoint` dan `checkpoint → citra uji → probabilitas/prediksi → metrik & Grad-CAM`. Tunjukkan tempat augmentasi **hanya** pada train dan tempat pembatasan akses test.

**4.2.2 Kontrak antar-komponen.** Tabel kecil: masukan (JPEG/PNG OPG dan metadata), keluaran transformasi (tensor 3×380×380), label numerik biner, keluaran model (satu logit), probabilitas sigmoid, keputusan berdasar ambang, serta keluaran evaluasi. Jika ukuran masukan atau kepala model berubah, perbarui Bab III sebelum Bab IV final.

**4.2.3 Pencegahan shortcut.** Rancang pemeriksaan border, teks/marker, framing, resolusi, dan kualitas per sumber; model dapat belajar ciri institusi alih-alih anatomi. Rancangan minimal adalah melaporkan variasi ini dan menelaah kasus salah/Grad-CAM; penghilangan marker/cropping hanya boleh dilakukan dengan aturan yang sama pada semua split, disepakati sebelum melihat skor tes.

### 4.3 Perancangan Praproses dan Pembagian Data

**4.3.1 Validasi citra.** Jelaskan pengecekan file dapat dibaca, orientasi, kanal, duplikasi hash, duplikasi visual, serta kepatuhan usia ≥18,0 dan label sumber. Keputusan manusia menentukan inklusi kasus QC. Audit ini tidak boleh menggunakan prediksi model sebagai alasan membuang foto.

**4.3.2 Transformasi deterministik.** Spesifikasikan penyesuaian area (bila dipakai, batasnya), padding simetris agar rasio aspek terjaga, resize 380×380, grayscale-ke-3-kanal, dan normalisasi yang sesuai bobot pralatih. Dokumentasikan interpolasi, nilai padding, serta urutan transformasi; jika belum dipilih, sisakan `TBD` eksplisit. Simpan contoh citra sebelum/sesudah dengan sampel berizin dan terdeidentifikasi. Hindari mengubah citra sumber.

**4.3.3 Augmentasi train saja.** Tentukan rentang rotasi, translasi, kecerahan/kontras dan probabilitasnya dari validasi/pustaka, dengan alasan anatomis; jangan otomatis memakai *horizontal flip* bila lateralisasi/marker masih bermakna. Val/test hanya mendapat transformasi deterministik. Semua angka rentang harus dicatat ketika sudah dikunci, bukan diisi semaunya dari rencana ini.

**4.3.4 Split.** Usulkan pemisahan berkelompok dan terstratifikasi per sumber dengan target sekitar 70/15/15. Pengelompokan didahulukan sehingga satu `subject_group_id` tidak lintas train/val/test; rasio tepat dapat bergeser akibat grup. Simpan satu manifest tetap yang berisi `sample_id`, sumber, label, grup, dan split. Set seed split 42 sesuai proposal, lalu audit tidak ada ID grup, hash identik, atau pasangan sangat mirip lintas split. Jika ditemukan kebocoran, perbaiki sebelum pelatihan dan version-kan manifestnya.

**4.3.5 Penggunaan split lintas sumber.** Model khusus FKG UB diuji pada FKG UB test dan IIUM test; model khusus IIUM diuji pada IIUM test dan FKG UB test. Semua subset uji dikunci sejak awal. Untuk model sumber tunggal, tidak ada contoh target yang digunakan untuk pelatihan, pemilihan checkpoint, normalisasi adaptif, atau pencarian ambang model itu. Proyek tetap dapat menyimpan folder/metadata gabungan untuk inventaris; tidak ada `gabungan_train`, `gabungan_val`, atau model pooled dalam eksperimen.

**Bukti yang dibutuhkan:** `split_manifest.csv` aman/privat, tabel jumlah citra dan grup per split×sumber×kelas, laporan nol tumpang tindih, konfigurasi transformasi.

### 4.4 Perancangan Arsitektur EfficientNet-B4

**4.4.1 Arsitektur tingkat sistem.** Gambar 4.2: input 3×380×380 → backbone EfficientNet-B4 pralatih → global pooling/fitur akhir sesuai implementasi pustaka → kepala klasifikasi → satu logit. Jelaskan asal bobot pralatih dan lapisan yang di-*fine-tune*. Jangan menggambar atau mengklaim dimensi internal yang belum dicek pada implementasi nyata.

**4.4.2 Kepala klasifikasi dan label.** Rancangan yang konsisten adalah `female=0`, `male=1` dengan satu logit. Pelatihan menggunakan `BCEWithLogitsLoss` pada logit; sigmoid digunakan ketika probabilitas diperlukan. Jika pustaka menyediakan opsi lain, pastikan persamaan dan kode tetap ekuivalen. Tentukan penggantian classifier bawaan, dropout bila digunakan, dan inisialisasi kepala. Tetapkan kelas positif sekali untuk semua metrik dan Grad-CAM.

**4.4.3 Aliran maju dan loss.** Tuliskan bentuk tensor dan persamaan ringkas `z=f_θ(x)`, `p=σ(z)`, `L=-[y log p+(1-y)log(1-p)]`, serta alasan menggunakan bentuk numerik stabil saat training. Jangan mengklaim model mempelajari representasi *domain-invariant*; tidak ada modul adversarial/GRL pada rancangan ini.

**4.4.4 Optimisasi.** Sesuaikan dengan proposal: Adam, *learning rate* awal 1×10⁻⁴ jika baseline tetap, bobot pralatih ImageNet, *fine-tuning* backbone. Parameter yang belum ada—batch size, epoch maksimum, early stopping, scheduler, weight decay, precision, grad clipping—harus ditetapkan dari kapasitas GPU/validasi dan dicatat pada tabel konfigurasi. Jangan mengisi nilai hasil perkiraan sebagai fakta pelaksanaan.

### 4.5 Perancangan Pelatihan dan Pemilihan Model

**4.5.1 Dua rezim model.** Latih satu keluarga model pada FKG UB dan satu keluarga pada IIUM, masing-masing dengan arsitektur dan prosedur sebanding. Pada setiap rezim ada baseline dan konfigurasi hasil tuning; keduanya dijalankan dengan seed pelatihan yang sama. Tidak ada pelatihan pada FKG UB+IIUM. Perbedaan ukuran data antar sumber tetap dibahas sebagai faktor interpretasi.

**4.5.2 Baseline vs tuning.** Tuning telah dipilih sebagai bagian eksperimen. Buat tabel parameter baseline, kandidat/rentang, jumlah total percobaan per sumber, serta metrik validasi pemilih. Terapkan pencarian **hanya** pada train/validation sumber masing-masing; **tidak pernah** berdasarkan test internal maupun cross-source. Pilih konfigurasi tuned final menurut aturan pra-tetap, kemudian kunci sebelum tes. Jelaskan apakah anggaran pencarian sama di kedua sumber; bila tidak, alasannya dicatat. Keputusan yang masih terbuka adalah *apa* yang dituning dan *berapa* anggaran eksperimennya, bukan apakah tuning dilakukan.

**4.5.3 Seed dan checkpoint.** Rekomendasi: satu split tetap (seed split 42), tiga seed pelatihan yang dinyatakan eksplisit dan identik antar rezim/konfigurasi. Simpan checkpoint terbaik per run berdasarkan metrik validasi yang ditentukan, bukan berdasarkan skor tes. Laporkan **semua** seed, rerata dan dispersi; jangan hanya memilih seed terbaik setelah melihat hasil. Catat keterbatasan nondeterminisme GPU bila ada.

**4.5.4 Log dan audit.** Log minimum: versi data/split, seed, konfigurasi, epoch, train/val loss, metrik validasi, checkpoint, waktu/GPU bila relevan, versi kode/pustaka, dan alasan run gagal. Jika eksperimen diulang karena bug, catat run yang dibatalkan secara transparan.

### 4.6 Perancangan Skenario Pengujian

Matriks final rancangan berisi **empat skenario**. Semua data uji adalah subset beku dan semua baris memakai aturan metrik/ambang yang sama; model FKG dan IIUM tidak melihat target saat training/selection.

| ID | Model dilatih/divalidasi pada | Dievaluasi pada | Tujuan |
| --- | --- | --- | --- |
| E1 | FKG UB | FKG UB test | Internal FKG UB |
| E2 | FKG UB | IIUM test | Lintas sumber FKG UB→IIUM |
| E3 | IIUM | IIUM test | Internal IIUM |
| E4 | IIUM | FKG UB test | Lintas sumber IIUM→FKG UB |

Untuk tiap baris simpan jumlah citra/grup/kelas dan versi checkpoint. Dengan **dua konfigurasi final × tiga seed × dua sumber pelatihan**, terdapat **12 run final** dan **24 baris evaluasi seed-level** (4 skenario×2×3). Percobaan selama pencarian hyperparameter adalah **tambahan**, belum termasuk hitungan tersebut. Tiga seed mengikuti rencana pada PDF; bila peneliti menetapkan jumlah lain, hitungan direvisi sebelum eksperimen.

**Transfer gap** harus didefinisikan sebelum tes, misalnya balanced accuracy internal sumber dikurangi balanced accuracy saat model yang sama diuji di sumber target (E1−E2; E3−E4). Dua test set berbeda; gap adalah selisih observasional yang juga dipengaruhi perbedaan kasus dan komposisi, bukan estimasi kausal *domain shift*.

### 4.7 Perancangan Evaluasi Kuantitatif

**4.7.1 Metrik.** Kunci satu metrik primer (rekomendasi **balanced accuracy**, karena ketidakseimbangan kelas dan klaim §3.2.4). Sekunder: accuracy, precision, recall/sensitivity untuk kelas positif, specificity untuk kelas negatif, F1, AUROC, dan confusion matrix. Jika pembimbing memilih primer lain, revisi Bab II–III dan tabel hasil secara seragam. Jelaskan kasus AUROC tidak terdefinisi pada test subset satu kelas; jangan memaksakan angka.

**4.7.2 Ambang.** Laporkan AUROC dari skor kontinu. Untuk metrik berbasis kelas, pakai 0,5 sebagai baseline atau satu ambang hasil validasi sumber yang dikunci **sebelum** test; tulis pilihan final. Tidak boleh mengoptimalkan ambang pada test internal/IIUM/FKG target.

**4.7.3 Ringkasan multi-seed dan ketidakpastian.** Simpan nilai tiap seed, rerata dan SD/rentang; bila ukuran data/grup cukup, hitung CI dengan bootstrap resampling **grup subjek**, bukan gambar independen. Jelaskan level resampling, jumlah bootstrap, dan apakah CI merefleksikan variasi sampel saja atau juga antar-seed. Bila belum layak, laporkan dispersi seed dan ukuran sampel tanpa CI yang tidak valid. Laporan per kelas dan per sumber tetap wajib; tidak ada skor model gabungan yang perlu diurai.

**4.7.4 Analisis kesalahan.** Siapkan tabel FP/FN menurut sumber, usia terkelompok bila ukuran memadai dan izin mendukung, serta kondisi citra/QC yang telah disetujui. Analisis subgroup bersifat eksploratif; tetapkan batas minimum sel dan privasi. Jangan menyebut perbedaan sebagai efek jenis kelamin/etnis/perangkat tanpa desain kausal.

**Rancangan tabel Bab VI, bukan hasil Bab IV:** `ID skenario | konfigurasi | seed | n/grup | balanced acc | acc | precision | recall | specificity | F1 | AUROC | CI/SD | checkpoint`. Pada Bab IV cukup tampilkan format dan definisinya, tanpa angka hasil.

### 4.8 Perancangan Grad-CAM

**4.8.1 Titik dan target.** Tentukan lapisan konvolusional akhir yang benar-benar ada dalam implementasi EfficientNet-B4 dan target skor untuk kelas yang divisualisasikan. Dengan satu logit, definisikan secara konsisten skor target kelas positif dan negatif; dokumentasikan apakah heatmap dibuat untuk **kelas prediksi** atau **kelas sebenarnya**. Jangan menukar keduanya antar-sampel.

**4.8.2 Pemilihan sampel pra-tetap.** Tetapkan jumlah dan cara memilih contoh per sumber, label, benar/salah, serta baseline/tuned. Idealnya gunakan aturan reproduksibel, misalnya semua salah klasifikasi jika sedikit dan sampel benar terpilih dengan seed tetap; batasi berdasarkan kapasitas dan privasi. Hindari memilih hanya heatmap yang terlihat “bagus” setelah melihat hasil.

**4.8.3 Keluaran yang disimpan.** ID anonim, sumber, split, label sumber, prediksi, probabilitas, status benar/salah, checkpoint/seed, citra praproses, heatmap, overlay, dan parameter normalisasi visual. Gambar untuk laporan harus aman dari identitas langsung dan sesuai izin. Deskripsikan fokus visual secara objektif: dentoalveolar, mandibula, maksila, border, marker/latar; tanpa diagnosis atau klaim anatomi kausal.

**4.8.4 Batas tafsir.** Grad-CAM adalah saliency kasar. Tanpa anotasi ROI dan validasi ahli, kalimat kesimpulan dibatasi pada “peta aktivasi tampak terkonsentrasi…”; tidak menjadi bukti pasti bahwa model menggunakan struktur biologis tertentu. Heatmap pada border/marker menjadi sinyal kemungkinan shortcut untuk investigasi, bukan bukti tunggal.

### 4.9 Contoh Perhitungan dan Pemeriksaan Rancangan

Ikuti **fungsi pedagogis** manualisasi Dzaki, bukan menyalin puluhan halaman turunan jaringan. Buat satu contoh sintetis yang transparan: satu-dua logit → sigmoid → BCE → ambang → TP/TN/FP/FN → balanced accuracy/F1. Angka contoh wajib diberi label **ilustrasi buatan**, bukan hasil pasien/dataset. Tambahkan uji bentuk tensor, pemetaan kelas, pembalikan label, dan verifikasi tidak ada item/grup lintas split. Manualisasi MBConv dan backprop seluruh EfficientNet-B4 hanya dikerjakan jika pembimbing mengharuskannya; secara teknis itu akan panjang dan tidak menambah kejelasan rancangan utama.

## 3. Gambar, tabel, dan lampiran yang perlu disiapkan

| Artefak | Isi minimal | Sumber/gate |
| --- | --- | --- |
| Gambar 4.1 alur sistem | QC/freeze → split → train/val/test → model → evaluasi/Grad-CAM | Dapat dibuat sebagai skema sekarang |
| Gambar 4.2 rancangan model | Input 3×380×380, backbone B4, kepala satu logit, sigmoid saat inferensi | Cek API/implementasi final |
| Gambar 4.3 matriks eksperimen | Dua sumber pelatihan, masing-masing panah internal dan lintas | Empat skenario terkunci |
| Tabel 4.1 provenance data | Raw dewasa, cleaned, QC final, distribusi kelas/grup per sumber | QC final |
| Tabel 4.2 split | Jumlah train/val/test × sumber × label dan grup | Manifest beku |
| Tabel 4.3 transformasi | Urutan dan parameter train vs val/test | Konfigurasi dibekukan |
| Tabel 4.4 konfigurasi pelatihan | Bobot, optimizer, LR, batch, epoch, seed, checkpoint, ruang tuning | Anggaran tuning/GPU |
| Tabel 4.5 skenario E1–E4 | Train/val/test dan apakah target pernah dilihat | Empat skenario terkunci |
| Tabel 4.6 format evaluasi | Metrik, kelas positif, ambang, CI/SD, definisi gap | Metrik dikunci |
| Lampiran privat | Manifest split, keputusan QC, checksum, versi kode, log run | Akses terbatas; tanpa DOB publik |

Gambar/tabel harus dirujuk dalam paragraf yang menjelaskan *mengapa* pilihan rancangan dibuat; jangan hanya ditempel. Nomor final mengikuti urutan aktual naskah.

## 4. Cara menulis agar Bab IV terasa “seperti Dzaki”, tetapi tetap milik Fatoni

1. Awali bab dengan 2–3 paragraf yang menyambungkan Bab II–III ke rancangan teknis dan menyebut ruang lingkup bab.
2. Pada setiap subbab, mulai dari tujuan komponen, lalu data/masukan, transformasi/keputusan, keluaran, serta alasan/risiko. Paragraf jangan terpecah menjadi satu kalimat pendek tanpa kebutuhan.
3. Letakkan diagram/tabel setelah konteksnya, kemudian bahas 2–3 temuan desain yang pembaca harus lihat; hindari mengulang legenda tabel kata demi kata.
4. Pakai kata **“dirancang”** untuk protokol yang belum dijalankan, **“diimplementasikan”** hanya setelah Bab V terbukti, dan **“menunjukkan”** hanya untuk hasil Bab VI yang benar-benar ada.
5. Jangan menyalin modul Dzaki (K-Means, GRL, pseudo-domain, Kuhn–Munkres, NIDS) karena topik dan model ini tidak menggunakannya. Ambil kedalaman dan urutan penjelasan desainnya.
6. Setiap subbab berakhir dengan kaitan ke komponen berikutnya agar alur terbaca sebagai satu sistem, bukan daftar alat.

## 5. Urutan drafting yang realistis

**Fase A — dapat dimulai sekarang:** tulis kerangka Bab IV, pengantar, alur sistem, konsep arsitektur B4, formulasi satu logit/BCE, kerangka evaluasi, dan batas Grad-CAM. Beri penanda `[PERLU DIKUNCI]` hanya pada rincian data/QC, parameter tuning, dan aturan statistik yang belum ditetapkan. Tidak ada angka hasil.

**Fase B — sebelum pelatihan:** revisi Bab I–III agar konsisten dengan Bab IV Perancangan, baseline+tuning, dan empat skenario tanpa pooled; kunci metrik primer, kelas positif, ambang, aturan split/seed, ruang dan anggaran tuning, serta rencana sampel Grad-CAM. Tetapkan daftar konfigurasi eksperimen pra-tes.

**Fase C — setelah data dibekukan:** isi Tabel 4.1–4.2 dengan agregat manifest final, selesaikan diagram dan tabel pelatihan/skenario, audit konsistensi Bab III↔IV. Baru kemudian implementasi Bab V serta eksekusi eksperimen.

**Fase D — setelah hasil ada:** hasil tiap seed, matriks metrik, gap, error analysis, dan Grad-CAM nyata ditulis di Bab VI. Bab IV hanya diralat bila implementasi sah memang menyimpang dari rencana, disertai jejak alasan; tidak mengubah metode diam-diam agar cocok dengan skor tes.

## 6. Checklist penerimaan draft Bab IV

- [ ] Struktur Bab IV disetujui pembimbing/panduan; tidak tertukar dengan bab hasil.
- [ ] Setiap jumlah data ditandai tahapnya (awal, cleaned, final QC); total/kelas/grup konsisten.
- [ ] Tidak ada data pasien pribadi atau tanggal individual di naskah/lampiran publik.
- [ ] Kelas positif, bentuk keluaran model, loss, dan ambang sejalan di Bab II–IV.
- [ ] Transformasi dan augmentasi train/val/test dibedakan jelas.
- [ ] Split group-aware dan tes tertutup; manifest versi tetap serta audit leakage tersedia.
- [ ] Bab III dan IV sama-sama berisi dua rezim model serta empat skenario tes; tidak ada pelatihan pooled.
- [ ] Tuning, seed, checkpoint, metrik primer, CI/gap punya aturan sebelum pengujian.
- [ ] Pemilihan Grad-CAM reproducible, menyertakan prediksi benar/salah dan dua sumber.
- [ ] Tidak ada klaim “domain-invariant”, efek etnis kausal, atau bukti anatomi definitif.
- [ ] Semua diagram/tabel dijelaskan; angka ilustrasi dibedakan dari hasil nyata.
- [ ] Bab IV menyambung Bab V dan Bab VI tanpa menduplikasi keduanya.

## 7. Detail yang masih perlu dikunci sebelum draft penuh

1. Siapa reviewer akhir untuk 97 kandidat QC yang masih berada di dataset dewasa, dan kapan keputusan/manifest final diterbitkan?
2. Parameter apa yang masuk tuning (misalnya LR, weight decay, batch, augmentasi), berapa batas percobaan per sumber, dan apa aturan seleksi dari validasi?
3. Apakah **tiga seed pelatihan** sesuai PDF menjadi jumlah final; mana saja nilai seed-nya? Satu seed 42 untuk split tetap dapat dipertahankan.
4. Apakah balanced accuracy disetujui sebagai metrik primer, dan apakah ambang prediksi tetap 0,5 atau ditentukan dari validasi sumber?
5. Berapa epoch maksimum/patience, serta berapa contoh Grad-CAM per sumber×kelas×status benar/salah yang layak ditampilkan?

Keputusan bab, tuning, dan tanpa pooled sudah diterima; daftar di atas menentukan isi teknis finalnya. Sampai itu dikunci, penanda `[PERLU DIKUNCI]` tetap digunakan, tanpa mengisi angka atau hasil buatan.
