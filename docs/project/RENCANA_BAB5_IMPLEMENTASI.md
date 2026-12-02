# Rencana Bab V dan Implementasi Eksperimen

Pembaruan 29 Oktober 2026: hasil eksperimen aktual telah diterima dan diperiksa. Draf naskah tersedia pada [Bab V Implementasi](../skripsi/chapters/bab5_implementasi_draft.md), sedangkan pemeriksaan artefak, bahan Bab VI, dan keterbatasan dicatat pada [Audit Hasil Eksperimen](ANALISIS_HASIL_EKSPERIMEN_20261029.md). Bagian rencana di bawah dipertahankan sebagai riwayat, bukan pernyataan bahwa eksperimen masih belum dijalankan.

Tanggal: 23 Oktober 2026. Acuan naskah adalah `Skripsi_FatoniMurfidSyaafii_235150207111014_P1.pdf`, SHA-256 `6cc7a5ee0804f6aa77b023c9ae0a6b5a19336ad301dfe5557a95e968987a08ce`. Dokumen ini merupakan rencana kerja internal untuk menyusun Bab V berdasarkan implementasi yang akan dibuat. Nama berkas, jalur proyek, dan status pekerjaan di sini tidak otomatis dimasukkan ke narasi skripsi.

Pembaruan pelaksanaan: tahap A–B telah dibuat dan diperiksa menggunakan CPU pada 23 Oktober 2026. Bukti, batas pemeriksaan, dan tahap berikutnya dirangkum pada [Progres Tahap A–B](PROGRES_BAB5_TAHAP_A_B_20261023.md). Struktur dan urutan di bawah tetap menjadi rencana untuk komponen lanjutan.

Pembaruan penyiapan kode berikutnya: trainer, tuning, registry pengembangan, evaluator, agregasi, dan Grad-CAM telah disiapkan serta diperiksa memakai integrasi sintetis. Rincian ada pada [Progres Pipeline Bab V](PROGRES_PIPELINE_BAB5_20261023.md). Peneliti menjalankan eksperimen aktual pada server mengikuti [runbook](../../implementation/RUNBOOK_GPU.md).

## 1. Arah Bab V

Bab V berjudul **Implementasi**. Bab IV telah menjelaskan rancangan; Bab V menunjukkan penerapan rancangan tersebut dalam program, konfigurasi yang benar-benar dipakai, serta pemeriksaan bahwa program menjalankan prosedur penelitian. Skor pengujian E1–E4, kurva hasil eksperimen, analisis perubahan performa, dan interpretasi peta Grad-CAM menjadi pembahasan Bab VI.

Pola penyajian mengikuti Bab V Dzaki: pengantar fungsi komponen, cuplikan kode bernomor, lalu penjelasan proses utama. Komponen yang dibahas disesuaikan dengan klasifikasi citra menggunakan EfficientNet-B4. Rincian klasterisasi, label domain semu, dan klasifikator domain dari metode Dzaki tidak menjadi komponen penelitian ini.

Semua kode eksperimen baru ditempatkan dalam `implementation/`. Konfigurasi disimpan dalam YAML. Folder `scripts/` yang sudah ada tetap menjadi tempat utilitas pengolahan arsip dan penyusunan dokumen. Penulisan isi Bab V dilakukan bertahap setelah komponen terkait telah berjalan dan diperiksa, sehingga uraian kode dan nilai konfigurasi dapat ditelusuri ke implementasi nyata.

## 2. Keputusan yang menjadi acuan

| Komponen | Acuan implementasi |
| --- | --- |
| Data skripsi | Rilis dewasa usia ≥18,0 tahun, termasuk tepat 18,0; 1.573 citra |
| Model sumber | Dua jalur: FKG UB dan IIUM, masing-masing dikembangkan dari latih/validasi sumber sendiri |
| Arsitektur | EfficientNet-B4 pralatih ImageNet, seluruh parameter dilatih melalui *fine-tuning*, kepala satu *logit* |
| Masukan | 380 × 380 piksel, tiga kanal dari *grayscale*, *padding* simetris untuk mempertahankan cakupan |
| Label | Perempuan = 0; laki-laki = 1 |
| Fungsi objektif | BCE berbasis *logit* tanpa pembobotan kelas; sigmoid untuk probabilitas |
| Pengoptimasi | Adam |
| Pembagian | Satu pembagian tetap dengan target 70%/15%/15%, stratifikasi sumber dan label pada kelompok utuh |
| *Seed* pembagian | 20260929; pembagian yang tersedia langsung dibaca dari manifest |
| *Seed* pencarian | 8128 pada semua kandidat dan kedua sumber |
| *Seed* final | 1103, 2207, 3301 pada kedua konfigurasi dan kedua sumber |
| Pemilihan model | *Balanced accuracy* validasi sumber; BCE validasi dan *epoch* sebagai pemecah seri |
| Prediksi | Sigmoid dengan ambang tetap 0,5 |
| Evaluasi | Empat skenario E1–E4; *baseline* dan konfigurasi terpilih; tiga *seed* |
| Analisis | Deskriptif: skor per *seed*, rerata, simpangan baku, dan selisih internal–lintas sumber |
| Grad-CAM | Delapan citra yang sudah dipilih; *seed* final pertama; target mengikuti label acuan |

Rilis dan pembagian yang dipakai:

- Citra: `dataset_filtered_final/`, menggunakan subfolder sumber `fkg_ub/` dan `iium/`.
- Manifest inklusi: `dataset_filtered_final/freeze_manifest.csv`.
- Manifest pembagian: `docs/project/assets/adult_split_20260929/split_manifest.csv`.
- Ringkasan pembagian: `docs/project/assets/adult_split_20260929/split_summary.json`.
- Pilihan visualisasi: `docs/project/assets/adult_split_20260929/gradcam_examples.csv`.

| Sumber | Latih P/L | Validasi P/L | Uji P/L | Jumlah |
| --- | ---: | ---: | ---: | ---: |
| FKG UB | 137/82 | 29/18 | 29/18 | 313 |
| IIUM | 562/320 | 120/69 | 120/69 | 1.260 |

`combined/` adalah salinan inventaris citra dari kedua sumber. Pemuat data menggunakan satu lokasi per citra pada subfolder sumber agar citra tidak dihitung dua kali. Terdapat 1.505 kelompok konservatif; angka ini tidak dinyatakan sebagai jumlah pasien terverifikasi.

Hash manifest yang telah diperiksa untuk rencana ini:

| Berkas | SHA-256 |
| --- | --- |
| Manifest inklusi | `d0cdadf3f8ff3c9d316f362a3048f81fc0ae44ee3b6d3b43dc401c1da9796ad3` |
| Manifest pembagian | `a18862b353691d9353cda5e1f47117076045fba4e5937b783a7889362c5825f0` |
| Pilihan Grad-CAM | `3a9fb73859187e5558fcf7b4998c6c33d3b046ee50991ed8843398372d98ee60` |

Gunakan nilai manifest dan ringkasan aktual ini saat membuat konfigurasi. Catatan lama `PROTOKOL_SPLIT_DAN_SEED_20260929.md` memuat salah salin hash manifest inklusi pada paragraf awal; `DATASET_SKRIPSI_FINAL.md` juga merupakan catatan sebelum pembagian 29 September. Keduanya tidak digunakan untuk menimpa hash atau status pembagian yang telah diperiksa.

## 3. Susunan Bab V yang direncanakan

### 5.1 Lingkungan dan Konfigurasi Implementasi

**5.1.1 Perangkat Keras dan Perangkat Lunak.** Jelaskan perangkat yang benar-benar digunakan: GPU NVIDIA L40 yang tersedia, CPU, RAM, sistem operasi, Python, PyTorch, Torchvision, serta versi CUDA/cuDNN. Lengkapi berdasarkan catatan eksekusi pada server eksperimen. Versi pustaka dan kapasitas aktual perangkat belum diisi dari perkiraan.

**5.1.2 Pengelolaan Konfigurasi Eksperimen.** Jelaskan cara program membaca YAML dan memvalidasi sumber, lokasi manifest, hiperparameter, *seed*, serta tahap eksekusi. Nilai yang dipakai disalin sebagai konfigurasi efektif pada setiap percobaan. Tampilkan cuplikan YAML yang ringkas dan sudah dibekukan, bukan seluruh berkas konfigurasi.

**5.1.3 Pengendalian Keacakan.** Jelaskan pengaturan Python, NumPy, PyTorch CPU/CUDA, pekerja dan generator `DataLoader`, serta komponen acak jaringan. Pengaturan proses diterapkan sebelum inisialisasi CUDA. Pelatihan pada tiga *seed* memakai manifest pembagian yang sama.

Bukti yang diperlukan: ringkasan lingkungan aktual, konfigurasi efektif, hash manifest, serta cuplikan fungsi konfigurasi dan pengaturan *seed*.

### 5.2 Implementasi Pemrosesan dan Pemuatan Data

**5.2.1 Pembacaan Metadata dan Pembagian Beku.** Gabungkan manifest inklusi, metadata sumber, dan manifest pembagian berdasarkan identitas citra. Periksa konsistensi sumber, label, SHA-256, dan kelompok. Baca penetapan `train`, `val`, atau `test` yang telah tersedia. Tidak diperlukan pengacakan ulang pembagian ketika memulai *run* baru.

**5.2.2 Implementasi Praproses dan Augmentasi.** Jelaskan orientasi, *padding* simetris, perubahan ukuran, replikasi tiga kanal, dan normalisasi sesuai bobot pralatih. Uraikan urutan transformasi acak pada data latih dan transformasi deterministik pada validasi/uji. Sertakan contoh transformasi dari bagian latih untuk memperlihatkan cakupan citra yang dipertahankan.

**5.2.3 Implementasi Kelas Dataset dan DataLoader.** Kelas dataset mengembalikan tensor, label numerik, dan identitas citra untuk pencatatan. `DataLoader` latih menggunakan pengacakan terkontrol; validasi dan uji menggunakan urutan tetap. Jelaskan ukuran *batch*, jumlah pekerja, dan perilaku *batch* terakhir yang benar-benar dipakai. Seluruh sampel validasi/uji harus diprediksi tepat sekali.

Bukti yang diperlukan: hitungan per sumber/kelas/bagian, pemeriksaan kelompok, contoh bentuk tensor, cuplikan kelas dataset dan transformasi, serta ringkasan pemeriksaan integritas. Pembersihan data yang telah dijelaskan pada Bab IV cukup dirujuk; tidak perlu menjalankan QC baru sebagai syarat menulis komponen ini.

### 5.3 Implementasi Model EfficientNet-B4

**5.3.1 Pemuatan Bobot Pralatih dan Penyesuaian Kepala.** Jelaskan identitas bobot pralatih yang telah diverifikasi. Ganti lapisan linear akhir menjadi satu keluaran; pertahankan agregasi dan *dropout* yang disepakati. Periksa aliran tensor dengan masukan 3 × 380 × 380 dan keluaran satu *logit* per citra.

**5.3.2 Fungsi Objektif dan Pengoptimasi.** Tampilkan penerapan `BCEWithLogitsLoss` dan Adam. Label diubah ke bentuk dan tipe yang sesuai dengan keluaran model. Perhitungan BCE menerima *logit* secara langsung; probabilitas disiapkan ketika evaluasi diperlukan.

**5.3.3 Propagasi Maju dan Mundur dalam Program.** Tampilkan satu langkah pelatihan: mengosongkan gradien, menjalankan model, menghitung BCE, melakukan propagasi mundur, dan memperbarui parameter. Jelaskan perpindahan mode pelatihan dan evaluasi, terutama BN, *dropout*, dan *stochastic depth*. Laporkan pemeriksaan bahwa gradien mencapai kepala dan ekstraktor fitur.

Bukti yang diperlukan: ringkasan model, jumlah parameter total/dapat dilatih, bentuk tensor, fungsi pembangunan model, serta pemeriksaan gradien. Operasi MBConv menggunakan implementasi pustaka; penjelasan kode berfokus pada penerapannya untuk penelitian ini.

### 5.4 Implementasi Pelatihan dan Penyesuaian Hiperparameter

**5.4.1 Pelatihan dan Validasi per Epoch.** Jelaskan iterasi *batch*, agregasi BCE, prediksi validasi, penghentian dini, dan pencatatan. BCE per *epoch* dirata-ratakan berdasarkan jumlah sampel agar *batch* terakhir yang lebih kecil tidak mendapat bobot berlebihan.

**5.4.2 Pemilihan dan Penyimpanan Checkpoint.** Jelaskan aturan pemilihan berdasarkan *balanced accuracy* validasi sumber tertinggi, lalu BCE terendah dan *epoch* terawal. Simpan keadaan yang diperlukan untuk memuat kembali model dan melanjutkan percobaan secara terdokumentasi.

**5.4.3 Pencarian Hiperparameter per Sumber.** Jalankan empat kandidat awal secara terpisah untuk FKG UB dan IIUM memakai *seed* 8128. Dokumentasikan konfigurasi, status percobaan, *epoch checkpoint*, dan kriteria pemilihan. Tabel penentuan konfigurasi berdasarkan validasi dapat disajikan sebagai bukti proses; perbandingan skor uji dibahas pada Bab VI.

**5.4.4 Pelatihan Final dengan Tiga Seed.** Muat ulang inisialisasi pralatih untuk setiap *seed* final pada *baseline* dan konfigurasi terpilih. Sertakan aturan ketika konfigurasi terpilih identik dengan *baseline*: hasil yang sama diberi keterkaitan yang jelas dan tidak diperlakukan sebagai dua percobaan independen.

Bukti yang diperlukan: cuplikan fungsi pelatihan/validasi, pengelola *checkpoint*, pencarian kandidat, dan register percobaan. Grafik kinerja atau kesimpulan apakah tuning meningkatkan generalisasi ditempatkan pada Bab VI.

### 5.5 Implementasi Prediksi dan Evaluator

**5.5.1 Prediksi Empat Skenario.** Muat *checkpoint* final, aktifkan mode evaluasi, hitung sigmoid dan label pada ambang 0,5, lalu tulis satu baris keluaran per citra. E1/E2 berbagi *checkpoint* model FKG UB; E3/E4 berbagi *checkpoint* model IIUM. E1/E4 memakai 47 citra uji FKG UB yang sama, sedangkan E2/E3 memakai 189 citra uji IIUM yang sama.

**5.5.2 Perhitungan Metrik dan Penanganan Nilai Tidak Terdefinisi.** Implementasikan TP, FP, FN, TN, *balanced accuracy*, *accuracy*, *precision*, sensitivitas, spesifisitas, F1, dan AUC-ROC. Tetapkan kelas positif laki-laki. Hitung AUC dari skor sebelum ambang. Nilai yang tidak terdefinisi ditulis NA beserta alasan spesifiknya.

**5.5.3 Penggabungan Hasil Antarseed.** Susun tabel per skenario/konfigurasi/*seed*, ringkasan rerata dan simpangan baku sampel (`ddof=1`), serta selisih berpasangan E1−E2 dan E3−E4. Laporkan jumlah hasil valid; bila ada NA, jangan menghilangkan nilai itu tanpa penjelasan. Skor dan selisih aktual menjadi isi Bab VI.

Bukti yang diperlukan: cuplikan prediksi, evaluator, dan penggabungan hasil; pemeriksaan terhadap sepuluh skor sintetis pada manualisasi; serta contoh struktur keluaran tanpa mengarang hasil uji.

### 5.6 Implementasi Visualisasi Grad-CAM

**5.6.1 Penetapan Lapisan dan Skor Target.** Verifikasi lapisan konvolusional akhir yang masih memiliki peta spasial pada implementasi yang dipakai. Hitung gradien terhadap skor `z` untuk laki-laki dan `-z` untuk perempuan. Model memakai mode evaluasi dengan pencatatan gradien aktif selama pembuatan peta.

**5.6.2 Pembentukan Peta dan Overlay.** Jelaskan pengambilan aktivasi/gradien, rerata gradien per kanal, kombinasi tertimbang, ReLU, perubahan ukuran peta, dan penempatan pada citra terpraproses. Tetapkan aturan normalisasi, warna, dan transparansi yang sama pada seluruh keluaran.

**5.6.3 Penyimpanan Visualisasi Berpasangan.** Baca delapan citra pilihan yang sudah dibekukan dan gunakan *seed* 1103. Setiap citra dibandingkan pada dua model sumber dan dua konfigurasi, sehingga rancangan memuat 32 keluaran visualisasi. Jika konfigurasi identik, keterkaitannya dicatat. Sertakan sumber, label acuan, prediksi, probabilitas, kelas target, konfigurasi, dan *checkpoint*. Interpretasi fokus model menjadi isi Bab VI.

Bukti yang diperlukan: cuplikan fungsi Grad-CAM, identitas lapisan, pemeriksaan kesesuaian koordinat, dan struktur penyimpanan hasil. Intensitas hasil normalisasi per citra tidak diperlakukan sebagai skala bukti yang dapat dibandingkan langsung antarcitra.

### 5.7 Implementasi Skrip Utama dan Pemeriksaan Sistem

**5.7.1 Orkestrasi Eksperimen.** Tunjukkan cara menjalankan tahap validasi data, uji teknis, pencarian, pelatihan final, evaluasi, dan visualisasi dari konfigurasi YAML. Pisahkan tahap pengembangan dan pembukaan prediksi uji melalui pencatatan keputusan konfigurasi kedua sumber.

**5.7.2 Pencatatan dan Pemeriksaan Implementasi.** Jelaskan direktori keluaran, identitas percobaan, konfigurasi efektif, versi kode/pustaka, dan status berhasil/gagal. Ringkas pemeriksaan yang membuktikan fungsi program: pembacaan data, gradien, pemuatan ulang *checkpoint*, evaluator sintetis, serta konsistensi pemilihan citra Grad-CAM.

Bukti yang diperlukan: cuplikan skrip utama dan daftar pemeriksaan implementasi. Dokumentasi ini menjadi penghubung menuju eksperimen dan hasil pada Bab VI.

## 4. Struktur folder implementasi

Kerangka berikut menunjukkan susunan implementasi. Pada tahap perencanaan awal baru tersedia README, contoh YAML, dan aturan pengabaian keluaran; pembaruan tahap A–B telah menambahkan validator, pemuat data, transformasi, model, langkah pelatihan, checkpoint, dan CLI. Modul lanjutan pada struktur ini dibuat mengikuti urutan pekerjaan.

```text
implementation/
├── README.md
├── .gitignore
├── pyproject.toml                 # dependensi; dibuat saat implementasi
├── configs/
│   ├── experiment_draft.yaml       # rencana dan parameter yang masih terbuka
│   └── experiment_frozen.yaml      # dibuat setelah uji teknis dan penguncian
├── src/opg/
│   ├── config.py                   # pembacaan, validasi, konfigurasi efektif
│   ├── reproducibility.py          # seed dan keadaan RNG
│   ├── data.py                     # manifest, metadata, Dataset, DataLoader
│   ├── transforms.py               # praproses dan augmentasi
│   ├── model.py                    # EfficientNet-B4 dan kepala biner
│   ├── engine.py                   # train/val, Adam, checkpoint, early stopping
│   ├── search.py                   # urutan kandidat dan pemilihan konfigurasi
│   ├── metrics.py                  # hitungan klasifikasi, AUC, NA
│   ├── inference.py                # E1–E4 dan tabel prediksi
│   ├── gradcam.py                  # peta dan dokumentasi pasangan
│   ├── reporting.py                # ringkasan seed dan selisih skenario
│   └── cli.py                      # pemilihan tahap dan run
├── tests/                          # pemeriksaan komponen inti
└── outputs/                        # hasil lokal; diabaikan Git
    ├── preflight/
    ├── search/
    ├── final/
    ├── evaluation/
    ├── gradcam/
    └── reports/
```

Dataset dibaca dari lokasi yang sudah ada melalui jalur relatif akar repo. Tidak ada salinan dataset baru di `implementation/`. Skrip pengaturan seed yang tersedia di `scripts/reproducibility.py` menjadi acuan untuk modul eksperimen; saat dipindahkan atau digunakan kembali, sediakan satu implementasi utama agar perilakunya tidak berkembang berbeda di dua tempat.

CLI yang direncanakan menggunakan satu titik masuk dengan tahap `validate`, `preflight`, `search`, `train-final`, `evaluate`, `gradcam`, dan `aggregate`. Tahap dipilih secara eksplisit; memulai pencarian tidak otomatis memanggil evaluasi uji. Perintah persisnya ditulis di README setelah CLI benar-benar tersedia.

## 5. Penggunaan YAML

Contoh konfigurasi ada pada [`implementation/configs/experiment_draft.yaml`](../../implementation/configs/experiment_draft.yaml). Nilai yang telah diputuskan disimpan bersama nilai awal dari Bab IV dan daftar keputusan yang masih terbuka. `planning_only: true` serta `execution_enabled: false` menandai konfigurasi rancangan. Validator yang telah dibuat menerima konfigurasi ini untuk audit, memerlukan nilai operasional konkret untuk preflight, dan menolak tahap eksperimen sebelum konfigurasi dibekukan.

Sebelum percobaan pembanding, buat `experiment_frozen.yaml` dari hasil uji teknis dan penetapan semua keputusan terbuka. Validator harus menolak tahap eksperimen bila nilai wajib masih kosong, ada sumber yang tidak sah, label terbalik, hash berbeda, atau konfigurasi masih berstatus perencanaan. Perubahan melalui CLI dibatasi pada identitas sumber, kandidat, dan *seed* yang sudah terdaftar; parameter yang memengaruhi metode tidak ditimpa diam-diam.

Setiap percobaan menyimpan `effective_config.yaml` yang sudah memuat seluruh nilai bawaan pustaka yang dipakai. Hash konfigurasi, hash manifest, identitas bobot, dan revisi kode dicatat bersama. Kredensial HF maupun kunci akses tidak dimasukkan ke YAML.

## 6. Keputusan operasional sebelum pencarian dimulai

| Keputusan | Posisi di P1 | Rencana penyelesaian |
| --- | --- | --- |
| Identitas bobot dan versi pustaka | Pralatih ImageNet; versi belum dicatat | Verifikasi ketersediaan pada lingkungan eksperimen, catat identitas dan versi tepat |
| *Batch size* | Awal 16, pemeriksaan 8 dan 32 | Uji kapasitas memakai latih, pilih satu ukuran bersama bagi kedua sumber |
| Presisi komputasi dan pekerja pemuat | Belum ditetapkan | Uji kestabilan dan memori; gunakan aturan sama pada semua konfigurasi |
| Interpolasi, nilai padding, statistik normalisasi | Belum rinci | Periksa contoh data latih dan metadata transformasi bobot |
| Rentang/peluang/urutan augmentasi | Rotasi, translasi, intensitas ringan | Pilih rentang setelah memeriksa contoh latih; catat urutan persis |
| Batas epoch dan patience | Awal 25 dan 5 | Bekukan sebelum pencarian, gunakan sama untuk sumber/konfigurasi pembanding |
| Hiperparameter baseline | Awal LR 0,0001 dan weight decay 0 | Bekukan bersama konstanta Adam dan aturan penghentian |
| Empat kandidat dan urutannya | Ruang awal LR {0,00003; 0,0001}, WD {0; 0,0001} | Konfirmasi ruang dan urutan dari YAML sebelum kandidat pertama |
| Percobaan gagal | Harus seragam; belum operasional | Tetapkan jumlah pengulangan dan keadaan yang menghentikan rangkaian |
| Checkpoint dan pemulihan | Aturan pemilihan tersedia | Simpan state model/Adam/RNG; verifikasi pemuatan ulang dan kebijakan melanjutkan run |
| Lapisan dan tampilan Grad-CAM | Lapisan akhir spasial; detail belum dikunci | Verifikasi nama lapisan, bentuk tensor, interpolasi, warna, transparansi |

Usulan aturan pencatatan tambahan: penghentian dini dihitung dari peningkatan ketat *balanced accuracy* validasi; seri BA dengan BCE lebih rendah dapat mengganti *checkpoint* tetapi tidak mengulang penghitung *patience*. Kandidat dengan BA dan BCE seri dipecahkan oleh urutan kandidat yang sudah ditetapkan. Semua aturan ini harus disahkan sebagai konfigurasi operasional sebelum pencarian.

Usulan penanganan gangguan infrastruktur adalah paling banyak satu pengulangan dari awal dengan konfigurasi dan *seed* yang sama, disertai alasan. Kehabisan memori, kesalahan determinisme, atau bentuk tensor yang salah memerlukan perbaikan seragam pada tahap uji teknis; jangan mengubah *batch size* hanya pada satu kandidat. Percobaan yang gagal dicatat sebagai gagal, bukan skor nol.

## 7. Urutan pekerjaan dan kriteria selesai

| Tahap | Pekerjaan | Kriteria selesai |
| --- | --- | --- |
| A | Validator konfigurasi, pembacaan manifest, dataset, transformasi, pengaturan seed | Hitungan sesuai pembagian; kelompok tetap utuh; tensor dan label benar |
| B | Model dan satu langkah propagasi maju–mundur | Keluaran satu logit/citra, BCE terhingga, gradien kepala dan backbone terisi |
| C | Uji teknis di GPU dan pembekuan YAML | Kapasitas dan setelan operasional tercatat; seluruh nilai wajib sudah terisi |
| D | Pencarian empat kandidat pada dua sumber | Maksimal delapan percobaan berhasil, seluruh kegagalan tercatat; dua keputusan konfigurasi tersimpan |
| E | Pelatihan final | Maksimal 12 run unik; pelatihan dimulai ulang dari bobot pralatih pada setiap seed final; konfigurasi identik ditautkan bila digunakan kembali |
| F | Pembukaan evaluasi E1–E4 | Keputusan pengembangan kedua sumber selesai sebelum prediksi uji dibuka |
| G | Grad-CAM dan penggabungan hasil | Delapan ID tetap, seed 1103, 32 keluaran yang direncanakan, tabel hasil/selisih tersusun |
| H | Penulisan Bab V berdasarkan kode aktual | Setiap subbab merujuk cuplikan dan bukti yang benar-benar tersedia |

Pencarian menggunakan seed 8128, sedangkan run final menggunakan 1103, 2207, dan 3301. Maksimum nominal adalah delapan run pencarian ditambah 12 run final, di luar uji teknis dan upaya pengulangan karena gangguan infrastruktur. Empat skenario × dua label konfigurasi × tiga seed menghasilkan 24 posisi pelaporan hasil; bila *baseline* identik dengan konfigurasi terpilih, posisi yang memakai hasil sama dinyatakan secara terbuka dan jumlah evaluasi unik bisa lebih kecil.

Untuk membuka evaluasi, skrip utama memeriksa register keputusan pengembangan yang memuat konfigurasi beku, konfigurasi terpilih kedua sumber, identitas checkpoint final, hash data/split, serta waktu penyelesaiannya. Membaca metadata untuk verifikasi integritas dan hitungan bagian diperbolehkan sejak tahap A. Prediksi uji dan pemakaian label uji untuk pengukuran dilakukan setelah tahap pengembangan selesai.

## 8. Bukti implementasi dan keluaran

| Keluaran | Isian minimum |
| --- | --- |
| Konfigurasi efektif | Semua setelan akhir, identitas run, sumber, kandidat, seed, hash konfigurasi |
| Lingkungan | Versi Python/pustaka, GPU/CUDA/cuDNN aktual, revisi kode, identitas bobot |
| Riwayat epoch | Train/val BCE, BA validasi, waktu, status checkpoint dan penghentian |
| Checkpoint | Bobot, keadaan Adam, epoch, skor pemilihan, konfigurasi, RNG/generator, state presisi bila dipakai |
| Register pencarian/final | Run ID, status, konfigurasi, seed, checkpoint, alasan gagal atau rujukan run identik |
| Prediksi per citra | ID, sumber uji, skenario, label, logit, probabilitas, prediksi, konfigurasi, seed, checkpoint |
| Metrik per run | TP/FP/FN/TN, semua metrik, dukungan kelas, NA dan alasannya |
| Ringkasan | Rerata, SD sampel, jumlah seed valid, dan selisih berpasangan pada seed yang sama |
| Visualisasi | Citra terpraproses, peta, overlay, label acuan/prediksi, target, model, konfigurasi, seed |

Keluaran besar dan citra ditempatkan di `implementation/outputs/` dan diabaikan Git. Kode, YAML, README, dan hasil pemeriksaan sintetis kecil dapat masuk Git. Penulisan Bab V menampilkan cuplikan yang cukup untuk menjelaskan keputusan penelitian, disertai penjelasan alur data dan parameter; penjelasan setiap baris kode sederhana tidak diperlukan.

## 9. Pemeriksaan implementasi yang diperlukan

1. **Konfigurasi dan data:** hash input sesuai, satu ID muncul sekali, seluruh ID cocok dengan manifest, kode label benar, serta kelompok tidak melintasi bagian.
2. **Transformasi:** keluaran tiga kanal 380 × 380 dan numerik terhingga; validasi/uji deterministik; augmentasi terkontrol oleh seed pada latih.
3. **Model dan BCE:** satu logit per citra, tipe/bentuk label cocok, BCE menerima logit, dan gradien mencapai backbone serta kepala.
4. **Checkpoint:** pemilihan mengikuti urutan BA/BCE/epoch; pemuatan ulang menghasilkan prediksi evaluasi yang sesuai pada lingkungan sama.
5. **Evaluator sintetis:** contoh sepuluh skor Bab IV menghasilkan TN=4, FP=2, FN=1, TP=3; accuracy=0,7; BA=0,708333; precision=0,6; recall=0,75; specificity=0,666667; F1=0,666667; AUC=0,875. Tambahkan kasus tanpa kelas positif dan tanpa prediksi positif untuk memeriksa NA.
6. **Penggabungan:** ringkas berdasarkan sumber/konfigurasi/seed; pasangkan selisih sebelum menghitung rerata dan SD. Jangan memperlakukan tiga seed sebagai tiga sampel populasi independen.
7. **Grad-CAM:** gunakan ID pilihan yang tepat, skor kelas dengan tanda yang benar, lapisan konsisten, koordinat sesuai padding, dan tidak memperbarui parameter.

## 10. Langkah berikutnya

Mulai dari tahap A–B: validator YAML, pembacaan dataset/split, transformasi, pengaturan seed, lalu EfficientNet-B4 dan satu langkah pelatihan. Sesudah komponen ini berjalan, uji teknis di GPU menetapkan nilai yang masih terbuka dan menghasilkan konfigurasi beku. Pada saat itu bagian 5.1–5.3 dapat mulai ditulis berdasarkan kode aktual, disusul bagian berikutnya sesuai kemajuan implementasi.
