# Perencanaan Penulisan Bab V — Implementasi

Tanggal: 30 Oktober 2026. Dokumen pendamping untuk diserahkan kepada GPT lain bersama PDF P1, skripsi Dzaki, dan draf Bab V. Ini pedoman penulisan berdasarkan eksperimen yang **sudah dijalankan**, bukan perintah membuat implementasi atau melakukan eksperimen baru. Rencana implementasi 23 Oktober dipertahankan sebagai arsip, bukan pengganti dokumen ini.

## 1. Tujuan dan kedudukan bab

Judul skripsi: **Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4**.

Kontribusi yang dibahas adalah analisis penerapan model, kinerja internal/lintas sumber, dan visualisasi, bukan penciptaan arsitektur baru. Bab IV menjelaskan rancangan dan contoh perhitungan; Bab V menjelaskan implementasi nyata; Bab VI menyajikan hasil dan pembahasan. Jangan mengubah klasifikasi administratif penelitian tanpa arahan pembimbing hanya karena bab ini berjudul Implementasi.

Acuan bentuk adalah **Bab V skripsi Dzaki Rafif Malik**, halaman cetak 95–155/PDF 113–173. Kelompok utama Dzaki adalah pemrosesan awal, pembuatan model, klasterisasi/pelabelan domain semu, serta trainer/evaluator. Adaptasi hanya mengambil kedalaman penjelasan dan pola pengantar–cuplikan–uraian. Penelitian ini tidak memerlukan padanan klasterisasi, domain classifier, GRL, atau loss gabungan Dzaki; tidak ada target menyamai 61 halaman acuannya.

Bahan awal: `bab5_implementasi_draft.md`, sekitar 6.290 kata pada versi yang ditelaah, dengan 25 cuplikan sumber aktual. Perbaiki keterbacaan dan kelengkapan yang relevan; jumlah kata dan jumlah cuplikan bukan sasaran yang harus ditambah tanpa alasan.

## 2. Fakta pelaksanaan yang menjadi acuan

### 2.1 Data dan pembagian

- Populasi berdasarkan usia tercatat ≥18,0 tahun, termasuk tepat 18,0.
- Total 1.573 citra dan 1.505 kelompok konservatif; kelompok **bukan pasien unik terverifikasi**.
- Sumber: Fakultas Kedokteran Gigi Universitas Brawijaya dan Kulliyyah of Dentistry, International Islamic University Malaysia.
- Label perempuan=0; laki-laki=1. Tidak menggunakan resampling atau pembobotan kelas.
- Target split 70%/15%/15%, mempertahankan kelompok utuh dan distribusi label per sumber; proporsi aktual dapat mendekati target. Split tetap untuk semua run, bukan cross-validation atau tiga split baru.
- Seed split 20260929; seed pencarian 8128; seed final 1103, 2207, 3301.

| Sumber | Bagian | Perempuan | Laki-laki | Total |
|---|---|---:|---:|---:|
| FKG UB | Latih | 137 | 82 | 219 |
| FKG UB | Validasi | 29 | 18 | 47 |
| FKG UB | Uji | 29 | 18 | 47 |
| IIUM | Latih | 562 | 320 | 882 |
| IIUM | Validasi | 120 | 69 | 189 |
| IIUM | Uji | 120 | 69 | 189 |

Tidak ada model yang dilatih pada gabungan kedua sumber. Inventaris gabungan bukan sumber pelatihan ketiga. Tidak ada kelompok yang melintasi bagian pada manifest yang diperiksa; hal ini tidak menjamin semua keterkaitan pasien yang tidak tercatat telah ditemukan.

### 2.2 Model, praproses, dan lingkungan

| Komponen | Nilai aktual |
|---|---|
| Arsitektur | EfficientNet-B4 Torchvision |
| Bobot | EfficientNet_B4_Weights.IMAGENET1K_V1 |
| Kepala | Linear 1.792 → 1 logit; dropout 0,4 |
| Parameter dilatih | Seluruh 17.550.409 parameter |
| Bentuk masukan | B × 3 × 380 × 380 |
| Aktivasi features.8 | B × 1.792 × 12 × 12 untuk masukan 380 × 380 |
| Objektif | BCE berbasis logit, tanpa class_weights/pos_weight |
| Pengoptimasi | Adam, bukan AdamW; β=(0,9;0,999), ε=10⁻⁸ |
| Batch dan pekerja | 8 dan 4; drop_last=False; persistent_workers=False |
| Presisi | Tensor float32; AMP tidak aktif |
| Batas epoch/patience | 25 dan 5; min_delta=0 |
| GPU tercatat | NVIDIA L40 |
| Python | 3.12.12 |
| PyTorch/Torchvision | 2.5.1+cu124 / 0.20.1+cu124 |
| CUDA/cuDNN tercatat | 12.4 / 90100 |
| NumPy/Pillow/PyYAML | 2.5.2 / 12.3.0 / 6.0.3 |

Praproses: orientasi EXIF → grayscale → padding hitam simetris menjadi persegi → resize bicubic 380×380 → augmentasi hanya pada latih → tiga kanal dari grayscale → normalisasi. Mean=[0,485;0,456;0,406], SD=[0,229;0,224;0,225]. Tidak ada center crop otomatis.

Augmentasi berurutan affine, brightness, contrast; peluang masing-masing 0,5. Rotasi maksimum ±5°, translasi maksimum 3% per sumbu, faktor kecerahan/kontras 0,9–1,1. Padding/resize mempertahankan cakupan sebelum augmentasi; rotasi/translasi tidak boleh diklaim selalu mempertahankan seluruh tepi. Transformasi validasi/uji deterministik.

CPU, RAM, versi driver NVIDIA, dan kapasitas GPU aktual belum dibuktikan dalam paket yang diperiksa. Jangan mengisinya menggunakan spesifikasi umum produk atau mesin GPT. Jangan menyimpulkan bahwa batch 16/32 gagal atau batch 8 optimal.

### 2.3 Tuning, seleksi, dan evaluasi

| Kandidat | Learning rate | Weight decay |
|---|---:|---:|
| C01/baseline | 0,0001 | 0 |
| C02 | 0,00003 | 0 |
| C03 | 0,0001 | 0,0001 |
| C04 | 0,00003 | 0,0001 |

- Empat kandidat berurutan dijalankan terpisah per sumber, hanya pada latih/validasi sumber.
- Checkpoint: BA validasi tertinggi → BCE terendah → epoch lebih awal.
- Patience diulang hanya pada kenaikan ketat BA; perbaikan BCE pada BA sama boleh menyimpan checkpoint tanpa mengulang patience.
- Kandidat: BA tertinggi → BCE terendah → urutan kandidat.
- Final dimulai kembali dari bobot pralatih, bukan meneruskan bobot run pencarian.
- Konfigurasi selected yang identik dengan baseline memakai alias pada seed yang sama, bukan eksperimen independen baru.
- Delapan run pencarian; sembilan final unik mengisi dua belas slot final. Selected IIUM identik dengan baseline; selected FKG UB berbeda. Nilai skor pemilihan dibahas di Bab VI.
- Maksimal satu pengulangan dari awal untuk gangguan infrastruktur yang diizinkan; bukan resume tengah epoch dan bukan pengulangan otomatis semua kegagalan.

| Skenario | Model sumber | Target uji | N uji |
|---|---|---|---:|
| E1 | FKG UB | FKG UB | 47 |
| E2 | FKG UB | IIUM | 189 |
| E3 | IIUM | IIUM | 189 |
| E4 | IIUM | FKG UB | 47 |

Prediksi: sigmoid float32, P(laki-laki)≥0,5 menjadi label 1. Tidak ada fine-tuning target atau kalibrasi threshold berdasarkan test. Kedua sumber harus menyelesaikan pengembangan sebelum prediksi test dibuka. Ada 24 slot evaluasi, tetapi 18 pasangan checkpoint–set uji unik akibat alias.

BA utama; pendamping accuracy, precision, sensitivity, specificity, F1 kelas positif laki-laki, AUC-ROC, dan confusion matrix. Bukan macro-F1. Nilai tidak terdefinisi ditulis null/NA beserta alasan, bukan semua diganti nol. AUC memakai probabilitas sebelum ambang. Analisis deskriptif: mean dan SD sampel antar-seed, n−1, dengan jumlah nilai sah. Gap E1−E2 dan E3−E4 dihitung per seed sebelum agregasi. SD bukan CI populasi; prediksi berulang bukan pasien uji tambahan.

### 2.4 Grad-CAM

- Delapan citra uji ditetapkan sebelum prediksi berdasarkan peringkat SHA-256; dua per kombinasi sumber/label.
- Seed final 1103; dua model sumber × dua konfigurasi × delapan citra = 32 slot.
- Target lapisan features.8; kelas target mengikuti label acuan, skor z untuk laki-laki dan −z untuk perempuan.
- Model eval, gradien skor aktif, tanpa langkah optimizer; hook dilepas dan mode lapisan dipulihkan.
- Bobot kanal dari rerata spasial gradien; penjumlahan aktivasi berbobot → ReLU → interpolasi bilinear → normalisasi maksimum per citra, aman terhadap maksimum nol.
- Colormap jet, alpha 0,4; citra masukan dikembalikan dari normalisasi untuk overlay. Warna dasar jet dapat mewarnai overlay meskipun peta nol.
- Probabilitas metadata tetap P(laki-laki), bukan otomatis probabilitas kelas target. Pada prediksi salah, target label acuan tidak otomatis menjelaskan kelas prediksi.
- Peta 12×12 yang diperbesar bukan segmentasi atau bukti lokalisasi presisi piksel. Normalisasi per citra menghalangi perbandingan warna sebagai besar pengaruh absolut. Tidak ada diagnosis atau klaim kausal.

## 3. Outline dan kebutuhan penjelasan

### 5.1 Lingkungan dan Konfigurasi Implementasi

5.1.1 perangkat yang tercatat; 5.1.2 YAML, identitas konfigurasi, dan study; 5.1.3 pengendalian keacakan proses dan pekerja. Jelaskan manfaat terhadap keterlacakan, tidak perlu menyalin semua utilitas sistem. Freeze konfigurasi dan pencatatan hash kode pada inisialisasi study dibedakan.

### 5.2 Implementasi Pemrosesan dan Pemuatan Data

5.2.1 penggabungan manifest/metadata dan split tetap; 5.2.2 urutan praproses serta augmentasi; 5.2.3 Dataset/DataLoader dan bentuk keluaran. Tampilkan distribusi data. Jelaskan label berasal dari metadata, bukan penilaian jenis kelamin/usia oleh program. Hindari mengulang seluruh cerita pembersihan Bab IV.

### 5.3 Implementasi Model EfficientNet-B4

5.3.1 bobot, dimensi fitur, dan penggantian kepala; 5.3.2 BCE berbasis logit dan Adam; 5.3.3 forward–loss–backward–pemeriksaan gradien–update parameter secara lengkap. Jangan merekonstruksi MBConv seolah modul baru buatan peneliti. Bedakan mode train/eval.

### 5.4 Implementasi Pelatihan dan Penyesuaian Hiperparameter

5.4.1 loop epoch dan BCE berbobot jumlah citra; 5.4.2 checkpoint/early stopping beserta contoh sintetis kecil untuk BA seri; 5.4.3 grid empat kandidat dan seleksi per sumber; 5.4.4 final tiga seed, alias, dan batas pengulangan gagal. Konfigurasi baseline bukan jaminan lebih buruk dari selected.

### 5.5 Implementasi Prediksi dan Evaluasi

5.5.1 sigmoid/threshold dan empat skenario; 5.5.2 pencatatan CSV, verifikasi identitas/label dan metrik; 5.5.3 ringkasan mean/SD serta gap berpasangan. Jelaskan cakupan test tepat satu kali per slot dan penggunaan kembali prediksi untuk alias. Jangan menampilkan tabel performa final di sini.

### 5.6 Implementasi Visualisasi Grad-CAM

5.6.1 capture aktivasi dan gradien target z/−z; 5.6.2 ReLU, resize, normalisasi, pemulihan input, serta overlay. Jelaskan arti metadata dan batas resolusi, bukan menafsirkan hotspot anatomi pada bab ini.

### 5.7 Implementasi Alur Eksekusi dan Pemeriksaan

Jelaskan validasi → preflight → freeze → search → final → evaluasi → agregasi/visualisasi. Bedakan artefak tiap tahap, run unik, dan slot pelaporan. Jelaskan registry yang membatasi akses test. Sajikan hasil pemeriksaan teknis secara proporsional, bukan klaim validitas klinis.

## 4. Pola penulisan setiap komponen

1. Paragraf pengantar menjawab fungsi, masukan, dan peran komponen dalam penelitian.
2. Cuplikan kode aktual yang relevan, bukan seluruh berkas panjang. Draf awal menyediakan 25 cuplikan yang dipetakan ke sumber.
3. Caption berurutan **Kode Sumber 5.x**; penjelasan mengacu pada baris cuplikan, bukan baris asli berkas.
4. Uraian per blok baris menjelaskan proses dan konsekuensinya, diakhiri keluaran atau pemeriksaan.

Penjelasan tidak perlu menyebut tindakan rutin setiap baris bila tidak menambah pemahaman. Hindari paragraf terfragmentasi maupun pemanjangan buatan. Format rujukan: **Tabel 5.x**, **Gambar 5.x**, **Kode Sumber 5.x**. Gunakan istilah asing miring dalam narasi, tetapi jangan mengubah kode. Nama jalur server, dokumen internal, agen, serta status pekerjaan tidak masuk tubuh bab.

## 5. Audit yang tersedia dan batas kesimpulan

Pada penelaahan 29 Oktober, 130 tes gabungan lolos. Pemeriksa arsip membaca 204 berkas dan mencocokkan metrik 24 slot, aturan seleksi/history, registry, alias, manifest uji, statistik berpasangan, serta komposisi gambar. Penghitungan confusion/AUC memakai pemeriksa terpisah dari kode produksi. Ini bukti konsistensi rekaman, bukan autentikasi pelaksanaan atau validasi klinis.

Status formal adalah **passed_with_warnings**. Semua 32 probabilitas Grad-CAM berbeda dari evaluator melampaui toleransi audit 10⁻⁶; maksimum absolut 0,0074187517166137695. Label, keputusan kelas, dan referensi checkpoint cocok. Penyebab tidak dibuktikan; jangan mengklaim pasti pembulatan. CSV evaluasi tetap sumber resmi metrik. Rincian angka dan implikasinya menjadi catatan audit/Bab VI, bukan alasan menyesuaikan model setelah test.

Tujuh belas checkpoint yang dirujuk tidak ada dalam paket audit, sehingga byte bobot dan inferensi tidak diverifikasi ulang. Log preflight dibagikan melalui percakapan tetapi tidak termasuk arsip. Pemeriksaan tidak mengonfirmasi ulang izin etik/publikasi, usia dari tanggal privat, atau identitas pasien otoritatif. Kekurangan bukti dicatat terpisah, bukan ditutupi dalam naskah.

## 6. Alur kerja dan kriteria penerimaan GPT tujuan

1. Baca lampiran, identifikasi unsur bentuk Dzaki yang sesuai, lalu gunakan draf terverifikasi sebagai titik awal.
2. Perbaiki alur dan bahasa tanpa mengubah metode. Cocokkan semua angka operasional dengan dokumen ini dan bukti terlampir; jika ada pertentangan penting, jelaskan, jangan mengubah diam-diam.
3. Pertahankan cuplikan dan keterlacakan. Jangan mengklaim memeriksa sumber penuh jika hanya menerima cuplikan/peta bukti.
4. Audit ulang urutan judul, caption, rujukan, rentang baris, istilah, serta batas Bab IV–V–VI.
5. Keluarkan Bab V lengkap sebagai Markdown dan catatan editorial terpisah. Jika terlalu panjang untuk satu respons, selesaikan per subbab dengan urutan tetap dan jangan mengganti bagian akhir dengan ringkasan yang menghilangkan detail penting.

Naskah diterima bila tidak ada kode/angka/referensi rekaan; tidak mengklaim arsitektur baru; semua komponen penelitian dijelaskan; tidak mencampurkan hasil test ke pembahasan implementasi; dan informasi belum terbukti dinyatakan pada catatan penulis. PDF P1 tidak ditimpa. Revisi lintas bab mengikuti catatan minimal yang sudah tersedia, bukan perombakan menyeluruh.
