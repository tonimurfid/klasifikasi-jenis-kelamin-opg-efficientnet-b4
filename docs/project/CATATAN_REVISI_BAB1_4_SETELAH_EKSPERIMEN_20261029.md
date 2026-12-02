# Catatan revisi minimal Bab I–IV setelah eksperimen

Tanggal: 29 Oktober 2026. Objek audit: PDF P1 aktual, bukan pengganti Markdown bab lama. Dokumen ini hanya usulan revisi; PDF, naskah bab, kode, konfigurasi, dan data tidak diubah.

## Ringkasan keputusan

Terdapat **4 butir WAJIB, 7 butir PELENGKAP, dan 9 butir TIDAK PERLU DIUBAH**, serta **4 keterbatasan bukti yang masih terbuka**. Satu butir dapat mencakup beberapa lokasi yang memerlukan koreksi sama. P1 berarti perlu dibereskan untuk ketepatan metode/notasi; P2 berarti klarifikasi/editorial. PELENGKAP berprioritas P1 tetap bukan tuduhan bahwa rancangan lama salah.

Temuan paling langsung: redaksi BCE pada §2.8 dan §3.5.2 tidak cukup membedakan logit dari probabilitas; LR baseline hilang pada tampilan Tabel 4.5; simbol irisan hilang pada Persamaan (2.23); beberapa notasi persamaan Bab II rusak saat ditampilkan. **Batch awal 16 versus aktual 8 adalah jembatan rancangan–pelaksanaan, bukan kontradiksi hasil eksperimen.**

Rumusan masalah, batas usia, jumlah data, pembagian tetap, empat skenario, target Grad-CAM berdasarkan label acuan, dan pembatasan manualisasi sudah kuat. Tidak diperlukan perancangan ulang penelitian atau penghapusan rumusan masalah penerapan arsitektur.

## 1. Dasar pemeriksaan dan cara membaca halaman

- [PDF P1](../../Skripsi_FatoniMurfidSyaafii_235150207111014_P1.pdf): 64 halaman; Bab I cetak 1–4/PDF 7–10, Bab II cetak 5–28/PDF 11–34, Bab III cetak 29–35/PDF 35–41, Bab IV cetak 36–56/PDF 42–62. Untuk isi ini, **halaman PDF = halaman cetak + 6**, dihitung mulai halaman PDF pertama sebagai 1.
- Teks halaman dibaca langsung melalui PDFJS pada /home/ubuntu/.npm/_npx/7673eca99d5dbcb2/node_modules/pdfjs-dist/legacy/build/pdf.mjs. Halaman bernomor tabel/persamaan/gambar yang relevan dirender memakai @napi-rs/canvas dan diperiksa dengan view_image: PDF 21, 23, 27–30, 35, 37, 41–45, 47, 49, 51, 53, 56–58, dan 61. Temuan notasi di bawah bukan semata artefak ekstraksi teks.
- Acuan pelaksanaan adalah [arsip hasil](../../hasil_eksperimen_analisis.tar.gz), terutama anggota implementation/configs/experiment_frozen.yaml dan implementation/outputs/study_beedb70b573b5a24/. Kedua salinan konfigurasi beku dalam arsip cocok byte demi byte. Konfigurasi draft tidak dipakai menggantikan konfigurasi ini.
- [Bab V yang sedang diperluas](../skripsi/chapters/bab5_implementasi_draft.md) digunakan sebagai acuan penjelasan implementasi, terutama §5.1–5.6. Naskah tersebut masih dikerjakan oleh penulis utama; catatan ini tidak mengunci format atau penomoran listing-nya.
- Bukti pendukung: [ringkasan split](assets/adult_split_20260929/split_summary.json), [manifest split](assets/adult_split_20260929/split_manifest.csv), [pilihan contoh Grad-CAM](assets/adult_split_20260929/gradcam_examples.csv), serta [audit hasil yang telah tersedia](ANALISIS_HASIL_EKSPERIMEN_20261029.md). Status “belum dilatih” pada dokumen pembekuan September adalah catatan historis, bukan status eksperimen Oktober.

Identitas yang diperiksa:

| Objek | SHA-256 |
|---|---|
| PDF P1 | 6cc7a5ee0804f6aa77b023c9ae0a6b5a19336ad301dfe5557a95e968987a08ce |
| Arsip hasil | 488924e77500ef737489c60f8ae8a664dfc5111ad1f677178414f06c3983e711 |
| Kode lokal paket opg, cocok dengan study | 3d45f1de46b2b86ab2493679f1dbdcdce12b2becf8b83bec08c2c1307a408948 |

Hash manifest inklusi, split, dan contoh Grad-CAM lokal juga cocok dengan konfigurasi beku. Pemeriksaan baca-saja tambahan membaca 24 CSV prediksi, memeriksa ambang dan identitas unik tiap slot, menghitung ulang accuracy/BA/F1/AUC, dan mencocokkan 32 ringkasan rerata serta SD sampel. Delapan hash hasil kandidat yang dirujuk keputusan pencarian cocok. Metadata Grad-CAM memuat 32 slot, 8 citra unik, dan target_class sama dengan label. Ini bukan pelatihan atau inferensi ulang.

## 2. WAJIB: koreksi terbatas pada kekeliruan atau ketidakselarasan nyata

### W01 — Bedakan keluaran logit dan formulasi probabilitas BCE — P1

**Lokasi:** §2.8 Fungsi Loss, cetak 22/PDF 28; §3.5.2 Perancangan Model, butir 4, cetak 33/PDF 39. Pembanding yang sudah benar: §4.2.3–4.3, cetak 42/PDF 48, dan Gambar 4.2, cetak 43/PDF 49.

**Petikan pendek:** “klasifikasi biner dengan satu keluaran sigmoid”; “menggunakan sigmoid, lalu dibandingkan dengan label melalui binary cross-entropy”.

**Temuan dan bukti:** Rumus BCE dalam probabilitas pada (2.25) sah. Yang perlu diselaraskan adalah urutan komputasi implementasinya: model menghasilkan satu logit; pelatihan memakai BCE berbasis logit tanpa sigmoid terpisah sebelumnya. Konfigurasi beku menetapkan output_logits = 1, objektif BCEWithLogitsLoss, tanpa class_weights/pos_weight. [train_epoch](../../implementation/src/opg/engine.py:94) memakai binary_cross_entropy_with_logits; [model](../../implementation/src/opg/model.py:16) menghasilkan satu keluaran linear. Bab V §5.3.2 sudah membedakannya.

**Pengganti minimal untuk kalimat terkait:**

> Model menghasilkan satu logit untuk setiap citra. Pelatihan menggunakan BCE berbasis logit tanpa sigmoid terpisah sebelum fungsi objektif. Persamaan (2.25) menyajikan bentuk ekuivalen dalam probabilitas, dengan p = sigmoid(z); sigmoid digunakan ketika probabilitas diperlukan untuk prediksi dan evaluasi.

Pertahankan penjelasan matematika (2.25), pengodean kelas, dan larangan pembobotan kelas. Tidak perlu mengganti teori BCE menjadi dua keluaran softmax.

### W02 — Pulihkan nilai baseline dan lengkapi rujukan empat kandidat — P1

**Lokasi:** §4.5, Tabel 4.5, cetak 45/PDF 51; paragraf pemilihan empat kombinasi, cetak 46/PDF 52.

**Petikan pendek:** sel baseline berbunyi “Awal dan 0”; paragraf berikutnya merujuk “empat kombinasi learning rate dan weight decay pada Tabel 4.5”.

**Temuan dan bukti:** Pemeriksaan visual memastikan angka learning rate tidak tampil. Tabel juga hanya menyebut nama dua hiperparameter, belum empat pasangan angkanya. Konfigurasi beku menetapkan baseline Adam dengan LR 0,0001 dan weight decay 0, serta ordered_grid berikut; Bab V §5.4.3 menyajikan pasangan yang sama.

| Urutan/kandidat | Learning rate | Weight decay |
|---|---:|---:|
| C01 | 0,0001 | 0 |
| C02 | 0,00003 | 0 |
| C03 | 0,0001 | 0,0001 |
| C04 | 0,00003 | 0,0001 |

**Pengganti minimal sel baseline:** “Adam; learning rate 0,0001 dan weight decay 0.”

**Tambahan minimal sesudah tabel:**

> Empat kandidat yang dibekukan adalah C01 (0,0001; 0), C02 (0,00003; 0), C03 (0,0001; 0,0001), dan C04 (0,00003; 0,0001), masing-masing berupa pasangan learning rate dan weight decay. Urutan tersebut digunakan sebagai pemecah seri terakhir antarkandidat.

Alternatif lebih pendek: pulihkan sel baseline dan arahkan pembaca secara eksplisit ke tabel kandidat Bab V. Jangan menyebut grid kecil ini sebagai pencarian optimum global, dan jangan mengubahnya setelah melihat test.

### W03 — Pulihkan irisan terakhir pada Persamaan (2.23) — P1

**Lokasi:** §2.7 Praproses Citra dan Integritas Pembagian Data, cetak 21/PDF 27.

**Petikan pendek tampilan:** bagian akhir terpecah menjadi “= G_val” lalu “G_test = ∅”, tanpa ∩ di antaranya.

**Temuan dan bukti:** Ini kerusakan notasi nyata pada render. Makna narasi dan manifest yang digunakan adalah tidak ada kelompok yang melintasi subset; ringkasan split mencatat group_overlap_count = 0.

**Pengganti minimal Persamaan (2.23):**

$$G_{\mathrm{train}}\cap G_{\mathrm{val}} =
G_{\mathrm{train}}\cap G_{\mathrm{test}} =
G_{\mathrm{val}}\cap G_{\mathrm{test}} = \varnothing.$$

Tata sebagai satu persamaan yang utuh atau tiga baris lengkap. Tidak perlu mengubah pembagian data.

### W04 — Rapikan notasi fungsi loss, keputusan kelas, dan indikator — P1

**Lokasi dan petikan pendek yang diperiksa secara visual:**

| Lokasi | Tampilan bermasalah | Koreksi minimal |
|---|---|---|
| §2.8, Pers. (2.24), cetak 22/PDF 28 | Lambang fungsi loss l menempel pada batas atas penjumlahan | Tempatkan l sebagai fungsi setelah simbol jumlah |
| §2.9, Pers. (2.26), cetak 23/PDF 29 | “(c)i” dan “(y)i” berbeda dari notasi prediksi bertopi pada keterangannya | Gunakan prediksi kelas dan probabilitas secara konsisten |
| §2.9.1, Pers. (2.27)–(2.30), cetak 24/PDF 30 | Muncul karakter tambahan “o” sebelum I | Hapus karakter tambahan; pertahankan kondisi indikator |

**Bukti pembanding:** [fungsi metrik](../../implementation/src/opg/metrics.py:61) menggunakan skor probabilitas ≥0,5 dan menghitung TP/TN/FP/FN menurut label 0/1; BCE dihitung per sampel lalu dirata-ratakan. Koreksi ini tidak mengubah metrik atau hasil.

**Pengganti minimal:**

$$\mathcal L(\theta)=\frac1N\sum_{i=1}^{N}l(y_i,f_\theta(x_i)).$$

Untuk (2.26), gunakan p_i sebagai probabilitas kelas laki-laki:

$$\hat c_i=\begin{cases}1,&p_i\ge\tau,\\0,&p_i<\tau.\end{cases}$$

Untuk (2.27)–(2.30), gunakan masing-masing:

$$TP=\sum_{i=1}^{N}I(y_i=1\land\hat c_i=1),\quad
TN=\sum_{i=1}^{N}I(y_i=0\land\hat c_i=0),$$
$$FP=\sum_{i=1}^{N}I(y_i=0\land\hat c_i=1),\quad
FN=\sum_{i=1}^{N}I(y_i=1\land\hat c_i=0).$$

Nomor persamaan lama dapat dipertahankan ketika diterapkan pada naskah sumber.

## 3. PELENGKAP: jembatan dan klarifikasi, bukan penulisan ulang

### C01 — Jembatan rancangan awal ke konfigurasi pelaksanaan — P1, bukan kontradiksi

**Lokasi:** §3.4, cetak 32/PDF 38; §4.2.3, cetak 40–42/PDF 46–48; §4.5 dan Tabel 4.5, cetak 44–46/PDF 50–52.

**Petikan:** “Ukuran batch awal 16 dapat diperiksa bersama 8 dan 32”; “Automatic mixed precision dapat diuji”.

**Penilaian/bukti:** Kalimat itu secara eksplisit merupakan rencana. Konfigurasi beku dan effective_config run aktual menetapkan batch 8, AMP nonaktif, 25 epoch maksimum, patience 5, seluruh parameter dilatih, serta dropout kepala 0,4. Runtime mencatat NVIDIA L40, Python 3.12.12, Torch 2.5.1+cu124, Torchvision 0.20.1+cu124, CUDA 12.4, dan cuDNN 90100. Tidak ada bukti dalam arsip bahwa batch 16/32 pasti gagal atau bahwa 8 adalah optimum.

**Tambahan minimal di akhir §4.5, tanpa menghapus riwayat awal:**

> Nilai pada rancangan awal dibedakan dari konfigurasi pelaksanaan. Eksperimen menggunakan batch 8 dan presisi float32 tanpa automatic mixed precision, dengan batas 25 epoch dan patience 5. Seluruh parameter dilatih dan dropout kepala ditetapkan 0,4. Konfigurasi operasional yang dibekukan dijelaskan pada Bab V; perubahan dari batch awal 16 tidak dipilih berdasarkan hasil data uji.

Apabila tabel lama dipertahankan sebagai riwayat, beri penanda “rancangan awal” dan rujukan ke nilai pelaksanaan. Jangan mengganti 16 menjadi 8 diam-diam atau mengarang alasan kehabisan memori.

### C02 — Konsistensi bahasa rancangan dan tabel instrumen — P2

**Lokasi:** §2.10, cetak 27/PDF 33 (“akan dibagi”); §3.5.1, cetak 33/PDF 39 (“akan dilakukan”); §4.3, cetak 42/PDF 48 (“setelah lembar perhitungan diperiksa”); §3.6/Tabel 3.2, cetak 35/PDF 41 (“hasil yang belum tersedia”).

**Penilaian/bukti:** Penggunaan bentuk rencana pada bab perancangan bukan otomatis salah. Yang perlu dihindari hanya kesan bahwa pembagian atau hasil masih belum ada setelah Bab V/VI menyajikannya. Manifest dan hasil final sudah tersedia.

**Pilihan revisi minimal:** “Pembagian data telah dibekukan sebelum pelatihan sebagaimana §4.2.2.” Untuk rujukan manualisasi: “Alur tersebut diilustrasikan pada Subbab 4.9.”

**Untuk instrumen:** “Tanda — menunjukkan tempat pengisian pada format instrumen, bukan nilai nol atau pernyataan bahwa eksperimen belum selesai; hasil aktual disajikan pada Bab VI.” Seed 1–3 dalam format adalah indeks pengulangan; bila perlu, jelaskan pemetaannya ke 1103, 2207, dan 3301.

Tidak perlu mengubah semua kata “akan” secara global, mengisi seluruh tabel hasil ke Bab III, atau mengubah kata “diharapkan” pada manfaat menjadi klaim keberhasilan.

### C03 — Bedakan slot pelaporan dan pelatihan unik — P1

**Lokasi:** §3.5.3, cetak 34/PDF 40 (“24 hasil pengujian final”); §4.5, cetak 46/PDF 52 (“rencana 12 pelatihan final”).

**Penilaian/bukti:** Kedua kalimat benar sebagai struktur evaluasi dan rencana. Pelaksanaan mempunyai 8 run pencarian dan 9 pelatihan final unik: 6 FKG UB serta 3 IIUM. selected_fkg_ub.json memilih C03; selected_iium.json memilih C01, identik dengan baseline. Tiga result selected IIUM memuat alias_of menuju baseline. Ada 12 slot final, 24 slot evaluasi, tetapi hanya 18 pasangan checkpoint–set uji unik.

**Tambahan minimal:**

> Rencana menghasilkan 12 slot pelatihan final. Dalam pelaksanaan, konfigurasi terpilih IIUM identik dengan baseline sehingga tiga slot selected menggunakan alias hasil baseline. Dengan demikian terdapat sembilan pelatihan final unik dan tetap 24 slot pelaporan evaluasi, bukan 24 model independen.

Hasil pemilihan beserta skornya tetap di bab hasil. Jangan mengubah empat skenario karena adanya alias.

### C04 — Perjelas transformasi aktual dengan satu rujukan ringkas — P2

**Lokasi:** §3.5.1, cetak 32–33/PDF 38–39; §4.1.3/Tabel 4.3, cetak 38/PDF 44. **Petikan:** “Aturan interpolasi, intensitas padding, dan statistik normalisasi ... ditetapkan”.

**Penilaian/bukti:** Tidak ada pertentangan. Frozen preprocessing dan [transformasi aktual](../../implementation/src/opg/transforms.py:21) menetapkan EXIF transpose, grayscale, padding hitam simetris hingga persegi, resize bicubic 380 × 380; augmentasi hanya latih, berurutan affine → brightness → contrast.

**Tambahan minimal:**

> Nilai pelaksanaan dijelaskan pada Bab V: padding bernilai 0 dan interpolasi bicubic; augmentasi latih memakai rotasi ±5°, translasi maksimum 3% per sumbu, serta faktor kecerahan dan kontras 0,9–1,1, dengan peluang 0,5 per operasi. Normalisasi mengikuti bobot pralatih.

Untuk pencatatan rinci, mean = [0,485; 0,456; 0,406], SD = [0,229; 0,224; 0,225]. Tiga kanal identik sebelum normalisasi, bukan citra berwarna baru. Pemeriksaan orientasi program mengikuti EXIF, bukan penentuan orientasi anatomi otomatis. Klaim cakupan utuh berlaku pada padding/resize, tidak menjamin rotasi/translasi selalu mempertahankan seluruh tepi.

### C05 — Lengkapi aturan penghentian, metrik, dan SD — P1

**Lokasi:** §4.5, cetak 45–46/PDF 51–52 (“penghentian dini membaca perkembangan validasi”); §3.5.4, cetak 34/PDF 40 dan §4.7, cetak 47–48/PDF 53–54 (“rerata serta simpangan baku tiga seed”).

**Penilaian/bukti:** Prinsip pada PDF sudah benar. Detail yang menutup ambiguitas tersedia pada frozen training/evaluation, [SelectionState](../../implementation/src/opg/engine.py:70), [kebijakan run](../../implementation/src/opg/experiments.py:39), dan [agregasi](../../implementation/src/opg/reporting.py:45).

**Tambahan minimal yang relevan di lokasi masing-masing:**

> Patience 5 dihitung dari tidak adanya peningkatan ketat BA validasi, dengan min_delta 0; perbaikan BCE pada BA seri dapat mengganti checkpoint tanpa mereset patience.

> F1 yang dilaporkan merupakan F1 kelas positif laki-laki, bukan macro-F1. Ringkasan menggunakan SD sampel antar-seed (pembagi n−1), bukan interval kepercayaan. Gap dihitung berpasangan per seed sebelum diringkas, bukan dengan mengurangkan dua SD.

Aturan checkpoint tetap BA tertinggi → BCE terendah → epoch lebih awal; seri antarkandidat berakhir pada urutan C01–C04. Jika perlu merujuk pemulihan run, tulis bahwa maksimal satu pengulangan gangguan infrastruktur yang diizinkan dimulai dari awal dengan konfigurasi/seed sama, bukan resume tengah epoch. Jangan menyebut semua kegagalan dapat diulang otomatis.

Confusion matrix Tabel 2.2 (cetak 23/PDF 29) mengurutkan positif dahulu, sementara contoh §4.9.5.1 (cetak 55/PDF 61) mengurutkan 0 dahulu. Keduanya benar karena label baris/kolom disebutkan. Cukup pertahankan label eksplisit; jangan menukar FP dan FN atau menggabungkan seed seolah memakai pasien uji berbeda.

### C06 — Bedakan kelas target Grad-CAM dari probabilitas P(laki-laki) — P1

**Lokasi:** §2.11, cetak 28/PDF 34 (“label sebenarnya, prediksi, skor probabilitas”); §3.5.4, cetak 34–35/PDF 40–41; §4.8, cetak 48–49/PDF 54–55.

**Penilaian/bukti:** PDF sudah tepat bahwa target mengikuti ground truth, bukan kelas prediksi. Frozen gradcam menetapkan features.8, seed 1103, skor z untuk laki-laki dan −z untuk perempuan, bilinear, normalisasi maksimum per citra, jet, dan alpha 0,4. [Gradien target](../../implementation/src/opg/gradcam.py:105) memakai tanda berdasarkan label. Sebaliknya, [metadata probabilitas](../../implementation/src/opg/inference.py:214) selalu menyimpan sigmoid(z), yaitu P(laki-laki), termasuk ketika target peta perempuan. Seluruh 32 baris metadata mengikuti aturan ini.

**Tambahan minimal pada uraian/caption:**

> Target peta mengikuti label acuan: z untuk laki-laki dan −z untuk perempuan. Probabilitas yang dicantumkan tetap P(laki-laki) = sigmoid(z), bukan probabilitas kelas target pada semua citra. Pada salah klasifikasi, peta kelas acuan tidak otomatis menjelaskan kelas prediksi.

Jika hendak menampilkan P(perempuan), labeli terpisah sebagai 1−P(laki-laki), bukan mengubah makna kolom probability yang ada. Delapan citra unik menghasilkan 32 slot visualisasi; slot alias IIUM bukan bukti replikasi model independen.

**Batas interpretasi yang cukup dipertahankan:** §4.1.3 cetak 38/PDF 44 sudah menyebut “potensi shortcut”; §4.8 cetak 49/PDF 55 menyebut area nonanatomi sebagai “indikasi yang harus diperiksa”. Audit hasil melaporkan hotspot padding pada beberapa contoh, tetapi itu bukan bukti kausal shortcut atau penyebab perbedaan sumber. Peta rendah resolusi, interpolasi, normalisasi per citra, dan rendering juga perlu dipertimbangkan. Warna maksimum antar-overlay bukan ukuran pengaruh absolut yang setara. Pembahasan hasilnya di Bab VI; tidak perlu mengganti padding, target, atau memilih ulang contoh/model setelah melihat test.

### C07 — Posisi analitik, rumusan masalah, dan harapan tuning — P2

**Lokasi:** §1.1–1.3, cetak 2–3/PDF 8–9; §2.1, cetak 7–9/PDF 13–15; §3.1, cetak 29/PDF 35. **Petikan:** “Bagaimana penerapan arsitektur ...”; “tidak bertujuan membangun arsitektur CNN baru”.

**Penilaian/bukti:** Sudah konsisten dengan penelitian analitik/eksperimen yang memakai program sebagai alat. Rumusan masalah penerapan tetap dapat dijawab oleh Bab IV/V, sedangkan kinerja dan fokus visual dijawab bab hasil. Tidak ditemukan subbab hipotesis atau H0/H1 eksplisit pada teks Bab I–IV. Tidak ada dasar menambahkan hipotesis konfirmatori setelah hasil diketahui atau menghapus rumusan masalah pertama karena tidak ada inovasi arsitektur.

**Tambahan opsional, hanya jika klasifikasi administratif perlu diperjelas:**

> Kontribusi utama penelitian berupa analisis kinerja dan generalisasi lintas sumber; implementasi EfficientNet-B4 merupakan alat untuk menjalankan eksperimen, bukan usulan arsitektur baru.

Penetapan istilah administratif “nonimplementatif–analitik” tetap mengikuti pembimbing/pedoman yang berlaku, bukan disimpulkan hanya dari adanya Bab Implementasi. Istilah “selected” berarti dipilih melalui validasi, bukan pasti meningkat pada test: BA E1 baseline 83,24% versus selected 79,53%; E2 76,81% versus 75,11% pada laporan aktual. Hasil tersebut tidak membatalkan pertanyaan penelitian atau membenarkan penggantian pemenang pencarian berdasarkan test. C03 tetap keputusan FKG UB dan C01 tetap keputusan IIUM.

## 4. TIDAK PERLU DIUBAH: bagian yang sudah sesuai

Untuk semua baris berikut, prioritasnya **PERTAHANKAN** dan pengganti minimalnya **tidak diperlukan**. Pelengkap di atas hanya memperjelas detail, bukan membatalkan substansi yang sudah benar.

| ID | Lokasi P1: cetak / PDF | Petikan pendek dan penilaian | Bukti pembanding |
|---|---|---|---|
| N01 | §1.2–1.3: 2–3 / 8–9; §3.1: 29 / 35 | “penerapan arsitektur”; “tidak ... arsitektur CNN baru”. Rumusan penerapan, evaluasi, dan fokus visual tetap valid; jangan dihapus atau dinaikkan menjadi klaim inovasi arsitektur. | Model Torchvision dan fokus Bab V aktual; hasil menjawab pertanyaan analisis. |
| N02 | §1.1: 2 / 8; §3.3/Tabel 3.1: 31 / 37; §4.1.1/Tabel 4.1: 36 / 42; §4.2.2: 40 / 46 | “1.573 citra”, “1.505 kelompok”, “usia tepat 18,0 tahun termasuk”. Bukan 1.573 atau 1.505 pasien terverifikasi. Jumlah 313 FKG UB + 1.260 IIUM, perempuan 997/laki-laki 576 sudah cocok. | Frozen data minimum_age_years 18.0, expected_images 1573, expected_groups 1505; manifest dan split. |
| N03 | §3.5.1: 32 / 38; §4.1.2/Tabel 4.2: 37 / 43 | “bukan ditentukan dari prediksi model”. Aliran 1.740 → 1.613 → 1.573 serta penanganan salinan identik berbeda dari citra hampir sama sudah dinyatakan tepat; variasi klinis lazim tidak otomatis dieksklusi. | Manifest inklusi/QC final dan kebijakan pembagian; tidak ada alasan melakukan QC ulang menurut kesalahan test. |
| N04 | §4.2.2: 40 / 46; §4.5: 45–46 / 51–52 | “seed ... bukan keanggotaan bagian uji”. Target 70/15/15, split seed 20260929, search seed 8128, final 1103/2207/3301, dan subset tetap sudah sesuai. Bukan tiga split atau cross-validation. | Frozen reproducibility dan ringkasan split: FKG UB 219/47/47; IIUM 882/189/189; overlap kelompok nol. |
| N05 | §3.5.3: 34 / 40; Gambar 4.1: 39 / 45; Tabel 4.6: 47 / 53 | “Tidak ada model ... gabungan”. E1 FKG→FKG, E2 FKG→IIUM, E3 IIUM→IIUM, E4 IIUM→FKG; checkpoint sama pada pasangan internal/lintas sumber, tanpa adaptasi target. | Frozen evaluation.scenarios dan 24 CSV; jumlah gabungan hanya inventaris. |
| N06 | §4.2.3/Tabel 4.4: 40–42 / 46–48; Gambar 4.2: 43 / 49 | “Vektor 1.792 → satu logit”. Struktur 32 MBConv dan pemisahan jalur BCE logit, sigmoid prediksi, serta gradien Grad-CAM sudah tepat sebagai spesifikasi, bukan hasil pelatihan. | Frozen model dan build_model; jangan menggantinya dengan dua-logit softmax atau model baru. |
| N07 | §3.5.4: 34 / 40; §4.6–4.7: 46–48 / 52–54 | “probabilitas sigmoid ≥0,5”; “laki-laki ... kelas positif”. BA utama; AUC dari probabilitas sebelum ambang, NA bila tak terdefinisi, tanpa pembobotan/resampling. Ringkasan SD sudah dibatasi pada variasi pelatihan, bukan CI/signifikansi. | Frozen objective/evaluation; metrics.py dan reporting.py. C05 hanya merinci F1 positif dan SD sampel. |
| N08 | §3.5.4: 34–35 / 40–41; §4.8: 48–49 / 54–55 | “Kelas target mengikuti label acuan”; “bukan ... penjelasan kausal”. Pilihan 8 citra sebelum prediksi, target z/−z, mode eval dengan gradien tanpa langkah Adam, dan batas anatomi sudah benar. | Frozen Grad-CAM dan metadata aktual. C06 hanya memperjelas P(laki-laki), parameter visual, dan slot. |
| N09 | §4.9: 49–56 / 55–62; Pers. (4.1)–(4.2): 50 / 56; Tabel 4.8–4.10: 51–55 / 57–61 | “contoh sintetis”; “kepala lokal”; “bukan ... skor E1–E4”. Toy 5×5, gradien numerik terbatas, satu langkah Adam, fitur tetap untuk prediksi/Grad-CAM lokal, serta 10 skor evaluasi terpisah sudah transparan. Tidak perlu menulis ulang menjadi perhitungan penuh B4. | Cocok dengan batas contoh: confusion matrix [[4,2],[1,3]], accuracy 0,7, BA 0,708333, F1 0,666667, AUC 0,875. Angka ini bukan capaian model aktual; audit ini bukan pemeriksaan ulang seluruh sel workbook. |

## 5. Keterbatasan bukti yang masih terbuka

Empat butir ini tidak menghalangi penerbitan catatan revisi, tetapi menghalangi pengisian fakta yang belum terbukti atau klaim verifikasi yang lebih kuat.

### B01 — Spesifikasi hardware lengkap belum tersedia

**Lokasi terkait:** §3.4, cetak 32/PDF 38; §4.5, cetak 44–45/PDF 50–51. **Petikan:** “Spesifikasi ... benar-benar digunakan dicatat pada tahap implementasi.”

Run mencatat GPU NVIDIA L40 dan versi runtime, tetapi arsip yang diperiksa tidak menetapkan CPU, RAM, kapasitas VRAM yang benar-benar tersedia, jumlah GPU yang dipakai, atau versi driver. Jangan menaksirnya dari nama GPU/host atau menulis spesifikasi mesin sesi ini sebagai mesin pelatihan.

**Redaksi aman bila perlu:** “Spesifikasi yang dapat diverifikasi dari rekaman eksperimen disajikan pada Bab V; komponen hardware lainnya belum dikonfirmasi.” Lengkapi hanya dari catatan server asli.

### B02 — Bukti izin penelitian, etik, anonimisasi, dan publikasi

**Lokasi terkait:** §3.3 kriteria inklusi butir 5, cetak 31/PDF 37. **Petikan:** “dapat digunakan sesuai izin institusi serta ketentuan etik”.

Ini persyaratan yang layak dipertahankan, bukan bukti bahwa nomor persetujuan, cakupan izin, masa berlaku, atau izin publikasi radiograf sudah diperiksa. Hash dan keberhasilan pelatihan tidak membuktikan otorisasi. Izin penelitian berbeda dari izin menerbitkan gambar/overlay; citra turunan tetap berpotensi sensitif.

**Tindakan minimum:** penulis mengonfirmasi dokumen dan cakupannya sebelum finalisasi/publikasi; catatan ini tidak menyimpulkan izin tidak ada. Jangan menambahkan nomor persetujuan atau klaim anonimisasi terverifikasi tanpa bukti.

### B03 — Metadata akuisisi, pasien, usia, dan lingkup penelaahan mutu

**Lokasi terkait:** §3.3, cetak 31/PDF 37; §3.5.1, cetak 32/PDF 38; §4.1.1–4.1.2, cetak 36–37/PDF 42–43.

PDF sudah tepat membedakan “Planmeca Romexis ... PACS, bukan ... unit radiografi panoramik” dan menyatakan Acteon X-MIND prime 2D menurut informasi pihak FKG UB. Frozen config tidak menambah bukti model unit IIUM, protokol akuisisi terperinci, pengenal pasien otoritatif, atau verifikasi usia dari tanggal individual. Usia ≥18 adalah usia tercatat; jangan mengubah kelompok konservatif menjadi pasien unik.

§3.5.1 menyebut pemeriksaan metadata/kriteria IIUM, sedangkan §4.1.2 menyebut peninjauan citra bertanda mutu kedua sumber oleh pihak FKG UB. Keduanya dapat saling melengkapi; tidak cukup bukti untuk menuduh kontradiksi atau mengklaim semua citra IIUM telah divalidasi pakar. Bila perlu, konfirmasikan siapa menelaah citra bertanda, cakupan, dan dasar pencatatannya.

**Redaksi minimum:** “Pemeriksaan metadata dibedakan dari penelaahan mutu citra bertanda; cakupan penelaahan mengikuti catatan QC yang tersedia.” Perbedaan sumber/perangkat tetap deskriptif dan tidak diatribusikan secara kausal.

### B04 — Tidak ada checkpoint biner/log preflight dalam arsip ini

**Lokasi terkait:** §4.5, cetak 45–46/PDF 51–52. **Petikan:** “hasil uji perangkat menetapkan satu ukuran bersama”.

Arsip berisi konfigurasi, history, hasil/identitas checkpoint, prediksi, serta Grad-CAM, tetapi tidak checkpoint biner maupun log preflight batch 8/16/32. Karena itu catatan ini tidak memverifikasi ulang bobot asli atau inferensi, tidak membuktikan alasan pemilihan batch, dan tidak menyatakan setiap kandidat batch telah diuji. Identitas kode lokal cocok dengan study, tetapi catatan git_dirty saja tidak menjelaskan seluruh keadaan server.

**Redaksi aman:** “Konfigurasi beku mencatat batch 8; rincian uji kapasitas hanya dapat dijelaskan sejauh log teknis tersedia.” Simpan bukti asli server; jangan mengisi kekosongan dengan perkiraan kegagalan memori, durasi, atau klaim optimalitas.

## 6. Urutan penerapan minimal

1. Perbaiki W01–W04 pada naskah sumber bila penulis menyetujui; pertahankan nomor persamaan dan cek render ulang.
2. Tambahkan jembatan C01 serta klarifikasi paling penting C03, C05, dan C06. C02, C04, dan C07 cukup dirujuk/disisipkan bila belum jelas; tidak memerlukan penulisan ulang Bab I–IV.
3. Pertahankan N01–N09. Hasil angka, keterbatasan generalisasi, serta temuan padding dibahas di bab hasil; jangan mendesain ulang metode setelah test.
4. Konfirmasi B01–B04 sebelum mengisi fakta tambahan. Pada finalisasi dokumen saja, sinkronkan §1.6 (cetak 4/PDF 10) dengan bab-bab sesudah Bab III dan perbarui daftar isi/tabel/gambar yang pada P1 masih belum mencantumkan Bab IV. Ini pekerjaan penyusunan final, bukan perubahan eksperimen.

Tidak dilakukan commit, push, perubahan PDF/bab/kode, atau publikasi radiograf. Satu-satunya dokumen proyek yang dibuat oleh audit ini adalah berkas catatan ini; render pemeriksaan bersifat sementara di /tmp.
