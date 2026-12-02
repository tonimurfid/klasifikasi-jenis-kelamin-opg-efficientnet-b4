# Rencana Bab VI — Hasil dan Pembahasan Penelitian

**Penelitian:** Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4.
**Status diperbarui 20 November 2026:** hasil kuantitatif, visualisasi awal, instrumen aktual, paket B01–B16, dan satu respons lengkap telah tersedia. Draf lengkap ditulis pada [Bab VI](../skripsi/chapters/bab6_hasil_dan_pembahasan_draft.md). Respons berasal dari satu penilai dari FKG yang sedang menjalani pendidikan profesi kedokteran gigi (*koas*), bukan disebut dokter gigi atau pakar. Tidak ada penilai tambahan yang direncanakan dalam analisis ini.

## 1. Pola penyajian yang diadaptasi dari Dzaki

Bab VI [skripsi Dzaki Rafif Malik](../references/Skripsi_DzakiRafifMalik_215150207111004.pdf) berada pada halaman cetak 156–170 (halaman PDF 174–188). Subbab 6.1 menyajikan hasil baseline dan hasil pelabelan domain semu secara terpisah. Subbab 6.2 bergerak dari analisis masing-masing konfigurasi ke perbandingan pada domain target, perbandingan pada domain sumber, lalu selisih kinerja sumber–target. Tabel memberi angka pembanding; grafik membantu membaca pola; paragraf menjelaskan temuan dan pengecualiannya. Halaman PDF 174, 179, dan 184 juga diperiksa secara visual untuk melihat penempatan tabel dan grafik.

Pertahankan urutan **hasil → analisis perbandingan → interpretasi**, tetapi jangan menyalin eksperimennya. Dzaki membandingkan metode deteksi intrusi dengan variasi pelabelan domain semu. Penelitian ini menganalisis EfficientNet-B4 yang sudah tersedia: apakah kinerjanya berubah saat sumber uji berbeda, apakah penyesuaian hiperparameter memperbaiki hasil uji, dan bagian citra mana yang tampak disorot Grad-CAM. Tidak ada algoritme generalisasi domain baru, pelabelan semu, atau pelatihan pada data gabungan. Pembahasan Grad-CAM berdiri sendiri karena menjawab pertanyaan yang tidak ada pada penelitian Dzaki.

## 2. Kerangka Bab VI dan bahan yang dimasukkan

| Subbab | Isi yang ditulis | Bahan utama |
|---|---|---|
| **6.1 Hasil Pengujian** | Perkenalkan skenario, dukungan per kelas pada set uji, metrik utama, dan pengulangan. Rujuk Bab III–V; jangan mengulang kode, arsitektur, atau manualisasi. | Peta E1–E4; 47 citra uji FKG UB (29 perempuan, 18 laki-laki) dan 189 citra uji IIUM (120 perempuan, 69 laki-laki). |
| **6.1.1 Hasil Penyesuaian Hiperparameter** | Tampilkan empat kandidat per sumber dengan laju pembelajaran, *weight decay*, *balanced accuracy* (BA) validasi, dan BCE validasi. Pisahkan seed pencarian 8128 dari seed final 1103, 2207, dan 3301. | Delapan `result.json` tahap `search`. UB memilih C03 (laju pembelajaran 0,0001, *weight decay* 0,0001; BA validasi 91,67%); IIUM memilih C01 (0,0001 dan 0; BA validasi 96,05%). Pemilihan berdasarkan BA validasi, lalu BCE dan urutan kandidat sebagai pemutus seri sesuai protokol. |
| **6.1.2 Hasil Pengujian Internal dan Lintas Sumber** | Sajikan BA utama dan metrik pendamping untuk baseline dan konfigurasi terpilih. Gunakan rerata ± simpangan baku (SD) sampel antar-seed; tampilkan hasil tiap seed di lampiran. | `per_scenario.csv` dan `per_run.csv`; metrik pendamping: akurasi, presisi, sensitivitas, spesifisitas, F1 kelas positif (laki-laki), dan AUC-ROC. |
| **6.2 Analisis Hasil Pengujian** | Buka dengan pola yang paling menonjol. Utamakan perubahan internal–lintas sumber, kemudian penyesuaian hiperparameter dan jenis kesalahan. Jangan membacakan ulang seluruh isi tabel. | Grafik BA E1–E4 dengan rerata dan titik tiap seed. |
| **6.2.1 Perubahan Kinerja Internal–Lintas Sumber** | Bandingkan **E1−E2** untuk model FKG UB dan **E3−E4** untuk model IIUM. Hitung selisih pada konfigurasi dan seed yang sama terlebih dahulu, lalu ringkas dalam poin persentase. | `gaps.csv` dan `per_run.csv`; tabel rerata ± SD selisih dan grafik pasangan internal–lintas sumber. |
| **6.2.2 Perbandingan Baseline dan Konfigurasi Terpilih** | Bandingkan BA *selected* − baseline pada skenario dan seed yang sama. Jelaskan bahwa pemenang validasi bukan otomatis pemenang uji. Jangan membaca alias IIUM sebagai model independen. | `per_run.csv`, hasil pencarian, dan catatan alias. Kurva BCE dan BA validasi cukup menjadi penunjang; jangan membuat kurva BA latih yang tidak direkam. |
| **6.2.3 Pola Kesalahan Klasifikasi** | Bahas sensitivitas dan spesifisitas; jelaskan kesalahan perempuan → laki-laki pada uji lintas sumber. Untuk perbandingan pendukung pada set uji yang sama, gunakan E1 vs E4 (uji FKG UB) dan E2 vs E3 (uji IIUM). Jangan menyamakannya dengan selisih utama dalam 6.2.1. | Tabel sensitivitas–spesifisitas. Jika menampilkan matriks kebingungan pada naskah utama, gunakan seed 1103 untuk semua skenario agar konsisten; matriks tiap seed tersedia di lampiran. |
| **6.3 Analisis Visualisasi Grad-CAM** | Pisahkan visualisasi berpasangan delapan citra uji dari telaah eksploratif Google Form B01–B16 oleh satu penilai dari FKG. | Panel perbandingan model, tabel komposisi kasus form, 2 relevan, 10 sebagian relevan, dan 4 tidak relevan. |
| **6.4 Keterbatasan dan Ringkasan Temuan** | Rangkum jawaban penelitian tanpa mengulang kesimpulan dan saran Bab VII. Bahas satu pembagian tetap, dua sumber, unit citra bukan pasien unik, dan keterbatasan interpretasi peta. | Tidak perlu tabel baru. |

### Angka jangkar untuk menulis narasi

| Skenario | Sumber latih → sumber uji | BA baseline (%) | BA terpilih (%) |
|---|---|---:|---:|
| E1 | FKG UB → FKG UB | 83,24 ± 3,14 | 79,53 ± 7,51 |
| E2 | FKG UB → IIUM | 76,81 ± 2,65 | 75,11 ± 2,01 |
| E3 | IIUM → IIUM | 94,15 ± 0,47 | 94,15 ± 0,47 (alias) |
| E4 | IIUM → FKG UB | 60,50 ± 4,49 | 60,50 ± 4,49 (alias) |

- **Selisih utama:** E1−E2 pada model FKG UB sebesar **6,43 ± 4,44 poin** untuk baseline dan **4,42 ± 8,55 poin** untuk konfigurasi terpilih. E3−E4 pada model IIUM sebesar **33,64 ± 4,66 poin**; kedua konfigurasi merujuk hasil yang sama. Gunakan angka tak dibulatkan untuk menghitung selisih, bukan angka persen yang sudah ditampilkan.
- **Penyesuaian hiperparameter:** BA terpilih FKG UB lebih rendah daripada baseline, sebesar **3,70 poin** di E1 dan **1,70 poin** di E2. Selisih internal–lintas sumber yang lebih kecil tidak berarti generalisasi membaik: kedua skor uji turun, dengan penurunan lebih besar pada E1. Hasil ini tidak membuktikan penyebabnya adalah *overfitting*.
- **Kesalahan per kelas:** pada baseline, sensitivitas/spesifisitas E2 adalah **98,07%/55,56%** dan E4 **79,63%/41,38%**. Laporkan banyaknya kesalahan pada kelas perempuan secara deskriptif. Jelaskan bahwa laki-laki adalah kelas positif agar arti sensitivitas, spesifisitas, dan F1 tidak terbalik.
- **Batas perbandingan:** E1−E2 dan E3−E4 membandingkan set uji yang berbeda. Perbedaan model perangkat panoramik dapat menjadi salah satu penjelas bersama protokol akuisisi, ukuran data, dan komposisi sampel. Rancangan ini tidak mengisolasi pengaruh alat, institusi, etnis, atau populasi. SD antar-seed pada set uji tetap bukan interval ketidakpastian pasien dan bukan bukti signifikansi statistik.
- **Jumlah percobaan:** delapan pencarian dan sembilan pelatihan final unik. Dua puluh empat slot pelaporan uji mewakili 18 pasangan checkpoint–set uji unik karena alias IIUM. Jangan menghitung alias sebagai pengulangan baru atau menjumlahkan matriks tiga seed seolah citranya berbeda.

## 3. Rincian Subbab 6.3 — dua analisis Grad-CAM

### 6.3.1 Visualisasi Grad-CAM Berpasangan pada Delapan Citra Uji

Gunakan keluaran server `gradcam/20261029T050028Z_1aca7330/` di arsip eksperimen, yang telah dipakai pada halaman 14–18 [laporan analisis eksperimen](../reports/LAPORAN_ANALISIS_EKSPERIMEN_20261103.pdf). Delapan citra dipilih menurut peringkat SHA-256 sebelum prediksi diperiksa, dua per kombinasi sumber dan label. Bandingkan empat slot per citra: FKG UB baseline/terpilih dan IIUM baseline/terpilih. Seluruhnya menggunakan seed 1103, lapisan `features.8`, dan target **label acuan**, bukan otomatis kelas prediksi. Dua slot IIUM menggunakan checkpoint yang sama.

Gunakan empat citra contoh pada isi utama: ambil citra pertama menurut urutan seleksi asli pada setiap kombinasi sumber–label, bukan menurut penampilan peta. Sajikan seluruh delapan panel di lampiran jika izin gambar dan verifikasi anonimisasi memungkinkan. Jelaskan perbedaan lokasi aktivasi serta sorotan pada tepi atau padding. Untuk kesalahan klasifikasi, jangan menyebut peta label acuan sebagai penjelasan kelas yang salah diprediksi. Jangan membandingkan warna merah sebagai pengaruh absolut antarcitra. Selisih maksimum probabilitas visualisasi terhadap evaluator sekitar 0,00742 dengan keputusan kelas tetap; jangan mengganti skor resmi uji dengan skor visualisasi atau menetapkan penyebab selisih tanpa bukti.

### 6.3.2 Telaah Eksploratif Grad-CAM oleh Penilai dari FKG

Gunakan paket Google Form **B01–B16** dari `qualitative_gradcam_16_mandibula_balanced/`, bukan K01–K16 sebagai satu paket utuh. Folder berisi 48 PNG dan `metadata_balanced.json`. Seluruh 16 kasus cocok dengan label, prediksi ambang 0,5, dan hash checkpoint yang tercatat pada CSV uji untuk skenario masing-masing; ini verifikasi konsistensi artefak, bukan inferensi ulang. Model yang digunakan adalah konfigurasi terpilih per sumber, seed 1103; targetnya **kelas prediksi**. Visualisasi memakai `features.8`, normalisasi `per_image_max`, dan palet *jet*. Overlay memadukan 40% peta warna dengan 60% radiograf; bidang persegi beserta padding tetap terlihat.

| Skenario | Laki-laki benar | Perempuan benar | Laki-laki salah | Perempuan salah |
|---|---:|---:|---:|---:|
| E1 — FKG UB → FKG UB | 0 | 2 | 1 | 1 |
| E2 — FKG UB → IIUM | 0 | 2 | 1 | 1 |
| E3 — IIUM → IIUM | 2 | 0 | 1 | 1 |
| E4 — IIUM → FKG UB | 2 | 0 | 1 | 1 |
| **Total** | **4** | **4** | **4** | **4** |

Pemilihan seimbang **secara total**, bukan satu citra per kombinasi jenis kelamin × status prediksi pada setiap skenario. Delapan kasus benar memiliki catatan pemilihan yang menonjolkan aktivasi di rahang bawah; delapan kasus salah dipertahankan dari daftar K terkunci tanpa syarat lokasi aktivasi. Karena kriterianya berbeda, penilaian **tidak dapat dipakai untuk menyimpulkan bahwa prediksi benar lebih sering menyorot mandibula**. Empat dari 16 kasus memiliki puncak pada padding menurut metadata ekspor; angka ini tidak mewakili seluruh data uji dan bukan temuan penilaian P01. Paket B mencakup 16 radiograf dan 16 kelompok tercatat berbeda, bukan 16 pasien terverifikasi. Satu radiograf juga masuk set awal, jadi jangan menyebut gabungannya sebagai 24 radiograf unik.

**Status tanggapan: satu respons lengkap, 16 kasus × tiga jawaban tanpa bagian kasus yang kosong.** Kategori hasil: relevan 2 (12,5%), sebagian relevan 10 (62,5%), tidak relevan 4 (25%), tidak dapat dinilai 0. Instrumen aktual meminta jawaban bebas untuk area, bukan pilihan majemuk kategori anatomi. Jangan mengubah jawaban bebas menjadi frekuensi kategori anatomi tanpa aturan pengodean eksplisit dan pemeriksaan terpisah.

| Tabel | Kolom atau ringkasan setelah respons tersedia |
|---|---|
| Kelengkapan penilaian | Jumlah penilai, jumlah kasus yang dijawab, jumlah respons penilai–kasus yang sah, jumlah kosong, dan jumlah “tidak dapat dinilai”. Bedakan baris kosong dari jawaban kategoris. |
| Area yang disorot | Tabel per kasus berdasarkan jawaban bebas aktual. Pertahankan transkrip asli; jangan mengklaim penilai mengisi kotak pilihan. B10 mengulang sisi kiri; B12 menyebut maksila pada area tetapi mandibula pada alasan. Keduanya ditandai untuk klarifikasi tanpa perubahan sepihak. |
| Relevansi dan alasan | Jumlah per kategori seperti pada instrumen aktual, disertai alasan deskriptif yang sudah dianonimkan. Laporkan satu penilai P01 pada 16 kasus; tidak ada suara mayoritas, penilai tambahan, atau penghitungan kesepakatan antarpenilai. |

Instrumen PDF aktual, 32 gambar formulir, dan urutan 16 kelompok pertanyaan telah dicocokkan dengan paket B dan Excel. Gunakan kode penilai P01, tanpa nama atau NIM. Laporkan apa yang disembunyikan dari penilai dan apakah penanda alat masih terlihat; jangan mengklaim penyamaran penuh tanpa pemeriksaan. Pisahkan catatan seleksi pada JSON dari respons P01. Telaah ini menilai kewajaran anatomis pada contoh terpilih, bukan standar acuan lokalisasi, validasi klinis, atau bukti kausal; tidak dilakukan penghitungan kesepakatan antarpenilai.

## 4. Urutan kerja dan pemeriksaan akhir

1. **Mulai dari 6.1 dan 6.2.** Gunakan `hasil_eksperimen_analisis.tar.gz` sebagai sumber utama. Tabel salinan dan kurva tersedia pada [aset audit eksperimen](assets/analisis_eksperimen_20261029/README.md), dengan penjelasan dalam [catatan audit](ANALISIS_HASIL_EKSPERIMEN_20261029.md). Verifikasi skenario, n uji per kelas, seed, alias, satuan persen versus poin persentase, dan metrik tidak terdefinisi (`NA` beserta alasannya).
2. **Tulis 6.3.1 dan kerangka metode 6.3.2.** Ambil contoh dari prosedur yang sesuai, bukan dari paket yang tampak lebih menarik. Susun tiap paragraf sebagai temuan → angka atau panel pendukung → interpretasi dan batasnya. Gunakan istilah “radiograf panoramik gigi” secara konsisten; beri nomor tabel/gambar berurutan dan tulis rujukan dengan kapital awal, misalnya “ditunjukkan pada **Tabel 6.1**”.
3. **Tulis hasil 6.3.2 menggunakan respons yang sudah diterima.** Sajikan kategori, tabel kasus, ringkasan alasan, dan keterbatasan satu penilai. Jangan menyebut 12/16 kasus sebagai 75% tervalidasi. Klarifikasi B10/B12 dan izin publikasi gambar tidak boleh diisi dengan asumsi; simpan sebagai catatan pendamping draf.
4. **Selaraskan Bab I–V setelah prosedur form terkonfirmasi.** Pada Bab III, tambahkan telaah eksploratif sebagai instrumen tambahan; pada Bab IV–V, bedakan pemilihan kasus, target kelas, dan tampilan visualnya dari protokol awal. [PDF Bab I–V saat ini](../../Skripsi_FatoniMurfidSyaafii_Bab_I_V_Revisi_20261103.pdf) masih memiliki rumusan tentang penerapan EfficientNet-B4. Jika rumusan itu dihapus, sesuaikan tujuan dan simpulan Bab VII; jangan mengklaim penelitian mengusulkan arsitektur baru. Tidak ada perubahan Bab I–V dalam pekerjaan perencanaan ini.

**Seluruh bagian 6.1–6.4 dapat ditulis sekarang.** Tidak diperlukan pelatihan ulang, pemilihan ulang kasus, atau perubahan skor uji. Pisahkan kebutuhan klarifikasi respons dan izin publikasi dari hasil yang telah tersedia. Draf tidak otomatis mengubah Bab I–V, mengunggah gambar, atau menerbitkan tanggapan.
