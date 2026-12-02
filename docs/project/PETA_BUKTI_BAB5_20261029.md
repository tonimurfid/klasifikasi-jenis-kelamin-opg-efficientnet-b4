# Peta bukti Bab V dan batas kesiapan naskah

Dokumen internal pendamping, bukan bagian narasi akademik. Dihasilkan ulang oleh `scripts/build_bab5_evidence.py`. Pemeriksaan mengabaikan indentasi awal baris pada pencocokan cuplikan, tetapi mempertahankan isi dan urutan baris. Cuplikan pendek merupakan bagian dari fungsi; tidak dimaksudkan sebagai program mandiri.

## 1. Identitas sumber

- SHA-256 kode eksperimen lokal cocok dengan rekaman study: `3d45f1de46b2b86ab2493679f1dbdcdce12b2becf8b83bec08c2c1307a408948`.
- Identitas konfigurasi beku: `beedb70b573b5a244ab748c4ff6f4e5fd6f30b2726b6cfa92e1700b897bc9885`.
- SHA-256 draf Bab V: `83e3cbdb5dded32d2a47025c05acdf4b6086c9a9890c3f852495f9a3da6c16e7`.

## 2. Keterlacakan cuplikan

| Kode Sumber | Fungsi yang ditampilkan | Sumber kode aktual | Baris asli | Panjang cuplikan |
|---|---|---|---|---:|
| 5.1 | Pemeriksaan lingkungan dan pembentukan identitas eksperimen | `implementation/src/opg/study.py` | 64–69 | 6 |
| 5.2 | Peluncuran percobaan pada proses dengan *seed* yang ditetapkan | `implementation/src/opg/experiments.py` | 117–121 | 5 |
| 5.3 | Pengaturan keacakan pada percobaan | `implementation/src/opg/reproducibility.py` | 33–41 | 9 |
| 5.4 | Pemeriksaan identitas pada manifest inklusi dan pembagian | `implementation/src/opg/manifests.py` | 151–154 | 4 |
| 5.5 | Penyesuaian bentuk citra sebelum augmentasi dan normalisasi | `implementation/src/opg/transforms.py` | 23–31 | 9 |
| 5.6 | Peluang penerapan dan pembentukan transformasi affine | `implementation/src/opg/transforms.py` | 34–44 | 11 |
| 5.7 | Konversi kanal dan normalisasi tensor | `implementation/src/opg/transforms.py` | 51–53 | 3 |
| 5.8 | Pembacaan dan pembentukan satu sampel dataset | `implementation/src/opg/data.py` | 22–29 | 8 |
| 5.9 | Pembentukan pemuat data | `implementation/src/opg/data.py` | 42–47 | 6 |
| 5.10 | Pemuatan model dan penyesuaian kepala klasifikasi | `implementation/src/opg/model.py` | 22–30 | 9 |
| 5.11 | Inisialisasi Adam dari konfigurasi efektif | `implementation/src/opg/engine.py` | 20–22 | 3 |
| 5.12 | Perhitungan fungsi objektif dan gradien pada satu *batch* | `implementation/src/opg/engine.py` | 99–113 | 15 |
| 5.13 | Mode evaluasi dan perhitungan BCE validasi | `implementation/src/opg/engine.py` | 124–131 | 8 |
| 5.14 | Pemilihan *checkpoint* dan pembaruan penghitung stagnasi | `implementation/src/opg/engine.py` | 82–91 | 10 |
| 5.15 | Penyimpanan *state* dan penggantian *checkpoint* terbaik | `implementation/src/opg/engine.py` | 174–181 | 8 |
| 5.16 | Pelaksanaan pencarian terpisah pada setiap sumber | `implementation/src/opg/experiments.py` | 133–137 | 5 |
| 5.17 | Pencatatan alias ketika *selected* identik dengan *baseline* | `implementation/src/opg/experiments.py` | 157–161 | 5 |
| 5.18 | Pembentukan catatan prediksi per citra | `implementation/src/opg/engine.py` | 134–142 | 9 |
| 5.19 | Perhitungan metrik dengan pemeriksaan nilai tidak terdefinisi | `implementation/src/opg/metrics.py` | 97–104 | 8 |
| 5.20 | Pencocokan label acuan pada tabel prediksi dengan metadata uji yang dikunci | `implementation/src/opg/inference.py` | 141–143 | 3 |
| 5.21 | Penghitungan gap berpasangan sebelum agregasi | `implementation/src/opg/reporting.py` | 123–127 | 5 |
| 5.22 | Pembentukan skor dan gradien kelas acuan | `implementation/src/opg/gradcam.py` | 105–109 | 5 |
| 5.23 | Pembobotan kanal dan pembentukan peta aktivasi positif | `implementation/src/opg/gradcam.py` | 116–117 | 2 |
| 5.24 | Interpolasi dan normalisasi peta yang aman terhadap maksimum nol | `implementation/src/opg/gradcam.py` | 124–132 | 9 |
| 5.25 | Pemeriksaan penyelesaian pengembangan sebelum evaluasi uji | `implementation/src/opg/inference.py` | 50–54 | 5 |

Nomor baris dalam penjelasan naskah mengacu pada cuplikan masing-masing, bukan nomor baris berkas asli pada tabel ini. Fungsi pemanggil, variabel konteks, dan langkah pemeriksaan yang tidak masuk cuplikan dijelaskan dalam paragraf pendamping. Kode eksperimen tidak diubah untuk menyesuaikan cuplikan.

## 3. Keputusan editorial

- Penelitian analitik menggunakan EfficientNet-B4; bukan klaim arsitektur baru atau modul domain generalization.
- Acuan Dzaki digunakan untuk pola pengantar–cuplikan–penjelasan blok baris, bukan menyalin modul/model/aturan eksperimennya.
- Bab V memuat implementasi, nilai konfigurasi aktual, pembagian data, dan mekanisme pemeriksaan. Skor test, keputusan pemenang dengan skor, grafik belajar, dan interpretasi Grad-CAM disiapkan untuk Bab VI.
- Istilah kode dipertahankan literal pada cuplikan. Narasi memakai bahasa Indonesia; istilah asing teknis yang belum diserap ditulis miring. Rujukan Tabel dan Kode Sumber diawali kapital serta dicetak tebal.
- Catatan lintas Bab I–IV disediakan terpisah. PDF P1 tidak diubah dan riwayat rancangan tidak ditulis ulang seolah merupakan konfigurasi aktual sejak awal.

## 4. Informasi yang belum dibuktikan oleh arsip

- Checkpoint biner tidak tersedia: tidak dilakukan pengukuran ulang model atau pemeriksaan byte bobot.
- CPU, RAM, versi driver NVIDIA, dan kapasitas memori GPU aktual belum tercantum dalam bukti yang diterima. Naskah tidak mengisinya berdasarkan dugaan nama host atau spesifikasi produk.
- Uji teknis GPU yang dibagikan melalui percakapan tidak disertakan sebagai report preflight dalam arsip. Narasi menjelaskan prosedur yang telah dijalankan, tetapi bukti arsipnya sebaiknya dilengkapi dari server.
- Kesesuaian manifest tidak memverifikasi ulang label sumber, usia individual dari tanggal privat, atau semua keterkaitan pasien yang tidak tercatat. Izin etik/publikasi harus dibuktikan melalui dokumen terpisah.
- Keberhasilan pemeriksaan rekaman tidak membuktikan deployment klinis aman, tidak ada shortcut, atau penyebab kausal gap lintas sumber.

## 5. Pemeriksaan sebelum dipindahkan ke Word

1. Lengkapi spesifikasi perangkat dari server bila diwajibkan pedoman; tidak perlu mengulang training.
2. Cocokkan nomor tabel, kode sumber, dan halaman secara otomatis setelah penggabungan dengan Bab I–IV.
3. Pada kotak kode, pertahankan indentasi asli; nomor baris harus terpisah dari teks kode, bukan bagian dari program.
4. Sumber pustaka model mengikuti referensi yang sudah digunakan Bab II. Jangan menciptakan entri rujukan atau mengklaim membaca sumber baru yang belum diperiksa.
5. Kurva dan peta hasil masuk Bab VI; gambar radiograf turunan tidak diunggah publik tanpa izin.

Untuk melengkapi spesifikasi, peneliti dapat membagikan keluaran `lscpu`, `free -h`, dan `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` dari server eksperimen. Jangan menyertakan token atau dump variabel lingkungan. Laporan preflight asli yang tersimpan di server juga dapat ditambahkan sebagai bukti diagnostik tanpa mengulang training.
