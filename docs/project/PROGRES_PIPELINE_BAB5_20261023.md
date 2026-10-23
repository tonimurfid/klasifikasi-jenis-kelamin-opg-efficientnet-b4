# Penyiapan Kode Pipeline Bab V

Tanggal: 23 Oktober 2026. Tindak lanjut dari [implementasi awal A–B](PROGRES_BAB5_TAHAP_A_B_20261023.md). Kode eksperimen kini tersedia di `implementation/`; eksekusi pada server dan penetapan pengaturan perangkat dilakukan peneliti mengikuti [runbook](../../implementation/RUNBOOK_GPU.md).

## Komponen yang telah ditambahkan

| Modul | Fungsi |
| --- | --- |
| `engine.py` | Train/validasi per epoch, rerata BCE berdasarkan sampel, float32/AMP CUDA, early stopping, pemilihan dan penyimpanan checkpoint terbaik |
| `study.py` | Pembekuan YAML, pemeriksaan versi perangkat lunak/kode, bukti pemenang pencarian, registry pengembangan kedua sumber |
| `experiments.py` | Empat kandidat per sumber, proses Python terpisah untuk setiap seed, percobaan final, pencatatan kegagalan, alias konfigurasi identik |
| `metrics.py` | Confusion matrix, accuracy, BA, precision, sensitivitas, spesifisitas, F1, AUC-ROC dengan penanganan skor seri dan NA |
| `inference.py` | Prediksi E1–E4, CSV per citra, pemeriksaan identitas hasil, penggabungan, dan penyimpanan visualisasi |
| `reporting.py` | Rerata/SD sampel tiap skenario, hitungan seed valid/NA, serta gap E1−E2/E3−E4 yang dipasangkan menurut seed |
| `gradcam.py` | Peta kelas z/−z, normalisasi per citra, pemetaan bilinear, serta heatmap/overlay tanpa dependensi plotting tambahan |
| `artifacts.py` | Hash dan penerbitan satu kali record JSON serta pemeriksaan lokasi berkas hasil |

CLI menyediakan `validate`, `preflight`, `freeze`, `search`, `train-final`, `evaluate`, `aggregate`, dan `gradcam`. Pekerja internal `_fit` dipanggil otomatis pada proses baru untuk mempertahankan pengaturan seed saat startup.

## Pengaturan dan pengamanan prosedur penelitian

- Contoh pengaturan GPU: [`server.example.yaml`](../../implementation/configs/server.example.yaml), mewarisi pengaturan data, split, seed, dan transformasi yang tersedia.
- `freeze` merupakan perintah eksplisit setelah pengaturan operasional ditinjau. Hasilnya YAML penuh dengan versi perangkat lunak aktual dan nilai yang telah diselesaikan.
- Study mengikat hash konfigurasi, kode, inklusi data, dan split. Perubahan identitas ini menghentikan penggunaan study yang sama.
- Pemilihan konfigurasi direkonstruksi dari keempat run pencarian sumber, termasuk BA, BCE, urutan kandidat, hash record, dan hash checkpoint. Label kandidat serta hiperparameternya harus sesuai pemenang yang terverifikasi.
- Semua run final kedua sumber dan tiga seed harus selesai sebelum registry pengembangan dibentuk. Evaluator dan visualisasi memeriksa registry sebelum membuka citra uji.
- Konfigurasi terpilih yang identik dengan baseline menggunakan alias pada run baseline dengan seed yang sama. Slot pelaporan dan run unik dicatat terpisah.
- Setiap CSV prediksi dikaitkan dengan skenario, sumber model/uji, konfigurasi, seed, dan checkpoint. Penggabungan memeriksa identitas citra/label, hash, aturan ambang, dan metrik yang dihitung ulang.
- Probabilitas memakai sigmoid float32 secara konsisten, termasuk ketika forward menggunakan AMP. Ini menjaga keputusan ambang tetap sama antara evaluator dan metadata visualisasi untuk logit yang sama.

## Cakupan verifikasi lokal

Pengujian menggunakan lingkungan CPU yang tercatat pada laporan tahap A–B. Suite mencakup validasi konfigurasi/data, pemilihan model, checkpoint/RNG, penerbitan record, proses worker, evaluasi dan pelaporan, serta Grad-CAM. Audit rilis nyata tetap hanya membaca manifest/metadata; pengujian evaluator dan visualisasi menggunakan data sintetis.

Eksekusi akhir `OPG_REAL_AUDIT=1 ... python -m unittest discover -s implementation/tests -q` menyelesaikan **88 pengujian, seluruhnya lulus**. Dua penelaah terpisah memeriksa pengikatan hasil terhadap run dan konsistensi Grad-CAM. Temuan bukti pemenang pencarian, identitas CSV, serta sigmoid AMP telah diperbaiki dan ditutup melalui pemeriksaan ulang serta pengujian regresi.

Integrasi sintetis memeriksa:

1. Pelatihan per epoch pada jaringan kecil dan penyimpanan state Adam/RNG/precision.
2. Pemilihan kandidat menurut BA tertinggi, BCE terendah, lalu urutan kandidat.
3. Penolakan pemilihan yang tidak mempunyai empat bukti run pencarian atau mengklaim pemenang yang berbeda.
4. Penyelesaian kedua sumber, enam run baseline dan enam alias selected pada kasus hiperparameter identik.
5. Dua belas slot final yang membuka 24 slot evaluasi, dengan 12 pasangan checkpoint–sumber uji unik pada fixture alias tersebut.
6. Penggabungan skor dan gap antar-seed, termasuk aturan nilai tidak terdefinisi.
7. Delapan citra sintetis pada empat pasangan model/konfigurasi, menghasilkan 32 slot Grad-CAM.
8. Penolakan CSV yang rusak atau tertukar antara baseline/selected walaupun referensi hash ikut tertukar.
9. Grad-CAM pada arsitektur EfficientNet-B4 sesungguhnya dengan bobot acak dan masukan sintetis 3 × 380 × 380.
10. Logit half precision yang berada dekat ambang 0,5 tetap berada pada sisi ambang yang benar setelah sigmoid float32.

Contoh metrik manual pada Bab IV juga diperiksa: TN=4, FP=2, FN=1, TP=3, BA=0,708333, serta AUC=0,875. Perhitungan SD memakai pembagi n−1 dan menghitung selisih dalam seed yang sama sebelum merangkum gap.

Kode AMP CUDA dan kapasitas L40 belum dijalankan pada mesin sesi ini. Pengujian lokal tidak menghasilkan skor penelitian, pemilihan hiperparameter nyata, checkpoint final penelitian, atau peta Grad-CAM radiograf uji. Hasil tersebut akan dibuat ketika peneliti menjalankan pipeline pada data dan konfigurasi beku di server.

## Langkah eksekusi di server

Urutannya adalah penyiapan lingkungan/dataset → tinjauan YAML dan preflight kedua sumber → freeze → search → train-final → evaluate → aggregate → gradcam. Perintah lengkap, susunan direktori hasil, serta penanganan percobaan terhenti ada pada runbook.

Checkpoint menyimpan state yang diperlukan pada titik terbaik. Perintah melanjutkan rangkaian dari run yang sudah selesai; pengulangan gangguan yang diizinkan dimulai dari awal. Pemulihan di tengah epoch belum disediakan. Semua hasil, bobot, dan lingkungan lokal tetap berada di lokasi yang diabaikan Git.
