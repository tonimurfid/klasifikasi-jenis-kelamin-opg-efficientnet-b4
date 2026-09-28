# Manualisasi EfficientNet-B4 contoh kecil — workbook parsial

`manualisasi_efficientnet_b4_contoh.xlsx` adalah spreadsheet **PARSIAL** untuk contoh sintetis Bab IV §4.2 pada draf lama, yang akan dilengkapi untuk §4.9 pada draf restrukturisasi. Ini bukan manualisasi jaringan EfficientNet-B4 penuh atau hasil data radiograf.

Rumus Excel sel-referensial menghitung forward stem (konvolusi, BN training, SiLU), pooling/dropout/logit/BCE kepala, backward kepala hingga peta fitur, dan satu langkah Adam untuk bobot kepala. Baris Adam kedua memperlihatkan pembaruan kernel pusat stem, tetapi gradiennya diimpor dari `scripts/verify_manualisasi_efficientnet.py`.

**Batas penting:** peta fitur akhir `A` di sheet `Fitur_Head` diimpor dari verifier. Karena itu, perubahan input di `Input_Stem` hanya menghitung ulang sheet `Stem`, tidak merambat ke kepala. Workbook belum merumuskan forward ekspansi, depthwise, SE, proyeksi, residual/stochastic depth, dan konvolusi akhir; juga belum merumuskan backward melalui bagian-bagian tersebut, BN/SiLU stem, atau gradien kernel stem. Statistik BN mode evaluasi, Grad-CAM, metrik evaluasi, dan pengulangan blok B4 juga di luar cakupan.

`Crosscheck` membandingkan keluaran default dengan snapshot numerik verifier. Rumus disimpan dengan cache nilai hasil hitungan Python independen; kalkulasi ulang workbook oleh aplikasi spreadsheet belum diuji di lingkungan pembuat yang tidak memiliki Excel/LibreOffice. Jika input diubah, rujukan snapshot tidak otomatis berubah.

Bangun ulang tanpa mengubah dependensi repo:

```bash
python3 -m venv /tmp/manualisasi-efficientnet-venv
/tmp/manualisasi-efficientnet-venv/bin/pip install xlsxwriter openpyxl
/tmp/manualisasi-efficientnet-venv/bin/python scripts/build_manualisasi_efficientnet_workbook.py
```
