# Manualisasi EfficientNet: audit rinci contoh kecil

Untuk pembacaan awal yang lebih mudah, gunakan dahulu [versi ringkas dengan penjelasan setiap langkah](../manualisasi_mbconv_ringkas_20260929/README.md). Workbook pada folder ini tetap disimpan sebagai audit gradien jaringan kecil yang lebih lengkap.

`manualisasi_efficientnet_b4_rumus_lengkap.xlsx` menghitung satu jaringan kecil yang mewakili **jenis operasi** EfficientNet-B4. Sebanyak 48 elemen masukan dan 77 parameter sintetis membentuk 1.172 node graf. Workbook memuat 2.734 rumus sel yang tersambung dari masukan melalui konvolusi awal, BN/SiLU, ekspansi, *depthwise*, SE, proyeksi, *stochastic depth*/residual, konvolusi akhir, agregasi, *dropout*, kepala, BCE, dan gradien balik sampai masukan. Langkah Adam untuk bobot kernel awal serta bobot kepala memakai gradien yang dihitung dalam workbook, bukan gradien yang diimpor. Sheet `Jejak` menampilkan nilai dan gradien per tahap, sedangkan `Forward`/`Backward` memperlihatkan rumus primitif yang dapat diaudit.

Sheet `Prediksi` dan `GradCAM` adalah **perhitungan kepala inferensi lokal** pada peta fitur contoh pelatihan yang dibekukan. Keduanya bukan *forward* ulang seluruh jaringan dengan statistik BN tersimpan. Sheet `Metrik` dan `Pasangan_AUC` memakai sepuluh skor sintetis terpisah, bukan skor hasil satu citra contoh. Perhitungan angka setiap blok dan jutaan nilai jaringan B4 yang sebenarnya tidak dilakukan. Rasio ekspansi dua pada contoh tidak mengganti konfigurasi B4. Semua angka bukan radiograf, bobot pralatih, atau hasil eksperimen.

`Check` membandingkan 33 keluaran representatif dengan [verifier numerik](../../../../scripts/verify_manualisasi_efficientnet.py). Verifier memeriksa 125 gradien terhadap beda hingga pusat; galat absolut maksimum `1,35 × 10⁻¹⁰`. Seluruh **2.734 rumus** juga dievaluasi ulang oleh mesin spreadsheet Python `formulas`; tidak ada rumus hilang atau tidak cocok dengan nilai cache, dan galat absolut terbesar `3,11 × 10⁻¹⁴`. Kalkulasi ulang dengan Excel/LibreOffice tetap disarankan sebelum tabel dipindahkan ke naskah.

Reproduksi workbook pada lokasi keluaran baru, bukan menimpa file lama:

```bash
python3 -m venv /tmp/manualisasi-efficientnet-venv
/tmp/manualisasi-efficientnet-venv/bin/pip install openpyxl xlsxwriter formulas
/tmp/manualisasi-efficientnet-venv/bin/python scripts/build_manualisasi_efficientnet_full.py --output /tmp/manualisasi_efficientnet_ulang.xlsx
/tmp/manualisasi-efficientnet-venv/bin/python scripts/audit_manualisasi_efficientnet_full.py --workbook /tmp/manualisasi_efficientnet_ulang.xlsx
```

Workbook parsial sebelumnya tetap disimpan terpisah sebagai riwayat kerja. Buka sheet `Panduan` lebih dahulu; mengubah sel kuning pada `Inputs` akan mengalirkan perubahan ke rumus jaringan kecil. Nilai cache pada file yang disimpan hanya sesuai masukan default; aplikasi spreadsheet perlu menghitung ulang setelah perubahan.
