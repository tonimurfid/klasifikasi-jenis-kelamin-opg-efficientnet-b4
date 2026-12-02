# Laporan PDF hasil eksperimen

`LAPORAN_ANALISIS_EKSPERIMEN_20261103.pdf` adalah laporan analisis internal dalam bahasa Indonesia, bukan perubahan hasil beku atau naskah Bab VI final. Berisi diagram alur pengembangan dan evaluasi, konfigurasi/data, hasil tuning, hasil test per skenario/seed, gap berpasangan, sembilan kurva pelatihan final unik, dan seluruh 32 slot Grad-CAM dari delapan citra.

**Privasi:** PDF menyertakan gambar turunan radiograf. Jangan mengunggahnya ke repo publik atau menerbitkan gambar tanpa memastikan izin. PDF diabaikan pada aturan Git lokal. Tidak ada token atau checkpoint yang disertakan.

## Pembuatan ulang

Gunakan environment terpisah dari environment penelitian, dengan Python 3.12 dan paket pada `scripts/requirements-results-report.txt`. Font DejaVu Sans regular/bold harus tersedia di `/usr/share/fonts/truetype/dejavu/`.

```bash
python3 -m venv /tmp/skripsi-results-report-env
/tmp/skripsi-results-report-env/bin/pip install -r scripts/requirements-results-report.txt
/tmp/skripsi-results-report-env/bin/python scripts/build_experiment_results_pdf.py
/tmp/skripsi-results-report-env/bin/python scripts/check_experiment_results_pdf.py
```

Jalankan dari root repo. Arsip `hasil_eksperimen_analisis.tar.gz`, sumber implementasi, dan manifest lokal yang sesuai dibutuhkan untuk cakupan audit lengkap. Script tidak memuat bobot, mengubah konfigurasi, menjalankan training, atau mengakses jaringan. Instalasi paket adalah tahap terpisah yang memerlukan jaringan.

## Pemeriksaan dan batas

- PDF dibangun dari JSON, CSV, history, dan PNG arsip setelah audit independen. Grafik bersifat vektor; gambar Grad-CAM memakai PNG sumber.
- Pemeriksa PDF mencocokkan 32 ringkasan metrik yang tampil, batas teks halaman, glyph, jumlah halaman, dan bookmark, lalu menghasilkan preview untuk pemeriksaan visual.
- Receipt pembuatan dan QA tersimpan pada JSON pendamping. Preview ditaruh di folder sementara; inspeksi visual tetap perlu dilakukan setelah membuat ulang dokumen.
- Audit berstatus `passed_with_warnings`: selisih probabilitas evaluator–Grad-CAM dipertahankan dan penyebabnya tidak diklaim pasti. Semua kelas dan referensi checkpoint pada 32 slot cocok.
- Checkpoint biner tidak tersedia; tidak dilakukan inferensi ulang. Tidak ada klaim validitas klinis, autentisitas menyeluruh, atau kausalitas perangkat.
