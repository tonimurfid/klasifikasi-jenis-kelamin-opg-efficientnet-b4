# Bahan analisis eksperimen

Dihasilkan oleh `scripts/analyze_experiment_archive.py` dari arsip penelitian, tanpa mengekstrak ke study aktif.

- `audit.json`: hasil pemeriksaan dan keterbatasan.
- `per_run.csv`, `per_scenario.csv`, `gaps.csv`: salinan tabel dari arsip; rerata, SD, dan gap diperiksa ulang.
- `search_*.svg`, `final_*.svg`: 17 grafik unik; sumbu kiri BCE latih/validasi, panel kanan BA validasi. Tidak ada BA latih dalam rekaman sumber.
- `gradcam_pair_*.jpg`: delapan pasangan empat-slot untuk pemeriksaan visual lokal, bukan pilihan baru berdasarkan performa. Gambar turunan radiograf; izin publikasi tetap diperlukan.

Checkpoint tidak terdapat dalam arsip. File `audit.json` tidak menyatakan bobot telah diverifikasi ulang.

Audit diperkuat melalui pemeriksaan independen confusion matrix/AUC, penghitungan BCE dari logit, replay checkpoint/patience, registry, manifest uji, serta konsistensi rendering PNG. Status saat ini **passed_with_warnings**: probabilitas satu-citra Grad-CAM berbeda dari CSV evaluasi batch (maksimum absolut 0,0074187517166137695), sedangkan seluruh 32 kelas/checkpoint cocok. Penyebab perbedaan belum dibuktikan. Skor resmi untuk analisis performa tetap berasal dari CSV evaluasi.

Pemeriksaan tanpa menulis ulang aset: `implementation/.venv/bin/python scripts/analyze_experiment_archive.py --check-only`. Catatan keterlacakan cuplikan berada pada `../../PETA_BUKTI_BAB5_20261029.md`; hasil review dan pengujian dicatat pada `../../ANALISIS_HASIL_EKSPERIMEN_20261029.md`.
