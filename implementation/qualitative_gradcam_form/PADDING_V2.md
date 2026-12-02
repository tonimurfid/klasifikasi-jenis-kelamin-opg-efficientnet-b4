# Ekspor Grad-CAM dengan padding utuh

Versi ini mempertahankan seluruh bidang persegi pada radiograf, heatmap, dan overlay. Citra radiograf tanpa heatmap tetap memuat padding yang sama. Tidak ada pemotongan peta, pemilihan ulang sampel, penggantian checkpoint, pelatihan ulang, atau normalisasi ulang untuk memaksakan warna merah.

Checkpoint selected seed 1103 dan K01–K16 tidak berubah. Normalisasi per-image-max tetap berlaku pada seluruh bidang input. Puncak yang berada di padding akan terlihat; ini merupakan informasi non-anatomis yang harus dapat dinilai, bukan disembunyikan. Warna merah tidak membuktikan relevansi anatomis.

## Jalankan di server eksperimen

Unggah `PRIVATE_generator_gradcam16_padding_v2.zip` ke root repositori server. Paket ini privat karena memuat pemetaan kasus. Jika direktori `gradcam16_generator_padding_v2` sudah ada, jangan mengekstrak ulang di atasnya tanpa memeriksa isinya.

```bash
cd ~/skripsi
implementation/.venv/bin/python -m zipfile -e PRIVATE_generator_gradcam16_padding_v2.zip .
implementation/.venv/bin/python gradcam16_generator_padding_v2/render_case_assets.py --repo-root "$PWD"
```

Output baru, tanpa menimpa hasil sebelumnya:

- `implementation/outputs/qualitative_gradcam_16_padding_v2.zip`: 48 PNG dan README.
- `implementation/outputs/qualitative_gradcam_16_padding_v2_PRIVATE_generation_metadata.json`: checkpoint, pengaturan, probabilitas, dan diagnostik lokasi puncak.
- `implementation/outputs/qualitative_gradcam_16_padding_v2_PRIVATE_maps/`: 16 NPZ berisi peta numerik ternormalisasi pada resolusi input model; bukan gradien mentah atau peta sebelum ReLU.

Kirim ZIP dan metadata untuk pemeriksaan. Simpan NPZ sebagai bukti peneliti; dapat dikirim terpisah bila perlu. Untuk form gunakan pasangan `Kxx_radiograf.png` dan `Kxx_overlay.png` setelah pemeriksaan anonimisasi/blinding. Jangan membagikan metadata atau pemetaan rahasia kepada penilai.

Ekspor memerlukan checkpoint terlatih asli pada server. PNG versi lama sudah kehilangan area peta di padding; area tersebut tidak dapat dipulihkan secara sah hanya dengan menambahkan bingkai hitam pada PNG lama.
