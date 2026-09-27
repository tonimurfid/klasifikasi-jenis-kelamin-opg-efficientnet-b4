# Bukti pemeriksaan manualisasi Bab IV

- `numeric_trace.json`: nilai forward, gradien, Adam, Grad-CAM, dan hasil pengujian numerik dari skrip lokal.
- `bab4_render.pdf`: pratinjau Markdown ke PDF, bukan PDF skripsi final atau hasil eksperimen.
- `figure_1.png`, `figure_2.png`, `figure_3.png`: hasil render diagram Mermaid pada draf.
- `render_receipt.json`: rekaman render beserta hash sumber saat render dilakukan.

Angka dan jaringan contoh seluruhnya sintetis. Tidak ada citra dataset dalam folder ini. Uraian cakupan dan batas pemeriksaan tersedia pada [catatan manualisasi](../../CATATAN_MANUALISASI_MBCONV_20260927.md). Reproduksi hitungan: `python3 scripts/verify_manualisasi_efficientnet.py --verify --output docs/project/assets/manualisasi_mbconv_20260927/numeric_trace.json` dari akar repositori.
