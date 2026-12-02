"""Package the renderer and locked case mapping; no images or weights fabricated."""
from pathlib import Path
import hashlib
import json
import zipfile

BASE=Path(__file__).resolve().parent


def main():
    output=BASE/'PRIVATE_generator_gradcam16_padding_v2.zip'
    instructions='''PAKET PRIVAT PENELITI — BUKAN HASIL GRAD-CAM

Berisi script generator dan pemetaan 16 kasus yang sudah dikunci.
Pemetaan memuat label/prediksi/sumber: jangan dibagikan kepada penilai.

Upload ZIP ini ke root repo skripsi pada server eksperimen, lalu jalankan:

implementation/.venv/bin/python -m zipfile -e PRIVATE_generator_gradcam16_padding_v2.zip .
implementation/.venv/bin/python gradcam16_generator_padding_v2/render_case_assets.py --repo-root "$PWD"

Jika folder gradcam16_generator_padding_v2 sudah ada, periksa dahulu sebelum mengekstrak.
Memerlukan environment, konfigurasi beku, dataset, catatan study, dan dua
checkpoint selected seed1103 asli yang tercatat dalam researcher_mapping.csv.

Hasil: implementation/outputs/qualitative_gradcam_16_padding_v2/
K01_radiograf.png, K01_heatmap.png, K01_overlay.png, ... K16_*.
ZIP hasil: implementation/outputs/qualitative_gradcam_16_padding_v2.zip
Metadata rahasia disimpan DI LUAR ZIP hasil pada sibling *_PRIVATE_generation_metadata.json.
Peta numerik ternormalisasi disimpan DI LUAR ZIP pada sibling *_PRIVATE_maps/.
Radiograf, heatmap, dan overlay memakai bidang persegi penuh termasuk padding.
Tidak ada pemotongan, pemilihan ulang kasus, atau normalisasi ulang agar merah.
Periksa display_diagnostics pada metadata untuk lokasi puncak di padding.

Tidak melatih ulang model. Target peta adalah kelas prediksi.
Jika prediksi satu-citra berbeda dari CSV beku, script berhenti: jangan
mengganti kasus atau target diam-diam. Status anonimisasi/blinding tetap
pending; periksa teks pada piksel sebelum unggah ke Drive atau penilai.
'''
    payload={
        'gradcam16_generator_padding_v2/render_case_assets.py':(BASE/'render_case_assets.py').read_bytes(),
        'gradcam16_generator_padding_v2/private_selection/researcher_mapping.csv':(BASE/'private_selection/researcher_mapping.csv').read_bytes(),
        'gradcam16_generator_padding_v2/private_selection/selection_receipt.json':(BASE/'private_selection/selection_receipt.json').read_bytes(),
        'gradcam16_generator_padding_v2/README.txt':instructions.encode(),
        'gradcam16_generator_padding_v2/.gitignore':b'private_selection/\n__pycache__/\n',
    }
    # Replace only this generated transfer bundle, never a dataset or study artifact.
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name,content in payload.items():z.writestr(name,content)
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:raise ValueError('ZIP integrity failure')
        if set(z.namelist())!=set(payload):raise ValueError('Unexpected bundle members')
        for name,content in payload.items():
            if z.read(name)!=content:raise ValueError('Bundle differs from current source')
    print(json.dumps({'bundle':str(output),'bytes':output.stat().st_size,
        'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'actual_heatmaps_included':False},indent=2))


if __name__=='__main__':main()
