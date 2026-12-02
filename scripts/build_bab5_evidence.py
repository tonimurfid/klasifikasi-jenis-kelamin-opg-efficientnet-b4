"""Map manuscript excerpts to frozen implementation without changing research code."""
from pathlib import Path
import hashlib
import json
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'implementation/src'))
from opg.artifacts import source_digest
from opg.config import config_digest
import yaml


def evidence():
    chapter = ROOT / 'docs/skripsi/chapters/bab5_implementasi_draft.md'
    text = chapter.read_text()
    sources = sorted((ROOT / 'implementation/src/opg').glob('*.py'))
    normalize = lambda value: [line.strip() for line in value.strip().splitlines()]
    rows = []
    pattern = r'```python\n(.*?)```\s+\*\*Kode Sumber 5\.(\d+) ([^\n]+)\*\*'
    for code, number, title in re.findall(pattern, text, flags=re.S):
        target = normalize(code)
        matches = []
        for source in sources:
            lines = source.read_text().splitlines()
            for start in range(len(lines)-len(target)+1):
                if [line.strip() for line in lines[start:start+len(target)]] == target:
                    matches.append((source, start+1, start+len(target)))
        if len(matches) != 1:
            raise ValueError(f'Listing {number}: expected unique source match, got {matches}')
        source, start, end = matches[0]
        rows.append((int(number), title, source.relative_to(ROOT), start, end, len(target)))
    if [r[0] for r in rows] != list(range(1,26)):
        raise ValueError('Expected 25 sequential listings')
    if len(re.findall(r'```python\n',text)) != len(rows):
        raise ValueError('Uncaptioned code block')
    with tarfile.open(ROOT / 'hasil_eksperimen_analisis.tar.gz') as archive:
        config = yaml.safe_load(archive.extractfile('implementation/configs/experiment_frozen.yaml'))
        study = json.load(archive.extractfile('implementation/outputs/study_beedb70b573b5a24/study.json'))
    if config_digest(config) != study['configuration_sha256']:
        raise ValueError('Frozen config digest differs from recorded study')
    if source_digest() != study['source_sha256']:
        raise ValueError('Local experiment source differs from recorded study')
    head = '''# Peta bukti Bab V dan batas kesiapan naskah

Dokumen internal pendamping, bukan bagian narasi akademik. Dihasilkan ulang oleh `scripts/build_bab5_evidence.py`. Pemeriksaan mengabaikan indentasi awal baris pada pencocokan cuplikan, tetapi mempertahankan isi dan urutan baris. Cuplikan pendek merupakan bagian dari fungsi; tidak dimaksudkan sebagai program mandiri.

## 1. Identitas sumber

'''
    head += f"- SHA-256 kode eksperimen lokal cocok dengan rekaman study: `{study['source_sha256']}`.\n"
    head += f"- Identitas konfigurasi beku: `{study['configuration_sha256']}`.\n"
    head += f"- SHA-256 draf Bab V: `{hashlib.sha256(chapter.read_bytes()).hexdigest()}`.\n"
    head += '\n## 2. Keterlacakan cuplikan\n\n| Kode Sumber | Fungsi yang ditampilkan | Sumber kode aktual | Baris asli | Panjang cuplikan |\n|---|---|---|---|---:|\n'
    for n,title,source,start,end,length in rows:
        head += f'| 5.{n} | {title} | `{source}` | {start}–{end} | {length} |\n'
    head += '''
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
'''
    path=ROOT/'docs/project/PETA_BUKTI_BAB5_20261029.md'
    path.write_text(head)
    print(f'PASS: {len(rows)} exact-source listings; frozen config and code identities match. {path}')
    return rows


if __name__ == '__main__':
    evidence()
