"""Copy the locked 16 source radiographs with anonymous case filenames.

Copying is not de-identification: burned-in text and source clues may remain.
No overlays are fabricated and no source images are edited or moved.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from PIL import Image

PACKAGE=Path(__file__).resolve().parent
ROOT=PACKAGE.parents[1]
OUTPUT=PACKAGE/'images_16_cases'
ZIP=PACKAGE/'images_16_cases.zip'


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    with (PACKAGE/'private_selection/researcher_mapping.csv').open() as f:
        rows=list(csv.DictReader(f))
    expected={f'K{i:02d}' for i in range(1,17)}
    if len(rows)!=16 or {r['case_id'] for r in rows}!=expected:raise ValueError('Expected locked K01–K16 mapping')
    planned=[]
    # Verify every input before copying any image.
    for row in sorted(rows,key=lambda r:r['case_id']):
        if row['case_status']=='EMPTY_STRATUM':raise ValueError(f"{row['case_id']}: no source case; do not fabricate")
        source=(ROOT/row['original_source_path']).resolve()
        if not source.is_relative_to((ROOT/'dataset_filtered_final').resolve()):raise ValueError('Unsafe source path')
        if digest(source)!=row['original_sha256']:raise ValueError('Source image hash mismatch')
        with Image.open(source) as image:
            extension={'JPEG':'.jpg','PNG':'.png'}.get(image.format)
            if not extension:raise ValueError('Unexpected source image format')
            image.verify()
        dest=OUTPUT/(row['case_id']+extension)
        if dest.exists() and digest(dest)!=row['original_sha256']:raise ValueError('Refuse to replace different destination file')
        planned.append((row,source,dest))
    OUTPUT.mkdir(exist_ok=True)
    for row,source,dest in planned:
        if not dest.exists():shutil.copyfile(source,dest)
        if digest(dest)!=row['original_sha256']:raise ValueError('Copied image hash mismatch')
    paths=sorted(OUTPUT.iterdir())
    if {p.name for p in paths}!={d.name for _,_,d in planned}|{'README.md'}:
        raise ValueError('Unexpected/missing files in package; inspect without deleting anything')
    if ZIP.exists():
        with zipfile.ZipFile(ZIP) as z:
            if set(z.namelist())!={f'images_16_cases/{p.name}' for p in paths}:raise ValueError('Existing ZIP differs; preserve it and inspect')
            for p in paths:
                if hashlib.sha256(z.read('images_16_cases/'+p.name)).hexdigest()!=digest(p):raise ValueError('Existing ZIP file mismatch')
    else:
        with zipfile.ZipFile(ZIP,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in paths:z.write(p,'images_16_cases/'+p.name)
    with zipfile.ZipFile(ZIP) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC failure')
        for row,source,dest in planned:
            if hashlib.sha256(z.read('images_16_cases/'+dest.name)).hexdigest()!=row['original_sha256']:
                raise ValueError('ZIP image hash differs from frozen selection')
    receipt={'count':len(planned),'output':str(OUTPUT),'zip':str(ZIP),'zip_sha256':digest(ZIP),
             'filenames':[d.name for _,_,d in planned],
             'source_images_unchanged':True,'original_hashes_verified':True,
             'anonymization_reviewed':False,'blinding_reviewed':False,
             'predicted_class_overlays_included':False,
             'note':'Only original radiographs. Actual model checkpoints are needed for new predicted-class overlays.'}
    (PACKAGE/'private_selection/originals_export_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
