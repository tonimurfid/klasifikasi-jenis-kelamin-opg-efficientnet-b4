"""Package only the 32 reviewer images and a blank, unapproved Drive manifest.

Does not certify provenance/de-identification, upload, publish, or edit pixels.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile

from PIL import Image

BASE=Path(__file__).resolve().parent


def main():
    source=BASE/'received/padding_v2/qualitative_gradcam_16_padding_v2.zip'
    output=BASE/'drive_upload/gradcam_form_16_padding_v2.zip'
    if output.exists():
        raise FileExistsError('Preserve existing export; do not overwrite it.')
    expected={f'K{i:02}_{kind}.png' for i in range(1,17) for kind in ('radiograf','overlay')}
    with zipfile.ZipFile(source) as src:
        if src.testzip() is not None:
            raise ValueError('Input ZIP failed CRC check')
        selected={}
        for info in src.infolist():
            name=info.filename.rsplit('/',1)[-1]
            if name in expected:
                if name in selected:
                    raise ValueError('Duplicate case image')
                selected[name]=info.filename
        if set(selected)!=expected:
            raise ValueError('Missing case images')
        for i in range(1,17):
            sizes=[]
            for kind in ('radiograf','overlay'):
                with Image.open(io.BytesIO(src.read(selected[f'K{i:02}_{kind}.png']))) as image:
                    sizes.append(image.size)
                    image.verify()
            if sizes[0]!=sizes[1] or sizes[0][0]!=sizes[0][1]:
                raise ValueError('Expected matched square images including padding')
        output.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as dst:
            for name in sorted(expected):
                dst.writestr('images/'+name,src.read(selected[name]))
            dst.writestr('manifest_cases.csv',(BASE/'manifest_cases_template.csv').read_bytes())
        with zipfile.ZipFile(output) as dst:
            if dst.testzip() is not None or set(dst.namelist())!={'images/'+n for n in expected}|{'manifest_cases.csv'}:
                raise ValueError('Unexpected output members or corrupt ZIP')
            for name in sorted(expected):
                if dst.read('images/'+name)!=src.read(selected[name]):
                    raise ValueError('Image bytes changed during packaging')
    print(json.dumps(dict(output=str(output),images=32,cases=16,
        manifest='blank Drive IDs; all review flags false',
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        bytes=output.stat().st_size,approved_for_reviewers=False),indent=2))


if __name__=='__main__':
    main()
