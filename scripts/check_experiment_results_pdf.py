"""Check PDF page bounds and published metrics; render pages for human inspection."""
from pathlib import Path
import io
import json
import statistics
import tarfile
import tempfile
import re

import fitz
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
PDF=ROOT/'docs/reports/LAPORAN_ANALISIS_EKSPERIMEN_20261103.pdf'


def main():
    document=fitz.open(PDF)
    if len(document)!=21:raise ValueError(f'Unexpected page count: {len(document)}')
    outside=[]
    for pi,page in enumerate(document):
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines',[]):
                for span in line['spans']:
                    box=fitz.Rect(span['bbox'])
                    if box.x0<0 or box.y0<0 or box.x1>page.rect.width+.2 or box.y1>page.rect.height+.2:
                        outside.append((pi+1,span['text'],tuple(box)))
        if '\ufffd' in page.get_text():raise ValueError(f'Unknown glyph on page {pi+1}')
    if outside:raise ValueError(f'Text outside page: {outside}')
    result_page=' '.join(document[6].get_text().split())
    with tarfile.open(ROOT/'hasil_eksperimen_analisis.tar.gz') as t:
        rows=json.load(t.extractfile('implementation/outputs/study_beedb70b573b5a24/evaluation/20261029T045246Z_0eacf8bb/results.json'))['rows']
    verified=0
    for sc in ['E1','E2','E3','E4']:
        for co in ['baseline','selected']:
            for metric in ['accuracy','balanced_accuracy','f1','auc_roc']:
                values=[r['metrics'][metric] for r in rows if r['scenario']==sc and r['configuration']==co]
                value=(f'{statistics.mean(values)*100:.2f} ± {statistics.stdev(values)*100:.2f}').replace('.',',')
                if value not in result_page:raise ValueError(f'Missing rendered metric: {sc}/{co}/{metric}: {value}')
                verified+=1
    folder=Path(tempfile.mkdtemp(prefix='skripsi-results-pdf-preview-'))
    # Full-page PNGs and a contact sheet, both local/private diagnostic artifacts.
    sheet=Image.new('RGB',(4*248,6*365),'#e4eaf0');draw=ImageDraw.Draw(sheet)
    for i,page in enumerate(document):
        pix=page.get_pixmap(matrix=fitz.Matrix(1.2,1.2),alpha=False)
        pix.save(folder/f'page_{i+1:02d}.png')
        im=Image.open(io.BytesIO(pix.tobytes('png')));im.thumbnail((238,337))
        x=(i%4)*248+5;y=(i//4)*365+20
        sheet.paste(im,(x,y));draw.text((x,y-16),f'Halaman {i+1}',fill='black')
    sheet.save(folder/'contact_sheet.jpg',quality=85)
    receipt={'pages':len(document),'bytes':PDF.stat().st_size,'rendered_metric_summaries_checked':verified,
             'text_bounds':'passed','unknown_glyphs':False,'bookmarks':len(document.get_toc()),
             'preview_directory':str(folder),'visual_review':'PNG previews generated; inspect before handoff'}
    (PDF.parent/'LAPORAN_ANALISIS_EKSPERIMEN_20261103_QA.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
