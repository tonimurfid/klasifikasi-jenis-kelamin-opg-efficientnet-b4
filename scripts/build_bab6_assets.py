"""Build local Bab VI evidence from immutable study/form exports, without ML.

Run with /tmp/skripsi-report-pdf-20261103/bin/python (Pillow + PyMuPDF).
Outputs are derived local assets; do not publish radiographs automatically.
"""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics as stats
import tarfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/project/assets/bab6'
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
SEEDS=('1103','2207','3301')


def column(i):
    value=''
    while i:
        i,r=divmod(i-1,26);value=chr(65+r)+value
    return value


def worksheet_rows(blob):
    """Read cell addresses rather than guessing column positions from blanks."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            shared=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si',NS)]
        sheets=[n for n in z.namelist() if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')]
        if len(sheets)!=1:raise ValueError('Inspect multiple sheets explicitly before analysis')
        rows=[]
        for row in ET.fromstring(z.read(sheets[0])).findall('s:sheetData/s:row',NS):
            values={}
            for c in row.findall('s:c',NS):
                v=c.find('s:v',NS);value=v.text if v is not None else ''
                if c.get('t')=='s':value=shared[int(value)]
                elif c.get('t')=='inlineStr':value=''.join(c.find('s:is',NS).itertext())
                values[c.get('r').rstrip('0123456789')]=value
            if any(values.values()):rows.append(values)
        return rows


def response_cases(rows):
    if len(rows)!=2:raise ValueError('Expected one completed response; inspect additions separately')
    if set(rows[0])!={column(i) for i in range(1,53)}:raise ValueError('Unexpected form columns')
    allowed={'Relevan','Sebagian relevan','Tidak relevan','Tidak dapat dinilai'}
    result=[]
    for i in range(16):
        area,relevance,reason=[rows[1].get(column(5+3*i+j),'') for j in range(3)]
        headers=[rows[0][column(5+3*i+j)] for j in range(3)]
        if not all(a.startswith(b) for a,b in zip(headers,('Area mana','Seberapa relevan','Apa alasan'))):
            raise ValueError('Unexpected question ordering')
        if not area.strip() or not reason.strip() or relevance.strip() not in allowed:
            raise ValueError('Missing or invalid case response')
        result.append(dict(case_id=f'B{i+1:02}',reviewer_id='P01',area_verbatim=area,
                           relevance=relevance.strip(),reason_verbatim=reason))
    return result


def pct(v):return f'{100*float(v):.2f}'.replace('.',',')
def number(v,n=5):return f'{float(v):.{n}f}'.replace('.',',')
def mean_sd(v):return f'{pct(stats.mean(v))} ± {pct(stats.stdev(v))}'
def md_table(headers,rows):
    clean=lambda s:str(s).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(clean(v) for v in row)+' |' for row in rows])+'\n'


def build():
    from PIL import Image,ImageDraw,ImageFont
    import fitz
    source_archive=ROOT/'hasil_eksperimen_analisis.tar.gz'
    with tarfile.open(source_archive) as tar:files={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    def find(suffix):
        found=[k for k in files if k.endswith(suffix)]
        if len(found)!=1:raise ValueError((suffix,found))
        return found[0]
    def readcsv(suffix):return list(csv.DictReader(io.StringIO(files[find(suffix)].decode())))
    def readjson(suffix):return json.loads(files[find(suffix)])
    runs=readcsv('/per_run.csv');summ=readcsv('/per_scenario.csv');gaps=readcsv('/gaps.csv')
    index={(r['scenario'],r['configuration'],r['seed']):r for r in runs}
    summary={(r['scenario'],r['configuration'],r['metric']):r for r in summ}
    qroot=ROOT/'qualitative_result'
    def single(pattern):
        found=list(qroot.glob(pattern))
        if len(found)!=1:raise ValueError(pattern)
        return found[0]
    xlsx,form,bundle=[single(pattern) for pattern in ('*.xlsx','*.pdf','*.zip')]
    responses=response_cases(worksheet_rows(xlsx.read_bytes()))
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:raise ValueError('Corrupt image ZIP')
        images={n.rsplit('/',1)[-1]:z.read(n) for n in z.namelist()}
    metadata=json.loads(images['metadata_balanced.json'])
    if len(metadata)!=16 or {m['case_id'] for m in metadata}!={r['case_id'] for r in responses}:
        raise ValueError('Unexpected image manifest')
    byid={m['case_id']:m for m in metadata}
    for r in responses:
        m=byid[r['case_id']]
        prediction={x['sample_id']:x for x in readcsv(f"/{m['scenario']}_selected_1103.csv")}[m['sample_id']]
        if (int(prediction['label']),int(prediction['prediction']),prediction['checkpoint_sha256'])!=(m['actual_label'],m['target_class'],m['checkpoint_sha256']):
            raise ValueError('Case does not match frozen test predictions')
        if m['prediction']!=m['target_class'] or m['correct']!=(m['actual_label']==m['prediction']):
            raise ValueError('Case target/correctness mismatch')
        r.update(scenario=m['scenario'],actual_label=m['actual_label'],prediction=m['prediction'],
                 correct=m['correct'],peak_in_padding=m['display_diagnostics']['peak_in_padding'])
    # PDF exports must show exactly B01..B16 and the three questions in order.
    doc=fitz.open(form)
    text='\n'.join(p.get_text() for p in doc)
    if len(doc)!=49 or any(text.count(f'Kasus B{i:02}')!=1 for i in range(1,17)):
        raise ValueError('Form version changed; remap Excel columns explicitly')
    # Downsampled pixel matching tolerates the compression/resizing in the PDF.
    import numpy as np
    candidates={f'B{i:02}_{kind}':np.asarray(Image.open(io.BytesIO(images[f'B{i:02}_{kind}.png'])).convert('RGB').resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)
                for i in range(1,17) for kind in ('radiograf','overlay')}
    image_errors=[]
    for i in range(1,17):
        for kind,page in [('radiograf',3*i-2),('overlay',3*i-1)]:
            refs=doc[page].get_images()
            if len(refs)!=1:raise ValueError('Unexpected PDF figures')
            a=np.asarray(Image.open(io.BytesIO(doc.extract_image(refs[0][0])['image'])).convert('RGB').resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)
            errors=sorted((float(np.abs(a-b).mean()),key) for key,b in candidates.items())
            if errors[0][1]!=f'B{i:02}_{kind}' or errors[0][0]>2:raise ValueError('PDF image mismatch')
            image_errors.append(errors[0][0])
    tables={}
    scenarios=[('E1','FKG UB','FKG UB','Internal',47,29,18),('E2','FKG UB','IIUM','Lintas sumber',189,120,69),
               ('E3','IIUM','IIUM','Internal',189,120,69),('E4','IIUM','FKG UB','Lintas sumber',47,29,18)]
    tables['6.1']=md_table(['ID','Sumber latih','Sumber uji','Jenis pengujian','n uji','Perempuan','Laki-laki'],scenarios)
    search=[]
    for source,label in [('fkg_ub','FKG UB'),('iium','IIUM')]:
        for c in ('C01','C02','C03','C04'):
            r=readjson(f'/search/{source}/{c}/seed_8128/result.json');search.append(r)
    tables['6.2']=md_table(['Sumber','Kandidat','Laju pembelajaran','Weight decay','BA validasi (%)','BCE validasi','Terpilih'],
        [(('FKG UB' if r['source']=='fkg_ub' else 'IIUM'),r['configuration'],number(r['hyperparameters']['learning_rate']),number(r['hyperparameters']['weight_decay']),pct(r['val_metrics']['balanced_accuracy']),number(r['val_bce']),
          'Ya' if (r['source'],r['configuration']) in [('fkg_ub','C03'),('iium','C01')] else 'Tidak') for r in search])
    configs=('baseline','selected')
    label=lambda s,c: 'Baseline' if c=='baseline' else ('Terpilih (alias)' if s in ('E3','E4') else 'Terpilih')
    get=lambda s,c,m:float(summary[s,c,m]['mean'])
    fmt=lambda s,c,m: pct(summary[s,c,m]['mean'])+' ± '+pct(summary[s,c,m]['sd'])
    tables['6.3']=md_table(['Skenario','Konfigurasi','BA (%)'],[(s,label(s,c),fmt(s,c,'balanced_accuracy')) for s,*_ in scenarios for c in configs])
    metrics=('accuracy','precision','sensitivity','specificity','f1','auc_roc')
    tables['6.4']=md_table(['Skenario','Konfigurasi','Akurasi (%)','Presisi (%)','Sensitivitas (%)','Spesifisitas (%)','F1 (%)','AUC-ROC (%)'],
                          [(s,label(s,c),*[fmt(s,c,m) for m in metrics]) for s,*_ in scenarios for c in configs])
    tables['6.5']=md_table(['Model sumber','Konfigurasi','Pasangan','Selisih BA (poin persentase)'],
        [('FKG UB' if r['gap']=='delta_fkg' else 'IIUM',label(r['left_scenario'],r['configuration']),r['left_scenario']+'−'+r['right_scenario'],pct(r['mean'])+' ± '+pct(r['sd'])) for r in gaps if r['metric']=='balanced_accuracy'])
    tables['6.6']=md_table(['Skenario','Seed 1103','Seed 2207','Seed 3301','Rerata ± SD (poin persentase)'],
        [(s,*[pct(float(index[s,'selected',seed]['balanced_accuracy'])-float(index[s,'baseline',seed]['balanced_accuracy'])) for seed in SEEDS],
          mean_sd([float(index[s,'selected',seed]['balanced_accuracy'])-float(index[s,'baseline',seed]['balanced_accuracy']) for seed in SEEDS])) for s,*_ in scenarios])
    tables['6.7']=md_table(['Skenario','Konfigurasi','TP','FP','FN','TN','n uji'],
        [(s,label(s,c),*[index[s,c,'1103'][m] for m in ('tp','fp','fn','tn','n')]) for s,*_ in scenarios for c in configs])
    tables['6.8']=md_table(['Skenario','Laki-laki benar','Perempuan benar','Laki-laki salah','Perempuan salah'],
        [(s,*[sum(m['scenario']==s and m['actual_label']==a and m['correct']==v for m in metadata) for a,v in [(1,True),(0,True),(1,False),(0,False)]]) for s,*_ in scenarios]+[('Total',4,4,4,4)])
    counts=Counter(r['relevance'] for r in responses)
    tables['6.9']=md_table(['Penilaian','Jumlah kasus','Persentase (%)','Kasus'],
        [(k,counts[k],number(100*counts[k]/16,1),', '.join(r['case_id'] for r in responses if r['relevance']==k) or '—') for k in ('Relevan','Sebagian relevan','Tidak relevan','Tidak dapat dinilai')])
    # Leave source wording untouched. A shorter interpreted table is authored
    # separately in the chapter; this table preserves the original responses.
    tables['L.1']=md_table(['Kasus','Area menurut P01 (verbatim)','Relevansi','Alasan P01 (verbatim)'],
        [(r['case_id'],r['area_verbatim'],r['relevance'],r['reason_verbatim']) for r in responses])
    tables['L.2']=md_table(['Skenario','Konfigurasi','Seed','BA (%)','Akurasi (%)','TP','FP','FN','TN'],
        [(s,label(s,c),seed,pct(index[s,c,seed]['balanced_accuracy']),pct(index[s,c,seed]['accuracy']),*[index[s,c,seed][k] for k in ('tp','fp','fn','tn')]) for s,*_ in scenarios for c in configs for seed in SEEDS])
    tables['L.3']=md_table(['Skenario','Konfigurasi','Seed','Presisi (%)','Sensitivitas (%)','Spesifisitas (%)','F1 (%)','AUC-ROC (%)'],
        [(s,label(s,c),seed,*[pct(index[s,c,seed][k]) for k in ('precision','sensitivity','specificity','f1','auc_roc')]) for s,*_ in scenarios for c in configs for seed in SEEDS])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'tables.md').write_text('# Tabel sumber Bab VI\n\n'+''.join(f'## {k}\n\n{v}\n' for k,v in tables.items()))
    with (OUT/'PRIVATE_case_responses.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(responses[0]));writer.writeheader();writer.writerows(responses)
    original=readcsv('/gradcam/20261029T050028Z_1aca7330/metadata.csv')
    ordered=list(dict.fromkeys(r['sample_id'] for r in original))
    primary=[ordered[i] for i in (0,2,4,6)]
    # C01–C04 are the four prespecified main examples; remaining examples
    # retain their original selection order as C05–C08 for the appendix.
    display_order=primary+[sid for sid in ordered if sid not in primary]
    aliases={sid:f'C{i+1:02}' for i,sid in enumerate(display_order)}
    camroot=find('/gradcam/20261029T050028Z_1aca7330/metadata.csv').rsplit('/',1)[0]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    def panel(cases,path,old):
        width,height=1120,264*len(cases)+36
        canvas=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(canvas)
        headers=['Radiograf','FKG UB baseline','FKG UB terpilih','IIUM baseline','IIUM terpilih (alias)'] if old else ['Radiograf','Heatmap','Overlay']
        cols=len(headers);cell=width//cols
        for j,h in enumerate(headers):draw.text((j*cell+5,7),h,fill='black',font=font)
        for i,case in enumerate(cases):
            if old:
                records=[next(r for r in original if (r['sample_id'],r['model_source'],r['configuration'])==(case,s,c)) for s,c in [('fkg_ub','baseline'),('fkg_ub','selected'),('iium','baseline'),('iium','selected')]]
                blobs=[files[camroot+'/'+records[0]['file_prefix']+'_input.png']]+[files[camroot+'/'+r['file_prefix']+'_overlay.png'] for r in records]
                caption=aliases[case]
            else:blobs=[images[f'{case}_{kind}.png'] for kind in ('radiograf','heatmap','overlay')];caption=case
            draw.text((5,36+i*264),caption,fill='black',font=font)
            for j,blob in enumerate(blobs):
                im=Image.open(io.BytesIO(blob)).convert('RGB');im.thumbnail((cell-12,232),Image.Resampling.LANCZOS)
                canvas.paste(im,(j*cell+(cell-im.width)//2,58+i*264))
        canvas.save(OUT/path)
    for i in range(2):panel(primary[2*i:2*i+2],f'gradcam_awal_{i+1}.png',True)
    for i in range(4):panel(ordered[2*i:2*i+2],f'lampiran_gradcam_awal_{i+1}.png',True)
    (OUT/'lampiran_bab6.md').write_text(
        '# Lampiran Pendukung Bab VI\n\nBahan lokal untuk penelaahan, bukan izin publikasi. '
        'P01 adalah satu penilai dari FKG pada tahap profesi kedokteran gigi. '
        'Jawaban verbatim mempertahankan ejaan dan rujukan yang diberikan penilai; '
        'rujukan dalam jawaban belum diverifikasi sebagai sitasi ilmiah naskah.\n\n'
        '## Hasil tiap seed\n\n'+tables['L.2']+'\n'+tables['L.3']+
        '\n## Transkrip penilaian anonim\n\nB10 dan B12 dipertahankan apa adanya. '
        'Tidak ada nama atau NIM dalam transkrip ini.\n\n'+tables['L.1']+
        '\n## Seluruh delapan contoh awal\n\nUrutan mengikuti seleksi awal, '
        'bukan tingkat kinerja atau penampilan heatmap. C01–C04 adalah empat contoh utama; '
        'C05–C08 contoh lainnya, sehingga ID tidak selalu berurutan pada panel di bawah.\n\n'+
        '\n\n'.join(f'![Panel awal {i}](lampiran_gradcam_awal_{i}.png)' for i in range(1,5))+'\n')
    panel(['B02','B03'], 'gradcam_fkg_1.png',False)
    panel(['B07','B12'], 'gradcam_fkg_2.png',False)
    # Descriptive figures only: paired values and sample SD, never patient CIs.
    def svg_open(title,w=1050,h=550):return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="16"><text x="70" y="28">{escape(title)}</text>']
    svg=svg_open('Balanced accuracy (%) menurut skenario: rerata, SD, dan tiga seed')
    y=lambda v:450-3.6*v
    for tick in range(0,101,20):svg.append(f'<path d="M70 {y(tick)}H1000" stroke="#ddd"/><text x="28" y="{y(tick)+5}">{tick}</text>')
    colors={'baseline':'#1565c0','selected':'#c44a15'}
    for j,(s,*_) in enumerate(scenarios):
        mid=190+230*j
        svg.append(f'<text x="{mid-12}" y="480">{s}</text>')
        for c,dx in [('baseline',-28),('selected',28)]:
            r=summary[s,c,'balanced_accuracy'];mean,sd=100*float(r['mean']),100*float(r['sd']);x=mid+dx;color=colors[c]
            svg.append(f'<path d="M{x} {y(mean-sd)}V{y(mean+sd)}m-7 0h14 M{x-7} {y(mean-sd)}h14" stroke="{color}" stroke-width="2"/><circle cx="{x}" cy="{y(mean)}" r="6" fill="{color}"/>')
            for k,seed in enumerate(SEEDS):svg.append(f'<circle cx="{x-10+10*k}" cy="{y(100*float(index[s,c,seed]["balanced_accuracy"]))}" r="3" fill="white" stroke="{color}"/>')
    svg.append('<text x="70" y="520" fill="#1565c0">Biru: baseline</text><text x="270" y="520" fill="#c44a15">Jingga: terpilih</text><text x="510" y="520">SD antar-seed; bukan interval kepercayaan</text></g></svg>')
    (OUT/'ba_skenario.svg').write_text(''.join(svg))
    svg=svg_open('Selisih BA internal − lintas sumber per seed (poin persentase)')
    for tick in range(-10,51,10):
        yy=440-5.5*(tick+10);svg.append(f'<path d="M70 {yy}H1000" stroke="#ddd"/><text x="25" y="{yy+5}">{tick}</text>')
    for j,(source,left,right,c) in enumerate([('FKG UB','E1','E2','baseline'),('FKG UB','E1','E2','selected'),('IIUM','E3','E4','baseline')]):
        values=[100*(float(index[left,c,s]['balanced_accuracy'])-float(index[right,c,s]['balanced_accuracy'])) for s in SEEDS]
        center=230+300*j;mean,sd=stats.mean(values),stats.stdev(values);yy=lambda v:440-5.5*(v+10)
        svg.append(f'<path d="M{center} {yy(mean-sd)}V{yy(mean+sd)}" stroke="#333" stroke-width="2"/><circle cx="{center}" cy="{yy(mean)}" r="6" fill="#333"/>')
        for k,v in enumerate(values):svg.append(f'<circle cx="{center-15+15*k}" cy="{yy(v)}" r="4" fill="white" stroke="#1565c0"/>')
        svg.append(f'<text x="{center-95}" y="480">{source} {"baseline" if c=="baseline" else "terpilih"}</text>')
    svg.append('<text x="70" y="525">Titik kecil: seed; titik besar dan garis: rerata ± SD. IIUM terpilih = baseline (alias).</text></g></svg>')
    (OUT/'gap_ba.svg').write_text(''.join(svg))
    for name in ('ba_skenario','gap_ba'):
        rendered=fitz.open(stream=(OUT/(name+'.svg')).read_bytes(),filetype='svg')
        rendered[0].get_pixmap(matrix=fitz.Matrix(1.6,1.6),alpha=False).save(OUT/(name+'.png'))
    receipt=dict(source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_archive,xlsx,form,bundle)},
        respondent_count=1,completed_cases=len(responses),missing_case_answers=0,relevance_counts=dict(counts),
        form_image_match='32/32 best matches at 64x64 RGB; MAE < 2/255',max_form_thumbnail_mae=max(image_errors),
        original_case_mapping=aliases,main_original_cases=[aliases[s] for s in primary],
        supplementary_cases=responses,model_weights_loaded=False,source_images_modified=False,
        unresolved=['B10 repeats left side in area answer; do not silently infer bilateral',
                    'B12 area mentions maxilla, rationale mentions mandible; retain both',
                    'Permission and de-identification review required before publication'],
        limits=['One FKG reviewer in professional education; not a dentist/expert validation',
                'Correct and incorrect examples use different case selection criteria',
                'Original maps target actual class; supplementary maps target predicted class'])
    (OUT/'PRIVATE_evidence.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(output=str(OUT),tables=len(tables),responses=len(responses),relevance_counts=dict(counts),
                          main_original_cases=[aliases[s] for s in primary],panels_created=8,plots_created=2),ensure_ascii=False))


if __name__=='__main__':build()
