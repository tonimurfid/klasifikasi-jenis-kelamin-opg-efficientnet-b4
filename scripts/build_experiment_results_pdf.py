"""Build an internal, evidence-grounded results PDF; never load research weights."""
from pathlib import Path
from collections import defaultdict
import csv
import importlib.util
import io
import json
import math
import statistics as stats
from xml.sax.saxutils import escape

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                               TableStyle, Image, PageBreak, KeepTogether)
from reportlab.graphics.shapes import Drawing, Rect, Line, String, Circle, Polygon

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/reports'
PDF=DEST/'LAPORAN_ANALISIS_EKSPERIMEN_20261103.pdf'
BLUE=colors.HexColor('#155e75'); ORANGE=colors.HexColor('#c65b22')
GREEN=colors.HexColor('#21856a'); INK=colors.HexColor('#20323e')
MUTED=colors.HexColor('#526572'); PALE=colors.HexColor('#edf3f6')
WIDTH=A4[0]-92


def register_fonts():
    base=Path('/usr/share/fonts/truetype/dejavu')
    for name,file in [('Body','DejaVuSans.ttf'),('Body-Bold','DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(base/file)))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body',boldItalic='Body-Bold')


def fmt(x,d=2):
    return 'NA' if x is None else f'{x:.{d}f}'.replace('.',',')


class Report(SimpleDocTemplate):
    def afterFlowable(self,flowable):
        if isinstance(flowable,Paragraph) and flowable.style.name=='Section':
            label=flowable.getPlainText(); key='section_'+str(self.page)
            self.canv.bookmarkPage(key); self.canv.addOutlineEntry(label,key,0,False)


def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#ccd8df'));c.line(46,39,A4[0]-46,39)
    c.setFont('Body',7);c.setFillColor(MUTED)
    c.drawString(46,27,'ANALISIS EKSPERIMEN | Internal • citra turunan radiograf tidak untuk publikasi otomatis')
    c.drawRightString(A4[0]-46,16,str(doc.page))


def label(d,x,y,s,size=8,color=INK,anchor='start'):
    d.add(String(x,y,str(s),fontName='Body',fontSize=size,fillColor=color,textAnchor=anchor))


def pipeline():
    d=Drawing(WIDTH,545)
    def box(x,y,w,h,title,lines,fill=PALE):
        d.add(Rect(x,y,w,h,rx=6,ry=6,fillColor=fill,strokeColor=colors.HexColor('#aac0cc')))
        label(d,x+w/2,y+h-17,title,9,BLUE,'middle')
        for i,line in enumerate(lines):label(d,x+w/2,y+h-32-i*12,line,8,INK,'middle')
    def arrow(x1,y1,x2,y2):
        d.add(Line(x1,y1,x2,y2,strokeColor=BLUE,strokeWidth=1.4))
        angle=math.atan2(y2-y1,x2-x1); a=5
        d.add(Polygon([x2,y2,x2-a*math.cos(angle-.5),y2-a*math.sin(angle-.5),x2-a*math.cos(angle+.5),y2-a*math.sin(angle+.5)],fillColor=BLUE,strokeColor=BLUE))
    box(45,477,WIDTH-90,64,'DATA DEWASA BEKU • 1.573 CITRA',['FKG UB: 313 | IIUM: 1.260','Metadata, hash, usia tercatat ≥18,0; kelompok utuh'])
    arrow(WIDTH/2,477,WIDTH/2,459)
    box(45,395,WIDTH-90,64,'SPLIT TETAP • TARGET 70 / 15 / 15',['Seed split 20260929; 1.505 kelompok konservatif','Tidak ada model sumber gabungan; bukan 3 split baru'])
    half=(WIDTH-35)/2
    for x,source,counts in [(0,'FKG UB','219 latih | 47 validasi'),(half+35,'IIUM','882 latih | 189 validasi')]:
        arrow(WIDTH/2,395,x+half/2,376)
        box(x,298,half,78,source+' • PENGEMBANGAN',['Praproses + augmentasi hanya latih',counts,'4 kandidat × seed pencarian 8128'])
        arrow(x+half/2,298,x+half/2,282)
        box(x,209,half,73,'SELEKSI DARI VALIDASI SUMBER',['BA tertinggi → BCE terendah',
            'Terpilih C03; berbeda dari baseline' if source=='FKG UB' else 'Terpilih C01; sama dengan baseline',
            'Test tidak dipakai memilih kandidat'])
        arrow(x+half/2,209,x+half/2,193)
        box(x,122,half,71,'PELATIHAN FINAL',['Baseline + selected, dari pralatih','Seed 1103, 2207, 3301',
            '6 run unik / 6 slot final' if source=='FKG UB' else '3 run unik / 6 slot (alias)'])
        arrow(x+half/2,122,WIDTH/2,105)
    box(45,42,WIDTH-90,63,'GERBANG PENGEMBANGAN LENGKAP → TEST',['E1–E4 × 2 konfigurasi × 3 seed = 24 slot','18 pasangan unik; threshold tetap 0,5','Test: 47 citra FKG UB | 189 citra IIUM'],colors.HexColor('#e6f3ed'))
    arrow(WIDTH/2,42,WIDTH/2,24)
    label(d,WIDTH/2,9,'AGREGASI MEAN/SD + GAP BERPASANGAN + GRAD-CAM 8 CITRA / 32 SLOT',8,BLUE,'middle')
    return d


def bars(groups,title,ylim=(0,100),height=225,legend=None):
    d=Drawing(WIDTH,height);left=58;bottom=46;w=WIDTH-75;h=height-78
    label(d,0,height-13,title,10,BLUE)
    low,high=ylim
    for tick in range(6):
        value=low+(high-low)*tick/5;y=bottom+h*tick/5
        d.add(Line(left,y,left+w,y,strokeColor=colors.HexColor('#dce5e9')))
        label(d,left-7,y-3,fmt(value,0),8,MUTED,'end')
    span=w/len(groups)
    for i,(name,items) in enumerate(groups):
        for j,(name2,value,sd,color) in enumerate(items):
            bw=min(32,span/(len(items)+1));x=left+i*span+span/2+(j-(len(items)-1)/2)*(bw+5)-bw/2
            y=bottom+(value-low)/(high-low)*h
            d.add(Rect(x,bottom,bw,max(0,y-bottom),fillColor=color,strokeColor=None))
            if sd is not None:
                y1=bottom+(value-sd-low)/(high-low)*h;y2=bottom+(value+sd-low)/(high-low)*h
                d.add(Line(x+bw/2,y1,x+bw/2,y2,strokeColor=INK));d.add(Line(x+bw/2-4,y1,x+bw/2+4,y1,strokeColor=INK));d.add(Line(x+bw/2-4,y2,x+bw/2+4,y2,strokeColor=INK))
            label(d,x+bw/2,y+6,fmt(value,1),7,INK,'middle')
        label(d,left+i*span+span/2,bottom-15,name,8,INK,'middle')
    label(d,left,7,legend or 'Biru: baseline | Jingga: selected | Garis galat: SD antar-seed (bukan CI)',7,MUTED)
    return d


def learning(history,title):
    d=Drawing(WIDTH,177);label(d,0,165,title,9,BLUE)
    for panel,(name,keys) in enumerate([('BCE: latih / validasi',['train_bce','val_bce']),('BA validasi',['balanced_accuracy'])]):
        x0=36+panel*253;y0=30;w=211;h=110
        maximum=max(r[k] for r in history for k in keys)*1.1 if panel==0 else 1
        maximum=max(maximum,.01)
        for k in range(3):
            y=y0+h*k/2; d.add(Line(x0,y,x0+w,y,strokeColor=colors.HexColor('#dce5e9')));label(d,x0-4,y-2,fmt(maximum*k/2,1),6,MUTED,'end')
        for idx,key in enumerate(keys):
            vals=[r[key] if panel==0 else r['val_metrics'][key] for r in history]
            pts=[(x0+i*w/max(1,len(vals)-1),y0+v/maximum*h) for i,v in enumerate(vals)]
            for a,b in zip(pts,pts[1:]):d.add(Line(*a,*b,strokeColor=[BLUE,ORANGE][idx],strokeWidth=1.2))
        label(d,x0,149,name,7,MUTED);label(d,x0,y0-13,'Epoch 1 → '+str(len(history)),7,MUTED)
    return d


def main():
    register_fonts(); DEST.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('archive_audit',ROOT/'scripts/analyze_experiment_archive.py')
    auditmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(auditmod)
    files,archive_sha=auditmod.read_archive(ROOT/'hasil_eksperimen_analisis.tar.gz')
    audit=dict(archive_sha256=archive_sha,**auditmod.audit_members(files,repo_root=ROOT))
    def by_suffix(suffix):
        matches=[n for n in files if n.endswith(suffix)]
        if len(matches)!=1:raise ValueError(suffix)
        return matches[0]
    def obj(suffix):return json.loads(files[by_suffix(suffix)])
    def csvrows(suffix):return list(csv.DictReader(io.StringIO(files[by_suffix(suffix)].decode())))
    evaluation=obj('/evaluation/20261029T045246Z_0eacf8bb/results.json')['rows']
    runs=[json.loads(b) for n,b in files.items() if n.endswith('/result.json')]
    unique=[r for r in runs if not r['alias_of']]
    histories={}
    for n,b in files.items():
        if n.endswith('/result.json'):
            r=json.loads(b)
            if not r['alias_of']:
                histories[r['kind'],r['source'],r['configuration'],r['seed']]=[json.loads(l) for l in files[n.rsplit('/',1)[0]+'/attempt_001/history.jsonl'].decode().splitlines()]
    scenarios=['E1','E2','E3','E4'];configs=['baseline','selected'];seeds=[1103,2207,3301]
    def values(sc,co,metric):return [next(r['metrics'][metric] for r in evaluation if (r['scenario'],r['configuration'],r['seed'])==(sc,co,seed)) for seed in seeds]
    def mean_sd(sc,co,metric):
        v=values(sc,co,metric);return stats.mean(v),stats.stdev(v)
    def rate(sc,co,metric):
        m,s=mean_sd(sc,co,metric);return fmt(m*100)+' ± '+fmt(s*100)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyReport',fontName='Body',fontSize=9.2,leading=14.2,spaceAfter=9,textColor=INK))
    styles.add(ParagraphStyle(name='Section',fontName='Body-Bold',fontSize=17,leading=22,spaceAfter=14,textColor=BLUE))
    styles.add(ParagraphStyle(name='SubReport',fontName='Body-Bold',fontSize=11,leading=16,spaceBefore=9,spaceAfter=7,textColor=INK))
    styles.add(ParagraphStyle(name='SmallReport',fontName='Body',fontSize=7.3,leading=10.2,spaceAfter=6,textColor=MUTED))
    styles.add(ParagraphStyle(name='TitleReport',fontName='Body-Bold',fontSize=28,leading=35,spaceAfter=20,textColor=BLUE))
    story=[];nsec=0
    def p(text,small=False):return Paragraph(text,styles['SmallReport' if small else 'BodyReport'])
    def para(text):story.append(p(text))
    def section(title):
        nonlocal nsec
        if story:story.append(PageBreak())
        nsec+=1;story.append(Paragraph(f'{nsec:02d}  {title}',styles['Section']))
    def sub(title):story.append(Paragraph(title,styles['SubReport']))
    def table(headers,rows,widths=None,size=7.4):
        cells=[[p(escape(str(v)),True) for v in row] for row in [headers]+rows]
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,BLUE),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9fa')]),('BOTTOMPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6)]))
        story.append(t);story.append(Spacer(1,9))
    story.extend([Spacer(1,35),Paragraph('Laporan Analisis<br/>Hasil Eksperimen',styles['TitleReport']),p('Klasifikasi Jenis Kelamin Berdasarkan Radiograf Panoramik Gigi Dewasa Menggunakan EfficientNet-B4'),Spacer(1,9),p('<b>Fatoni Murfid Syaafii</b><br/>Disusun 3 November 2026 • hasil eksperimen 27–29 Oktober 2026'),Spacer(1,15)])
    table(['Cakupan','Rekaman yang diperiksa'],[['Data','1.573 citra dewasa; 1.505 kelompok konservatif'],['Pengembangan','8 run tuning; 9 run final unik; 3 alias'],['Evaluasi','24 slot; 18 pasangan checkpoint–set uji unik'],['Visualisasi','8 citra; 32 slot Grad-CAM'],['Status audit','LOLOS DENGAN CATATAN (passed_with_warnings)']],[120,WIDTH-120])
    sub('Temuan utama')
    para('Model IIUM memiliki BA internal 94,15%, tetapi BA lintas sumber ke FKG UB 60,50%. Model FKG UB baseline mencapai BA internal 83,24% dan lintas sumber 76,81%. Pemilihan hiperparameter melalui validasi tidak menjamin peningkatan skor test: selected FKG UB berada di bawah baseline pada kedua skenario.')
    para('<b>Batas penting:</b> seluruh metrik test konsisten dengan CSV, tetapi checkpoint biner tidak tersedia untuk inferensi ulang. Skor metadata Grad-CAM berbeda dari evaluator hingga 0,00742, dengan kelas prediksi tetap sama. Laporan tidak menyatakan sebab tunggal perbedaan sumber, diagnosis, atau kesiapan klinis.')
    story.append(p('Dokumen analisis internal, bukan naskah Bab VI final. Angka hasil berasal dari arsip beku, bukan eksperimen baru. Gambar turunan radiograf disertakan untuk penelaahan; izin publikasi harus diperiksa terpisah.',True))

    section('Alur percobaan dan gerbang evaluasi')
    story.append(pipeline())
    para('<b>Urutan yang dijaga:</b> validasi data dan uji teknis → konfigurasi dibekukan → tuning hanya pada sumber → pelatihan final → kedua sumber selesai → pengujian test. Kode sumber diikat ketika study diinisialisasi. Pengujian target tidak memilih ulang hiperparameter atau ambang.')
    para('Diagram membedakan proses pengembangan per sumber dari empat arah evaluasi. Dua cabang memakai metode yang sama, tetapi jumlah citra berbeda. Alias bukan run independen dan tidak menggandakan jumlah bukti statistik.')

    section('Data, distribusi kelas, dan pembagian')
    table(['Sumber','Bagian','Perempuan','Laki-laki','Total'],[['FKG UB','Latih',137,82,219],['FKG UB','Validasi',29,18,47],['FKG UB','Uji',29,18,47],['IIUM','Latih',562,320,882],['IIUM','Validasi',120,69,189],['IIUM','Uji',120,69,189]],[85,90,110,110,WIDTH-395])
    para('Usia inklusi adalah usia tercatat ≥18,0 tahun, termasuk tepat 18,0. Total FKG UB 313 citra; IIUM 1.260 citra. Label perempuan=0 dan laki-laki=1. Kelompok konservatif berjumlah 1.505, bukan pasien unik yang telah diverifikasi.')
    para('Satu split tetap menargetkan 70% latih, 15% validasi, dan 15% uji, sambil mempertahankan kelompok utuh serta distribusi label per sumber. Seed pembagian 20260929. Seed pelatihan berubah, keanggotaan split tidak berubah; ini bukan cross-validation. Tidak ditemukan kelompok melintasi split pada manifest yang diperiksa.')
    para('Tidak diterapkan resampling atau bobot kelas. Balanced accuracy dipakai sebagai metrik utama agar kedua kelas menyumbang setara dalam ringkasan. Accuracy tetap dilaporkan, tetapi dibaca bersama sensitivitas dan spesifisitas. Inventaris gabungan tidak menjadi model sumber ketiga.')
    sub('Arti ukuran sampel dan batasnya')
    para('E1 dan E4 memakai 47 citra test FKG UB yang sama; E2 dan E3 memakai 189 citra test IIUM yang sama. Pengulangan tiga seed tidak membuat jumlah citra uji menjadi tiga kali lipat. Variasi antar-seed menunjukkan variasi proses pelatihan pada pembagian tetap, bukan interval kepercayaan populasi.')
    para('Audit mencocokkan identitas dan label dengan manifest lokal yang hash-nya sesuai konfigurasi. Pemeriksaan ini tidak menetapkan ulang jenis kelamin, usia dari tanggal privat, izin institusi, maupun seluruh kemungkinan hubungan pasien yang tidak tercatat.')

    section('Konfigurasi model dan protokol')
    table(['Komponen','Pelaksanaan'],[['Model','EfficientNet-B4 Torchvision; bobot ImageNet IMAGENET1K_V1'],['Kepala','1.792 fitur → satu logit; dropout 0,4'],['Pelatihan','Seluruh 17.550.409 parameter dilatih'],['Input','3 × 380 × 380; batch 8; empat pekerja'],['Komputasi','NVIDIA L40; float32; AMP nonaktif'],['Perangkat lunak','Python 3.12.12; torch 2.5.1+cu124; torchvision 0.20.1+cu124'],['Objektif','BCE berbasis logit; tanpa class_weights/pos_weight'],['Optimizer','Adam; β=(0,9; 0,999); ε=10⁻⁸; tanpa scheduler'],['Batas','25 epoch maksimum; patience 5; min_delta 0'],['Keputusan','Sigmoid float32; P(laki-laki) ≥0,5 → label 1']],[115,WIDTH-115])
    para('Praproses: orientasi EXIF → grayscale → padding hitam simetris menjadi persegi → resize bicubic 380×380 → augmentasi khusus latih → replikasi tiga kanal → normalisasi ImageNet. Mean [0,485; 0,456; 0,406], SD [0,229; 0,224; 0,225].')
    para('Augmentasi berurutan affine, brightness, contrast; peluang masing-masing 0,5. Rotasi ±5°, translasi maksimal 3% per sumbu, faktor brightness/contrast 0,9–1,1. Validasi dan test tanpa augmentasi acak. Padding/resize mempertahankan cakupan sebelum augmentasi; transformasi acak tidak dijamin selalu mempertahankan seluruh tepi.')
    para('Checkpoint dipilih dari BA validasi tertinggi, lalu BCE terendah, lalu epoch lebih awal. Patience hanya diulang saat BA meningkat ketat. BA sama dengan BCE lebih rendah dapat mengganti checkpoint tanpa mengulang penghitung stagnasi. CPU, RAM, kapasitas GPU aktual dan driver belum terdokumentasi lengkap dalam paket ini.')

    section('Tuning: delapan kandidat yang dijalankan')
    searches=sorted([r for r in unique if r['kind']=='search'],key=lambda r:(r['source'],r['configuration']))
    table(['Sumber / kandidat','LR / WD','BA val. %','BCE val.','Epoch terbaik / total','Menit'],[[r['source']+' / '+r['configuration'],f"{r['hyperparameters']['learning_rate']:g} / {r['hyperparameters']['weight_decay']:g}",fmt(r['val_metrics']['balanced_accuracy']*100),fmt(r['val_bce'],4),f"{r['best_epoch']} / {r['epochs_completed']}",fmt(r['seconds']/60,1)] for r in searches],[95,110,65,65,95,WIDTH-430])
    groups=[]
    for source in ['fkg_ub','iium']:
        for r in searches:
            if r['source']==source:groups.append((('F' if source=='fkg_ub' else 'I')+' '+r['configuration'],[(r['configuration'],r['val_metrics']['balanced_accuracy']*100,None,BLUE if source=='fkg_ub' else ORANGE)]))
    story.append(bars(groups,'BA validasi pencarian • satu seed 8128',height=210,
        legend='Biru: FKG UB | Jingga: IIUM | Satu skor per kandidat; bukan ringkasan 3 seed'))
    para('FKG UB memilih C03 (LR 0,0001; WD 0,0001), BA validasi 91,67%. IIUM memilih C01 (LR 0,0001; WD 0), BA 96,05%; C01 identik dengan baseline. Aturan pemilihan kandidat: BA, BCE, lalu urutan kandidat. Skor ini adalah validasi pencarian, bukan hasil test final.')
    para('C02/C04 FKG UB mendekati BA 0,5 pada checkpoint terpilih. Ini memperlihatkan perbedaan respons konfigurasi pada seed pencarian, bukan bukti optimum global atau bukti bahwa satu nilai LR selalu gagal. Pemenang tidak boleh diganti berdasarkan test yang kemudian terlihat.')

    section('Pelatihan final dan biaya komputasi')
    finals=sorted([r for r in unique if r['kind']=='final'],key=lambda r:(r['source'],r['configuration'],r['seed']))
    table(['Sumber / konfigurasi','Seed','Epoch terbaik / total','BA val. %','Menit'],[[r['source']+' / '+r['configuration'],r['seed'],f"{r['best_epoch']} / {r['epochs_completed']}",fmt(r['val_metrics']['balanced_accuracy']*100),fmt(r['seconds']/60,1)] for r in finals],[150,65,115,80,WIDTH-410])
    para('Pelatihan final dimulai kembali dari bobot pralatih pada seed 1103, 2207, dan 3301; bukan melanjutkan bobot tuning. Selected IIUM memakai alias baseline pada seed yang sama. Enam run FKG UB dan tiga run IIUM menghasilkan sembilan checkpoint final unik untuk dua belas slot final.')
    search_minutes=sum(r['seconds'] for r in searches)/60;final_minutes=sum(r['seconds'] for r in finals)/60
    table(['Durasi tercatat run unik','Menit'],[['Tuning (8 run)',fmt(search_minutes,1)],['Final (9 run)',fmt(final_minutes,1)],['Jumlah tuning + final',fmt(search_minutes+final_minutes,1)]],[WIDTH-100,100])
    para('Durasi di atas adalah penjumlahan waktu run yang dicatat program, bukan pengukuran GPU murni dan bukan seluruh rentang kalender dari awal sampai akhir eksperimen. Pemuatan, validasi, dan penyimpanan dapat menyumbang waktu. Variasi durasi IIUM antar-seed tidak membuktikan bottleneck NAS atau kondisi GPU tanpa profil tambahan.')

    section('Hasil test: ringkasan empat skenario')
    table(['Skenario / konfigurasi','Accuracy %','BA %','F1 positif %','AUC ×100'],[[sc+' / '+co,rate(sc,co,'accuracy'),rate(sc,co,'balanced_accuracy'),rate(sc,co,'f1'),rate(sc,co,'auc_roc')] for sc in scenarios for co in configs],[105,100,100,100,WIDTH-405])
    story.append(bars([(sc,[(co,mean_sd(sc,co,'balanced_accuracy')[0]*100,mean_sd(sc,co,'balanced_accuracy')[1]*100,BLUE if co=='baseline' else ORANGE) for co in configs]) for sc in scenarios],'Balanced accuracy test • mean ± SD',height=245))
    para('E1=FKG UB→FKG UB; E2=FKG UB→IIUM; E3=IIUM→IIUM; E4=IIUM→FKG UB. Semua ringkasan berasal dari tiga seed. AUC dikalikan 100 hanya untuk keseragaman skala tabel; AUC aslinya berada pada rentang 0–1. F1 adalah F1 kelas positif laki-laki, bukan macro-F1.')
    para('Selected FKG UB lebih rendah daripada baseline pada E1 dan E2. Pada IIUM, selected sama dengan baseline karena alias, bukan karena dua pelatihan berbeda kebetulan menghasilkan skor identik. Tidak dilakukan uji signifikansi; selisih ini dibahas secara deskriptif.')

    section('Pola kesalahan dan pembandingan target sama')
    table(['Skenario / konfigurasi','Sensitivitas %','Spesifisitas %','Precision %'],[[sc+' / '+co,rate(sc,co,'sensitivity'),rate(sc,co,'specificity'),rate(sc,co,'precision')] for sc in scenarios for co in configs],[125,125,125,WIDTH-375])
    para('Dengan laki-laki sebagai positif, sensitivitas tinggi berarti banyak citra laki-laki dikenali; spesifisitas rendah berarti banyak citra perempuan salah diprediksi laki-laki. Pada E2 baseline, sensitivitas 98,07% disertai spesifisitas 55,56%. Pada E4 baseline, nilainya 79,63% dan 41,38%. Karena itu, sensitivitas tinggi saja bukan bukti keberhasilan lintas sumber.')
    sub('Bandingkan pada target yang sama')
    para('Pada target FKG UB, bandingkan E1 dengan E4: model baseline FKG UB mencapai BA 83,24%, sedangkan model IIUM 60,50%. Pada target IIUM, bandingkan E2 dengan E3: BA baseline FKG UB 76,81%, model IIUM 94,15%. Pembandingan ini mempertahankan set uji target yang sama, tetapi masih melibatkan data pengembangan sumber yang berbeda.')
    para('Rerata TP/FP/FN/TN antar-seed dapat berupa pecahan. Angka tersebut bukan satu confusion matrix observasi aktual. Untuk pelaporan confusion matrix nyata, tampilkan per seed dengan label baris=acuan dan kolom=prediksi. Tabel per-seed disertakan pada lampiran akhir laporan.')

    section('Variasi seed dan efek tuning')
    table(['Skenario / konfigurasi','BA seed 1103','BA seed 2207','BA seed 3301','SD (poin)'],[[sc+' / '+co]+[fmt(v*100) for v in values(sc,co,'balanced_accuracy')]+[fmt(mean_sd(sc,co,'balanced_accuracy')[1]*100)] for sc in scenarios for co in configs],[125,100,100,100,WIDTH-425])
    para('Pada E1, BA baseline 83,24 ± 3,14%, sedangkan selected 79,53 ± 7,51%. Selected tidak hanya memiliki rerata lebih rendah, tetapi variasi seed lebih besar pada set test FKG UB. Ini temuan deskriptif tiga pelatihan, bukan estimasi presisi populasi atau bukti penyebab tertentu.')
    for sc in ['E1','E2']:
        differences=[b-a for a,b in zip(values(sc,'baseline','balanced_accuracy'),values(sc,'selected','balanced_accuracy'))]
        para(f'{sc}: selisih BA selected−baseline yang dihitung berpasangan antar-seed adalah <b>{fmt(stats.mean(differences)*100)} ± {fmt(stats.stdev(differences)*100)} poin persentase</b>. SD selisih tidak diperoleh dengan mengurangkan dua SD konfigurasi.')
    para('Tuning memakai validasi satu seed pencarian, sementara test final diringkas dari seed lain. Keputusan validasi yang sah tidak menjamin perbaikan test. Riwayat belajar membantu memeriksa dinamika, tetapi penurunan skor test saja tidak cukup untuk menyatakan overfitting sebagai sebab. Tidak ada pemilihan ulang pemenang setelah test.')

    section('Gap internal–lintas sumber')
    gaps=[]
    for source,left,right in [('FKG UB','E1','E2'),('IIUM','E3','E4')]:
        for co in configs:
            vals=[a-b for a,b in zip(values(left,co,'balanced_accuracy'),values(right,co,'balanced_accuracy'))]
            gaps.append([source+' / '+co,left+' − '+right,fmt(stats.mean(vals)*100)+' ± '+fmt(stats.stdev(vals)*100)])
    table(['Model / konfigurasi','Perbandingan','Gap BA (poin persentase)'],gaps,[190,100,WIDTH-290])
    para('Gap BA baseline model IIUM sekitar 33,64 poin, jauh lebih besar daripada baseline FKG UB sekitar 6,43 poin. Ini menunjukkan ketidaksimetrian generalisasi pada dua sumber yang diteliti. Performa internal IIUM yang tinggi belum menjamin transfer yang baik ke FKG UB.')
    para('Gap selected FKG UB yang lebih kecil, 4,42 poin, tidak berarti performa lintas sumber membaik. Skor internal dan lintas sumbernya sama-sama turun dibanding baseline. Gap perlu dibaca bersama skor absolut, bukan dijadikan satu-satunya ukuran keberhasilan.')
    sub('Mengapa tidak boleh langsung menyalahkan alat?')
    para('Sumber berbeda dapat mencakup variasi alat panoramik, prosedur akuisisi, komposisi sampel, jumlah data, dan karakteristik gambar. Desain ini tidak mengisolasi perubahan alat sambil mempertahankan faktor lain. Karena itu, perbedaan alat adalah faktor yang mungkin relevan, bukan penyebab tunggal yang telah dibuktikan. Istilah lintas sumber juga tidak membuktikan perbedaan etnis tiap individu.')
    para('Gap mengurangkan metrik pada dua set test yang berbeda ukuran dan komposisinya. Seed dipasangkan untuk mempertahankan identitas proses pelatihan; pairing tersebut tidak mengubah dua set test menjadi pasangan pasien atau eksperimen kausal.')

    for source,configuration,title in [('fkg_ub','baseline','Kurva belajar: FKG UB baseline'),('fkg_ub','selected','Kurva belajar: FKG UB selected'),('iium','baseline','Kurva belajar: IIUM baseline / selected alias')]:
        section(title)
        for seed in seeds:
            run=next(r for r in finals if (r['source'],r['configuration'],r['seed'])==(source,configuration,seed))
            history=histories['final',source,configuration,seed]
            story.append(learning(history,f'Seed {seed} • checkpoint epoch {run["best_epoch"]} • selesai {run["epochs_completed"]} epoch'))
        para('Biru pada panel BCE=latih; jingga=validasi. Panel kanan menampilkan BA validasi. BCE latih dihitung selama pembaruan parameter dan augmentasi aktif; validasi memakai mode evaluasi tanpa augmentasi acak. Keduanya tidak diukur pada kondisi yang sepenuhnya identik.')
        para('Checkpoint mengikuti BA/BCE sesuai aturan, bukan harus berada pada BCE validasi minimum global. Tidak ada kurva accuracy/BA latih karena metrik tersebut tidak dicatat dalam history. Selected IIUM tidak digambarkan ulang sebagai run independen.')

    section('Grad-CAM: cara membaca dan temuan audit')
    para('Delapan citra uji dipilih sebelum prediksi menurut peringkat SHA-256: dua per kombinasi sumber/label. Semua memakai seed final 1103 dan lapisan features.8 (1.792×12×12), kemudian peta diperbesar ke 380×380. Empat slot per citra adalah FKG UB baseline/selected dan IIUM baseline/selected.')
    table(['Aspek','Makna'],[['Target kelas','Label acuan: skor z untuk laki-laki, −z untuk perempuan'],['Probabilitas metadata','Tetap P(laki-laki), tidak otomatis P(kelas target)'],['Warna','Normalisasi maksimum per citra; merah antar-peta bukan besaran absolut yang setara'],['Overlay','Jet; alpha 0,4; padding ikut terlihat; peta nol masih dapat memberi warna dasar'],['Citra salah prediksi','Peta kelas acuan tidak otomatis menjelaskan kelas prediksi yang salah'],['Alias','IIUM selected memakai checkpoint baseline; peta identik bukan bukti replikasi model berbeda']],[135,WIDTH-135])
    para('<b>Temuan visual:</b> sejumlah peta memperlihatkan area hangat pada padding/sudut luar radiograf. Ini menuntut kehati-hatian terhadap kemungkinan penggunaan unsur non-anatomis. Namun, overlay beresolusi rendah, interpolasi, dan rendering tidak membuktikan shortcut kausal. Peta tidak boleh diperlakukan sebagai diagnosis atau segmentasi anatomi.')
    comparison=audit['gradcam_probability_comparison']
    para(f'<b>Temuan numerik terbuka:</b> {comparison["slots_above_tolerance"]}/32 skor visualisasi berbeda dari evaluator melampaui toleransi audit 10⁻⁶. Maksimum absolut {fmt(comparison["max_absolute_difference"],8)} (sekitar 0,742 poin persentase). Seluruh 32 keputusan kelas, label dan referensi checkpoint cocok. Penyebab belum dibuktikan; tidak dinyatakan pasti pembulatan.')
    para('Contoh selisih terbesar: fkg_ub_000255, model IIUM seed 1103, P(laki-laki) evaluasi 0,64640927 versus visualisasi 0,65382802. CSV evaluasi tetap sumber resmi kinerja. Pemeriksaan ini tidak mengoreksi atau mengganti skor beku untuk membuatnya sama.')

    meta=csvrows('/gradcam/20261029T050028Z_1aca7330/metadata.csv');camroot=by_suffix('/gradcam/20261029T050028Z_1aca7330/metadata.csv').rsplit('/',1)[0]
    ids=list(dict.fromkeys(r['sample_id'] for r in meta))
    visual_notes={
      'fkg_ub_000040':'Model FKG UB menyoroti bagian atas-tengah; model IIUM lebih terkonsentrasi pada sisi kiri tampilan.',
      'fkg_ub_000184':'Model FKG UB menyoroti bagian tengah/bawah; model IIUM memiliki area hangat dekat sudut kanan bawah dan tepi luar anatomi.',
      'fkg_ub_000255':'Hotspot padding kanan atas terlihat; aktivasi pada citra berbeda antara kedua model sumber. Periksa konteks padding sebelum memberi interpretasi anatomis.',
      'fkg_ub_000294':'Area hangat FKG UB dominan bawah-kanan tampilan; model IIUM lebih luas pada sisi kiri/tengah; padding atas juga mendapat aktivasi.',
      'iium_001179':'Peta FKG UB menyoroti bagian tengah-atas dan sebagian tepi; model IIUM lebih dominan pada bagian kanan-atas radiograf.',
      'iium_000292':'Aktivasi model FKG UB tampak pada sisi kiri dan padding bawah; model IIUM menyoroti sisi kanan radiograf.',
      'iium_000021':'Model FKG UB memiliki hotspot padding kanan atas yang dominan; model IIUM memperlihatkan peta lebih luas pada bagian bawah radiograf.',
      'iium_001283':'Model FKG UB menyoroti sudut padding atas; model IIUM memiliki area hangat pada kedua sisi bagian bawah radiograf.'}
    for pair in range(4):
        section(f'Grad-CAM berpasangan • contoh {pair*2+1}–{pair*2+2}')
        for sid in ids[pair*2:pair*2+2]:
            selected=[next(r for r in meta if (r['sample_id'],r['model_source'],r['configuration'])==(sid,s,c)) for s,c in [('fkg_ub','baseline'),('fkg_ub','selected'),('iium','baseline'),('iium','selected')]]
            sub(sid+' • label acuan '+('perempuan (0)' if selected[0]['label']=='0' else 'laki-laki (1)'))
            ims=[Image(io.BytesIO(files[camroot+'/'+r['file_prefix']+'_overlay.png']),width=(WIDTH-12)/4,height=(WIDTH-12)/4) for r in selected]
            grid=Table([[p('FKG baseline',True),p('FKG selected',True),p('IIUM baseline',True),p('IIUM selected (alias)',True)],ims],colWidths=[WIDTH/4]*4)
            grid.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0)]));story.append(grid)
            table(['Keluaran','FKG base','FKG sel.','IIUM base','IIUM sel.'],[['P(laki-laki)']+[fmt(float(r['probability']),4) for r in selected],['Prediksi']+[r['prediction'] for r in selected]],[100]+[(WIDTH-100)/4]*4)
            para(visual_notes[sid])
        story.append(p('Kiri/kanan adalah sisi tampilan, bukan penetapan sisi pasien. Kelas acuan dari metadata, bukan ditaksir dari gambar. Delapan contoh bukan estimasi prevalensi pola aktivasi seluruh test.',True))

    section('Keterbatasan, kesimpulan, dan langkah berikut')
    for title,text in [
        ('1. Generalisasi terbatas','Dua sumber dan satu split tetap tidak mewakili semua populasi atau alat. Ketidakseimbangan ukuran data sumber dan test membatasi penjelasan gap. Tidak ada klaim sebab tunggal atau etnis individu.'),
        ('2. Tuning terbatas','Empat kandidat dan satu seed pencarian bukan optimasi menyeluruh. Selected berarti pemenang validasi, bukan jaminan peningkatan test. Hasil negatif tuning tetap harus dilaporkan.'),
        ('3. Ketidakpastian deskriptif','Tiga seed mengukur variasi pelatihan pada test yang sama. SD bukan CI pasien, dan perbedaan skor belum diuji sebagai signifikansi statistik.'),
        ('4. Bobot dan izin','17 checkpoint yang dirujuk tidak disertakan; bobot/inferensi tidak diuji ulang. Metadata/usia/kelompok konservatif bukan verifikasi pasien otoritatif. Izin penelitian dan izin publikasi gambar perlu bukti terpisah.'),
        ('5. Visualisasi','Target kelas acuan, normalisasi per citra, hotspot padding, dan selisih probabilitas membatasi interpretasi. Validasi rendering tidak membuktikan kebenaran atribusi anatomis.')]:
        sub(title);para(text)
    sub('Kesimpulan yang didukung')
    para('Model dapat mencapai performa internal tinggi, terutama pada IIUM, tetapi transfer lintas sumber tidak simetris. Tuning FKG UB tidak meningkatkan skor test pada konfigurasi yang dipilih. Temuan paling relevan adalah kebutuhan mengevaluasi lintas sumber dan membaca kesalahan per kelas, bukan hanya accuracy internal.')
    para('<b>Langkah berikut:</b> simpan bukti beku; susun Bab V dari implementasi aktual dan Bab VI dari hasil ini; lengkapi spesifikasi CPU/RAM/driver dan laporan preflight asli. Untuk menelusuri selisih visualisasi, gunakan checkpoint asli pada pemeriksaan teknis terpisah tanpa memilih ulang model dari test. Setiap analisis tambahan pasca-test harus diberi label eksploratif.')

    section('Lampiran: hasil per seed dan confusion counts')
    para('Setiap baris adalah satu slot. TP/FP/FN/TN merupakan hitungan aktual, bukan rerata. Kelas positif laki-laki; N FKG UB=47 dan IIUM=189. Baris selected IIUM menggunakan alias baseline. BA disajikan dalam persen, AUC dalam skala aslinya.')
    table(['Skenario / konfigurasi','Seed','TP','FP','FN','TN','BA %','AUC'],[[r['scenario']+' / '+r['configuration'],r['seed'],r['metrics']['tp'],r['metrics']['fp'],r['metrics']['fn'],r['metrics']['tn'],fmt(r['metrics']['balanced_accuracy']*100),fmt(r['metrics']['auc_roc'],4)] for r in sorted(evaluation,key=lambda r:(r['scenario'],r['configuration'],r['seed']))],[110,55,38,38,38,38,85,WIDTH-402])
    section('Lampiran: keterlacakan dan bukti audit')
    para('Sumber utama adalah hasil_eksperimen_analisis.tar.gz. Laporan ini dibangun langsung dari catatan JSON/CSV/history/PNG, setelah audit offline dijalankan. Tidak ada bobot penelitian yang dimuat dan tidak dilakukan training baru. Semua angka tabel dan grafik berasal dari rekaman, kecuali perhitungan turunan yang dinyatakan secara eksplisit.')
    table(['Identitas','Nilai'],[['Study','beedb70b573b5a24'],['Status audit',audit['status']],['Arsip SHA-256',archive_sha],['Konfigurasi SHA-256',audit['configuration_sha256']],['Kode SHA-256','3d45f1de46b2b86ab2493679f1dbdcdce12b2becf8b83bec08c2c1307a408948'],['Manifest inklusi','d0cdadf3f8ff3c9d316f362a3048f81fc0ae44ee3b6d3b43dc401c1da9796ad3'],['Manifest split','a18862b353691d9353cda5e1f47117076045fba4e5937b783a7889362c5825f0']],[115,WIDTH-115])
    para('Audit mencakup grid lengkap, identitas konfigurasi/kode, replay history checkpoint/patience, hash seleksi dan registry, alias, keanggotaan test, perhitungan confusion/AUC independen, sigmoid/BCE dari logit, ringkasan mean/SD dan gap berpasangan, serta provenance/rendering/alias gambar. Pemeriksaan tetap aktif pada Python -O. Pada penelaahan 29 Oktober, 130 tes gabungan telah lolos; jumlah itu adalah bukti pemeriksaan implementasi saat itu, bukan skor penelitian.')
    para('Bukti yang tidak tersedia tidak dinyatakan telah diverifikasi: byte checkpoint, validasi AUC/BCE tanpa prediksi validasi per citra, gradien/peta asli yang dihitung ulang, dan dokumen etik. Hash internal mendeteksi ketidakkonsistenan terhadap rekaman pembanding, bukan bukti autentikasi independen terhadap seluruh tindakan operator.')
    story.append(p('Bahan pendamping: laporan audit 29 Oktober 2026, konfigurasi beku, dua keputusan selected, registry pengembangan, 17 history unik, 24 CSV test, tabel agregasi, dan metadata 32 slot visualisasi. PDF skripsi P1 serta acuan Dzaki adalah konteks penulisan bab, bukan sumber angka hasil laporan ini.',True))

    doc=Report(str(PDF),pagesize=A4,rightMargin=46,leftMargin=46,topMargin=46,bottomMargin=55,
               title='Analisis Hasil Eksperimen EfficientNet-B4',author='Fatoni Murfid Syaafii',allowSplitting=1)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    receipt={'pdf':str(PDF.relative_to(ROOT)),'archive_sha256':archive_sha,'audit_status':audit['status'],
             'evaluation_slots':len(evaluation),'unique_runs':len(unique),'gradcam_slots':len(meta),
             'max_gradcam_probability_difference':comparison['max_absolute_difference'],
             'scope':'Internal report; no weights loaded; no new training; radiograph-derived images included.'}
    (DEST/'LAPORAN_ANALISIS_EKSPERIMEN_20261103.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
