"""Publication-size descriptive figures and an anonymized copy of the actual form.

Requires matplotlib, PyMuPDF, Pillow. Never loads research weights or changes data.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import statistics as stats
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/project/assets/bab6_cetak_20261201'
SEEDS=('1103','2207','3301')


def build():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator,FuncFormatter
    import pymupdf as fitz
    archive=ROOT/'hasil_eksperimen_analisis.tar.gz'
    with tarfile.open(archive) as tar:files={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    def find(suffix):
        n=[n for n in files if n.endswith(suffix)]
        if len(n)!=1:raise ValueError((suffix,n))
        return n[0]
    def rows(suffix):return list(csv.DictReader(io.StringIO(files[find(suffix)].decode())))
    def js(suffix):return json.loads(files[find(suffix)])
    runs=rows('/per_run.csv');summary=rows('/per_scenario.csv');gaps=rows('/gaps.csv')
    index={(r['scenario'],r['configuration'],r['seed']):r for r in runs}
    for r in summary:
        if r['metric']!='balanced_accuracy':continue
        v=[float(index[r['scenario'],r['configuration'],s]['balanced_accuracy']) for s in SEEDS]
        assert abs(stats.mean(v)-float(r['mean']))<1e-12 and abs(stats.stdev(v)-float(r['sd']))<1e-12
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':14,
        'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':12,'axes.titlesize':14,
        'svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
    formatter=FuncFormatter(lambda v,_:f'{v:g}'.replace('.',','))
    colors={'baseline':'#0072B2','selected':'#D55E00'};markers=('o','s','^')
    seed_handles=[Line2D([],[],marker=m,linestyle='',markerfacecolor='white',markeredgecolor='#222',label=f'Seed {s}',markersize=7) for s,m in zip(SEEDS,markers)]
    mean_handle=Line2D([],[],marker='D',color='#222',label='Rerata ± SD',markersize=6)
    def axes_style(ax):
        ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True);ax.yaxis.set_major_formatter(formatter)
    def dots(ax,x,values,color):
        mean,sd=stats.mean(values),stats.stdev(values)
        ax.errorbar(x,mean,yerr=sd,fmt='D',color=color,markersize=6,capsize=5,elinewidth=2,zorder=3)
        for k,(v,marker) in enumerate(zip(values,markers)):
            ax.scatter(x+(-.055,0,.055)[k],v,s=52,marker=marker,facecolors='white',edgecolors=color,linewidths=1.4,zorder=4)
        return mean,sd
    def save(fig,name):
        for extension in ('png','svg','pdf'):fig.savefig(OUT/(name+'.'+extension))
        plt.close(fig)
    # 15.24 cm wide: 13–14 pt source text remains approximately 12 pt at 14 cm.
    fig,ax=plt.subplots(figsize=(6,4.8));fig.subplots_adjust(left=.17,right=.98,top=.96,bottom=.36)
    for j,s in enumerate(('E1','E2','E3','E4')):
        for c,dx in [('baseline',-.16),('selected',.16)]:
            dots(ax,j+dx,[100*float(index[s,c,seed]['balanced_accuracy']) for seed in SEEDS],colors[c])
    ax.set(ylim=(0,102),xlim=(-.5,3.5),xticks=range(4),xticklabels=['E1','E2','E3','E4'],ylabel='Balanced accuracy (%)',xlabel='Skenario pengujian')
    axes_style(ax)
    fig.legend(handles=[Line2D([],[],color=colors[c],lw=2,label=label) for c,label in [('baseline','Baseline'),('selected','Terpilih')]],loc='lower center',bbox_to_anchor=(.5,.145),ncol=2,frameon=False)
    fig.legend(handles=seed_handles+[mean_handle],loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False,columnspacing=1.7)
    save(fig,'gambar_6_1_ba_skenario')
    fig,ax=plt.subplots(figsize=(6,4.8));fig.subplots_adjust(left=.19,right=.98,top=.96,bottom=.30)
    gap_rows=[]
    for j,(label,left,right,c) in enumerate([('FKG UB\nBaseline','E1','E2','baseline'),('FKG UB\nTerpilih','E1','E2','selected'),('IIUM\nBaseline = terpilih','E3','E4','baseline')]):
        values=[100*(float(index[left,c,s]['balanced_accuracy'])-float(index[right,c,s]['balanced_accuracy'])) for s in SEEDS]
        mean,sd=dots(ax,j,values,'#222')
        r=next(r for r in gaps if r['left_scenario']==left and r['configuration']==c and r['metric']=='balanced_accuracy')
        assert abs(mean-100*float(r['mean']))<1e-10 and abs(sd-100*float(r['sd']))<1e-10
        gap_rows.append(dict(group=label.replace('\n',' '),seed_1103=values[0],seed_2207=values[1],seed_3301=values[2],mean_pp=mean,sd_pp=sd))
    ax.set(xlim=(-.5,2.5),ylim=(-10,50),xticks=range(3),xticklabels=['FKG UB\nBaseline','FKG UB\nTerpilih','IIUM\nBaseline/terpilih\n(alias)'],ylabel='Selisih BA (poin persentase)')
    ax.tick_params(axis='x',labelsize=12);ax.axhline(0,color='#777',lw=1,linestyle='--');axes_style(ax)
    fig.legend(handles=seed_handles+[mean_handle],loc='lower center',bbox_to_anchor=(.5,.01),ncol=2,frameon=False)
    save(fig,'gambar_6_2_gap_ba')
    histories=[]
    groups=[('fkg_ub','baseline','FKG UB — baseline'),('fkg_ub','selected','FKG UB — terpilih'),('iium','baseline','IIUM — baseline = terpilih (alias)')]
    history_receipt=[]
    for source,configuration,title in groups:
        fig,axes=plt.subplots(3,2,figsize=(6.6,8.6))
        fig.subplots_adjust(left=.13,right=.98,top=.90,bottom=.16,wspace=.34,hspace=.65)
        fig.suptitle(title,fontsize=15,y=.98)
        for row,seed in enumerate(SEEDS):
            run=js(f'/final/{source}/{configuration}/seed_{seed}/result.json')
            history_path=str(Path(run['checkpoint']).parent/'history.jsonl')
            history=[json.loads(line) for line in files[find('/'+history_path)].decode().splitlines()]
            assert len(history)==run['epochs_completed']
            assert [h['epoch'] for h in history]==list(range(1,len(history)+1))
            assert [h['epoch'] for h in history if h['checkpoint_selected']][-1]==run['best_epoch']
            selected=history[run['best_epoch']-1]
            assert abs(selected['val_bce']-run['val_bce'])<1e-10
            assert abs(selected['val_metrics']['balanced_accuracy']-run['val_metrics']['balanced_accuracy'])<1e-10
            for h in history:
                histories.append(dict(source=source,configuration=configuration,seed=seed,epoch=h['epoch'],train_bce=h['train_bce'],val_bce=h['val_bce'],val_ba=100*h['val_metrics']['balanced_accuracy'],checkpoint_selected=h['checkpoint_selected']))
            epochs=[h['epoch'] for h in history];left,right=axes[row]
            left.plot(epochs,[h['train_bce'] for h in history],color=colors['baseline'],lw=1.8)
            left.plot(epochs,[h['val_bce'] for h in history],color=colors['selected'],lw=1.8)
            right.plot(epochs,[100*h['val_metrics']['balanced_accuracy'] for h in history],color='#009E73',lw=1.8)
            for a in (left,right):
                a.axvline(run['best_epoch'],color='#555',ls='--',lw=1)
                a.set_xlabel('Epoch',fontsize=12);a.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True));a.tick_params(labelsize=11);axes_style(a)
                a.set_xlim(1,len(history))
            left.scatter(run['best_epoch'],selected['val_bce'],s=26,color=colors['selected'],zorder=4)
            right.scatter(run['best_epoch'],100*selected['val_metrics']['balanced_accuracy'],s=26,color='#009E73',zorder=4)
            left.set_ylabel('BCE',fontsize=12);left.set_ylim(bottom=0)
            right.set_ylabel('BA validasi (%)',fontsize=12);right.set_ylim(0,102);right.set_yticks([0,25,50,75,100])
            left.set_title(f'Seed {seed} · Loss',fontsize=12);right.set_title(f'Seed {seed} · BA validasi',fontsize=12)
            history_receipt.append(dict(source=source,configuration=configuration,seed=seed,best_epoch=run['best_epoch'],epochs_completed=len(history)))
        fig.legend(handles=[Line2D([],[],color=colors['baseline'],label='BCE latih'),Line2D([],[],color=colors['selected'],label='BCE validasi'),Line2D([],[],color='#009E73',label='BA validasi'),Line2D([],[],color='#555',ls='--',label='Epoch checkpoint')],loc='lower center',ncol=2,fontsize=11,frameon=False,bbox_to_anchor=(.5,0))
        save(fig,f'kurva_final_{source}_{configuration}')
    for name,data in [('seri_gap_ba.csv',gap_rows),('riwayat_final.csv',histories)]:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    with (OUT/'ba_per_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['scenario','configuration','seed','balanced_accuracy']);writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in runs)
    # The source is the actual blank instrument, not the response workbook.
    source_form=next((ROOT/'qualitative_result').glob('*.pdf'));document=fitz.open(source_form)
    original_text='\n'.join(p.get_text() for p in document)
    for page in document:
        page.add_redact_annot(fitz.Rect(0,0,page.rect.width,33),fill=(1,1,1))
        page.add_redact_annot(fitz.Rect(0,page.rect.height-38,page.rect.width,page.rect.height),fill=(1,1,1))
        if page.number==0:
            page.add_redact_annot(fitz.Rect(65,465,page.rect.width-40,752),fill=(1,1,1))
        for link in page.get_links():page.delete_link(link)
        page.apply_redactions(images=0,graphics=0)
        page.insert_text((24,page.rect.height-17),f'Salinan instrumen aktual - identitas dan tautan disamarkan | {page.number+1}/{len(document)}',fontsize=8)
    first=document[0]
    first.insert_text((80,490),'Identitas responden (disamarkan untuk lampiran)',fontsize=12)
    first.insert_textbox(fitz.Rect(80,510,515,615),'Formulir asli meminta nama lengkap, NIM, dan fakultas.\nPada salinan lampiran, penilai diwakili oleh kode P01.\nPertanyaan dan kategori penilaian kasus tidak diubah.\nSalinan ini bukan formulir baru untuk pengumpulan respons.',fontsize=11)
    document.set_metadata({'title':'Instrumen aktual telaah Grad-CAM - salinan anonim'})
    target_form=OUT/'lampiran_instrumen_gradcam_anonim.pdf'
    document.save(target_form,garbage=4,deflate=True)
    check=fitz.open(target_form);edited='\n'.join(p.get_text() for p in check)
    assert len(check)==49 and 'docs.google.com/forms' not in edited
    for question in ['Area mana yang paling menonjol','Seberapa relevan area yang disorot','Apa alasan penilaian']:
        assert original_text.count(question)==edited.count(question)==16
    for option in ['Relevan','Sebagian relevan','Tidak relevan','Tidak dapat dinilai']:
        assert original_text.count(option)==edited.count(option),(option,original_text.count(option),edited.count(option))
    for i in range(1,17):
        assert edited.count(f'Kasus B{i:02}')==original_text.count(f'Kasus B{i:02}')==1
    # The copy must retain the same 32 embedded image payloads.
    original_form=fitz.open(source_form)
    src_images=[hashlib.sha256(original_form.extract_image(x[0])['image']).hexdigest() for p in original_form for x in p.get_images()]
    dst_images=[hashlib.sha256(check.extract_image(x[0])['image']).hexdigest() for p in check for x in p.get_images()]
    assert src_images==dst_images and len(dst_images)==32
    proof=fitz.open()
    for name,caption,width_cm in [
        ('gambar_6_1_ba_skenario','Gambar 6.1 - ukuran cetak 14 cm',14),
        ('gambar_6_2_gap_ba','Gambar 6.2 - ukuran cetak 14 cm',14),
        ('kurva_final_fkg_ub_baseline','Kurva FKG UB baseline - ukuran cetak 16 cm',16),
        ('kurva_final_fkg_ub_selected','Kurva FKG UB terpilih - ukuran cetak 16 cm',16),
        ('kurva_final_iium_baseline','Kurva IIUM baseline/terpilih (alias) - ukuran cetak 16 cm',16)]:
        page=proof.new_page(width=595.28,height=841.89)
        page.insert_text((45,35),'Pratinjau ukuran cetak A4 - bukan halaman naskah',fontsize=11)
        vector=fitz.open(OUT/(name+'.pdf'))
        width=width_cm/2.54*72;height=width*vector[0].rect.height/vector[0].rect.width
        left=(page.rect.width-width)/2
        page.show_pdf_page(fitz.Rect(left,60,left+width,60+height),vector,0)
        box=fitz.Rect(45,70+height,550,120+height)
        assert page.insert_textbox(box,caption,fontsize=11)>=0
    proof.save(OUT/'pratinjau_cetak_A4.pdf',garbage=4,deflate=True)
    receipt=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),form_sha256=hashlib.sha256(source_form.read_bytes()).hexdigest(),
        per_seed_values_verified=True,paired_gap_verified=True,history_runs=history_receipt,
        main_figure_width_cm=15.24,main_axis_font_pt=14,main_tick_font_pt=13,main_legend_font_pt=12,png_dpi=300,
        training_curves='9 unique final runs; IIUM selected is baseline alias; no training BA invented',
        instrument=dict(pages=49,unchanged_case_images=32,unchanged_questions=48,respondent_fields='replaced with P01 explanatory note',links_removed=True),
        limitations=['SD across seeds is not a patient confidence interval','Embedded radiograph source/device markers remain; not a new patient de-identification audit'])
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'output':str(OUT),'figures':5,'unique_final_training_runs':len(history_receipt),'instrument_pages':len(check),'history_rows':len(histories)}))


if __name__=='__main__':build()
