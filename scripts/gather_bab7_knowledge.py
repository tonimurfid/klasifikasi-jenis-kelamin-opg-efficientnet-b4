"""Gather final-PDF and frozen-result evidence for Bab VII, without training."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import tarfile

ROOT=Path(__file__).resolve().parents[1]
PDF=Path('/home/ubuntu/Skripsi_FatoniMurfidSyaafii_Final.pdf')
OUT=ROOT/'docs/project/assets/bab7_20261128'


def main():
    import pymupdf
    document=pymupdf.open(PDF)
    pages=[p.get_text() for p in document]
    starts={}
    for n,text in enumerate(pages,1):
        m=re.search(r'(?m)^BAB ([1-7]) ',text)
        if m:starts[int(m[1])]=n
    assert starts=={1:13,2:17,3:41,4:49,5:72,6:94,7:112},starts
    archive=ROOT/'hasil_eksperimen_analisis.tar.gz'
    with tarfile.open(archive) as tar:files={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    def lookup(suffix):
        names=[n for n in files if n.endswith(suffix)]
        assert len(names)==1,(suffix,names)
        return files[names[0]]
    def rows(suffix):return list(csv.DictReader(io.StringIO(lookup(suffix).decode())))
    runs=rows('/per_run.csv');summary=rows('/per_scenario.csv');gaps=rows('/gaps.csv')
    index={(r['scenario'],r['configuration'],r['seed']):r for r in runs}
    # Independent recheck from actual per-image predictions, never CAM scores.
    for run in runs:
        predictions=rows(f"/{run['scenario']}_{run['configuration']}_{run['seed']}.csv")
        pairs=[(int(p['label']),int(p['prediction'])) for p in predictions]
        tp=sum(a==b==1 for a,b in pairs);tn=sum(a==b==0 for a,b in pairs)
        fp=sum(a==0 and b==1 for a,b in pairs);fn=sum(a==1 and b==0 for a,b in pairs)
        assert [tp,fp,fn,tn]==[int(run[k]) for k in ('tp','fp','fn','tn')]
        assert abs((tp/(tp+fn)+tn/(tn+fp))/2-float(run['balanced_accuracy']))<1e-12
    for r in summary:
        values=[float(index[r['scenario'],r['configuration'],s][r['metric']]) for s in ('1103','2207','3301')]
        assert abs(statistics.mean(values)-float(r['mean']))<1e-12
        assert abs(statistics.stdev(values)-float(r['sd']))<1e-12
    for r in gaps:
        values=[float(index[r['left_scenario'],r['configuration'],s][r['metric']])-float(index[r['right_scenario'],r['configuration'],s][r['metric']]) for s in ('1103','2207','3301')]
        assert abs(statistics.mean(values)-float(r['mean']))<1e-12
        assert abs(statistics.stdev(values)-float(r['sd']))<1e-12
    table=re.sub(r'\s+',' ',pages[96]).split('Tabel 6.3 Balanced accuracy pada empat skenario pengujian',1)[1].split('Metrik pelengkap',1)[0]
    extracted=re.findall(r'(E[1-4]) (Baseline|Terpilih(?: \(alias\))?) ([\d,]+) ± ([\d,]+)',table)
    assert len(extracted)==8,extracted
    for scenario,config,mean,sd in extracted:
        r=next(r for r in summary if (r['scenario'],r['configuration'],r['metric'])==(scenario,'baseline' if config=='Baseline' else 'selected','balanced_accuracy'))
        assert mean==f"{100*float(r['mean']):.2f}".replace('.',',')
        assert sd==f"{100*float(r['sd']):.2f}".replace('.',',')
    qualitative=ROOT/'docs/project/assets/bab6/PRIVATE_evidence.json'
    q=json.loads(qualitative.read_text())
    counted=Counter(r['relevance'] for r in q['supplementary_cases'])
    assert counted=={'Relevan':2,'Sebagian relevan':10,'Tidak relevan':4}
    for name,digest in q['source_hashes'].items():
        p=archive if name==archive.name else ROOT/'qualitative_result'/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    search=[json.loads(lookup(f'/search/{source}/{c}/seed_8128/result.json')) for source in ('fkg_ub','iium') for c in ('C01','C02','C03','C04')]
    result=dict(pdf=dict(path=str(PDF),sha256=hashlib.sha256(PDF.read_bytes()).hexdigest(),pages=len(document),chapter_starts_pdf=starts),
        experiment_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        search=search,per_run=runs,per_scenario=summary,gaps=gaps,
        qualitative_counts=dict(counted),reviewer_count=1,
        checked=dict(frozen_evaluation_slots=24,ba_pdf_table_rows=8,summary_rows=len(summary),gap_rows=len(gaps),qualitative_source_hashes=True),
        conflicts=dict(existing_chapter7='Contains MoMLD/NIDS conclusions: exclude from thesis knowledge',
                      reviewer_pdf_pages=[47,105,110,111],reviewer_pdf='preklinik',reviewer_prior_user='koas',
                      neutral_default='satu penilai dari FKG'))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'evidence.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    (OUT/'pdf_bab1_6.txt').write_text('\n\n'.join(f'=== PDF {i+1}; cetak {i-11} ===\n{pages[i]}' for i in range(12,111)))
    for name,rs in [('per_run.csv',runs),('per_scenario.csv',summary),('gaps.csv',gaps)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    print(json.dumps({'pdf_pages':len(document),'chapter_starts':starts,'checks':result['checked'],
                      'existing_chapter7_wrong_topic':True,'reviewer_conflict':True,'output':str(OUT)},indent=2))


if __name__=='__main__':main()
