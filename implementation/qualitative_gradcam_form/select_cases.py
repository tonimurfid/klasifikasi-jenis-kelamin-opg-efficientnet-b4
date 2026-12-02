"""Supplementary case selection from locked test predictions, never from heatmaps."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[2]
SELECTION_SEED=20261116
ORDER_SEED=20261117
MODEL_SEED=1103
SCENARIOS={'E1':('fkg_ub','fkg_ub'),'E2':('fkg_ub','iium'),
           'E3':('iium','iium'),'E4':('iium','fkg_ub')}
PUBLIC_FIELDS=['case_id','original_drive_file_id','overlay_drive_file_id',
               'anonymization_reviewed','blinding_reviewed','overlay_target','overlay_verified']


def select_from_predictions(predictions,groups,seed=SELECTION_SEED):
    """Randomized matching maximizes distinct recorded groups; no heatmap input."""
    strata=[(sc,label,correct) for sc in SCENARIOS for label,correct in
            [(1,True),(0,True),(1,False),(0,False)]]
    candidates={};group_orders={};rngs={}
    for key in strata:
        sc,label,correct=key
        local_seed=int.from_bytes(hashlib.sha256(f'{seed}|{sc}|{label}|{correct}'.encode()).digest()[:8],'big')
        rng=random.Random(local_seed);rngs[key]=rng
        pool=[dict(r) for r in predictions[sc] if int(r['label'])==label and
              (int(r['prediction'])==label)==correct]
        pool.sort(key=lambda r:r['sample_id']);rng.shuffle(pool)
        if any(r['sample_id'] not in groups for r in pool):raise ValueError('Missing group identity')
        candidates[key]=pool
        group_orders[key]=list(dict.fromkeys(groups[r['sample_id']] for r in pool))
    owner={}
    def match(key,seen):
        for group in group_orders[key]:
            if group in seen:continue
            seen.add(group)
            if group not in owner or match(owner[group],seen):
                owner[group]=key;return True
        return False
    for key in sorted(strata,key=lambda k:(len(group_orders[k]),strata.index(k))):match(key,set())
    assigned={k:g for g,k in owner.items()};chosen={};used_images=set()
    for key in strata:
        if key in assigned:
            pool=[r for r in candidates[key] if groups[r['sample_id']]==assigned[key]]
            chosen[key]=rngs[key].choice(pool);used_images.add(chosen[key]['sample_id'])
    # If a full unique-group matching is impossible, retain the stratum and
    # report the reuse. Never replace an empty stratum with another outcome.
    for key in strata:
        if key in chosen:continue
        pool=candidates[key]
        if not pool:chosen[key]=None;continue
        fresh=[r for r in pool if r['sample_id'] not in used_images]
        chosen[key]=rngs[key].choice(fresh or pool);used_images.add(chosen[key]['sample_id'])
    return [(key,chosen[key],len(candidates[key])) for key in strata]


def write_csv(path,rows,fields=None):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,default=ROOT/'hasil_eksperimen_analisis.tar.gz')
    ap.add_argument('--output',type=Path,default=Path(__file__).parent/'private_selection')
    args=ap.parse_args(argv)
    if args.output.exists():raise ValueError('Output exists. Preserve locked selection; use a new version directory.')
    spec=importlib.util.spec_from_file_location('archive_audit',ROOT/'scripts/analyze_experiment_archive.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    files,archive_sha=mod.read_archive(args.archive);audit=mod.audit_members(files,repo_root=ROOT)
    with (ROOT/'docs/project/assets/adult_split_20260929/split_manifest.csv').open() as f:
        split={r['sample_id']:r for r in csv.DictReader(f)}
    with (ROOT/'dataset_filtered_final/freeze_manifest.csv').open() as f:
        inclusion={r['sample_id']:r for r in csv.DictReader(f)}
    study='implementation/outputs/study_beedb70b573b5a24'
    evaluation=next(n for n in files if '/evaluation/' in n and n.endswith('/results.json'))
    base=evaluation.rsplit('/',1)[0];predictions={}
    for sc in SCENARIOS:
        predictions[sc]=list(csv.DictReader(io.StringIO(files[f'{base}/{sc}_selected_{MODEL_SEED}.csv'].decode())))
        for r in predictions[sc]:
            s=split[r['sample_id']]
            if s['split']!='test' or s['source']!=SCENARIOS[sc][1]:raise ValueError('Not fixed source test')
            if int(r['prediction'])!=int(float(r['probability'])>=.5):raise ValueError('Threshold mismatch')
    groups={sid:r['split_group_id'] for sid,r in split.items()}
    selection=select_from_predictions(predictions,groups)
    researcher=[];public=[]
    for number,(key,row,count) in enumerate(selection,1):
        sc,label,correct=key;case=f'K{number:02d}';sid=row['sample_id'] if row else ''
        run=json.loads(files[f'{study}/final/{SCENARIOS[sc][0]}/selected/seed_{MODEL_SEED}/result.json'])
        researcher.append(dict(case_id=case,scenario=sc,model_source=SCENARIOS[sc][0],test_source=SCENARIOS[sc][1],
            actual_label=label,prediction=int(row['prediction']) if row else '',correct=correct,
            sample_id=sid,split_group_id=groups[sid] if row else '',candidate_count=count,
            evaluation_probability=row['probability'] if row else '',configuration='selected',model_seed=MODEL_SEED,
            checkpoint_sha256=run['checkpoint_sha256'],checkpoint_relative_path=run['checkpoint'],
            original_source_path=str(Path('dataset_filtered_final')/inclusion[sid]['source']/inclusion[sid]['file_name']) if row else '',
            original_sha256=inclusion[sid]['sha256'] if row else '',case_status='SELECTED_IMAGES_PENDING' if row else 'EMPTY_STRATUM',
            original_drive_file_id='',overlay_drive_file_id='',overlay_target='predicted',
            anonymization_reviewed='false',blinding_reviewed='false',overlay_verified='false'))
        public.append({k:researcher[-1][k] for k in PUBLIC_FIELDS})
    by_image={};by_group={}
    for r in researcher:
        if r['sample_id']:by_image.setdefault(r['sample_id'],[]).append(r['case_id']);by_group.setdefault(r['split_group_id'],[]).append(r['case_id'])
    pdf=ROOT/'Skripsi_FatoniMurfidSyaafii_Bab_I_V_Revisi_20261103.pdf'
    receipt=dict(selection_seed=SELECTION_SEED,order_seed=ORDER_SEED,checkpoint_rule='selected per source from source validation; first frozen final seed 1103; no test/heatmap ranking',
        configuration_sha256=audit['configuration_sha256'],archive_sha256=archive_sha,
        latest_thesis=pdf.name,latest_thesis_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        target_slots=16,selected_slots=sum(bool(r['sample_id']) for r in researcher),
        empty_strata=[r['case_id'] for r in researcher if not r['sample_id']],
        repeated_images={k:v for k,v in by_image.items() if len(v)>1},
        repeated_recorded_groups={k:v for k,v in by_group.items() if len(v)>1},
        patient_identity_limit='Recorded conservative groups, not verified patient IDs; uniqueness of patients cannot be guaranteed.',
        randomization='Per-stratum SHA-derived RNG; shuffled candidate order; maximum bipartite matching prioritizes distinct recorded groups; random within chosen group. This is constrained random selection, not unconditional equal probability over all radiographs.',
        missing_inputs=['Checkpoint binaries for predicted-class Grad-CAM generation','16 image pairs reviewed for de-identification and source blinding','Google Drive file IDs','FKG/dospem approval of supplementary protocol and anatomy options'],
        methodology_change='Supplementary post-test qualitative review: 16 strata, predicted-class target; does not replace frozen 8-image ground-truth-target analysis.',
        form_created=False)
    args.output.mkdir(parents=True)
    write_csv(args.output/'researcher_mapping.csv',researcher)
    write_csv(args.output/'manifest_cases.csv',public,PUBLIC_FIELDS)
    (args.output/'selection_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
