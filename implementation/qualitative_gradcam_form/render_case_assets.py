"""Optional server-side generation for the locked supplementary case list.

Requires actual frozen model checkpoints. Outputs are PRIVATE and NOT certified
anonymous/blinded. Never edits study records, model parameters or source images.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'implementation/src'))


def full_square_display(native, maps, padding_fill):
    """Keep the complete padded field; never crop or renormalize the CAM."""
    import torch
    from torchvision.transforms import functional as TF
    w,h=native.size
    edge=max(w,h)
    left,top=(edge-w)//2,(edge-h)//2
    padded=TF.pad(native,[left,top,edge-w-left,edge-h-top],fill=padding_fill)
    square=torch.nn.functional.interpolate(
        maps[:,None],size=(edge,edge),mode='bilinear',align_corners=False)[0,0]
    return TF.to_tensor(padded.convert('RGB')),square,(left,top,w,h)


def map_diagnostics(square, rectangle):
    """Descriptive values on normalized maps, not probabilities or diagnoses."""
    import torch
    left,top,w,h=rectangle
    content=square[top:top+h,left:left+w]
    padding=torch.ones_like(square,dtype=torch.bool)
    padding[top:top+h,left:left+w]=False
    peak=int(square.reshape(-1).argmax().item())
    y,x=divmod(peak,square.shape[1])
    total=float(square.sum().item())
    return dict(display_map_min=float(square.min().item()),
        display_map_max=float(square.max().item()),
        radiograph_region_max=float(content.max().item()),
        padding_region_max=float(square[padding].max().item()) if padding.any() else None,
        peak_xy=[x,y],peak_in_padding=bool(padding[y,x].item()),
        padding_normalized_map_sum_fraction=float(square[padding].sum().item())/total if total>0 else None,
        all_zero=bool(square.max().item()==0))


def main():
    global ROOT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root',type=Path,default=ROOT)
    ap.add_argument('--config',type=Path,default=None)
    ap.add_argument('--mapping',type=Path,default=Path(__file__).parent/'private_selection/researcher_mapping.csv')
    ap.add_argument('--output',type=Path,default=None)
    args=ap.parse_args()
    ROOT=args.repo_root.resolve()
    sys.path.insert(0,str(ROOT/'implementation/src'))
    args.config=args.config or ROOT/'implementation/configs/experiment_frozen.yaml'
    args.output=args.output or ROOT/'implementation/outputs/qualitative_gradcam_16_padding_v2'
    bundle=args.output.with_suffix('.zip')
    private_receipt=args.output.parent/(args.output.name+'_PRIVATE_generation_metadata.json')
    private_maps=args.output.parent/(args.output.name+'_PRIVATE_maps')
    env=dict(os.environ,PYTHONHASHSEED='1103',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if any(os.environ.get(k)!=env[k] for k in ('PYTHONHASHSEED','CUBLAS_WORKSPACE_CONFIG')):
        os.execve(sys.executable,[sys.executable,*sys.argv],env)
    if any(p.exists() for p in [args.output,bundle,private_receipt,private_maps]):
        raise ValueError('Output already exists; preserve prior generated assets and choose a new --output.')
    import torch
    from PIL import Image,ImageOps
    import numpy as np
    from opg.config import load_config
    from opg.study import ensure_study,result_path,verified_result
    from opg.inference import check_checkpoint_identity
    from opg.engine import load_checkpoint
    from opg.model import build_model,binary_logits,binary_probabilities
    from opg.gradcam import gradcam_maps,render_maps
    from opg.transforms import OPGTransform
    from opg.reproducibility import configure_run
    config=load_config(args.config,stage='experiment');study=ensure_study(config)
    configure_run(1103)
    with args.mapping.open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=16 or {r['case_id'] for r in rows}!={f'K{i:02d}' for i in range(1,17)}:
        raise ValueError('Expected locked K01–K16 mapping')
    # Resolve BOTH real checkpoints before generating any case. ImageNet base
    # weights alone are not a substitute for the trained research models.
    runs={source:verified_result(study,result_path(study,source,'selected',1103))
          for source in ('fkg_ub','iium')}
    args.output.mkdir(parents=True)
    private_maps.mkdir()
    metadata=[]
    # Probability/target checks occur BEFORE any heatmap of that case is viewed.
    for source in ('fkg_ub','iium'):
        run=runs[source]
        model=build_model(config,pretrained=False).to(config['runtime']['device']).eval()
        check_checkpoint_identity(config,run,load_checkpoint(study/run['checkpoint'],model))
        for r in rows:
            if r['model_source']!=source:continue
            if r['case_status']=='EMPTY_STRATUM':continue
            if r['checkpoint_sha256']!=run['checkpoint_sha256']:raise ValueError('Mapping checkpoint mismatch')
            path=(ROOT/r['original_source_path']).resolve()
            if not path.is_relative_to((ROOT/'dataset_filtered_final').resolve()):raise ValueError('Source path escapes dataset')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=r['original_sha256']:raise ValueError('Original hash mismatch')
            with Image.open(path) as raw:
                native=ImageOps.exif_transpose(raw).convert('L')
                tensor=OPGTransform(config,training=False)(native).unsqueeze(0).to(config['runtime']['device'])
            with torch.no_grad():probability=float(binary_probabilities(binary_logits(model,tensor)).item())
            predicted=int(probability>=.5)
            if predicted!=int(r['prediction']):
                raise ValueError(f"{r['case_id']}: single-image class differs from locked test CSV; STOP, do not resample or change target silently")
            target=torch.tensor([predicted],device=tensor.device,dtype=torch.float32)
            settings=config['gradcam']
            maps=gradcam_maps(model,tensor,target,settings['target_layer'],settings['normalization'])
            # Retain the ENTIRE square field, including the same padding as
            # inference. Bilinear display resizing only: no crop, no rescaling
            # of intensities to force warm colors, no change to model input.
            display_tensor,display_map,rectangle=full_square_display(
                native,maps,config['preprocessing']['padding']['fill_value'])
            heat,overlay,original=render_maps(display_tensor,display_map.cpu(),[0,0,0],[1,1,1],settings['overlay_alpha'],settings['colormap'])
            case=r['case_id']
            map_path=private_maps/f'{case}_normalized_model_input_map.npz'
            np.savez_compressed(map_path,normalized_model_input_map=maps[0].detach().cpu().numpy())
            original.save(args.output/f'{case}_radiograf.png')
            heat.save(args.output/f'{case}_heatmap.png')
            overlay.save(args.output/f'{case}_overlay.png')
            print(f'{case}: radiograf + heatmap + overlay disimpan.',flush=True)
            metadata.append(dict(case_id=case,target_class=predicted,overlay_target='predicted',
                checkpoint_sha256=run['checkpoint_sha256'],model_seed=1103,configuration='selected',
                target_layer=settings['target_layer'],normalization=settings['normalization'],
                colormap=settings['colormap'],alpha=settings['overlay_alpha'],
                csv_probability=float(r['evaluation_probability']),single_image_probability=probability,
                display_geometry='Full native-resolution EXIF-corrected grayscale square INCLUDING padding; bilinear projection of normalized model-input map; no cropping or renormalization',
                display_size=list(original.size),radiograph_rectangle_xywh=list(rectangle),
                model_input_size=list(tensor.shape[-2:]),
                normalized_model_input_map_max=float(maps.max().item()),
                normalized_model_input_map_file=str(map_path),
                normalized_model_input_map_sha256=hashlib.sha256(map_path.read_bytes()).hexdigest(),
                display_diagnostics=map_diagnostics(display_map,rectangle),
                anonymization_reviewed=False,blinding_reviewed=False,
                warning='Source image text/markers may remain. Not ready for Drive/Form until human review.'))
        del model
    if len(metadata)!=16:raise ValueError('Not all 16 cases generated. Do not present an incomplete set as complete.')
    private_receipt.write_text(json.dumps(metadata,indent=2)+'\n')
    (args.output/'README.txt').write_text(
        '16 kasus Grad-CAM: K01–K16, masing-masing radiograf, heatmap, dan overlay.\n'
        'Target: kelas prediksi model; seed 1103; konfigurasi selected.\n'
        'Seluruh bidang persegi dipertahankan TERMASUK padding pada ketiga gambar.\n'
        'Padding adalah area tambahan non-anatomis. Aktivasi di sana tetap ditampilkan.\n'
        'Tidak ada pemotongan atau normalisasi ulang untuk memaksakan warna merah.\n'
        'Belum tersertifikasi anonim/blind. Periksa teks/penanda pada piksel sebelum dibagikan.\n'
        'Metadata rahasia peneliti berada DI LUAR folder/ZIP gambar.\n')
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path in sorted(args.output.iterdir()):z.write(path,args.output.name+'/'+path.name)
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:raise ValueError('ZIP integrity failure')
    print(f'SELESAI: 16 radiograf + 16 heatmap + 16 overlay.\nFolder: {args.output}\nZIP: {bundle}\n'
          f'Metadata rahasia (jangan dibagikan ke penilai): {private_receipt}\n'
          'Anonimisasi/blinding masih PENDING; tidak ada upload Drive otomatis.')


if __name__=='__main__':main()
