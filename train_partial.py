import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

import torch
from ultralytics import YOLO

from dataset_tools.audit_sources import sha256
from dataset_tools.build_subset import balanced_order
from partial_training.adapter import PartialDetectionTrainer
from partial_training.policy import CLASSES, NEGATIVE_CLASSES, POLICY, source_for, policy_for

BASE=Path(__file__).resolve().parent
DEFAULT_ROOT=BASE/'datasets/navigation_candidate_v1'


def prepare(root,output,pilot):
    output.mkdir(parents=True,exist_ok=False)
    manifest=root/'manifest.jsonl'
    rows=[json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
    prep=json.loads((root/'preparation.json').read_text(encoding='utf-8'))
    classes=prep['classes']
    policy,coverage=policy_for(classes)
    excluded=set(prep.get('visual_review',{}).get('excluded_training_images',[]))
    available=[r for r in rows if r['split'] in {'train','val'} and r['output_image'] not in excluded]
    train_paths=set((root/r['output_image']).resolve() for r in available if r['split']=='train')
    val_paths=set((root/r['output_image']).resolve() for r in available if r['split']=='val')
    if train_paths & val_paths:
        raise ValueError('Training/validation overlap.')
    selected=[]
    for split in ['train','val']:
        for source in coverage:
            pool=[r for r in available if r['split']==split and r['source']==source]
            limit=(32 if split=='train' else 8) if pilot else len(pool)
            if len(pool)<limit or not pool:
                raise ValueError(f'Insufficient {source}/{split} examples')
            chosen=[]
            for row in balanced_order(pool):
                if len(chosen)==limit:
                    break
                path=root/row['output_image']
                label=root/'labels'/split/(path.stem+'.txt')
                if source_for(path)!=source or not path.is_file() or not label.is_file():
                    raise ValueError(f'Invalid candidate: {path}')
                chosen.append(row)
            selected.extend(chosen)
        paths=[(root/r['output_image']).resolve().as_posix() for r in selected if r['split']==split]
        (output/f'{split}.txt').write_text('\n'.join(paths)+'\n',encoding='utf-8')
    config=f'path: {output.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n'
    config+=''.join(f'  {i}: {name}\n' for i,name in enumerate(classes))
    (output/'data.yaml').write_text(config,encoding='utf-8')
    fingerprint=hashlib.sha256()
    for index,row in enumerate(selected):
        image=root/row['output_image']
        label=root/'labels'/row['split']/(image.stem+'.txt')
        fingerprint.update(row['output_image'].encode()+b'\0'+bytes.fromhex(sha256(image))+bytes.fromhex(sha256(label)))
        if index and index%500==0:
            print(f'Preparación: {index}/{len(selected)} imágenes y etiquetas verificadas.',flush=True)
    report={'mode':'pilot' if pilot else 'full','ready_for_partial_training':True,
            'fully_annotated_dataset':False,'test_used':False,'policy':policy,
            'counts':dict(Counter(f'{r["source"]}/{r["split"]}' for r in selected)),
            'manifest_sha256':sha256(manifest),'selected_content_sha256':fingerprint.hexdigest(),
            'root':str(root),'samples':[r['output_image'] for r in selected]}
    (output/'preparation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--name',default='partial_pilot_v1')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--pilot',action='store_true',help='Train one epoch on 96 images and validate on 24; not a quality benchmark.')
    modes.add_argument('--train',action='store_true',help='Train full source-aware subset; no deployment.')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--imgsz',type=int,help='Defaults: pilot 320; full training 640.')
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if not args.name or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.name):
        parser.error('Name must contain only ASCII letters, digits, hyphens and underscores.')
    imgsz=args.imgsz if args.imgsz is not None else (320 if args.pilot else 640)
    if min(args.epochs,imgsz,args.batch,args.threads)<=0:
        parser.error('Training sizes, epochs and threads must be positive.')
    torch.set_num_threads(args.threads)
    data_dir=BASE/'datasets/partial_experiments'/args.name
    report=prepare(args.root.resolve(),data_dir,pilot=args.pilot)
    print(json.dumps({k:v for k,v in report.items() if k not in {'samples','policy'}},ensure_ascii=False),flush=True)
    if not (args.pilot or args.train):
        print('Preparación terminada. No se entrenó; usar --pilot o --train explícitamente.',flush=True)
        return
    weights=BASE/'yolov8n.pt'
    if not weights.is_file():
        raise FileNotFoundError('Local transfer-learning weights missing; no automatic download.')
    epochs=1 if args.pilot else args.epochs
    start=time.monotonic()
    training_dir=BASE/'runs/partial'/args.name
    if training_dir.exists():
        raise FileExistsError('Refusing to overwrite an existing training run.')
    status={'phase':'training','mode':report['mode'],'initial_weights_sha256':sha256(weights),
            'transfer_learning':True,'test_used':False,'active_app_model_modified':False,
            'epochs':epochs,'imgsz':imgsz,'batch':args.batch,'threads':args.threads,
            'policy_version':report['policy']['version'],'pid':os.getpid(),
            'started_at_utc':datetime.now(timezone.utc).isoformat()}
    status_path=data_dir/'job_status.json'
    status_path.write_text(json.dumps(status,indent=2),encoding='utf-8')
    try:
        model=YOLO(str(weights))
        model.add_callback('on_pretrain_routine_start',lambda trainer: torch.set_num_threads(args.threads))
        def progress(trainer):
            if sha256(args.root.resolve()/'manifest.jsonl') != report['manifest_sha256']:
                raise RuntimeError('Candidate annotations changed during training; stopping to preserve experiment integrity.')
            status.update({'completed_epochs':trainer.epoch+1,
                           'elapsed_seconds':round(time.monotonic()-start,2),
                           'updated_at_utc':datetime.now(timezone.utc).isoformat(),
                           'metrics':{k:float(v) for k,v in trainer.metrics.items()}})
            temporary=status_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
            temporary.replace(status_path)
        model.add_callback('on_fit_epoch_end',progress)
        result=model.train(trainer=PartialDetectionTrainer,data=str(data_dir/'data.yaml'),
                           epochs=epochs,imgsz=imgsz,batch=args.batch,device='cpu',workers=0,
                           project=str(BASE/'runs/partial'),name=args.name,exist_ok=False,
                           mosaic=0,mixup=0,cutmix=0,copy_paste=0,close_mosaic=0,
                           amp=False,cache=False,compile=False,plots=False,seed=42,deterministic=True,
                           optimizer='AdamW',lr0=.001,patience=10,nbs=args.batch,
                           val=True,split='val',save=True,save_period=-1,verbose=False)
        status.update({'phase':'complete','elapsed_seconds':round(time.monotonic()-start,2),
                       'run_directory':str(model.trainer.save_dir),
                       'metrics':{k:float(v) for k,v in result.results_dict.items()},
                       'interpretation':('Pilot verifies execution only; not a quality benchmark.' if args.pilot else
                                         'Full training completed. Metrics are limited to source-covered categories; no automatic app deployment.')})
    except BaseException as error:
        status.update({'phase':'failed','elapsed_seconds':round(time.monotonic()-start,2),'error':repr(error)})
        raise
    finally:
        status_path.write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(status,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
