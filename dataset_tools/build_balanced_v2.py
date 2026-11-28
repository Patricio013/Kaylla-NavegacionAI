from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageOps
from dataset_tools.audit_sources import WORKSPACE, COCO_MAPPING, normalized_box, sha256
from dataset_tools.build_subset import rank, split_for, difference_hash
from partial_training.policy import CLASSES_V2, policy_for

BASE=WORKSPACE/'NavegacionAI'
OLD=BASE/'datasets/navigation_candidate_v1'
OUT=BASE/'datasets/navigation_balanced_v2'
QUOTAS={0:250,1:150,4:120,5:60,7:450,8:400,9:350,10:350,11:400,12:400}


def clear_classes(row):
    scale=640/max(row['width'],row['height'])
    return {int(c) for c,x,y,w,h in row['boxes']
            if min(w*row['width'],h*row['height'])*scale >= (24 if c in {4,5} else 32)}


def coco_rows(split):
    print(f'Leyendo COCO original {split}',flush=True)
    directory=WORKSPACE/'visiondataset/COCO'
    data=json.loads((directory/f'annotations_trainval2017/annotations/instances_{split}2017.json').read_bytes())
    mapping={**COCO_MAPPING,'dog':'dog','potted plant':'potted-plant'}
    cats={r['id']:mapping.get(r['name']) for r in data['categories']}
    images={r['id']:r for r in data['images']}
    boxes=defaultdict(list)
    rejected=set()
    for ann in data['annotations']:
        target=cats[ann['category_id']]
        if target not in CLASSES_V2:
            continue
        image=images[ann['image_id']]
        geometry=normalized_box(ann['bbox'],image['width'],image['height'])
        if ann.get('iscrowd') or geometry is None:
            rejected.add(ann['image_id'])
        else:
            boxes[ann['image_id']].append([CLASSES_V2.index(target),*geometry])
    rows=[]
    for image_id,labels in boxes.items():
        if image_id in rejected:
            continue
        image=images[image_id]
        rows.append({'source':'COCO','original_split':split,'split':split_for('COCO',split,image['file_name']),
                     'image_id':str(image_id),'path':str(directory/f'{split}2017/{split}2017'/image['file_name']),
                     'width':image['width'],'height':image['height'],'boxes':labels})
    del data,images,boxes
    gc.collect()
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    original=[json.loads(s) for s in (OLD/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    prep=json.loads((OLD/'preparation.json').read_text(encoding='utf-8'))
    excluded=set(prep.get('visual_review',{}).get('excluded_training_images',[]))
    old_by_id={(r['source'],r['image_id']):r for r in original}
    reserved=[r for r in original if r['split']=='test']
    seen_sha={r['source_sha256'] for r in reserved}
    seen_visual={r['dhash'] for r in reserved}
    forbidden={(r['source'],r['image_id']) for r in reserved}
    forbidden.update((r['source'],r['image_id']) for r in original if r['output_image'] in excluded)
    own_hash={sha256(p) for p in (WORKSPACE/'visiondataset/cositas').glob('*') if p.is_file()}
    manifest=[]
    rejected=Counter()
    common=[]

    def export(row,existing=None):
        key=(row['source'],row['image_id'])
        if key in forbidden:
            return False
        digest=row.get('source_sha256') if existing else sha256(Path(row['path']))
        if digest in seen_sha or digest in own_hash:
            rejected['duplicate_sha_or_own_scene']+=1
            return False
        source=OLD/existing['output_image'] if existing else Path(row['path'])
        with Image.open(source) as im:
            im.load()
            image=im.convert('RGB')
        visual=row.get('dhash') if existing else f'{difference_hash(image):016x}'
        if visual in seen_visual:
            rejected['identical_dhash']+=1
            return False
        seen_sha.add(digest);seen_visual.add(visual);forbidden.add(key)
        split=row['split']
        stem=f'{row["source"].lower()}_{row["image_id"]}'
        relative=f'images/{split}/{stem}.jpg'
        destination=OUT/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        labels=OUT/f'labels/{split}/{stem}.txt'
        labels.parent.mkdir(parents=True,exist_ok=True)
        if existing:
            shutil.copyfile(source,destination)
        else:
            image.thumbnail((640,640),Image.Resampling.LANCZOS)
            image.save(destination,quality=92)
        unique=list(dict.fromkeys(tuple(b) for b in row['boxes']))
        labels.write_text(''.join(f'{int(b[0])} '+ ' '.join(f'{v:.8f}' for v in b[1:])+'\n' for b in unique),encoding='utf-8')
        row={**row,'boxes':[list(b) for b in unique],'output_image':relative,
             'source_sha256':digest,'dhash':visual,'export_size':list(image.size)}
        manifest.append(row)
        return True

    val_coco={r['image_id']:r for r in coco_rows('val')}
    for old in original:
        if old['split']!='val':
            continue
        row={**old,'boxes':list(old['boxes'])}
        extra=val_coco.get(row['image_id']) if row['source']=='COCO' else None
        if extra:
            row['boxes']+= [b for b in extra['boxes'] if b[0]>=11]
        if not export(row,old):
            raise ValueError('The common validation set must be preserved exactly.')
        common.append(str((OUT/row['output_image']).resolve()).replace('\\','/'))
    extra_counts=Counter()
    for row in sorted(val_coco.values(),key=lambda r:rank('extra-val:'+r['image_id'])):
        targets={b[0] for b in row['boxes']} & {11,12}
        if row['split']=='val' and any(extra_counts[c]<40 for c in targets) and export(row):
            extra_counts.update(targets)
    del val_coco
    for old in original:
        if old['split']=='train' and old['source']!='COCO' and old['output_image'] not in excluded:
            export(dict(old),old)
    counts=Counter()
    pool=coco_rows('train')
    for row in pool:
        row['_clear']=clear_classes(row)
    buckets={c:sorted([r for r in pool if c in r['_clear']],key=lambda r:rank(f'v2:{c}:'+r['image_id']),reverse=True)
             for c in QUOTAS}
    while buckets:
        c=min(buckets,key=lambda k:counts[k]/QUOTAS[k])
        if counts[c]>=QUOTAS[c] or not buckets[c]:
            del buckets[c];continue
        row=dict(buckets[c].pop())
        present=row.pop('_clear')
        old=old_by_id.get(('COCO',row['image_id']))
        if old and old['split']=='train':
            row['boxes']=old['boxes']+[b for b in row['boxes'] if b[0]>=11]
            row.update({k:old[k] for k in ('source_sha256','dhash')})
        if export(row,old if old and old['split']=='train' else None):
            counts.update(present)
            if sum(r['source']=='COCO' and r['split']=='train' for r in manifest)%200==0:
                print(f'Cuotas COCO: {dict(counts)}',flush=True)
    for row in manifest:
        row.pop('_clear',None)
    (OUT/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in manifest),encoding='utf-8')
    config=f'path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n'
    config+=''.join(f'  {i}: {name}\n' for i,name in enumerate(CLASSES_V2))
    (OUT/'data.yaml').write_text(config,encoding='utf-8')
    prior_order=(BASE/'datasets/partial_experiments/partial_full_v1/val.txt').read_text(encoding='utf-8').splitlines()
    common_by_stem={Path(p).stem:p for p in common}
    assert set(common_by_stem)=={Path(p).stem for p in prior_order}
    common=[common_by_stem[Path(p).stem] for p in prior_order]
    (OUT/'common_val.txt').write_text('\n'.join(common)+'\n',encoding='utf-8')
    (OUT/'common.yaml').write_text(config.replace('val: images/val','val: common_val.txt'),encoding='utf-8')
    report={'classes':CLASSES_V2,'ready_for_partial_training':True,'fully_annotated_dataset':False,
            'policy':policy_for(CLASSES_V2)[0],'test_used':False,'own_scenes_used_for_training':False,
            'images':dict(Counter(f'{r["source"]}/{r["split"]}' for r in manifest)),
            'common_validation_images':len(common),'extra_validation_new_class_presence':dict(extra_counts),
            'coco_clear_image_quotas':QUOTAS,'coco_achieved_clear_images':dict(counts),
            'selection':'COCO object min side >=32px at 640; signs/lights >=24px; all labels retained. Existing corrected outdoor train retained.',
            'reserved_test_images_not_opened':len(reserved),'rejected':dict(rejected),
            'original_manifest_sha256':sha256(OLD/'manifest.jsonl'),
            'limitations':['Source coverage is partial; not exhaustive annotation.',
                          'Common validation is comparable only on the original 11 classes.',
                          'Larger furniture is a context proxy, not an indoor scene annotation.',
                          'Identical dHash/SHA removal is not exhaustive scene deduplication.']}
    (OUT/'preparation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    for row in manifest:
        with Image.open(OUT/row['output_image']) as im:
            im.load()
        label=OUT/'labels'/row['split']/(Path(row['output_image']).stem+'.txt')
        actual=[[float(v) for v in line.split()] for line in label.read_text().splitlines()]
        assert len(actual)==len(row['boxes']) and actual
        for box in actual:
            assert len(box)==5 and int(box[0])==box[0] and 0<=box[0]<13
            assert all(0<=v<=1 for v in box[1:]) and min(box[3:])>0
    (OUT/'verification.json').write_text(json.dumps({'complete':True,'verified_images':len(manifest),'common_val':len(common),'test_used':False},indent=2),encoding='utf-8')
    canvas=Image.new('RGB',(960,4*260),'white')
    for index,c in enumerate([0,1,2,3,4,5,6,7,8,9,11,12]):
        row=next(r for r in sorted(manifest,key=lambda r:rank(r['image_id'])) if r['split']=='train' and c in clear_classes(r))
        with Image.open(OUT/row['output_image']) as original_image:
            image=original_image.copy()
        draw=ImageDraw.Draw(image);w,h=image.size
        for cls,x,y,bw,bh in row['boxes']:
            if cls==c:
                draw.rectangle(((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h),outline='red',width=3)
        x,y=index%3*320,index//3*260
        canvas.paste(ImageOps.pad(image,(320,230),color='white'),(x,y+25))
        ImageDraw.Draw(canvas).text((x+5,y+5),CLASSES_V2[c],fill='black')
    canvas.save(OUT/'selection_review.jpg')
    (OUT/'RESULTADOS.md').write_text('# Dataset de navegación v2\n\n'+
        'Selección reproducible de objetos más grandes de COCO, con perros y plantas en maceta. '+
        'Se conservan las correcciones previas de Mapillary y BDD100K, las 600 imágenes de validación común y el test reservado.\n\n'+
        'No se usaron las escenas propias para entrenar. Las cuotas, cantidades y limitaciones constan en preparation.json. '+
        'verification.json confirma la lectura y geometría de todas las imágenes y etiquetas exportadas. '+
        'Esta verificación no equivale a una anotación manual exhaustiva.\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
