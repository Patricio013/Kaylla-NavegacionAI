import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from ultralytics import YOLO
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou

from dataset_tools.audit_sources import sha256
from partial_training.adapter import PartialDetectionValidator, filter_labels
from partial_training.policy import CLASSES, POLICY, source_for, policy_for

BASE=Path(__file__).resolve().parent
THRESHOLDS=(.25,.45)


def matches_at_half_iou(iou,gt_classes,pred_classes):
    compatible=np.asarray(iou)* (np.asarray(gt_classes)[:,None]==np.asarray(pred_classes)[None,:])
    pairs=np.array(np.nonzero(compatible>=.5)).T
    if len(pairs)>1:
        pairs=pairs[compatible[pairs[:,0],pairs[:,1]].argsort()[::-1]]
        pairs=pairs[np.unique(pairs[:,1],return_index=True)[1]]
        pairs=pairs[np.unique(pairs[:,0],return_index=True)[1]]
    return pairs.reshape(-1,2).astype(int)


def size_bucket(width,height):
    minimum=min(width,height)
    return 'under_3px' if minimum<3 else '3_to_16px' if minimum<16 else 'at_least_16px'


def ratios(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0
    r=tp/(tp+fn) if tp+fn else 0
    return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'tp':tp,'fp':fp,'fn':fn}


class DiagnosticValidator(PartialDetectionValidator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fixed=defaultdict(Counter)
        self.sizes=defaultdict(Counter)
        self.examples=[]

    def update_metrics(self,preds,batch):
        super().update_metrics(preds,batch)
        covered=filter_labels(batch,self.class_names,self.metric_class_ids)
        for index,pred in enumerate(preds):
            pbatch=self._prepare_batch(index,covered)
            source=source_for(pbatch['im_file'])
            gt_cls=pbatch['cls'].cpu().numpy().astype(int)
            gt_boxes=pbatch['bboxes']
            for threshold in THRESHOLDS:
                selected=pred['conf']>=threshold
                prediction={k:v[selected] for k,v in pred.items()}
                pred_cls=prediction['cls'].cpu().numpy().astype(int)
                ious=box_iou(gt_boxes,prediction['bboxes']).cpu().numpy()
                pairs=matches_at_half_iou(ious,gt_cls,pred_cls)
                official=self._process_batch(prediction,pbatch)['tp'][:,0]
                assert set(np.flatnonzero(official))==set(pairs[:,1])
                matched_gt=set(pairs[:,0])
                for c in range(len(CLASSES)):
                    tp=int(sum(gt_cls[g]==c for g in pairs[:,0]))
                    gt_count=int(sum(gt_cls==c))
                    pred_count=int(sum(pred_cls==c))
                    for domain in ['all',source]:
                        self.fixed[(threshold,domain,c)].update(tp=tp,fp=pred_count-tp,fn=gt_count-tp)
                dims=(gt_boxes[:,2:]-gt_boxes[:,:2]).cpu().numpy()
                for g,(w,h) in enumerate(dims):
                    bucket=size_bucket(w,h)
                    self.sizes[(threshold,bucket)].update(targets=1,matched=int(g in matched_gt))
                if threshold==.45:
                    native_gt=ops.scale_boxes(pbatch['imgsz'],gt_boxes.clone(),pbatch['ori_shape'],ratio_pad=pbatch['ratio_pad'])
                    native_pred=self.scale_preds(prediction,pbatch)
                    big=[g for g,(w,h) in enumerate(dims) if min(w,h)>=16]
                    self.examples.append({'image':pbatch['im_file'],'source':source,
                        'gt_classes':gt_cls.tolist(),'gt_boxes':native_gt.cpu().tolist(),
                        'pred_classes':pred_cls.tolist(),'pred_boxes':native_pred['bboxes'].cpu().tolist(),
                        'pred_conf':prediction['conf'].cpu().tolist(),'matched_gt':sorted(int(g) for g in matched_gt),
                        'missed_large':sum(g not in matched_gt for g in big),
                        'matched_large':sum(g in matched_gt for g in big),
                        'false_positives':len(pred_cls)-len(pairs),
                        'missed_total':len(gt_cls)-len(pairs)})


def native(value):
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,np.ndarray): return value.tolist()
    raise TypeError(type(value).__name__)


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_examples(output,examples):
    chosen=[]
    for source in ['COCO','Mapillary','BDD100K']:
        pool=[r for r in examples if r['source']==source]
        failures=sorted(pool,key=lambda r:(-r['missed_large'],-r['missed_total'],r['image']))[:2]
        success=sorted(pool,key=lambda r:(-r['matched_large'],r['missed_large'],r['image']))[:1]
        for kind,row in [('failure',r) for r in failures]+[('detections',r) for r in success]:
            chosen.append(dict(row,kind=kind))
    for page,start in enumerate(range(0,len(chosen),3),1):
        canvas=Image.new('RGB',(1280,1080),'white')
        for index,row in enumerate(chosen[start:start+3]):
            with Image.open(row['image']) as original:
                for side in [0,1]:
                    image=original.convert('RGB')
                    draw=ImageDraw.Draw(image)
                    boxes=row['gt_boxes'] if side==0 else row['pred_boxes']
                    classes=row['gt_classes'] if side==0 else row['pred_classes']
                    for j,(box,c) in enumerate(zip(boxes,classes)):
                        color=('lime' if j in row['matched_gt'] else 'red') if side==0 else 'blue'
                        draw.rectangle(box,outline=color,width=2)
                        if min(box[2]-box[0],box[3]-box[1])>=12:
                            draw.text((max(0,box[0]),max(0,box[1])),CLASSES[c],fill=color,stroke_width=1,stroke_fill='white')
                    canvas.paste(ImageOps.pad(image,(640,320),color='white'),(side*640,index*360+38))
                    label='Referencias: verde detectado, rojo omitido' if side==0 else 'Predicciones: confianza >= 0.45'
                    ImageDraw.Draw(canvas).text((side*640+4,index*360+4),label,fill='black')
                    ImageDraw.Draw(canvas).text((side*640+4,index*360+20),Path(row['image']).name[:80],fill='black')
        canvas.save(output/f'validation_examples_{page}.jpg',quality=94)
    return chosen


def main():
    global CLASSES
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=BASE/'runs/partial/partial_full_v1/weights/best.pt')
    parser.add_argument('--data',type=Path,default=BASE/'datasets/partial_experiments/partial_full_v1/data.yaml')
    parser.add_argument('--output',type=Path,default=BASE/'reports/partial_model_analysis_v1')
    parser.add_argument('--batch',type=int,default=4,help='Match final training validation batch size.')
    parser.add_argument('--common-classes',action='store_true',help='Compare only original 11 classes; use common.yaml.')
    args=parser.parse_args()
    taxonomy_model=YOLO(str(args.weights.resolve()))
    CLASSES=[taxonomy_model.names[i] for i in range(len(taxonomy_model.names))]
    policy,_=policy_for(CLASSES)
    del taxonomy_model
    args.output.mkdir(parents=True,exist_ok=False)
    validator=DiagnosticValidator(save_dir=args.output/'validation',metric_class_ids=list(range(11)) if args.common_classes else None,args={
        'model':str(args.weights.resolve()),'data':str(args.data.resolve()),'device':'cpu',
        'imgsz':640,'batch':args.batch,'rect':True,'workers':0,'plots':False,'verbose':True,'split':'val',
        'mosaic':0,'mixup':0,'cutmix':0,'copy_paste':0,'conf':.001,'iou':.7,'max_det':300})
    torch.set_num_threads(4)
    aggregate=validator(model=str(args.weights.resolve()))
    per_class=validator.metrics.summary(decimals=6)
    fixed=[]
    for (threshold,source,c),counts in sorted(validator.fixed.items()):
        fixed.append({'confidence':threshold,'source':source,'class':CLASSES[c],**ratios(counts['tp'],counts['fp'],counts['fn'])})
    sizes=[]
    for (threshold,bucket),counts in sorted(validator.sizes.items()):
        sizes.append({'confidence':threshold,'size':bucket,**dict(counts),
                      'recall':counts['matched']/counts['targets'] if counts['targets'] else 0})
    gallery=render_examples(args.output,validator.examples)
    write_csv(args.output/'per_class.csv',per_class)
    write_csv(args.output/'fixed_thresholds.csv',fixed)
    write_csv(args.output/'size_recall.csv',sizes)
    (args.output/'per_image.json').write_text(json.dumps(validator.examples,indent=2),encoding='utf-8')
    model=YOLO(str(args.weights.resolve()))
    unmasked=[]
    for image in dict.fromkeys(row['image'] for row in gallery):
        result=model.predict(image,imgsz=640,conf=.45,verbose=False,device='cpu')[0]
        unmasked.append({'image':image,'classes':result.boxes.cls.cpu().int().tolist(),
                         'confidence':result.boxes.conf.cpu().tolist(),'boxes':result.boxes.xyxy.cpu().tolist(),
                         'note':'Source-unmasked inference; unsupported source classes cannot be judged as false positives from these annotations.'})
    report={'weights':str(args.weights.resolve()),'weights_sha256':sha256(args.weights),
            'test_used':False,'own_scene_test_completed':False,'app_model_changed':False,
            'validation_images':validator.seen,'policy':policy,'aggregate':aggregate,
            'common_classes_only':args.common_classes,
            'batch':args.batch,'imgsz':640,'rect':True,
            'per_class':per_class,'fixed_thresholds':fixed,'size_recall':sizes,
            'gallery':[{'image':r['image'],'kind':r['kind']} for r in gallery],
            'ordinary_inference_probe':unmasked,
            'scope':'Dataset validation with source annotation coverage. Not own-camera validation or a depth/distance test.'}
    (args.output/'analysis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,default=native),encoding='utf-8')
    print(json.dumps({'validation_images':validator.seen,'per_class':per_class,'size_recall':sizes,
                      'aggregate':aggregate},indent=2,default=native),flush=True)


if __name__=='__main__': main()
