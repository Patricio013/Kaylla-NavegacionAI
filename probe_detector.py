import argparse
import json
import math
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from dataset_tools.audit_sources import sha256
from partial_training.policy import CLASSES, policy_for

BASE=Path(__file__).resolve().parent
IMAGES={'.jpg','.jpeg','.png','.bmp','.webp'}
VIDEOS={'.mp4','.mov','.avi','.mkv','.webm'}


def frame_schedule(frame_count,fps,interval,limit):
    if frame_count<=0 or not math.isfinite(fps) or fps<=0 or interval<=0 or limit<=0:
        raise ValueError('Video metadata or sampling limits are invalid.')
    count=min(limit,max(1,int((frame_count-1)/fps/interval)+1))
    if count==1: return [0]
    return sorted({round(i*(frame_count-1)/(count-1)) for i in range(count)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Own image, video or directory (not a dataset split).')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=BASE/'runs/partial/partial_full_v1/weights/best.pt')
    parser.add_argument('--confidence',type=float,default=.45)
    parser.add_argument('--max-files',type=int,default=30)
    parser.add_argument('--frames-per-video',type=int,default=20)
    parser.add_argument('--interval-seconds',type=float,default=2)
    args=parser.parse_args()
    source=args.source.resolve()
    if not source.exists(): parser.error('Source does not exist.')
    if not 0<args.confidence<1 or min(args.max_files,args.frames_per_video,args.interval_seconds)<=0:
        parser.error('Confidence must be between 0 and 1; sampling limits must be positive.')
    forbidden=[BASE/'datasets',BASE/'dataset',*(BASE.parent/'visiondataset'/name for name in ['COCO','Mapillary','BDD100K','BD100K'])]
    if any(source.is_relative_to(path.resolve()) for path in forbidden):
        parser.error('This tool is for own scenes; dataset evaluation has a separate source-aware runner.')
    files=sorted(p for p in source.rglob('*') if p.suffix.lower() in IMAGES|VIDEOS) if source.is_dir() else [source]
    files=files[:args.max_files]
    if not files: parser.error('No supported photos or videos found.')
    if args.output.resolve().is_relative_to(source) and source.is_dir():
        parser.error('Output must be outside the source directory.')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    model=YOLO(str(args.weights.resolve()))
    classes=[model.names[i] for i in range(len(model.names))]
    policy_for(classes)
    results=[]
    input_files=[]
    def inspect(frame,path,index,time_s=None,frame_index=None):
        prediction=model.predict(frame,imgsz=640,conf=args.confidence,verbose=False,device='cpu')[0]
        name=f'{index:04d}_{path.stem}.jpg'
        if not cv2.imwrite(str(args.output/name),prediction.plot()):
            raise OSError(f'Could not save annotated sample: {name}')
        results.append({'source':str(path),'sample_time_seconds':time_s,'frame_index':frame_index,'output':name,
                        'detections':[{'class_id':int(c),'class':classes[int(c)],'confidence':float(conf),'xyxy':box}
                                      for c,conf,box in zip(prediction.boxes.cls.cpu().tolist(),prediction.boxes.conf.cpu().tolist(),prediction.boxes.xyxy.cpu().tolist())],
                        'inference_ms':prediction.speed.get('inference')})
    for path in files:
        if any(path.resolve().is_relative_to(p.resolve()) for p in forbidden):
            raise ValueError('Dataset media cannot be passed off as own-scene testing.')
        input_files.append({'path':str(path.resolve()),'sha256':sha256(path)})
        if path.suffix.lower() in IMAGES:
            frame=cv2.imread(str(path))
            if frame is None: raise ValueError(f'Cannot decode {path}')
            inspect(frame,path,len(results))
        elif path.suffix.lower() in VIDEOS:
            video=cv2.VideoCapture(str(path))
            if not video.isOpened(): raise ValueError(f'Cannot open {path}')
            try:
                fps=video.get(cv2.CAP_PROP_FPS)
                total=int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                previous=-1
                for frame_index in frame_schedule(total,fps,args.interval_seconds,args.frames_per_video):
                    video.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
                    ok,frame=video.read()
                    if not ok: break
                    actual=int(round(video.get(cv2.CAP_PROP_POS_FRAMES)))-1
                    if actual<=previous or actual>=total:
                        raise ValueError(f'Video seek returned a repeated/out-of-range frame: {path}')
                    previous=actual
                    inspect(frame,path,len(results),actual/fps,actual)
            finally:
                video.release()
        else:
            raise ValueError(f'Unsupported media: {path}')
    if not results:
        raise ValueError('No decodable frames were sampled; own-scene testing was not completed.')
    report={'scope':'Qualitative own-scene detection, no source class filtering or ground truth metrics.',
            'weights_sha256':sha256(args.weights),'confidence':args.confidence,'imgsz':640,
            'test_dataset_used':False,'distance_tested':False,'app_modified':False,
            'video_sampling':'Unique in-range frame indices spanning each clip; times estimated from reported average FPS, not exact variable-frame-rate timestamps.',
            'sampled_files':len(files),'sampled_frames':len(results),'input_files':input_files,'results':results}
    (args.output/'predictions.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'{len(results)} muestras procesadas. Resultados: {args.output.resolve()}')


if __name__=='__main__': main()
