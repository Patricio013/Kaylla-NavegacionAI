"""Small adapter around the installed YOLOv8 loss, without copying the upstream loss."""
from copy import copy, deepcopy
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
import ultralytics
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

from .policy import CLASSES, CLASSES_V2, NEGATIVE_CLASSES, POLICY, ULTRALYTICS_VERSION, source_for, validate_training_args, policy_for


def check_version():
    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise RuntimeError(f'Adapter tested on ultralytics {ULTRALYTICS_VERSION}; found {ultralytics.__version__}.')


def coverage_mask(filenames, device, classes=CLASSES):
    _,coverage=policy_for(classes)
    mask=torch.zeros((len(filenames),len(classes)),dtype=torch.bool,device=device)
    for i,name in enumerate(filenames):
        mask[i,list(coverage[source_for(name)])]=True
    return mask


class CoveredBCE(nn.Module):
    def __init__(self,classes=CLASSES):
        super().__init__()
        self.filenames=None
        self.classes=list(classes)
        policy_for(self.classes)

    def forward(self, logits, targets):
        if self.filenames is None or logits.ndim!=3 or logits.shape!=targets.shape:
            raise ValueError('Classification needs an explicit source for each image and B x anchors x classes tensors.')
        if logits.shape[0]!=len(self.filenames) or logits.shape[-1]!=len(self.classes):
            raise ValueError('Source batch or class taxonomy mismatch.')
        mask=coverage_mask(self.filenames,logits.device,self.classes)[:,None,:] | (targets>0)
        # No extra renormalization: retain upstream target-score normalization.
        return F.binary_cross_entropy_with_logits(logits,targets,reduction='none')*mask


class PartialDetectionLoss(v8DetectionLoss):
    def __init__(self,model):
        check_version()
        if getattr(model,'end2end',False):
            raise ValueError('This adapter supports YOLOv8 detection, not end-to-end heads.')
        names=model.names
        classes=[names[i] for i in range(len(names))]
        policy_for(classes)
        super().__init__(model)
        self.bce=CoveredBCE(classes)

    def __call__(self,preds,batch):
        if 'im_file' not in batch:
            raise ValueError('Missing image source metadata.')
        self.bce.filenames=tuple(batch['im_file'])
        try:
            return super().__call__(preds,batch)
        finally:
            self.bce.filenames=None


def filter_labels(batch,classes=CLASSES,metric_class_ids=None):
    """Filter a shallow batch copy; never change training labels or source files."""
    filtered=dict(batch)
    keep=torch.zeros(batch['cls'].shape[0],dtype=torch.bool,device=batch['cls'].device)
    cls=batch['cls'].view(-1).long()
    _,coverage=policy_for(classes)
    for i,name in enumerate(batch['im_file']):
        ids=set(coverage[source_for(name)])
        if metric_class_ids is not None: ids.intersection_update(metric_class_ids)
        allowed=torch.tensor(sorted(ids),device=cls.device)
        keep |= (batch['batch_idx']==i) & torch.isin(cls,allowed)
    for key in ('cls','bboxes','batch_idx'):
        filtered[key]=batch[key][keep]
    return filtered


def mask_validation_scores(predictions,filenames,classes=CLASSES,metric_class_ids=None):
    # Direct model returns a tuple; AutoBackend returns a list when reloading best.pt.
    raw=predictions[0] if isinstance(predictions,(tuple,list)) else predictions
    if not isinstance(raw,torch.Tensor) or raw.ndim!=3 or raw.shape[0]!=len(filenames) or raw.shape[1]!=4+len(classes):
        raise ValueError('Unexpected YOLOv8 validation predictions.')
    masked=raw.clone()
    _,coverage=policy_for(classes)
    for i,name in enumerate(filenames):
        allowed=set(coverage[source_for(name)])
        if metric_class_ids is not None: allowed.intersection_update(metric_class_ids)
        ignored=set(range(len(classes)))-allowed
        masked[i,[4+c for c in ignored],:]=0
    return masked


class PartialDetectionValidator(DetectionValidator):
    def __init__(self,*args,metric_class_ids=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.metric_class_ids=metric_class_ids
        self.class_names=CLASSES
        self.policy=POLICY

    def init_metrics(self,model):
        check_version()
        validate_training_args(self.args)
        self.class_names=[model.names[i] for i in range(len(model.names))]
        self.policy,_=policy_for(self.class_names)
        super().init_metrics(model)
        self.source_image_counts={source:0 for source in NEGATIVE_CLASSES}

    def preprocess(self,batch):
        self.source_filenames=tuple(batch['im_file'])
        for name in self.source_filenames:
            source_for(name)  # Fail before inference if test or unknown source.
        return super().preprocess(batch)

    def postprocess(self,preds):
        # Mask BEFORE NMS/max_det so ignored classes cannot displace covered ones.
        return super().postprocess(mask_validation_scores(preds,self.source_filenames,self.class_names,self.metric_class_ids))

    def update_metrics(self,preds,batch):
        for name in batch['im_file']:
            self.source_image_counts[source_for(name)]+=1
        return super().update_metrics(preds,filter_labels(batch,self.class_names,self.metric_class_ids))

    def finalize_metrics(self):
        super().finalize_metrics()
        (self.save_dir/'partial_validation_scope.json').write_text(json.dumps(
            {'policy':self.policy,'images_per_source':self.source_image_counts,
             'metric_class_ids':self.metric_class_ids,
             'interpretation':'mAP pooled over source-covered classes/images, NOT fully annotated scene performance.'},
            indent=2,ensure_ascii=False),encoding='utf-8')


class PartialDetectionTrainer(DetectionTrainer):
    def __init__(self,*args,**kwargs):
        check_version()
        super().__init__(*args,**kwargs)
        validate_training_args(self.args)

    def get_model(self,cfg=None,weights=None,verbose=True):
        names=[self.data['names'][i] for i in range(len(self.data['names']))]
        if names!=CLASSES_V2:
            return super().get_model(cfg,weights,verbose)
        if weights is None:
            raise ValueError('V2 requires explicit local initialization weights.')
        model=deepcopy(weights).float()
        if len(model.names)==80:
            model=remap_coco_head(model)
        elif [model.names[i] for i in range(len(model.names))]!=CLASSES_V2:
            raise ValueError('V2 initialization must be COCO-80 or a matching V2 checkpoint.')
        model.requires_grad_(True)
        return model

    def set_model_attributes(self):
        super().set_model_attributes()
        self.model.criterion=PartialDetectionLoss(self.model)
        policy,_=policy_for(self.model.names)
        (self.save_dir/'partial_label_policy.json').write_text(json.dumps(policy,indent=2,ensure_ascii=False),encoding='utf-8')

    def get_validator(self):
        self.loss_names=('box_loss','cls_loss','dfl_loss')
        return PartialDetectionValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)

    def save_model(self):
        # Save plain upstream DetectionModel checkpoints, portable for inference.
        ema=unwrap_model(self.ema.ema)
        criterion=getattr(ema,'criterion',None)
        if criterion is not None:
            delattr(ema,'criterion')
        try:
            super().save_model()
        finally:
            if criterion is not None:
                ema.criterion=criterion
        paths=[self.last]
        if self.best_fitness==self.fitness:
            paths.append(self.best)
        for path in paths:
            if path.exists():
                checkpoint=torch.load(path,map_location='cpu',weights_only=False)
                checkpoint['kaylla_partial_labels']=policy_for(ema.names)[0]
                temporary=path.with_suffix('.partial.tmp')
                torch.save(checkpoint,temporary)
                temporary.replace(path)


def remap_coco_head(model):
    """Preserve pretrained classifier features; replace and explicitly map only output rows."""
    if len(model.names)!=80 or getattr(model,'end2end',False):
        raise ValueError('Expected a standard COCO-80 YOLOv8 detector.')
    original_names={v:k for k,v in model.names.items()}
    native={'person':'person','vehicle':'car','traffic-light':'traffic light',
            'traffic-sign':'stop sign','chair':'chair','table':'dining table',
            'sofa':'couch','bed':'bed','dog':'dog','potted-plant':'potted plant'}
    head=model.model[-1]
    for scale,branch in enumerate(head.cv3):
        old=branch[-1]
        if not isinstance(old,nn.Conv2d) or old.out_channels!=80:
            raise ValueError('Unexpected classification branch architecture.')
        new=nn.Conv2d(old.in_channels,len(CLASSES_V2),old.kernel_size,old.stride,old.padding,bias=True).to(old.weight)
        with torch.no_grad():
            new.bias.fill_(math.log(5/len(CLASSES_V2)/(640/float(head.stride[scale]))**2))
            for target,source in native.items():
                destination=CLASSES_V2.index(target)
                original=original_names[source]
                new.weight[destination].copy_(old.weight[original])
                new.bias[destination].copy_(old.bias[original])
        branch[-1]=new
    head.nc=len(CLASSES_V2)
    head.no=head.reg_max*4+head.nc
    model.yaml['nc']=head.nc
    model.names=dict(enumerate(CLASSES_V2))
    model.classification_initialization={'method':'COCO classifier body retained; named output rows copied',
                                       'native_mapping':native,'random_new_rows':['post','cone','barrier'],
                                       'vehicle_seed':'car; other vehicle types learned during fine-tuning'}
    return model
