"""Fixed annotation coverage, not inferred from whether a class occurs in an image."""
from pathlib import PurePosixPath
from copy import deepcopy

from dataset_tools.build_subset import CLASSES

POLICY_VERSION = 'kaylla-partial-v1'
ULTRALYTICS_VERSION = '8.3.253'
# These classes receive positive AND negative supervision on the given source.
# All explicit annotated positives are learned, including manually added boxes.
# COCO's stop signs do not cover all traffic signs: positive-only for that class.
NEGATIVE_CLASSES = {
    'COCO': (0, 1, 4, 7, 8, 9, 10),
    'Mapillary': (0, 1, 2, 3, 4, 5, 6),
    'BDD100K': (0, 1, 4, 5),
}
POLICY = {
    'version': POLICY_VERSION,
    'classes': CLASSES,
    'negative_supervision_classes': {s:[CLASSES[c] for c in ids] for s,ids in NEGATIVE_CLASSES.items()},
    'positive_rule': 'Every explicit assigned positive is supervised, even outside source coverage.',
    'metric_rule': 'Only source-covered classes enter predictions and ground truth for validation.',
    'coco_sign_rule': 'All COCO traffic-sign boxes are positive-only in training and excluded from validation metrics.',
    'barrier_definition': 'Temporary barrier instances only; fences and guardrails are outside this class.',
    'limitations': ['Not a complete-label benchmark or a commercial-readiness certification.',
                    'Does not repair missing instances or wrong labels within source-covered classes.',
                    'Vehicle type coverage and annotation conventions differ among sources.',
                    'Does not teach metric depth or guarantee a three-meter cutoff.'],
}

CLASSES_V2 = CLASSES + ['dog', 'potted-plant']
NEGATIVE_CLASSES_V2 = {**NEGATIVE_CLASSES, 'COCO': NEGATIVE_CLASSES['COCO']+(11,12)}


def policy_for(classes):
    names=list(classes.values()) if isinstance(classes,dict) else list(classes)
    if names==CLASSES:
        return deepcopy(POLICY),NEGATIVE_CLASSES
    if names!=CLASSES_V2:
        raise ValueError('Unsupported taxonomy: expected the versioned 11- or 13-class order.')
    policy=deepcopy(POLICY)
    policy.update(version='kaylla-partial-v2',classes=CLASSES_V2,
                  negative_supervision_classes={s:[CLASSES_V2[c] for c in ids] for s,ids in NEGATIVE_CLASSES_V2.items()})
    return policy,NEGATIVE_CLASSES_V2


def source_for(filename):
    path = PurePosixPath(str(filename).replace('\\','/'))
    if 'test' in path.parts:
        raise ValueError('Reserved test cannot be used by the training/validation runner.')
    for prefix, source in [('coco_', 'COCO'), ('mapillary_', 'Mapillary'), ('bdd100k_', 'BDD100K')]:
        if path.stem.startswith(prefix):
            return source
    raise ValueError(f'Unknown source filename: {path.name}')


def validate_training_args(args):
    for name in ('mosaic','mixup','cutmix','copy_paste'):
        if getattr(args,name,0) != 0:
            raise ValueError(f'{name} must be zero: mixed sources need region-level coverage masks.')
    if getattr(args,'single_cls',False) or getattr(args,'agnostic_nms',False):
        raise ValueError('Source-aware detection requires separate classes and class-aware NMS.')
    if getattr(args,'compile',False):
        raise ValueError('Compiled training is not supported by this tested adapter.')
    if getattr(args,'split','val') != 'val':
        raise ValueError('Only validation is permitted; test remains reserved.')
