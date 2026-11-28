import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil

try:
    from .build_subset import CLASSES
    from .audit_sources import sha256
except ImportError:
    from build_subset import CLASSES
    from audit_sources import sha256


def validate_decisions(rows, decisions):
    lookup = {row['output_image']: row for row in rows}
    seen = set()
    for decision in decisions:
        row = lookup[decision['image']]
        if row['split'] == 'test':
            raise ValueError('Test annotations and membership are reserved.')
        if row['source_sha256'] != decision['source_sha256']:
            raise ValueError('Source hash does not match reviewed image.')
        if not decision.get('reason'):
            raise ValueError('A visual finding requires a reason.')
        action = decision['action']
        if action == 'reclassify':
            index = decision['box_index']
            if type(index) is not int or not 0 <= index < len(row['boxes']):
                raise ValueError('Invalid box index')
            if tuple(row['boxes'][index]) != tuple(decision['expected_box']):
                raise ValueError('Label changed since visual inspection.')
            if type(decision['new_class']) is not int or not 0 <= decision['new_class'] < len(CLASSES):
                raise ValueError('Invalid class')
            key = (row['output_image'], index)
        elif action == 'exclude_train':
            if row['split'] != 'train':
                raise ValueError('Only training images can be excluded by this review.')
            key = (row['output_image'], 'exclude')
        elif action == 'add_box':
            box = decision['box']
            if len(box) != 5 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
                raise ValueError('Invalid added box')
            c, cx, cy, w, h = box
            if c != int(c) or not 0 <= c < len(CLASSES) or w <= 0 or h <= 0:
                raise ValueError('Invalid class or box size')
            if min(cx-w/2, cy-h/2) < -1e-10 or max(cx+w/2, cy+h/2) > 1+1e-10:
                raise ValueError('Added box outside image')
            if box in row['boxes']:
                raise ValueError('Added box already exists')
            if decision.get('export_size') != row['export_size']:
                raise ValueError('Reviewed image dimensions do not match')
            if not decision.get('export_sha256') or not decision.get('labels_before_sha256'):
                raise ValueError('Added boxes require exported-image and label fingerprints')
            key = (row['output_image'], tuple(box))
        else:
            raise ValueError('Unsupported visual correction')
        if key in seen:
            raise ValueError('Repeated correction')
        seen.add(key)


def apply(root, decision_file, batch_name=None):
    manifest_path = root / 'manifest.jsonl'
    rows = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines()]
    decisions = json.loads(decision_file.read_text(encoding='utf-8'))
    validate_decisions(rows, decisions)
    for decision in decisions:
        if decision['action'] == 'add_box':
            label = root/'labels'/Path(decision['image']).parent.name/(Path(decision['image']).stem+'.txt')
            if sha256(root/decision['image']) != decision['export_sha256'] or sha256(label) != decision['labels_before_sha256']:
                raise ValueError('Reviewed export or labels changed since annotation')
    if batch_name is not None and (not batch_name or not all(c.isascii() and (c.isalnum() or c in '-_') for c in batch_name)):
        raise ValueError('Invalid batch name')
    output = root/'review_v1'/'batches'/batch_name if batch_name is not None else root/'review_v1'/'visual_corrections'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    lookup = {row['output_image']: row for row in rows}
    for name in ['manifest.jsonl', 'preparation.json', 'data.candidate.yaml']:
        shutil.copy2(root / name, output / name)
    prep_path = root / 'preparation.json'
    prep = json.loads(prep_path.read_text(encoding='utf-8'))
    previous = prep.get('visual_review', {})
    applied, excluded = [], set(previous.get('excluded_training_images', []))
    for decision in decisions:
        row = lookup[decision['image']]
        if decision['action'] in {'reclassify', 'add_box'}:
            label = root / 'labels' / row['split'] / (Path(row['output_image']).stem + '.txt')
            backup = output / 'labels' / row['split'] / label.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copy2(label, backup)
            if decision['action'] == 'reclassify':
                row['boxes'][decision['box_index']][0] = decision['new_class']
            else:
                row['boxes'].append(decision['box'])
            label.write_text(''.join(f'{int(b[0])} '+' '.join(f'{v:.8f}' for v in b[1:])+'\n' for b in row['boxes']), encoding='utf-8')
        else:
            excluded.add(row['output_image'])
        applied.append(decision)
    manifest_path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')
    instances = defaultdict(Counter)
    for row in rows:
        instances[row['split']].update(CLASSES[int(box[0])] for box in row['boxes'])
    prep['instances'] = dict(instances)
    prep['visual_review'] = {'reclassified_boxes': previous.get('reclassified_boxes',0)+sum(d['action']=='reclassify' for d in decisions),
                            'added_boxes': previous.get('added_boxes',0)+sum(d['action']=='add_box' for d in decisions),
                            'excluded_training_images': sorted(excluded),
                            'test_labels_modified': False, 'ready_for_training': False}
    prep.setdefault('visual_review_batches', []).append({'name': batch_name or 'visual_corrections',
                                                       'decisions':len(decisions), 'backup':str(output)})
    prep_path.write_text(json.dumps(prep, indent=2, ensure_ascii=False), encoding='utf-8')
    train_list = root / 'review_v1/train.filtered.txt'
    train_rows = [r for r in rows if r['split']=='train' and r['output_image'] not in excluded]
    train_list.write_text(''.join((root/r['output_image']).resolve().as_posix()+'\n' for r in train_rows), encoding='utf-8')
    config_path = root / 'data.candidate.yaml'
    config = config_path.read_text(encoding='utf-8').replace('train: images/train', 'train: review_v1/train.filtered.txt')
    config_path.write_text(config, encoding='utf-8')
    result = {'applied_decisions': applied, 'training_images_in_candidate_list':len(train_rows),
              'manifest_sha256': sha256(manifest_path), 'ready_for_training':False,
              'scope':'Explicit visual box additions, class corrections and domain exclusions; not exhaustive missing-object annotation.'}
    (output/'applied.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='applied_decisions'}, ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('decisions',type=Path)
    parser.add_argument('--batch-name')
    args=parser.parse_args()
    apply(args.directory.resolve(),args.decisions.resolve(),args.batch_name)
