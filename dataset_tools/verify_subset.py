import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image

try:
    from .build_subset import CLASSES, split_for
except ImportError:
    from build_subset import CLASSES, split_for


def verify(root):
    report = json.loads((root / 'preparation.json').read_text(encoding='utf-8'))
    counts, classes, tiny = Counter(), Counter(), Counter()
    exact, visual, names, bdd_groups = set(), set(), set(), {}
    with (root / 'manifest.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            relative = Path(row['output_image'])
            assert row['split'] == split_for(row['source'], row['original_split'], Path(row['path']).name)
            assert row['original_split'] in {'train', 'val'}
            assert row['source_sha256'] not in exact, 'Repeated source image'
            assert row['dhash'] not in visual, 'Repeated visual fingerprint'
            assert str(relative) not in names, 'Repeated output name'
            exact.add(row['source_sha256'])
            visual.add(row['dhash'])
            names.add(str(relative))
            if row['source'] == 'BDD100K':
                group = Path(row['path']).stem.split('-')[0]
                assert bdd_groups.setdefault(group, row['split']) == row['split']
            with Image.open(root / relative) as image:
                image.load()
                assert list(image.size) == row['export_size']
                assert max(image.size) <= 640
                width, height = image.size
            labels = root / 'labels' / row['split'] / (relative.stem + '.txt')
            parsed = [[float(v) for v in text.split()] for text in labels.read_text().splitlines()]
            assert len(parsed) == len(row['boxes'])
            for expected, actual in zip(row['boxes'], parsed):
                assert len(actual) == 5
                assert all(abs(a-b) <= 1e-8 for a, b in zip(expected, actual))
                c, cx, cy, bw, bh = actual
                assert c == int(c) and 0 <= c < len(CLASSES)
                assert 0 < bw <= 1 and 0 < bh <= 1
                assert cx-bw/2 >= -1e-8 and cx+bw/2 <= 1+1e-8
                assert cy-bh/2 >= -1e-8 and cy+bh/2 <= 1+1e-8
                classes[(row['split'], CLASSES[int(c)])] += 1
                if bw * width < 3 or bh * height < 3:
                    tiny[(row['split'], CLASSES[int(c)])] += 1
            counts[f'{row["source"]}/{row["split"]}'] += 1
    assert dict(counts) == report['images']
    assert sum(counts.values()) == report['total_images']
    for split in ['train', 'val', 'test']:
        assert all(classes[(split, name)] > 0 for name in CLASSES), f'Empty class in {split}'
    assert len(list((root / 'images').rglob('*.jpg'))) == len(names)
    assert len(list((root / 'labels').rglob('*.txt'))) == len(names)
    filtered_training_count = None
    if report.get('visual_review'):
        rows = [json.loads(line) for line in (root/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        exclusions = set(report['visual_review']['excluded_training_images'])
        expected_train = {(root/row['output_image']).resolve().as_posix() for row in rows
                          if row['split']=='train' and row['output_image'] not in exclusions}
        listed = (root/'review_v1/train.filtered.txt').read_text(encoding='utf-8').splitlines()
        assert len(listed)==len(set(listed)) and set(listed)==expected_train
        filtered_training_count = len(listed)
        original_path = root/'review_v1/backup/manifest.jsonl'
        original_test = {r['output_image']:r['boxes'] for r in
                         (json.loads(line) for line in original_path.read_text(encoding='utf-8').splitlines())
                         if r['split']=='test'}
        current_test = {r['output_image']:r['boxes'] for r in rows if r['split']=='test'}
        assert current_test == original_test, 'Reserved test annotations changed'
    result = {'verified_images': len(names), 'checks_passed': True,
              'filtered_training_images': filtered_training_count,
              'training_ready': False,
              'scope': 'Export decoding, geometry, labels/manifest correspondence, class coverage, split assignment and duplicate fingerprints; not annotation completeness.',
              'boxes_under_3_pixels_in_either_dimension': {f'{s}/{c}': n for (s, c), n in tiny.items()},
              'note': 'Tiny boxes are retained to avoid silently unlabelling visible targets; review resolution and annotations before training.'}
    (root / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    verify(parser.parse_args().directory)
