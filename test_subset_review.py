import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from dataset_tools.review_subset import find_similar, review, unique_boxes


class SubsetReviewTests(unittest.TestCase):
    def test_only_identical_class_and_geometry_are_redundant(self):
        boxes = [[0, .5, .5, .2, .2], [0, .5, .5, .2, .2],
                 [1, .5, .5, .2, .2], [0, .51, .5, .2, .2]]
        self.assertEqual(unique_boxes(boxes), [boxes[0], boxes[2], boxes[3]])

    def test_similarity_is_a_candidate_not_ground_truth(self):
        rows = [{'output_image': f'{i}.jpg', 'split': s} for i, s in enumerate(['train', 'val'])]
        thumb = np.zeros((64,64), dtype=np.float32)
        pairs = find_similar(rows, [thumb, thumb.copy()], [0, 1])
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]['cross_split'])
        self.assertFalse(pairs[0]['confirmed_duplicate'])

    def test_review_backs_up_changes_and_does_not_touch_test_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            box = [0, .5, .5, .2, .2]
            for split in ['val', 'test']:
                image_dir, label_dir = root/'images'/split, root/'labels'/split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                Image.new('RGB',(100,80),'white').save(image_dir/'toy.jpg')
                (label_dir/'toy.txt').write_text('0 .5 .5 .2 .2\n'*2)
                rows.append({'source': 'COCO', 'image_id': split, 'split':split,
                             'output_image':f'images/{split}/toy.jpg',
                             'boxes':[box, box.copy()], 'export_size':[100,80]})
            (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            (root/'preparation.json').write_text('{}',encoding='utf-8')
            test_bytes = (root/'labels/test/toy.txt').read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                review(root)
            self.assertEqual((root/'labels/test/toy.txt').read_bytes(),test_bytes)
            self.assertEqual(len((root/'labels/val/toy.txt').read_text().splitlines()),1)
            self.assertEqual(len((root/'review_v1/backup/labels/val/toy.txt').read_text().splitlines()),2)
            result = json.loads((root/'review_v1/review.json').read_text(encoding='utf-8'))
            self.assertFalse(result['ready_for_training'])
            self.assertEqual(result['redundant_labels_removed'],1)
            self.assertEqual(result['test_label_changes'],0)


if __name__ == '__main__':
    unittest.main()
