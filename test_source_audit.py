import json
from pathlib import Path
import tempfile
import unittest
from dataset_tools.audit_sources import audit_annotations, audit_bdd, map_mapillary, normalized_box
from dataset_tools.bdd_records import normalize_record


class SourceAuditTests(unittest.TestCase):
    def test_bdd_per_image_and_merged_records_preserve_box_coordinates(self):
        label = {'category': 'person', 'box2d': {'x1': 10, 'y1': 20, 'x2': 30, 'y2': 50}}
        name, objects, _ = normalize_record({'name': 'image', 'frames': [{'timestamp': 10000, 'objects': [label]}]})
        self.assertEqual(name, 'image.jpg')
        self.assertEqual(objects[0]['box2d']['x2'], 30)
        self.assertEqual(normalize_record({'name': 'image.jpg', 'labels': [label]})[1], objects)

    def test_bdd_rejects_ambiguous_frames_and_path_names(self):
        for record in [{'name': '../image', 'labels': []}, {'name': 'image', 'frames': []},
                       {'name': 'image', 'frames': [{'objects': []}, {'objects': []}]}, {'name': 'image', 'attributes': {}}]:
            with self.assertRaises(ValueError): normalize_record(record)

    def test_bdd_directory_layout_audits_train_and_val_without_opening_test(self):
        from PIL import Image
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'tmp') as directory:
            root = Path(directory)
            for split in ['train', 'val']:
                labels = root / 'BDD100K' / 'bdd100k_labels' / '100k' / split
                images = root / 'BDD100K' / 'bdd100k_images_100k' / '100k' / split
                labels.mkdir(parents=True); images.mkdir(parents=True)
                Image.new('RGB', (1280, 720)).save(images / 'sample.jpg')
                (labels / 'sample.json').write_text(json.dumps({'name': 'sample', 'frames': [{'objects': [
                    {'category': 'person', 'box2d': {'x1': 10, 'y1': 20, 'x2': 30, 'y2': 50}},
                    {'category': 'lane', 'poly2d': []}]}], 'attributes': {'weather': 'clear'}}))
            test_labels = root / 'BDD100K' / 'bdd100k_labels' / '100k' / 'test'
            test_labels.mkdir(); (test_labels / 'reserved.json').write_text('DO NOT PARSE TEST')
            result = audit_bdd(root)
            self.assertTrue(result['ready'])
            self.assertEqual(result['splits']['train']['counts_by_category'], {'person': 1})
            self.assertEqual(result['splits']['train']['non_box_objects'], 1)
            self.assertEqual(result['reserved_test_annotation_files'], 1)
            self.assertEqual(result['splits']['val']['missing_images'], 0)
            self.assertEqual(result['splits']['train']['sampled_image_dimensions'], 1)

    def test_pixel_box_conversion_and_clipping(self):
        self.assertEqual(normalized_box([-10, 10, 30, 20], 100, 100), [.1, .2, .2, .2])
        self.assertEqual(normalized_box([0, 0, 100, 50], 100, 50), [.5, .5, 1., 1.])

    def test_polygons_and_invalid_boxes_are_not_silently_truncated(self):
        for box in [[0, 0, 1, 1, 2, 2], [0, 0, 0, 2], [0, 0, -1, 2], [200, 0, 5, 5], [0, 0, float('nan'), 2]]:
            self.assertIsNone(normalized_box(box, 100, 100))

    def test_class_mapping_does_not_turn_benches_into_sofas(self):
        self.assertIsNone(map_mapillary('object--bench'))
        self.assertEqual(map_mapillary('object--support--pole'), 'post')
        self.assertEqual(map_mapillary('construction--flat--sidewalk'), 'sidewalk')
        self.assertEqual(map_mapillary('object--pothole'), 'pothole')
        self.assertIsNone(map_mapillary('void--ego-vehicle'))

    def test_panoptic_category_ids_are_joined_not_assumed_to_be_zero_based(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'tmp') as directory:
            root = Path(directory); images = root / 'images'; images.mkdir()
            (images / 'sample.jpg').write_bytes(b'filename-check-only')
            (root / 'sample.png').write_bytes(b'filename-check-only')
            data = {'categories': [{'id': 25, 'name': 'construction--flat--sidewalk', 'isthing': 0},
                                   {'id': 86, 'name': 'object--support--pole', 'isthing': 1}],
                    'images': [{'id': 'sample', 'file_name': 'sample.jpg', 'width': 100, 'height': 100}],
                    'annotations': [{'image_id': 'sample', 'file_name': 'sample.png', 'segments_info': [
                        {'category_id': 25, 'bbox': [0, 0, 100, 100]},
                        {'category_id': 86, 'bbox': [50, 10, 0, 30]}]}]}
            path = root / 'panoptic.json'; path.write_text(json.dumps(data))
            result = audit_annotations(path, images, panoptic=True)
            self.assertEqual(result['semantic_region_counts'], {'construction--flat--sidewalk': 1})
            self.assertEqual(result['instance_counts'], {'object--support--pole': 1})
            self.assertEqual(result['invalid_boxes'], 1)
            self.assertEqual(result['missing_images'], 0)
            self.assertEqual(result['missing_panoptic_masks'], 0)


if __name__ == '__main__':
    unittest.main()
