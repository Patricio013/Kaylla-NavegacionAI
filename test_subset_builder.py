import unittest

from dataset_tools.build_subset import CLASSES, balanced_order, mapped_box, split_for


class SubsetBuilderTests(unittest.TestCase):
    def test_grouped_split_and_training_preservation(self):
        self.assertEqual(split_for('BDD100K', 'val', 'abcdef01-111.jpg'),
                         split_for('BDD100K', 'val', 'abcdef01-222.jpg'))
        self.assertEqual(split_for('COCO', 'train', 'anything.jpg'), 'train')

    def test_geometry_and_no_semantic_targets(self):
        self.assertNotIn('sidewalk', CLASSES)
        self.assertNotIn('pothole', CLASSES)
        self.assertNotIn('door', CLASSES)
        self.assertEqual(mapped_box('person', [0, 0, 100, 50], 100, 50,
                                    {'person': 'person'}), [0, .5, .5, 1., 1.])
        with self.assertRaises(ValueError):
            mapped_box('person', [0, 0, 1, 2, 3, 4], 100, 50, {'person': 'person'})

    def test_balancing_is_reproducible_and_keeps_all_labels(self):
        rows = [{'source': 'COCO', 'image_id': str(i),
                 'boxes': [[i % 2, .5, .5, .2, .2]]} for i in range(12)]
        first = list(balanced_order(rows))
        second = list(balanced_order(list(reversed(rows))))
        self.assertEqual([r['image_id'] for r in first], [r['image_id'] for r in second])
        self.assertEqual(len({r['image_id'] for r in first}), len(rows))
        self.assertEqual({r['boxes'][0][0] for r in first[:2]}, {0, 1})


if __name__ == '__main__':
    unittest.main()
