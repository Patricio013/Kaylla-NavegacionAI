import unittest
import numpy as np

from analyze_partial_model import matches_at_half_iou, size_bucket, ratios


class DiagnosticMatchingTests(unittest.TestCase):
    def test_duplicate_predictions_cannot_double_count_object(self):
        pairs=matches_at_half_iou(np.array([[.9,.7]]),np.array([0]),np.array([0,0]))
        self.assertEqual(pairs.tolist(),[[0,0]])

    def test_wrong_class_is_not_a_true_positive(self):
        pairs=matches_at_half_iou(np.array([[.99]]),np.array([0]),np.array([1]))
        self.assertEqual(len(pairs),0)

    def test_no_predictions_and_size_boundaries(self):
        self.assertEqual(matches_at_half_iou(np.zeros((2,0)),np.array([0,1]),np.array([])).shape,(0,2))
        self.assertEqual(size_bucket(2.9,100),'under_3px')
        self.assertEqual(size_bucket(3,100),'3_to_16px')
        self.assertEqual(size_bucket(16,100),'at_least_16px')
        self.assertEqual(ratios(0,0,2)['recall'],0)


if __name__=='__main__': unittest.main()
