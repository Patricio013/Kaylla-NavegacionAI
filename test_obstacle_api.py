from contextlib import ExitStack
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import cv2
import numpy as np


class ObstacleApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ExitStack() as stack:
            stack.enter_context(patch('ultralytics.YOLO'))
            stack.enter_context(patch('easyocr.Reader'))
            stack.enter_context(patch('transformers.BlipProcessor.from_pretrained'))
            stack.enter_context(patch('transformers.BlipForConditionalGeneration.from_pretrained'))
            import api
            cls.api = api

    def setUp(self):
        self.client = self.api.app.test_client()
        self.image = cv2.imencode('.jpg', np.zeros((100, 100, 3), np.uint8))[1].tobytes()
        box = SimpleNamespace(cls=np.array([0]), conf=np.array([.9]),
                              xyxyn=np.array([[0, 0, 1, 1]]))
        self.api.model.return_value = [SimpleNamespace(boxes=[box])]

    def post(self, distance=3):
        return self.client.post('/detect', data={
            'image': (io.BytesIO(self.image), 'frame.jpg'),
            'max_distance_meters': str(distance),
        })

    def test_large_far_object_does_not_alert(self):
        with patch.object(self.api.depth_estimator, 'predict', return_value=np.full((100, 100), 8.)):
            response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json['closest_obstacle'])

    def test_original_coco_detector_selected(self):
        self.assertTrue(self.api.USE_PRETRAINED_COCO)

    def test_person_chair_and_bicycle_can_alert(self):
        for class_id, name in [(0, 'persona'), (56, 'silla'), (1, 'bici')]:
            box = SimpleNamespace(cls=np.array([class_id]), conf=np.array([.9]),
                                  xyxyn=np.array([[0, 0, 1, 1]]))
            self.api.model.return_value = [SimpleNamespace(boxes=[box])]
            with patch.object(self.api.depth_estimator, 'predict', return_value=np.full((100, 100), 1.5)):
                self.assertEqual(self.post().json['closest_obstacle'], name)

    def test_near_object_returns_estimate_and_honors_setting(self):
        with patch.object(self.api.depth_estimator, 'predict', return_value=np.full((100, 100), 2.5)):
            response = self.post()
            self.assertEqual(response.json['closest_obstacle'], 'persona')
            self.assertEqual(response.json['distance_meters'], 2.5)
            self.assertEqual(response.json['distance_method'], 'monocular_metric_estimate')
            self.assertIsNone(self.post(2).json['closest_obstacle'])

    def test_invalid_input(self):
        self.assertEqual(self.client.post('/detect').status_code, 400)
        for limit in ['nan', 'inf', 0, 4, 'invalid']:
            self.assertEqual(self.post(limit).status_code, 400)

    def test_unavailable_depth_does_not_fall_back_to_box_size(self):
        with patch.object(self.api.depth_estimator, 'predict', side_effect=RuntimeError('test unavailable')):
            with self.assertLogs(self.api.app.logger, level='ERROR'):
                response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertIsNone(response.json['closest_obstacle'])

    def test_no_candidates_does_not_run_depth(self):
        self.api.model.return_value = []
        with patch.object(self.api.depth_estimator, 'predict') as depth:
            self.assertIsNone(self.post().json['closest_obstacle'])
            depth.assert_not_called()


if __name__ == '__main__':
    unittest.main()
