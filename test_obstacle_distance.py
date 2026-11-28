import unittest
import numpy as np
from obstacle_distance import select_near_obstacles


class DistanceTests(unittest.TestCase):
    def test_large_far_object_is_not_near(self):
        self.assertEqual(select_near_obstacles([
            {'name': 'vehiculo', 'box': [0, 0, 1, 1]},
        ], np.full((100, 100), 8.0)), [])

    def test_small_near_object_is_not_discarded_by_area(self):
        result = select_near_obstacles([
            {'name': 'poste', 'box': [.4, .4, .5, .5]},
        ], np.full((100, 100), 2.5))
        self.assertEqual(result[0]['distance_meters'], 2.5)

    def test_boundary_full_precision(self):
        candidate = [{'name': 'silla', 'box': [0, 0, 1, 1]}]
        for distance, accepted in [(3., True), (3.0001, False), (0., False), (float('nan'), False)]:
            self.assertEqual(bool(select_near_obstacles(candidate, np.full((20, 20), distance))), accepted)

    def test_nearest_depth_wins_over_box_area(self):
        depth = np.full((100, 100), 2.8)
        depth[0:30, 0:30] = 1.5
        result = select_near_obstacles([
            {'name': 'silla', 'box': [0, 0, .3, .3]},
            {'name': 'vehiculo', 'box': [.4, .4, 1, 1]},
        ], depth)
        self.assertEqual([x['name'] for x in result], ['silla', 'vehiculo'])

    def test_user_threshold(self):
        self.assertEqual(select_near_obstacles([
            {'name': 'silla', 'box': [0, 0, 1, 1]},
        ], np.full((20, 20), 2.0), 1), [])
        for value in [0, 4, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                select_near_obstacles([], np.ones((20, 20)), value)

    def test_invalid_or_background_depth_is_not_a_measurement(self):
        depth = np.zeros((100, 100))
        depth[:5, :5] = 1
        self.assertEqual(select_near_obstacles([
            {'name': 'silla', 'box': [0, 0, 1, 1]},
            {'name': 'silla', 'box': [2, 2, 3, 3]},
        ], depth), [])


if __name__ == '__main__':
    unittest.main()
