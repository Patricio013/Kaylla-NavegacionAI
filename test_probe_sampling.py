import unittest

from probe_detector import frame_schedule


class VideoSamplingTests(unittest.TestCase):
    def test_short_video_never_seeks_past_end_or_repeats_last_frame(self):
        result=frame_schedule(966,27.12,2,40)
        self.assertEqual(result[0],0)
        self.assertEqual(result[-1],965)
        self.assertEqual(len(result),len(set(result)))
        self.assertTrue(all(0<=i<966 for i in result))
        self.assertLess(len(result),40)

    def test_long_video_is_bounded_but_includes_end(self):
        result=frame_schedule(100000,30,2,20)
        self.assertEqual(len(result),20)
        self.assertEqual(result[-1],99999)
        self.assertEqual(frame_schedule(1,30,2,20),[0])

    def test_invalid_metadata_is_rejected(self):
        for count,fps in [(0,30),(100,0),(100,float('nan'))]:
            with self.assertRaises(ValueError): frame_schedule(count,fps,2,20)


if __name__=='__main__': unittest.main()
