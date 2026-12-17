import unittest

import numpy as np

from app.detect import YoloDetector, best_ball_from


class _Arr:
    def __init__(self, value):
        self._v = value

    def cpu(self):
        return self

    def numpy(self):
        return self._v


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _Arr(np.asarray(xyxy, dtype=float))
        self.conf = _Arr(np.asarray(conf, dtype=float))
        self.cls = _Arr(np.asarray(cls, dtype=float))

    def __len__(self):
        return len(self.cls._v)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, names, boxes):
        self.names = names
        self._boxes = boxes
        self.calls = 0

    def predict(self, frame, **kwargs):
        self.calls += 1
        return [_Result(self._boxes)]


FOOTBALL_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
COCO_NAMES = {0: "person", 32: "sports ball"}


def make_detector(main, ball_model=None):
    det = object.__new__(YoloDetector)
    det.model = main
    det.ball_model = ball_model
    det.confidence = 0.25
    det.imgsz = 640
    det.device = "cpu"
    det.name = "fake"
    return det


class BestBallFromTest(unittest.TestCase):
    def test_picks_highest_confidence_ball(self):
        xyxy = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], dtype=float)
        best = best_ball_from(xyxy, np.array([0.3, 0.9, 0.5]), np.array([0, 2, 0]), FOOTBALL_NAMES)
        self.assertIsNotNone(best)
        self.assertEqual(best[0], 0.5)  # both are balls (idx 0 and 2): higher confidence wins
        self.assertEqual(best[2], "мяч")

    def test_no_ball_returns_none(self):
        xyxy = np.array([[0, 0, 10, 10]], dtype=float)
        self.assertIsNone(best_ball_from(xyxy, np.array([0.9]), np.array([2]), FOOTBALL_NAMES))


class HybridBallFallbackTest(unittest.TestCase):
    def test_coco_ball_used_when_football_misses_ball(self):
        main = FakeModel(FOOTBALL_NAMES, _Boxes([[10, 10, 50, 90]], [0.9], [2]))
        coco = FakeModel(
            COCO_NAMES,
            _Boxes([[10, 10, 50, 90], [100, 100, 120, 115]], [0.95, 0.8], [0, 32]),
        )
        det = make_detector(main, coco).detect(object())
        labels = list(map(str, det.data["label"]))
        self.assertEqual(labels.count("мяч"), 1)
        self.assertEqual(len(det), 2)  # COCO-person duplicate is ignored, ball is added
        ball_box = det.xyxy[labels.index("мяч")]
        self.assertEqual(list(ball_box), [100.0, 100.0, 120.0, 115.0])
        self.assertEqual(coco.calls, 1)

    def test_fallback_not_called_when_football_has_ball(self):
        main = FakeModel(
            FOOTBALL_NAMES,
            _Boxes([[10, 10, 50, 90], [5, 5, 15, 12]], [0.9, 0.7], [2, 0]),
        )
        coco = FakeModel(COCO_NAMES, _Boxes([[100, 100, 120, 115]], [0.99], [32]))
        det = make_detector(main, coco).detect(object())
        labels = list(map(str, det.data["label"]))
        self.assertEqual(coco.calls, 0)
        self.assertEqual(list(det.xyxy[labels.index("мяч")]), [5.0, 5.0, 15.0, 12.0])

    def test_without_fallback_model_no_ball(self):
        main = FakeModel(FOOTBALL_NAMES, _Boxes([[10, 10, 50, 90]], [0.9], [2]))
        det = make_detector(main, None).detect(object())
        self.assertEqual(len(det), 1)
        self.assertNotIn("мяч", list(map(str, det.data["label"])))


if __name__ == "__main__":
    unittest.main()
