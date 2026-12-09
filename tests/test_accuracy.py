import unittest

from bench.accuracy import imgsz_of, tag_of, with_deltas


def row(tag, m50, m, per):
    return {"tag": tag, "map50": m50, "map50_95": m, "precision": 0.5, "recall": 0.5, "per_class_map50_95": per}


class AccuracyTest(unittest.TestCase):
    def test_tags(self):
        self.assertEqual(tag_of("models/yolo11n.pt"), "pytorch")
        self.assertEqual(tag_of("models/engines/yolo11n_fp16_640.engine"), "trt_fp16")
        self.assertEqual(tag_of("models/engines/football_int8_960.engine"), "trt_int8")

    def test_imgsz_from_engine_name(self):
        self.assertEqual(imgsz_of("models/engines/yolo11n_fp16_960.engine", 640), 960)
        self.assertEqual(imgsz_of("models/yolo11n.pt", 640), 640)

    def test_deltas_in_percentage_points(self):
        rows = with_deltas([
            row("pytorch", 0.540, 0.390, {"person": 0.50, "sports ball": 0.30}),
            row("trt_fp16", 0.539, 0.389, {"person": 0.50, "sports ball": 0.28}),
        ])
        self.assertEqual(rows[0]["d_map50_95_pp"], 0.0)
        self.assertEqual(rows[1]["d_map50_95_pp"], -0.1)
        self.assertEqual(rows[1]["d_per_class_pp"]["sports ball"], -2.0)


if __name__ == "__main__":
    unittest.main()
