import tempfile
import unittest
from pathlib import Path

from app.detect import resolve_ball_fallback, resolve_weights


class ResolveWeightsTest(unittest.TestCase):
    def test_coco_fallback_when_no_custom_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights, title = resolve_weights(Path(tmp))
        self.assertEqual(weights, "yolo11n.pt")
        self.assertIn("COCO", title)

    def test_local_coco_used_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "yolo11n.pt").write_bytes(b"x")
            weights, title = resolve_weights(Path(tmp))
        self.assertTrue(weights.endswith("models/yolo11n.pt") or weights.endswith("/yolo11n.pt"))
        self.assertIn("COCO", title)

    def test_pt_is_used_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "football.pt").write_bytes(b"x")
            weights, title = resolve_weights(Path(tmp))
        self.assertTrue(weights.endswith("football.pt"))
        self.assertEqual(title, "football.pt")

    def test_ball_fallback_none_when_main_is_coco(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "yolo11n.pt").write_bytes(b"x")
            self.assertIsNone(resolve_ball_fallback(Path(tmp), main_weights="yolo11n.pt"))

    def test_ball_fallback_pt_for_football_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "yolo11n.pt").write_bytes(b"x")
            resolved = resolve_ball_fallback(Path(tmp), main_weights="football.pt", imgsz=640)
        self.assertTrue(resolved.endswith("yolo11n.pt"))

    def test_ball_fallback_engine_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            engines = Path(tmp) / "engines"
            engines.mkdir()
            (engines / "yolo11n_fp16_640.engine").write_bytes(b"x")
            (Path(tmp) / "yolo11n.pt").write_bytes(b"x")
            resolved = resolve_ball_fallback(Path(tmp), main_weights="football.engine", imgsz=640)
        self.assertTrue(resolved.endswith("yolo11n_fp16_640.engine"))

    def test_ball_fallback_wrong_imgsz_engine_uses_pt(self):
        with tempfile.TemporaryDirectory() as tmp:
            engines = Path(tmp) / "engines"
            engines.mkdir()
            (engines / "yolo11n_fp16_960.engine").write_bytes(b"x")
            (Path(tmp) / "yolo11n.pt").write_bytes(b"x")
            resolved = resolve_ball_fallback(Path(tmp), main_weights="football.pt", imgsz=640)
        self.assertTrue(resolved.endswith("yolo11n.pt"))

    def test_ball_fallback_none_without_coco(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(resolve_ball_fallback(Path(tmp), main_weights="football.pt"))

    def test_engine_has_priority_over_pt(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "football.pt").write_bytes(b"x")
            (Path(tmp) / "football.engine").write_bytes(b"x")
            weights, _ = resolve_weights(Path(tmp))
        self.assertTrue(weights.endswith("football.engine"))


if __name__ == "__main__":
    unittest.main()
