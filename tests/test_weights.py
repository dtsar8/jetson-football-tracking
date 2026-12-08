import tempfile
import unittest
from pathlib import Path

from app.detect import resolve_weights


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

    def test_engine_has_priority_over_pt(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "football.pt").write_bytes(b"x")
            (Path(tmp) / "football.engine").write_bytes(b"x")
            weights, _ = resolve_weights(Path(tmp))
        self.assertTrue(weights.endswith("football.engine"))


if __name__ == "__main__":
    unittest.main()
