import tempfile
import unittest
from pathlib import Path

from app.demo import ScriptDetector, write_demo_video
from app.pipeline import process_video


class DemoPipelineTest(unittest.TestCase):
    def test_scripted_clip_counts_players_and_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "input.avi"
            write_demo_video(source)
            report = process_video(
                source,
                folder,
                ScriptDetector(),
                stride=1,
                crop_top=0.0,
                meters_per_pixel=None,
            )
        players = report["players"]
        self.assertGreaterEqual(len(players), 2)
        distances = sorted((row["distance_px"] for row in players), reverse=True)
        self.assertGreater(distances[0], 400)
        self.assertGreater(distances[1], 400)
        self.assertEqual(len(report["passes"]), 1)
        roles = {row["role"] for row in report["others"]}
        self.assertIn("мяч", roles)
        self.assertIn("судья", roles)
        teams = {row["team"] for row in players}
        self.assertIn("команда A", teams)
        self.assertIn("команда B", teams)


if __name__ == "__main__":
    unittest.main()
