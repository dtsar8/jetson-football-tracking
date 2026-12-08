import unittest

from app.classify import classify_name
from app.metrics import Det, MatchAccumulator, TrackState, build_report
from app.teams import TeamBook


def player(track_id, x):
    return Det(track_id, (x, 0, x + 20, 40), "игрок", "полевой")


def ball(x):
    return Det(99, (x, 10, x + 8, 18), "мяч", "мяч")


class MetricsTest(unittest.TestCase):
    def test_distance_skips_long_gap(self):
        acc = MatchAccumulator()
        acc.update([player(1, 0)], 0.0, 300)
        acc.update([player(1, 3)], 0.5, 300)
        acc.update([player(1, 500)], 2.0, 300)
        self.assertAlmostEqual(acc.states[1].distance_px, 3.0)
        self.assertEqual(acc.states[1].zone_counts["левая треть"], 2)
        self.assertEqual(acc.states[1].zone_counts["правая треть"], 1)

    def test_pass_then_reset_after_lost_ball(self):
        acc = MatchAccumulator()
        acc.update([player(1, 0), ball(4)], 0.0, 300)
        acc.update([player(1, 0), ball(4)], 0.1, 300)
        acc.update([player(1, 0), player(2, 100), ball(104)], 0.2, 300)
        acc.update([player(1, 0), player(2, 100), ball(104)], 0.3, 300)
        self.assertEqual(acc.possession.passes, [{"from": 1, "to": 2, "t": 0.3}])

        acc.update([player(2, 100)], 0.4, 300)
        acc.update([player(3, 200), ball(204)], 2.2, 300)
        acc.update([player(3, 200), ball(204)], 2.3, 300)
        self.assertEqual(len(acc.possession.passes), 1)
        self.assertEqual(acc.states[3].passes_received, 0)
        self.assertGreater(acc.states[3].possession_frames, 0)
        self.assertEqual(acc.states[1].touches, 1)
        self.assertEqual(acc.states[2].touches, 1)
        self.assertEqual(acc.states[3].touches, 1)

    def test_activity_is_relative_inside_clip(self):
        acc = MatchAccumulator()
        acc.update([player(1, 0)], 0.0, 300)
        acc.update([player(1, 10), player(2, 200)], 0.5, 300)
        acc.states[1].possession_frames = 4
        acc.states[2].possession_frames = 0
        report = build_report(
            acc,
            video={"fps": 2},
            frame_dt=0.5,
            meters_per_pixel=0.1,
            detector_name="test",
            limitations=[],
        )
        by_id = {row["track_id"]: row for row in report["players"]}
        self.assertEqual(by_id[1]["activity"], 100)
        self.assertLess(by_id[2]["activity"], 100)
        self.assertIn("distance_m", by_id[1])
        self.assertEqual(by_id[1]["distance_km"], 0.001)
        self.assertEqual(by_id[1]["touches"], 0)
        self.assertEqual(by_id[1]["role"], "полевой")

    def test_goalkeeper_counts_as_player(self):
        self.assertEqual(classify_name("goalkeeper"), ("игрок", "вратарь"))
        self.assertEqual(classify_name("sports ball"), ("мяч", "мяч"))
        self.assertEqual(classify_name("person"), ("игрок", "полевой"))
        self.assertIsNone(classify_name("car"))

    def test_teams_split_red_and_blue(self):
        book = TeamBook()
        book.add(1, (210, 40, 30))
        book.add(2, (30, 40, 210))
        book.add(3, (30, 180, 40))
        states = {
            1: TrackState(1, "игрок", "полевой", "не определена"),
            2: TrackState(2, "игрок", "полевой", "не определена"),
            3: TrackState(3, "игрок", "полевой", "не определена"),
        }
        book.assign(states)
        self.assertEqual(states[2].team, "команда A")
        self.assertEqual(states[1].team, "команда B")
        self.assertEqual(states[3].team, "не определена")


if __name__ == "__main__":
    unittest.main()
