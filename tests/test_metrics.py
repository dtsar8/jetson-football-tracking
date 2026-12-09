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


class ShotsAndSpeedTest(unittest.TestCase):
    W, H = 1000.0, 400.0

    def run_frames(self, ball_xs, player_x=500, dt=0.04):
        acc = MatchAccumulator()
        for i, bx in enumerate(ball_xs):
            items = [Det(1, (player_x, 170, player_x + 20, 230), "игрок", "полевой")]
            if bx is not None:
                items.append(Det(99, (bx, 196, bx + 8, 204), "мяч", "мяч"))
            acc.update(items, i * dt, self.W, self.H)
        return acc

    def test_fast_ball_into_goal_zone_is_shot(self):
        # 3 кадра у игрока, потом 0.4 с полёт вправо до края (≈1100 px/s > 0.25 W/s)
        xs = [505, 505, 505] + [520 + 45 * k for k in range(1, 11)]
        acc = self.run_frames(xs)
        self.assertEqual(acc.states[1].shots, 1)
        self.assertEqual(len(acc.shots), 1)

    def test_ball_stopping_midfield_is_not_shot(self):
        xs = [505, 505, 505] + [520 + 30 * k for k in range(1, 8)] + [730] * 10
        self.assertEqual(self.run_frames(xs).states[1].shots, 0)

    def test_min_max_speed_over_1s_windows(self):
        acc = MatchAccumulator()
        x = 0.0
        for i in range(76):   # 3 с по 25 к/с: 1 с стоит, 1 с 100 px/s, 1 с 300 px/s
            t = i * 0.04
            x += 0 if t <= 1.0 else (4 if t <= 2.0 else 12)
            acc.update([Det(1, (x, 0, x + 20, 40), "игрок", "полевой")], t, self.W, self.H)
        st = acc.states[1]
        self.assertLess(st.min_speed_px_s, 10)
        self.assertAlmostEqual(st.max_speed_px_s, 300, delta=15)

    def test_track_jump_is_rejected(self):
        acc = MatchAccumulator(max_step_px_s=200.0)
        for i, x in enumerate([0, 4, 8, 600, 604]):   # 600 px за 0.04 с = перескок
            acc.update([Det(1, (x, 0, x + 20, 40), "игрок", "полевой")], i * 0.04, self.W, self.H)
        self.assertEqual(acc.rejected_steps, 1)
        self.assertAlmostEqual(acc.states[1].distance_px, 12.0)

    def test_camera_pan_is_not_running(self):
        # игрок стоит на поле, камера едет: в кадре он смещается на 10 px/кадр, offset столько же
        acc = MatchAccumulator()
        for i in range(30):
            x = 500 - 10 * i
            acc.update([Det(1, (x, 0, x + 20, 40), "игрок", "полевой")], i * 0.04, self.W, self.H,
                       cam_offset=(-10.0 * i, 0.0))
        self.assertAlmostEqual(acc.states[1].distance_px, 0.0)


if __name__ == "__main__":
    unittest.main()
