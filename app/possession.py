from dataclasses import dataclass, field


@dataclass
class PossessionTracker:
    """Tracks whichever player is currently closest to the ball.

    A possession change is only confirmed on the second consecutive
    frame; otherwise a single missed detection would draw a false pass.
    If the ball is missing for longer than reset_gap_s, the pass chain
    is reset.
    """

    confirm_frames: int = 2
    reset_gap_s: float = 1.5
    holder: int | None = None
    pending: int | None = None
    pending_n: int = 0
    last_ball_t: float | None = None
    passes: list = field(default_factory=list)

    def step(self, t: float, nearest_player_id: int | None, states: dict) -> None:
        if nearest_player_id is None and self.last_ball_t is None:
            return
        if nearest_player_id is None:
            return

        if self.last_ball_t is not None and (t - self.last_ball_t) > self.reset_gap_s:
            self.holder = None
            self.pending = None
            self.pending_n = 0
        self.last_ball_t = t

        raw = nearest_player_id
        if raw == self.holder:
            self.pending = None
            self.pending_n = 0
            states[raw].possession_frames += 1
            return

        if raw == self.pending:
            self.pending_n += 1
        else:
            self.pending = raw
            self.pending_n = 1

        if self.pending_n >= self.confirm_frames:
            new_id = self.pending
            if self.holder is not None and self.holder != new_id:
                self.passes.append({"from": self.holder, "to": new_id, "t": round(t, 3)})
                states[self.holder].passes_made += 1
                states[new_id].passes_received += 1
            if self.holder != new_id:
                states[new_id].touches += 1
            self.holder = new_id
            states[new_id].possession_frames += 1
            self.pending = None
            self.pending_n = 0
        elif self.holder is not None:
            states[self.holder].possession_frames += 1
