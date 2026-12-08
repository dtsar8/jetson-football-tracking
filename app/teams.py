"""Две команды по цвету футболки. Без sklearn: на клипе игроков мало."""


def _mean(colors: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    n = len(colors)
    return tuple(sum(c[i] for c in colors) / n for i in range(3))


def _dist(a, b) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


def kmeans2(points: list[tuple[float, float, float]], iters: int = 12):
    c0 = points[0]
    c1 = max(points, key=lambda p: _dist(p, c0))
    if _dist(c0, c1) < 1e-6:
        return [0] * len(points), [c0, c1]
    labels = [0] * len(points)
    for _ in range(iters):
        labels = [0 if _dist(p, c0) <= _dist(p, c1) else 1 for p in points]
        g0 = [p for p, lab in zip(points, labels) if lab == 0]
        g1 = [p for p, lab in zip(points, labels) if lab == 1]
        if g0:
            c0 = _mean(g0)
        if g1:
            c1 = _mean(g1)
    return labels, [c0, c1]


def _is_grass(bgr: tuple[float, float, float]) -> bool:
    b, g, r = bgr
    return g > r + 12 and g > b + 12


class TeamBook:
    def __init__(self) -> None:
        self.samples: dict[int, list[tuple[float, float, float]]] = {}

    def add(self, track_id: int, bgr: tuple[float, float, float] | None) -> None:
        if bgr is None or _is_grass(bgr):
            return
        bucket = self.samples.setdefault(track_id, [])
        if len(bucket) < 15:
            bucket.append(bgr)

    def assign(self, states: dict) -> None:
        ids: list[int] = []
        means: list[tuple[float, float, float]] = []
        for track_id, colors in self.samples.items():
            state = states.get(track_id)
            if state is None or state.label != "игрок" or not colors:
                continue
            ids.append(track_id)
            means.append(_mean(colors))
        if not ids:
            return
        if len(ids) == 1:
            states[ids[0]].team = "команда A"
            states[ids[0]].color = means[0]
            return
        labels, centers = kmeans2(means)
        # Имя команды стабильно: более красная футболка -> команда A.
        # order[0] - индекс более красного центра, его называем командой A.
        order = sorted((0, 1), key=lambda i: centers[i][2] - centers[i][0], reverse=True)
        names = {order[0]: "команда A", order[1]: "команда B"}
        for track_id, label, mean in zip(ids, labels, means):
            states[track_id].team = names[label]
            states[track_id].color = mean
