"""Detector class names -> accounting roles.

We consider the goalkeeper as a player: in the original article due to the rare class
its track was taken together with field players.
"""

BALL_NAMES = {"sports ball", "ball", "football", "soccer ball"}
REF_NAMES = {"referee", "ref", "official"}
GK_NAMES = {"goalkeeper", "goal keeper", "goalie", "gk"}
PLAYER_NAMES = {"person", "player", "football player", "soccer player"}


def classify_name(raw_name: str) -> tuple[str, str] | None:
    name = raw_name.strip().lower().replace("_", " ")
    if name in BALL_NAMES:
        return "мяч", "мяч"
    if name in REF_NAMES:
        return "судья", "судья"
    if name in GK_NAMES:
        return "игрок", "вратарь"
    if name in PLAYER_NAMES:
        return "игрок", "полевой"
    return None
