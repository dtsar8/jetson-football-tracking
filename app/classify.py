"""Имена классов детектора -> роли учёта.

Вратаря считаем игроком: в исходной статье из-за редкого класса
его трек вели вместе с полевыми.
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
