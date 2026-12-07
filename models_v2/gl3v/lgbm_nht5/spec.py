"""В29-T19E: кандидаты (28), пути, правило выбора. Карточка — `docs/plany/lgbm/nh/t19e/KARTOCHKA.md` (записана до первого счёта; список и правило не меняются).

Кандидат = смесь членов (подмножество N, P, O, PO с хотя бы одним членом с HAR-J) × без `S` / со слоем `S` (имя `<смесь>` / `<смесь>_S`).
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[3]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root)
OUT = REPO / "data/regen/gl3v_lgbm/nh/t19e"
DOC = REPO / "docs/plany/lgbm/nh/t19e"
VOROTA = REPO / "docs/plany/lgbm/VOROTA.csv"
MEMBERS = ("N", "P", "O", "PO")
SEEDS = (42, 43, 44)
TIE_REL = 1e-3  # разность меньше 0,1 % от наименьшей М17 — равенство
GOAL_H5 = 0.372
OPENED = "P"  # уже открытая в круге 3 (тест 0,377776)
KNOWN_TOL = 1e-12
KNOWN_ROWS = 4233
WIDTH = 60


class Cand(NamedTuple):
    members: tuple
    s: bool

    @property
    def name(self) -> str:
        return "+".join(self.members) + ("_S" if self.s else "")


def candidates() -> list:
    """28 кандидатов: по числу членов, затем в порядке N, P, O, PO; без `S` раньше `S`."""
    mixes = [c for k in range(1, len(MEMBERS) + 1) for c in itertools.combinations(MEMBERS, k) if c != ("N",)]
    return [Cand(m, s) for m in mixes for s in (False, True)]


def by_name(name: str) -> Cand:
    for c in candidates():
        if c.name == name:
            return c
    raise KeyError(f"кандидата {name!r} нет в списке из 28")


def gate_id(name: str) -> str:
    return f"H5-T2.{name}.t19"


def select(scores: dict) -> Cand:
    """Наименьшая М17 валидации 2018; в пределах 0,1 % от наименьшей — меньше членов, затем без `S`, затем меньшая М17. Видит только оценки (по имени кандидата)."""
    cs = {c.name: c for c in candidates()}
    if set(scores) != set(cs):
        raise ValueError("оценки нужны ровно по 28 кандидатам")
    best = min(scores.values())
    group = [n for n, v in scores.items() if v <= best * (1.0 + TIE_REL)]
    return cs[min(group, key=lambda n: (len(cs[n].members), cs[n].s, scores[n]))]
