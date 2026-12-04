"""Выбор ступени по правилу карточки п. 0.11 (слова владельца X-009), кодом.

Все шесть чисел в коридоре → лучшая по среднему рангу М17 dev трёх горизонтов (ранг среди попадающих; равенство — меньше входов,
затем имя). Иначе для каждого h — лучшая по М17 dev среди попадающих по двум числам своего h; нет таких — «нет попадающих» и ближайшая
по максимуму |отклонения|. Отбор — только по dev; full и 2019 дают лишь допуск в коридор. Общая модель Т0 — справка, не кандидат.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .otchet_metrika import WINDOWS, in_band, otkl

HS = (1, 5, 22)
N_BY_KIND = {"ALL": 234, "OWN": 23, "X122": 122}  # карточка п. 0.2, 1 (Т3а — 23, Т3б — 122)


def n_inputs(stage: str) -> int:
    from .consts import STAGES
    return N_BY_KIND[STAGES[stage][0]]


@dataclass
class Cand:
    key: tuple  # (ступень, форма)
    n_inputs: int
    dev: dict  # h -> М17 dev
    fact: dict  # (окно, h) -> М17 окна
    pooled: bool = False
    extra: dict = field(default_factory=dict)


def hits(c: Cand, targets: dict, hs=HS) -> bool:
    return all(in_band(c.fact[(w, h)], targets[(w, h)]) for h in hs for w in WINDOWS)


def worst(c: Cand, targets: dict, hs=HS) -> float:
    """Максимум |отклонения от цели| по числам горизонтов `hs` (доля)."""
    return max(abs(otkl(c.fact[(w, h)], targets[(w, h)])) for h in hs for w in WINDOWS)


def mean_rank(c: Cand, group: list) -> float:
    """Средний по h ранг М17 dev среди `group` (1 + число строго лучших)."""
    return sum(1 + sum(1 for o in group if o.dev[h] < c.dev[h]) for h in HS) / len(HS)


def _first(group: list, key) -> Cand:
    return min(group, key=key)


def select(cands: list, targets: dict) -> dict:
    """{"obshchaya": Cand|None, "blizhajshaya": Cand|None, "po_h": {h: Cand|None}, "blizhajshaya_h": {h: Cand}, "n_obshchih": int}."""
    pool = [c for c in cands if not c.pooled]
    res = {"obshchaya": None, "blizhajshaya": None, "po_h": {}, "blizhajshaya_h": {}, "n_obshchih": 0}
    if not pool:
        return res
    allin = [c for c in pool if hits(c, targets)]
    res["n_obshchih"] = len(allin)
    if allin:
        res["obshchaya"] = _first(allin, lambda c: (mean_rank(c, allin), c.n_inputs, c.key))
    else:
        res["blizhajshaya"] = _first(pool, lambda c: (worst(c, targets), c.n_inputs, c.key))
    for h in HS:
        ok = [c for c in pool if hits(c, targets, (h,))]
        res["po_h"][h] = _first(ok, lambda c: (c.dev[h], c.n_inputs, c.key)) if ok else None
        res.setdefault("n_h", {})[h] = len(ok)
        res["blizhajshaya_h"][h] = _first(pool, lambda c: (worst(c, targets, (h,)), c.n_inputs, c.key))
    return res
