"""HARJ-K3: правило выбора (карточка круга 3, разд. 4.1; слова владельца ZHURNAL.md:120). Full служит только воротами (коридор ±5 % цели, границы включаются); среди попавших выбор по dev:
R(s) = Σ_h М17 dev(s, h) / T_h; равенство — меньше параметров на тикер, затем порядок таблицы. Если одной ступени на все горизонты нет — картина 1 (лучшая по dev на каждом горизонте среди попавших) и картина 2 (больше всего горизонтов в коридоре, затем R)."""
from __future__ import annotations

from . import k3_spec as S


def in_corridor(h: int, q: float) -> bool:
    lo, hi = S.CORRIDOR[h]
    return lo <= q <= hi


def r_key(dev: dict) -> float:
    return sum(dev[h] / S.TARGET[h] for h in S.HORIZONS)


def _rank(t: dict, sid: str, h: int | None = None) -> tuple:
    r = t[sid]["dev"][h] if h else r_key(t[sid]["dev"])
    return (r, t[sid]["param"], t[sid]["order"])


def _nearest(t: dict, ids: list, h: int) -> dict:
    lo, hi = S.CORRIDOR[h]
    up = [i for i in ids if t[i]["full"][h] > hi]
    dn = [i for i in ids if t[i]["full"][h] < lo]
    return {"above": min(up, key=lambda i: t[i]["full"][h]) if up else None, "below": max(dn, key=lambda i: t[i]["full"][h]) if dn else None}


def select(t: dict) -> dict:
    """`t[id] = {adm: bool, dev: {h: М17}, full: {h: М17}, param: int, order: int}`. Возвращает {'A': ids попавших на всех трёх, 'single': id | None, 'pic1': {h: …}, 'pic2': …}."""
    adm = [i for i in t if t[i]["adm"]]
    inn = {i: {h: in_corridor(h, t[i]["full"][h]) for h in S.HORIZONS} for i in adm}
    A = [i for i in adm if all(inn[i].values())]
    if A:
        return {"A": A, "single": min(A, key=lambda i: _rank(t, i)), "pic1": None, "pic2": None}
    pic1 = {}
    for h in S.HORIZONS:
        Ah = [i for i in adm if inn[i][h]]
        pic1[h] = {"A_h": Ah, "chosen": min(Ah, key=lambda i: _rank(t, i, h)) if Ah else None, **(_nearest(t, adm, h) if not Ah else {"above": None, "below": None})}
    m = {i: sum(inn[i].values()) for i in adm}
    top = max(m.values()) if m else 0
    B = [i for i in adm if m[i] == top]
    pic2 = {"m": top, "B": B, "chosen": min(B, key=lambda i: _rank(t, i)) if B else None, "misses": {h: S.CORRIDOR[h] for h in S.HORIZONS if B and not inn[min(B, key=lambda i: _rank(t, i))][h]}}
    return {"A": [], "single": None, "pic1": pic1, "pic2": pic2}
