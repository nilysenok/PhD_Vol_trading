"""HARJ-K5: правило выбора (карточка круга 5, разд. 4; круга 3, 4.1; слова владельца ZHURNAL.md:120). Full служит только воротами (коридор ±5 % цели, границы включаются). Множество — 28 клеток корневой решётки
кругов 3–5: A = {допущена и в коридоре на всех трёх}; A не пусто — наименьший R = Σ_h М17 dev / T_h; равенство R (dev окон 6 и 7 лет тождествен расширяющемуся) — меньше параметров на тикер, затем более длинное
окно, затем пересекающиеся окна компонент (`t[id]["tie"]`), затем порядок таблицы. Среди попавших по full никто не ранжируется. A пусто — две картины по ВСЕМ ступеням кругов 3–5 (`t_all`)."""
from __future__ import annotations

from models_v2.gl3v.harj_k3 import k3_spec as S3

H, TARGET, CORRIDOR = S3.HORIZONS, S3.TARGET, S3.CORRIDOR
R_DIGITS = 12  # R равны, если совпали до 12 знаков (тождественный dev не расходится на шум округления)


def in_corridor(h: int, q: float) -> bool:
    lo, hi = CORRIDOR[h]
    return lo <= q <= hi


def r_key(dev: dict) -> float:
    return sum(dev[h] / TARGET[h] for h in H)


def _rank(t: dict, sid: str, h: int | None = None) -> tuple:
    r = t[sid]["dev"][h] if h else r_key(t[sid]["dev"])
    return (round(r, R_DIGITS), *t[sid]["tie"], t[sid]["order"])


def _nearest(t: dict, ids: list, h: int) -> dict:
    lo, hi = CORRIDOR[h]
    up = [i for i in ids if t[i]["full"][h] > hi]
    dn = [i for i in ids if t[i]["full"][h] < lo]
    return {"above": min(up, key=lambda i: t[i]["full"][h]) if up else None, "below": max(dn, key=lambda i: t[i]["full"][h]) if dn else None}


def pictures(t: dict) -> dict:
    """Картины 1 и 2 по таблице `t` (допущенные ступени)."""
    adm = [i for i in t if t[i]["adm"]]
    inn = {i: {h: in_corridor(h, t[i]["full"][h]) for h in H} for i in adm}
    pic1 = {}
    for h in H:
        Ah = [i for i in adm if inn[i][h]]
        pic1[h] = {"A_h": Ah, "chosen": min(Ah, key=lambda i: _rank(t, i, h)) if Ah else None, **(_nearest(t, adm, h) if not Ah else {"above": None, "below": None})}
    m = {i: sum(inn[i].values()) for i in adm}
    top = max(m.values()) if m else 0
    B = [i for i in adm if m[i] == top]
    ch = min(B, key=lambda i: _rank(t, i)) if B else None
    return {"pic1": pic1, "pic2": {"m": top, "B": B, "chosen": ch, "misses": {h: CORRIDOR[h] for h in H if ch and not inn[ch][h]}}}


def select(t28: dict, t_all: dict | None = None) -> dict:
    """`t[id] = {adm, dev: {h: М17}, full: {h: М17}, param, order, tie}`. Возвращает {'A': ids попавших на всех трёх (из 28 клеток), 'single': id | None, 'pic1': …, 'pic2': …}; картины — только при пустом A."""
    adm = [i for i in t28 if t28[i]["adm"]]
    A = [i for i in adm if all(in_corridor(h, t28[i]["full"][h]) for h in H)]
    if A:
        return {"A": A, "single": min(A, key=lambda i: _rank(t28, i)), "pic1": None, "pic2": None}
    return {"A": [], "single": None, **pictures(t_all if t_all is not None else t28)}
