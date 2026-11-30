"""Одна клетка «модель × горизонт» таблицы 3.6 — одно число (Р7-SVOD10): текущая (рекомендованная), лучшая (точная), печать — отдельными подписанными столбцами.

Числа — только из снимка манифестов FIX (`TAB3_SNAPSHOT.json`, класс № 178): М17 full на ключах FIX, 4 знака. «Итоговый» столбец таблицы 3.6 — М17 на общих ключах семи рядов
и с этими числами не смешивается. Номер выпуска — поле `release` манифеста в снимке.
"""
from __future__ import annotations

from . import snap as S, spec
from .readers import Inputs
from .tabs_full import HLAB, _exact

COLS = ("модель", "h", "текущая М17 full (рекомендованная)", "версия текущей", "лучшая М17 full (точная)", "версия лучшей", "цель", "достигнута (текущая ≤ цели)",
        "печать диссертации (табл. 3.7, full D1; не М17)", "выпуск FIX")
KL = lambda s: s.replace("KL", "КЛ")


def _lab(v: dict) -> str:
    return f"{v['series_id']}, {KL(v['kl'])}"


def release(snap: dict) -> str:
    rel = {snap["fix"][str(h)].get("release") for h in spec.HS}
    return f"R{rel.pop()}" if len(rel) == 1 and None not in rel else "не записан в снимке (нужен --write)"


def rows(inp: Inputs, snap: dict) -> list:
    """12 строк: HAR-J, XGBoost, LightGBM — по версиям манифеста; гибрид — канал блока `hybrid` (текущая = лучшая)."""
    out, rel = [], release(snap)
    for m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
        for h in spec.HS:
            goal = spec.TARGETS[(m, h)]
            if m == "Гибрид":
                b = snap[f"hyb_h{h}"]
                cur = best = b["m17_full"]
                lc = lb = f"{b['id']}, {KL(b['kl'])}"
            else:
                rc, ex = S.pick(snap, m, h), _exact(snap, m, h)
                cur, best, lc, lb = rc["m17_full_cal"], ex["m17_full_cal"], _lab(rc), _lab(ex)
            out.append(dict(zip(COLS, (m, h, cur, lc, best, lb, goal, "да" if cur <= goal else "нет", inp.o("3.7", HLAB[m], f"H = {h}"), rel))))
    return out
