"""Общая модель по всем бумагам (I120 для h1, XL6·К1 для h5, L6 для h22) — числа ИЗ csv листа spec, ничего не пересчитывается.

Источники: S2_ITOG.csv (М17 full и строгое окно, D1), S2_2019.csv (М17 2019), S2_GODY.csv (М17 по годам, основное окно), S2_BUMAGI.csv
(потеря по бумагам, full, основное окно). Окна: «osn» — как в их отчёте, «strog» — строгое (цель не позже 31.12.2025), как у версий по тикерам.
Окно 2019 цели из 2026 года не содержит — для обоих окон одно число. Чего нет в csv, в словаре отсутствует (отчёт пишет «нет в csv»).
Справка: UPR8.XG5.I5 (действует в R14 для h5), строка T0 (dev считается из ячеек, full не открыт).
"""
from __future__ import annotations

import csv
from pathlib import Path

SPEC = {1: "UPR8.XG1.I120", 5: "LAD.XG5.XL6.К1", 22: "UPR8.XG22.L6"}
I5 = "UPR8.XG5.I5"
WINS = ("osn", "strog")
WIN_NAMES = {"osn": "основное окно", "strog": "строгое окно"}  # основное — как в отчёте спецификации (n_rows), строгое — цель не позже 31.12.2025


def rows(path: Path) -> list:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _one(table: list, spec: str, spec_id: str, h: int):
    got = [r for r in table if r["spec"] == spec and r["spec_id"] == spec_id and int(r["h"]) == h]
    return got[0] if got else None


def _put(out: dict, key: str, spec: str, spec_id: str, h: int, itog: list, y19: list) -> None:
    """Числа одной версии: M17 full (osn / strog), D1 (osn / strog), M17 2019."""
    a, b = _one(itog, spec, spec_id, h), _one(y19, spec, spec_id, h)
    for w, col, d1 in (("osn", "M17", "D1"), ("strog", "M17_strict", "D1_strict")):
        if a is not None and a.get(col):
            out[key]["fact"][w][("full", h)] = float(a[col])
            out[key]["d1"][w][h] = float(a[d1])
        if b is not None:
            out[key]["fact"][w][("test2019", h)] = float(b["M17_2019"])


def load(ctx) -> dict:
    """{"main": {fact: {окно: {(окно_счёта, h): М17}}, d1: {окно: {h: D1}}}, "i5": то же для h5, "gody": {h: {год: М17 года}},
    "tik_full": {h: {бумага: QLIKE}}, "m16_full": {h: М16 без IRAO}} — по тому, что есть в csv."""
    itog, y19, gody, bum = rows(ctx.s2itog), rows(ctx.s2_2019), rows(ctx.s2_gody), rows(ctx.s2_bumagi)
    out = {k: {"fact": {w: {} for w in WINS}, "d1": {w: {} for w in WINS}} for k in ("main", "i5")}
    out.update({"gody": {}, "tik_full": {}, "m16_full": {}})
    for h, sid in SPEC.items():
        _put(out, "main", "cur", sid, h, itog, y19)
        g = {int(r["year"]): float(r["m17_year"]) for r in gody if r["spec"] == "cur" and r["spec_id"] == sid and int(r["h"]) == h}
        t = {r["ticker"]: float(r["q_cur"]) for r in bum if int(r["h"]) == h}
        if g:
            out["gody"][h] = g
        if t:
            out["tik_full"][h] = t
            out["m16_full"][h] = sum(v for k, v in t.items() if k != "IRAO") / sum(1 for k in t if k != "IRAO")
    _put(out, "i5", "cur_i5", I5, 5, itog, y19)
    return out


def complete(fact: dict) -> bool:
    return all((w, h) in fact for w in ("full", "test2019") for h in SPEC)
