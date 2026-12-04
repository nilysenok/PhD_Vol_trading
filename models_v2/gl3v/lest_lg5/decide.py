"""Лестница LG5: таблица решения — чистые функции от чисел ступени (тесты на синтетике, мутанты параметрами).

В2 (действует) = ворота цели на full + пороги устойчивости на dev против базы K2 (четыре строки; все границы включительно, пустое окно кризиса — не проходит). Пороги читаются из
`upr8/spec.py` (`LIM_PCT`, `MIN_TICKERS`, `MIN_YEARS`, `GATE_WINDOW`), не копируются. В1 (только ворота) и В3 (против точной, пороги 3 % / 4 % / 1 %) — справочно, на выбор не влияют.
Выбранная — первая снизу из допущенных, прошедшая все четыре строки В2.
"""
from __future__ import annotations

from models_v2.gl3v.upr8 import spec as U

B3_YEAR, B3_TICKER, B3_CRISIS = 3.0, 4.0, 1.0  # справочно (карточка § 6, В3: 1,03 / 1,04 / 1,01 от точной)
ROWS = ("gate", "tickers", "years", "crisis")


def b2(st: dict, gate: float, *, gate_key: str = "m17_full", lim: float | None = None, min_t: int | None = None, min_y: int | None = None) -> dict:
    """Четыре строки В2 для ступени `st` (поля m17_full, m17_dev, tickers_ok, years_ok, crisis_pct). Параметры по умолчанию — из `upr8/spec.py`; подмена — только в тестах-мутантах."""
    lim = U.LIM_PCT if lim is None else lim
    min_t = U.MIN_TICKERS if min_t is None else min_t
    min_y = U.MIN_YEARS if min_y is None else min_y
    cr = st["crisis_pct"]
    r = {"gate": bool(st[gate_key] <= gate), "tickers": bool(st["tickers_ok"] >= min_t), "years": bool(st["years_ok"] >= min_y), "crisis": bool(cr is not None and cr <= lim)}
    r["pass"] = all(r[k] for k in ROWS)
    return r


def b1(st: dict, gate: float) -> bool:
    """В1 (справочно): только ворота full."""
    return bool(st["m17_full"] <= gate)


def b3(st: dict, gate: float) -> dict:
    """В3 (справочно): ворота + потеря против точной по годам ≤ 3 %, по бумагам ≤ 4 %, кризис ≤ 1 %."""
    ey, et, ec = st["exact_years"], st["exact_tickers"], st["exact_crisis_pct"]
    r = {"gate": b1(st, gate), "years": bool(ey and max(ey.values()) <= B3_YEAR), "tickers": bool(et and max(et.values()) <= B3_TICKER), "crisis": bool(ec is not None and ec <= B3_CRISIS)}
    r["pass"] = all(r[k] for k in ("gate", "years", "tickers", "crisis"))
    return r


def first(stats: list, ok) -> dict | None:
    """Первая снизу ступень (список уже в порядке обхода), для которой `ok(st)` истинно и которая допущена к выбору."""
    return next((s for s in stats if s.get("admitted", True) and ok(s)), None)


def decision(stats: list, gate: float) -> dict:
    """В2 — выбор; В1, В3 — справочно. Ступень — первая в порядке обхода, прошедшая условие своего критерия."""
    return {"B2": first(stats, lambda s: b2(s, gate)["pass"]), "B1": first(stats, lambda s: b1(s, gate)), "B3": first(stats, lambda s: b3(s, gate)["pass"])}
