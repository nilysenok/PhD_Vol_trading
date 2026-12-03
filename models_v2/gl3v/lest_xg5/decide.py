"""Решение по В2 (действует) и справочные В1, В3 для лестницы XG5. Чистые функции от таблиц потерь и чисел; пороги — из `spec` (то есть из `upr8/spec.py` и карточки).

В2 = ворота (М17 full ≤ 0,97 × цель) + пороги устойчивости на dev против базы K2 (бумаги ≥ 14 из 17, годы ≥ 4 из 5, кризис 2020-02…04 ≤ 1,0 %), все границы включительно;
без условия (42). В1 — только ворота (справочно). В3 — провал > 4,5 % против D1 (справочно). Выбор — первая снизу ступень, прошедшая все условия; ступени между собой по full не сравниваются (№ 213).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.upr8 import evalr as E

from . import spec as S

THR = {"lim": S.LIM_PCT, "tickers": S.MIN_TICKERS, "years": S.MIN_YEARS, "b3_fail": S.B3_FAIL_PCT, "b3_tickers": S.B3_MAX_TICKERS}


def own_m17(frames: list, window: str) -> float:
    """М17 ряда (зёрна усредняются в потерях) в окне dev | full — одно определение `common.m17`; окно обязано быть покрыто целиком."""
    L = core.pair_losses(frames, frames, S.H, window)
    core.require_years(L, window)
    return float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS[window]))["a"])


def loss_table(fin: list, ref: list, window: str) -> pd.DataFrame:
    L = core.pair_losses(fin, ref, S.H, window)
    core.require_years(L, window)
    return L


def pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def count_ok(values: dict, lim: float | None = None) -> int:
    """Число бумаг (лет) с потерей ≤ lim (включительно)."""
    lim = THR["lim"] if lim is None else lim
    return int(sum(v <= lim for v in values.values()))


def measures(L: pd.DataFrame) -> dict:
    """Величины устойчивости на dev против базы таблицы L (a — кандидат, b — база): потери по бумагам и годам, окно кризиса, общая потеря М17."""
    st, cr = E.stability(L), E.crisis(L)[S.GATE_WINDOW]
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    return {"tickers": st["tickers"], "years": st["years"], "tickers_ok": count_ok(st["tickers"]), "years_ok": count_ok(st["years"]), "crisis": cr,
            "max_ticker": max(st["tickers"].values()), "max_year": max(st["years"].values()), "loss_pct": pct(float(tk["a"].mean()), float(tk["b"].mean()))}


def gate_value(row: dict):
    """Величина для ворот: М17 full (ворота — на full; не dev)."""
    return row.get("m17_full")


def b2_flags(row: dict, gate: float | None = None) -> dict:
    """Условия В2 по одной строке (None — не посчитано: не проходит). Ключи: gate, tickers, years, crisis."""
    gate = S.gate() if gate is None else gate
    g = gate_value(row)
    cr = row["crisis"]
    return {"gate": None if g is None else bool(g <= gate), "tickers": row["tickers_ok"] >= THR["tickers"], "years": row["years_ok"] >= THR["years"],
            "crisis": bool(cr is not None and np.isfinite(cr) and cr <= THR["lim"])}


def b2_pass(row: dict, gate: float | None = None) -> bool:
    return all(v is True for v in b2_flags(row, gate).values())


def b1_pass(row: dict, gate: float | None = None) -> bool:
    """В1 (справочно): только ворота full."""
    f = b2_flags(row, gate)["gate"]
    return f is True


def b3_pass(d1: dict) -> bool:
    """В3 (справочно), опора D1: нет годов с потерей > 4,5 %, не более 3 бумаг из 17 с потерей > 4,5 %, кризис не провал."""
    ty = sum(v > THR["b3_fail"] for v in d1["years"].values())
    tt = sum(v > THR["b3_fail"] for v in d1["tickers"].values())
    cr = d1["crisis"]
    return bool(ty == 0 and tt <= THR["b3_tickers"] and cr is not None and cr <= THR["b3_fail"])


def first_passing(order: list, rows: dict, crit) -> str | None:
    """Первая снизу в порядке `order` (список id вариантов) строка, прошедшая критерий; выше не смотрим. Нет строки — пропуск (не считалась)."""
    for k in order:
        r = rows.get(k)
        if r is not None and r.get("admitted", True) and crit(r):  # не допущенная (без скачка) — контроль, на выбор не влияет
            return k
    return None


def b3_row(row: dict) -> bool:
    """В3 по строке: устойчивость против D1 (`row["d1"]`) и ворота full (общие для всех вариантов)."""
    return b1_pass(row) and b3_pass(row["d1"])


def select(order: list, rows: dict) -> dict:
    """Выбор по В2 и справочные В1, В3: первая допущенная ступень снизу (ключ карточки), прошедшая критерий."""
    return {"B2": first_passing(order, rows, b2_pass), "B1": first_passing(order, rows, b1_pass), "B3": first_passing(order, rows, b3_row)}


def reasons(row: dict, gate: float | None = None) -> list:
    """Почему вариант отвергнут по В2: перечень непройденных условий с числами (для отчёта)."""
    gate = S.gate() if gate is None else gate
    f, out = b2_flags(row, gate), []
    if f["gate"] is not True:
        out.append("ворота: full не считался" if f["gate"] is None else f"ворота: М17 full {row['m17_full']:.4f} > {gate:.4f}")
    if not f["tickers"]:
        out.append(f"бумаг {row['tickers_ok']} из 17 < {THR['tickers']}")
    if not f["years"]:
        out.append(f"лет {row['years_ok']} из 5 < {THR['years']}")
    if not f["crisis"]:
        out.append(f"кризис {row['crisis']:+.2f} % > {THR['lim']}")
    return out
