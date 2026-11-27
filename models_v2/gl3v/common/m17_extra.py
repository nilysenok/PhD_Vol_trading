"""Дополнения сводки М17 (Р2-B): строгое окно dev, кризис по протоколу, строка «без сессий выходного дня».

Строгий dev (толкование (18)): строки с t⁺ ≤ 31.12.2021 — ключи (дата, бумага) пар dev-панели `data.load('dev')` (цели считаются после отсечки,
`assert_scope`), а не «год даты прогноза 2017–2021». Кризис (19): весь 2020 год и 24.02–24.03.2022 по дате прогноза; весь 2022 год — дополнительный срез
(он остаётся в `m17.CRISES`). Строка «без сессий выходного дня» (8) — только справочно: строки с датой прогноза в субботу и воскресенье исключаются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, m17

CRISIS_WIN = (pd.Timestamp("2022-02-24"), pd.Timestamp("2022-03-24"))
_KEYS: dict = {}


def strict_keys(h: int) -> pd.MultiIndex:
    """Ключи (дата, бумага) dev-пар горизонта h с RV > 0 и датой ≥ 2017 (2016 — прогрев); t⁺ ≤ 31.12.2021 по построению панели."""
    if h not in _KEYS:
        p = data.pairs(data.load("dev"), h)
        p = p[(p["y"] > 0) & (p["date"].dt.year >= 2017) & (p["tp"] <= data.CUT["dev"])]
        _KEYS[h] = pd.MultiIndex.from_frame(p[["date", "ticker"]])
    return _KEYS[h]


def strict(L: pd.DataFrame, h: int) -> pd.DataFrame:
    """Строки `L` из строгого окна dev горизонта h."""
    return L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(strict_keys(h))]


def _m17_of(L: pd.DataFrame, years) -> float:
    try:
        return float(m17.m17(m17.per_ticker(L, ["a"], years))["a"])
    except m17.M17Refusal:
        return float("nan")


def extra_cols(L: pd.DataFrame, years) -> dict:
    """М17 без сессий выходного дня и срезы окна 24.02–24.03.2022 (кадр L с датой; без даты — пустой словарь)."""
    if "date" not in L.columns:
        return {}
    sub = L[L["year"].isin(list(years))]
    wk = sub["date"].dt.dayofweek >= 5
    win = sub["date"].between(*CRISIS_WIN)
    nan = float("nan")
    return {"n_weekend": int(wk.sum()), "M17_no_weekend": _m17_of(sub[~wk], years), "n_crisis_win": int(win.sum()),
            "crisis_win_drop": _m17_of(sub[~win], years) if win.any() else nan,
            "crisis_win_only": _m17_of(sub[win], years) if win.any() else nan}


def _f(x, nd: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def extra_table(rows) -> list:
    """Таблица срезов по протоколу и без выходных: `rows` — (подпись, окно, строка M17_ALL)."""
    out = ["| ряд | окно | М17 | без окна 24.02–24.03.2022 | только окно 24.02–24.03.2022 (строк) | без сессий выходного дня (исключено строк) |",
           "|---|---|---|---|---|---|"]
    for label, w, r in rows:
        out.append(f"| {label} | {w} | {_f(r['M17'])} | {_f(r.get('crisis_win_drop'))} | {_f(r.get('crisis_win_only'))} ({int(r.get('n_crisis_win', 0))}) | "
                   f"{_f(r.get('M17_no_weekend'))} ({int(r.get('n_weekend', 0))}) |")
    return out + [""]
