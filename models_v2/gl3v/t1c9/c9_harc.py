"""T1 цикл 9: HAR-C h22 — отдельная справочная строка «HAR-C (отдельно)» (толкование (81), блок п. 6.2); в зачёт цели HAR-J не идёт (карточка `T1/C9/C9_CARD.md`, разд. 8).

Ряд — `t1c3b.cb_engine.base_forecast(22, …)` (HAR-C, принят на dev по правилу и основному контролю C3B). Калибровка выбирается правилом (24)/(37) на собственном ряде на dev
(варианты NO5 = КЛ1, КЛ2, КЛ3, КЛ4, КЛ6, КЛ6b против КЛ0, `s_calc.dev_rows`); full считается с выбранной калибровкой."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.kal import calc as kcalc, spec as kspec
from models_v2.gl3v.t1c3b import cb_engine
from models_v2.gl3v.t1c8.c8_tables import _tabs
from models_v2.gl3v.t1s import s_calc

from . import c9_spec as S

CELL = kspec.Cell("HARC", "HAR-C", S.H, "harc22", False, kspec.NO5)


def frame(scope: str) -> pd.DataFrame:
    """Ряд HAR-C h22 (КЛ0): date, ticker, rv, f, tp; шаги 2017…LAST_YEAR."""
    fr = cb_engine.base_forecast(S.H, scope)
    fr = fr[fr["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True)
    return s_calc.frame(fr)


def dev() -> tuple:
    """(строки правила по вариантам КЛ на dev, выбранный вариант)."""
    base = frame("dev")
    alts = {kl: kcalc.calibrate(base, kl, CELL) for kl in CELL.variants}
    rows, pick = s_calc.dev_rows(base, alts, S.H)
    return rows, pick


def full(pick: str) -> tuple:
    """(таблицы {имя: DataFrame}, ряд выбранной калибровки). Столбцы `variant`: KL0 и `pick`."""
    base = frame("full")
    alt = base if pick == "KL0" else kcalc.calibrate(base, pick, CELL)
    rows, yrs, tick = _tabs(base, {pick: alt}, "full")
    return {"harc_full.csv": pd.DataFrame(rows), "harc_years.csv": pd.DataFrame(yrs), "harc_tick.csv": pd.DataFrame(tick)}, alt
