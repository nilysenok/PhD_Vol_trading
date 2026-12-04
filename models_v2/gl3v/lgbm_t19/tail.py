"""Разбор «странности» В10-T19b: вклад строк с t⁺ после 2019-12-30 (цель — январь–февраль 2020) в М17 и сверка с общим рядом (ITOG_2019.csv).

`decompose(L)` — L: date, ticker, tp, L (потеря строки). М17 = среднее по бумагам от (Σ потерь бумаги / строк бумаги); вклад головы (t⁺ ≤ 2019-12-30) и хвоста
(t⁺ > 2019-12-30) считаются теми же суммами по бумаге, поэтому contrib_head + contrib_tail = М17 точно. `matches` — известный ответ с допуском 1e-9.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_t19 import cut, score

TOL = 1e-9


def decompose(L: pd.DataFrame) -> dict:
    """Разложение М17 на голову и хвост; пустой кадр — отказ."""
    if not len(L):
        raise ValueError("пустая лента")
    tail = pd.to_datetime(L["tp"]) > cut.LAST
    by = L.assign(tail=tail.to_numpy()).groupby("ticker")
    n = by["L"].size()
    head_c = L["L"].where(~tail).fillna(0.0).groupby(L["ticker"]).sum() / n
    tail_c = L["L"].where(tail).fillna(0.0).groupby(L["ticker"]).sum() / n
    tp = pd.to_datetime(L.loc[tail, "tp"])
    head_only = float(L[~tail.to_numpy()].groupby("ticker")["L"].mean().mean()) if (~tail).any() else float("nan")
    return {"n_rows": int(len(L)), "n_tail": int(tail.sum()), "m17_head_only": head_only,
            "mean_loss_tail": float(L.loc[tail, "L"].mean()) if tail.any() else float("nan"),
            "mean_loss_head": float(L.loc[~tail, "L"].mean()) if (~tail).any() else float("nan"),
            "m17": float((head_c + tail_c).mean()), "contrib_head": float(head_c.mean()), "contrib_tail": float(tail_c.mean()),
            "tp_min": str(tp.min().date()) if tail.any() else "", "tp_max": str(tp.max().date()) if tail.any() else "",
            "tp_jan": int((tp.dt.month == 1).sum()), "tp_feb": int((tp.dt.month == 2).sum())}


def by_date(L: pd.DataFrame) -> pd.DataFrame:
    """Хвост по датам цели t⁺ (> 2019-12-30): строк, средняя потеря, средний факт RV; сумма `share` = 1 (доля хвоста в сумме потерь хвоста). Хвоста нет — пустая таблица."""
    t = L[pd.to_datetime(L["tp"]) > cut.LAST]
    g = t.groupby("tp").agg(n=("L", "size"), mean_loss=("L", "mean"), mean_rv=("rv", "mean")).reset_index()
    g["share"] = g["n"] * g["mean_loss"] / max(float(t["L"].sum()), 1e-300)
    return g


def with_tp(L: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Потеря строки + дата цели из `pairs` (date, ticker, tp) по ключу; строка без t⁺ — отказ."""
    m = L.merge(pairs[["date", "ticker", "tp"]].drop_duplicates(["date", "ticker"]), on=["date", "ticker"], how="left", validate="many_to_one")
    if m["tp"].isna().any():
        raise ValueError("строка теста без даты цели")
    return m


def date_table(version: str, frames, pairs: pd.DataFrame, how: str = "loss") -> pd.DataFrame:
    """`by_date` версии (отдельный прогон) с именем версии."""
    return by_date(with_tp(score.loss_rows(frames, how), pairs)).assign(version=version)


def table_row(version: str, kind: str, frames, pairs: pd.DataFrame, how: str = "loss") -> dict:
    """Строка таблицы хвоста: версия, вид (заморожено / размороженный общий ряд), разложение М17 (свёртка зёрен `how` — как в оценке версии)."""
    return {"version": version, "kind": kind, **decompose(with_tp(score.loss_rows(frames, how), pairs))}


def matches(value: float, ref: float, tol: float = TOL) -> bool:
    """Известный ответ: |значение − ссылка| ≤ tol; нечисло — нет."""
    return bool(np.isfinite(value) and np.isfinite(ref) and abs(value - ref) <= tol)
