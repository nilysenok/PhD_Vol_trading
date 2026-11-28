"""Чистые расчёты листа Р5-XGB на таблицах потерь (без чтения файлов): вклад бумаги, LOTO, годы, диагностика «почему».

М17 здесь — среднее QLIKE бумаг (`common.m17.per_ticker`). Исключение бумаги — только диагностика (справочно): определение М17 (17 бумаг) не меняется.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17

TOL_EQ = 1e-9  # «равно» в счёте лет и бумаг (как в `m17_table`)


def q_by_ticker(L: pd.DataFrame, name: str, years) -> pd.Series:
    """QLIKE каждой бумаги — среднее дневных потерь по строкам лет `years` (`common.m17.per_ticker`)."""
    return m17.per_ticker(L, [name], years)[name]


def mean_without(Q: pd.Series, ticker: str | None = None) -> float:
    """Среднее по бумагам без `ticker` (None — все); бумаги нет в таблице — KeyError (не молчаливое «ничего не исключено»)."""
    if ticker is not None and ticker not in Q.index:
        raise KeyError(f"бумаги {ticker} нет в таблице")
    return float((Q if ticker is None else Q.drop(index=ticker)).mean())


def loto_rows(Q: pd.Series) -> pd.DataFrame:
    """LOTO: для каждой бумаги — её QLIKE, среднее без неё и вклад (М17 всех − М17 без неё): положительный вклад — бумага ухудшает М17."""
    full = mean_without(Q)
    rows = [{"ticker": t, "q": float(Q[t]), "m17_without": mean_without(Q, t), "contribution": full - mean_without(Q, t)} for t in Q.index]
    return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)


def variants(L: pd.DataFrame, name: str, years, drop_ticker: str | None, drop_year: int | None) -> dict:
    """Цель-диагностика: М17 при исключении бумаги, года или обоих (справочно). Годы — по году даты прогноза."""
    ys = [y for y in years if y != drop_year]
    Q = q_by_ticker(L, name, ys)
    return {"m17": mean_without(Q, drop_ticker), "n_tickers": len(Q) - (1 if drop_ticker else 0), "years": ys}


def years_table(L: pd.DataFrame, a: str, b: str, years) -> pd.DataFrame:
    """М17 по годам для рядов a и b (на общих ключах L) и разность b − a: положительная — a лучше."""
    yr, ny = m17.m17_by_year(L, [a, b], years)
    out = yr.rename(columns={a: "m17_a", b: "m17_b"})
    out["diff"] = out["m17_b"] - out["m17_a"]
    out["n_tickers"] = ny
    return out.rename_axis("year").reset_index()


def count_years(T: pd.DataFrame, tol: float = TOL_EQ) -> dict:
    """Число лет, где a лучше / хуже / равно b (по знаку `diff`, NaN-годы не считаются)."""
    d = T["diff"].dropna()
    return {"better": int((d > tol).sum()), "worse": int((d < -tol).sum()), "equal": int((d.abs() <= tol).sum()), "n": int(len(d))}


def level_stats(df: pd.DataFrame) -> dict:
    """Диагностика строк бумаги: уровень RV (средний ln RV), смещение (средний ln F − ln RV), доля строк QLIKE > 1, доля потерь в 1 % худших строк."""
    loss = df["loss"].to_numpy(float)
    k = max(1, int(np.ceil(0.01 * len(loss))))
    top = np.sort(loss)[-k:].sum()
    return {"n": len(df), "mean_ln_rv": float(np.log(df["rv"]).mean()), "bias_ln": float(np.mean(np.log(df["f"]) - np.log(df["rv"]))),
            "share_q_gt1": float((loss > 1.0).mean()), "top1pct_share": float(top / loss.sum()), "q": float(loss.mean())}


def check_known(fn_without=mean_without) -> list:
    """Известный ответ на синтетике: Q = (1, 2, 3, 10) — среднее 4,0; без T3 — 2,0; без T0 — 5,0; неизвестная бумага — отказ."""
    Q = pd.Series({"T0": 1.0, "T1": 2.0, "T2": 3.0, "T3": 10.0})
    bad = []
    if abs(fn_without(Q) - 4.0) > 1e-12:
        bad.append("среднее всех")
    if abs(fn_without(Q, "T3") - 2.0) > 1e-12:
        bad.append("без T3")
    if abs(fn_without(Q, "T0") - 5.0) > 1e-12:
        bad.append("без T0")
    try:
        fn_without(Q, "NO")
        bad.append("неизвестная бумага принята")
    except KeyError:
        pass
    return bad
