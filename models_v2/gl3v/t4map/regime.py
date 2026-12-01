"""Р11-MAP: режимы дня d (PIT — только данные ≤ d): σ бумаги, доля скачков, всплеск, рыночный стресс.

Реализация заново по определениям `T4/C13/diag/c13_common.py::states` (сверка на трёх датах — `tests/test_gl3v_t4map_regime.py`).
Панель читается с фильтром date ≤ 2021-12-31. Режимы (классы 0/1/2; всплеск 0/1):
  sig3  — терциль ln R22 бумаги (среднее RV за 22 строки бумаги) относительно строго прошлых значений бумаги (≥ 250 прошлых, иначе класс 1);
  jsh3  — терциль доли скачков 22 (Σ J / Σ RV за 22 строки) так же;
  spike — RV_d > 2 × среднее RV за 22 строки, оканчивающихся днём d;
  mk3   — рыночный стресс: доля прошлых дат (строго раньше d), где среднее по бумагам ln C22 было ниже, чем в d; классы ≤ 1/3, ≤ 2/3, выше.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import data
from .inputs import DEV_END

MIN_PAST = 250
VARS = ("sig3", "jsh3", "spike", "mk3")
LABELS = {"sig3": ("σ низкая", "σ средняя", "σ высокая"), "jsh3": ("скачков мало", "скачков средне", "скачков много"),
          "spike": ("без всплеска", "всплеск"), "mk3": ("рынок спокоен", "рынок средний", "рынок в стрессе")}


def _past(v: np.ndarray, i: int) -> np.ndarray:
    """Значения строго до строки i (граница PIT для порогов терцилей)."""
    return v[:i]


def _roll_mean(x: pd.Series, w: int) -> pd.Series:
    """Среднее за w строк, оканчивающихся текущей (min_periods = w)."""
    return x.rolling(w).mean()


def _roll_sum(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w).sum()


def edges(v: np.ndarray, i: int):
    """Пороги терцилей (q1, q2) по строго прошлым конечным значениям; None — меньше 250 прошлых."""
    past = _past(v, i)
    past = past[np.isfinite(past)]
    if len(past) < MIN_PAST:
        return None
    return tuple(np.quantile(past, [1 / 3, 2 / 3]))


def terc(v: np.ndarray) -> np.ndarray:
    """Классы 0/1/2 по строкам: v ≤ q1 → 0, v > q2 → 2; строки до 250-й и нечисловые — класс 1 (как c13)."""
    o = np.full(len(v), 1)
    for i in range(MIN_PAST, len(v)):
        e = edges(v, i)
        if e is not None and np.isfinite(v[i]):
            o[i] = 0 if v[i] <= e[0] else (2 if v[i] > e[1] else 1)
    return o


def market_pct(vals: np.ndarray) -> np.ndarray:
    """mk_pct: доля прошлых дат (строго раньше), где значение ниже сегодняшнего; NaN до 250-й даты."""
    out = np.full(len(vals), np.nan)
    for i in range(MIN_PAST, len(vals)):
        out[i] = (_past(vals, i) < vals[i]).mean()
    return out


def states(p: pd.DataFrame) -> pd.DataFrame:
    """Режимы по строкам панели (date, ticker, rv, jump): столбцы date, ticker, lR22, jsh22, sig3, jsh3, spike, mk_pct, mk3."""
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    tk = p["ticker"]
    rv = p["rv"].where(p["rv"] > 0).groupby(tk, sort=False).ffill()
    J = p["jump"].fillna(0.0)
    cc = (rv - J).clip(lower=1e-10)
    out = p[["date", "ticker"]].copy()
    out["lC22"] = np.log(cc.groupby(tk, sort=False).transform(lambda x: _roll_mean(x, 22)))
    out["lR22"] = np.log(rv.groupby(tk, sort=False).transform(lambda x: _roll_mean(x, 22)))
    out["jsh22"] = J.groupby(tk, sort=False).transform(lambda x: _roll_sum(x, 22)) / rv.groupby(tk, sort=False).transform(lambda x: _roll_sum(x, 22))
    out["spike"] = (rv > 2 * rv.groupby(tk, sort=False).transform(lambda x: _roll_mean(x, 22))).astype(int)
    for src, dst in (("lR22", "sig3"), ("jsh22", "jsh3")):
        out[dst] = out.groupby("ticker", sort=False)[src].transform(lambda x: pd.Series(terc(x.to_numpy()), index=x.index))
    mk = out.groupby("date")["lC22"].mean()
    pct = pd.Series(market_pct(mk.to_numpy()), index=mk.index, name="mk_pct")
    out = out.merge(pct, left_on="date", right_index=True, how="left")
    out["mk3"] = np.where(out["mk_pct"] <= 1 / 3, 0, np.where(out["mk_pct"] <= 2 / 3, 1, 2))
    out.loc[out["mk_pct"].isna(), "mk3"] = -1  # до 250-й даты рынка класса нет (в dev не встречается — проверяет `attach`)
    return out.drop(columns=["lC22"])


def panel_dev(root=None) -> pd.DataFrame:
    """Панель режимов: date ≤ 2021-12-31, 17 бумаг; столбцы date, ticker, rv, jump."""
    path = (root / "moex_volatility/data/features/features_all.parquet") if root is not None else data.FEATURES_DISS
    p = pd.read_parquet(path, columns=["date", "ticker", "rv", "jump"], filters=[("date", "<=", DEV_END)])
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["ticker"].isin(data.TICKERS)]
    if p["date"].max() > DEV_END:
        raise SystemExit("панель режимов: дата позже dev")
    return p.reset_index(drop=True)


def attach(L: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """Режимы к таблице потерь по (date, ticker); строка без режима или с mk3 = −1 — отказ."""
    m = L.merge(s[["date", "ticker", *VARS]], on=["date", "ticker"], how="left", validate="one_to_one")
    if m[list(VARS)].isna().any().any() or (m["mk3"] < 0).any():
        raise SystemExit("режимы: у строк dev нет состояния (мало истории рынка или нет строки панели)")
    return m
