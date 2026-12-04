"""Слой K1 (карточка H22-16; определение — `T4/K1/K1_CARD.md`, разд. 2): F' = F + g² на строке (d, бумага), где дата цели — день гэпа события, известного на d; g = ln(1 − ΣDPS / P_d).

Дата цели строки — d + 22 сессии по календарю, видимому на d (`lgbm_h22c.cal.target_dates`: версия календаря известна с 1 января своего года), а НЕ `tp` из панели бумаги.
Условие известности — `known_mask` (announce_pit ≤ d), цена — `price_day` (закрытие дня d). Функции вынесены отдельно: тесты подменяют их мутантами.
Контроли карточки (даты сдвинуты на k сессий общего календаря панели, 19 перестановок внутри года, задержка объявления) — как в `diag/r3_div.py` (читалось, не импортировалось).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22c import cal


def target_rows(days: pd.DataFrame, dates_u: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """t⁺ каждой строки по календарю, видимому на d (NaT — календарь не достаёт); `codes` — номер даты строки в `dates_u`."""
    return cal.target_dates(days, dates_u).to_numpy("datetime64[ns]")[codes]


def known_mask(m: pd.DataFrame) -> np.ndarray:
    """Событие входит в строку, только если объявлено не позже дня d строки."""
    return (m["announce_pit"] <= m["date"]).to_numpy()


def price_day(close: pd.DataFrame, s: pd.DataFrame) -> np.ndarray:
    """P_d — закрытие основной сессии дня d строки (не дня цели и не d + 1)."""
    return s.merge(close.rename(columns={"close": "p"}), on=["ticker", "date"], how="left")["p"].to_numpy(float)


def g2_rows(date: np.ndarray, ticker: np.ndarray, tp: np.ndarray, ev: pd.DataFrame, close: pd.DataFrame) -> np.ndarray:
    """g² по строкам (0 — поправки нет): ev с `gap` == tp строки, announce_pit ≤ d, ΣDPS по событиям одного дня гэпа; нет цены или ΣDPS ≥ P — 0."""
    f = pd.DataFrame({"date": date, "ticker": ticker, "tp": tp, "i": np.arange(len(date))})
    m = f.merge(ev[["ticker", "gap", "dps", "announce_pit"]], left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    m = m[known_mask(m)]
    s = m.groupby("i").agg(dps=("dps", "sum"), date=("date", "first"), ticker=("ticker", "first")).reset_index()
    x = s["dps"].to_numpy(float) / price_day(close, s)
    ok = np.isfinite(x) & (x < 1.0)
    out = np.zeros(len(date))
    out[s["i"].to_numpy(int)] = np.where(ok, np.log1p(-np.where(ok, x, 0.0)) ** 2, 0.0)
    return out


def apply(f: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """F' = F + g² в уровнях; строки без поправки — F побитно."""
    return np.where(g2 > 0, np.asarray(f, float) + g2, np.asarray(f, float))


def shift_events(ev: pd.DataFrame, cal_dates: np.ndarray, k: int) -> pd.DataFrame:
    """Контроль даты: гэп на k сессий общего календаря панели (k < 0 раньше); дата объявления — на тот же интервал; за краем календаря событие отброшено. k = 0 — события без изменений."""
    i = np.searchsorted(cal_dates, ev["gap"].to_numpy("datetime64[ns]")) + k
    ok = (i >= 0) & (i < len(cal_dates))
    g = pd.DatetimeIndex(cal_dates[np.clip(i, 0, len(cal_dates) - 1)])
    out = ev.assign(announce_pit=ev["announce_pit"] + (g - ev["gap"]), gap=g)
    return out[ok].reset_index(drop=True)


def permute_events(ev: pd.DataFrame, cal_dates: np.ndarray, seed: int) -> pd.DataFrame:
    """Контроль перестановкой: гэп события — в случайную сессию того же года (общий календарь панели); объявление — с тем же сдвигом; зёрна 1…19, без `np.roll`."""
    rng, ci = np.random.default_rng(seed), pd.DatetimeIndex(cal_dates)
    g = pd.DatetimeIndex([pd.Timestamp(cal_dates[ci.year == d.year][int(rng.integers((ci.year == d.year).sum()))]) for d in ev["gap"]])
    return ev.assign(announce_pit=ev["announce_pit"] + (g - ev["gap"]), gap=g)


def delay_announce(ev: pd.DataFrame, cal_dates: np.ndarray, k: int) -> pd.DataFrame:
    """Дата объявления на k сессий позже (запас PIT): событие известно в день d, только если announce_pit + k сессий ≤ d."""
    i = np.minimum(np.searchsorted(cal_dates, ev["announce_pit"].to_numpy("datetime64[ns]")) + k, len(cal_dates) - 1)
    return ev.assign(announce_pit=pd.DatetimeIndex(cal_dates[i]))


def gap_counts(date: np.ndarray, g2: np.ndarray) -> dict:
    """Число строк гэпа всего и по годам даты d."""
    yr = pd.DatetimeIndex(date).year
    by = pd.Series(g2 > 0).groupby(yr).sum()
    return {"rows": int((g2 > 0).sum()), "by_year": {int(y): int(n) for y, n in by.items()}}
