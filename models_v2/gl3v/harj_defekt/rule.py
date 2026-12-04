"""Правило дня с дефектом и список задетых пар. Панель: столбцы ticker, date, close, rv; строки позже `LAST` отбрасываются первым действием."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k2.defect import LN5, WIN

LAST = pd.Timestamp("2025-12-31")
R_TARGET = "цель на дефектном дне"
PAIR_COLS = ["бумага", "дата_t", "дата_цели", "горизонт", "причина", "дефектный_день", "k"]


def sort_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Панель до `LAST`, по (бумага, дата): первое действие — отсечка, позже 31.12.2025 ничего не читается дальше."""
    p = panel[panel["date"] <= LAST]
    return p[["ticker", "date", "close", "rv"]].sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def moves(p: pd.DataFrame) -> pd.DataFrame:
    """Для каждой строки: прежняя дата и цена той же бумаги, разрыв в календарных днях, ln отношения цен (у первой строки бумаги NaN)."""
    g = p.groupby("ticker", sort=False)
    m = p.assign(prev_date=g["date"].shift(1), prev_close=g["close"].shift(1))
    m["gap"] = (m["date"] - m["prev_date"]).dt.days
    m["lnr"] = np.log(m["close"] / m["prev_close"])
    return m


def defect_days(p: pd.DataFrame, thr: float = LN5) -> pd.DataFrame:
    """Дни с дефектом по правилу: |ln(close_t / close_{t−1})| > thr между соседними строками бумаги."""
    m = moves(p)
    return m[m["lnr"].abs() > thr].reset_index(drop=True)


def pair_rows(p: pd.DataFrame, days: pd.DataFrame, h: int, win: int = WIN, check_target: bool = True) -> pd.DataFrame:
    """Задетые пары (бумага, день t) горизонта h: цель — строка t + h бумаги (пара существует, только если она есть) на дефектном дне (`check_target`) или дефектный день в окне
    из `win` строк, оканчивающемся на t (k = 0 — сам день t, k = win − 1 — самая старая строка окна). Пара с двумя причинами даёт две строки."""
    out = []
    for t, g in p.groupby("ticker", sort=False):
        dates = g["date"].to_numpy()
        js = np.flatnonzero(np.isin(dates, days.loc[days["ticker"] == t, "date"].to_numpy()))
        for j in js:
            if check_target and j - h >= 0:
                out.append((t, dates[j - h], dates[j], h, R_TARGET, dates[j], ""))
            for k in range(win):
                if j + k + h < len(dates):
                    out.append((t, dates[j + k], dates[j + k + h], h, f"дефектный день в окне, позиция k={k}", dates[j], k))
    df = pd.DataFrame(out, columns=PAIR_COLS)
    for c in ("дата_t", "дата_цели", "дефектный_день"):
        df[c] = pd.to_datetime(df[c])
    return df.sort_values(["бумага", "дата_t", "причина"], kind="stable").reset_index(drop=True)


def all_pairs(p: pd.DataFrame, days: pd.DataFrame, hs=(1, 5, 22), **kw) -> pd.DataFrame:
    return pd.concat([pair_rows(p, days, h, **kw) for h in hs], ignore_index=True)


def keys(pairs: pd.DataFrame, h: int) -> pd.MultiIndex:
    """Ключи (бумага, дата t) пар горизонта h — для сверки с `harj_k2.defect.bad_pairs`."""
    s = pairs[pairs["горизонт"] == h][["бумага", "дата_t"]].drop_duplicates()
    return pd.MultiIndex.from_frame(s.rename(columns={"бумага": "ticker", "дата_t": "date"}))
