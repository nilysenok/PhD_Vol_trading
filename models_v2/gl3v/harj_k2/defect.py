"""HARJ-K2: дефектные дни и дефектные пары (карточка круга 2, разд. 2). День с дефектом определяется ПРАВИЛОМ, а не списком: |ln(close_t / close_{t−1})| > ln 5 между соседними строками бумаги
(цена закрытия изменилась более чем в 5 раз за одну сессию — корпоративное действие без корректировки). Дефектная пара (бумага, день t) горизонта h: цель (строка t + h) приходится на дефектный день
или хотя бы один день окна регрессоров (22 строки бумаги, оканчивающиеся днём t) — дефектный. Пары исключаются ТОЛЬКО из обучения (`core.drop_bad`), строки оценки не меняются."""
from __future__ import annotations

import numpy as np
import pandas as pd

LN5 = float(np.log(5.0))
WIN = 22  # окно RV^m, строк бумаги, включая день t


def _sorted(panel: pd.DataFrame) -> pd.DataFrame:
    return panel[["ticker", "date", "close", "rv"]].sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def scan(panel: pd.DataFrame, last: str = "2025-12-31") -> pd.DataFrame:
    """Все дефектные дни панели до даты `last` включительно: бумага, дата, цена закрытия предыдущей строки и дня, отношение, RV дня."""
    p = _sorted(panel[panel["date"] <= pd.Timestamp(last)])
    prev = p.groupby("ticker", sort=False)["close"].shift(1)
    r = np.log(p["close"] / prev)
    hit = r.abs() > LN5
    out = p.loc[hit, ["ticker", "date"]].assign(close_prev=prev[hit].to_numpy(), close=p.loc[hit, "close"].to_numpy(), ratio=np.exp(r[hit]).to_numpy(), rv=p.loc[hit, "rv"].to_numpy())
    return out.reset_index(drop=True)


def bad_pairs(panel: pd.DataFrame, days: pd.DataFrame, h: int, last: str = "2025-12-31") -> pd.MultiIndex:
    """Ключи (ticker, date) дефектных пар горизонта h по панели до `last`: строка t + h — дефектный день или дефектный день в окне из WIN строк, оканчивающемся на t."""
    p = _sorted(panel[panel["date"] <= pd.Timestamp(last)])
    keys = []
    for t, g in p.groupby("ticker", sort=False):
        dates = g["date"].to_numpy()
        js = np.flatnonzero(np.isin(dates, days.loc[days["ticker"] == t, "date"].to_numpy()))
        flag = np.zeros(len(g), bool)
        for j in js:
            flag[j:j + WIN] = True
            if j - h >= 0:
                flag[j - h] = True
        keys += [(t, d) for d in dates[flag]]
    return pd.MultiIndex.from_tuples(keys, names=["ticker", "date"]) if keys else pd.MultiIndex.from_arrays([[], []], names=["ticker", "date"])
