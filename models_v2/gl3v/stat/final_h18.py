"""H1.8 — устойчивость преимущества гибрида по годам, бумагам и режимам (Р4-DMF, `DMF_CARD.md` §5; критерии объявлены до счёта).

Выигрыш на каждой бумаге или в каждом году не требуется: порог — 2/3 лет и бумаг. Режим — по состоянию на дату d, известному к d (цели закрыты), с порогом по датам ≤ d.
Удаление бумаг и периодов не используется. `L` — таблица потерь пары (a — гибрид, b — эталон): date, ticker, rv, year, a, b.

Определение режима У3 (не терцили В9 — это другое определение, блок В9 в `tab3/regimes.py`; воспроизведение — `FIX/DEF7_V9.md`, метки — `FIX/DEF7_U3_LABELS.csv`):
даты ряда — отсортированные уникальные `date` строк L (дата прогноза d); `rv` строки — цель, то есть RV сессии d + h, поэтому «окно, последняя дата d − h» — это строки с датами i − h − 21 … i − h,
а не RV самих сессий с этими датами. Состояние сессии i = среднее по этим 22 датам среднего по бумагам `rv`. Порог — медиана конечных состояний по датам ≤ i (расширяющееся окно, включая i),
нужно ≥ 252 значений; режим 1 — состояние > порога, иначе 0; иначе −1 (даты без режима: 21 + h + 251, то есть 273 при h = 1). Δ режима — по строкам режима; М17 режима — среднее по бумагам среднего QLIKE бумаги в режиме.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import m17

YEARS_MIN, TICKERS_MIN = 6, 12  # из 9 лет и из 17 бумаг
WINDOW = 22  # окно состояния, сессий
BURN_IN = 252  # прогрев порога режима, сессий


def state_series(r: np.ndarray, h: int) -> np.ndarray:
    """Состояние на сессию i — среднее r по сессиям [i − h − 21 … i − h] (цель сессии j закрыта к сессии j + h ≤ i); где окна нет — NaN."""
    n = len(r)
    out = np.full(n, np.nan)
    for i in range(h + WINDOW - 1, n):
        out[i] = float(np.mean(r[i - h - WINDOW + 1: i - h + 1]))
    return out


def regime_labels(state: np.ndarray) -> np.ndarray:
    """Режим сессии: 1 — состояние выше медианы состояний по сессиям ≤ i (расширяющееся окно), 0 — не выше; −1 — режим не определён (прогрев)."""
    med = pd.Series(state).expanding(min_periods=BURN_IN).median().to_numpy()
    lab = np.where(state > med, 1, 0)
    return np.where(np.isfinite(med) & np.isfinite(state), lab, -1)


def labels_table(L: pd.DataFrame, h: int) -> pd.DataFrame:
    """Метки У3 по датам для воспроизведения (DEF7): date, rv_day (среднее по бумагам `rv` строк этой даты; `rv` строки даты j — цель, RV сессии j + h), state, med, regime.
    state[i] = среднее rv_day по датам ряда с номерами i − h − 21 … i − h; med[i] — медиана state[0..i] (конечных; нужно ≥ BURN_IN значений); regime 1, если state[i] > med[i]."""
    dates = np.sort(L["date"].unique())
    r = L.groupby("date")["rv"].mean().reindex(dates).to_numpy()
    st = state_series(r, h)
    med = pd.Series(st).expanding(min_periods=BURN_IN).median().to_numpy()
    return pd.DataFrame({"date": dates, "rv_day": r, "state": st, "med": med, "regime": regime_labels(st)})


def _delta(T: pd.DataFrame) -> float:
    q = m17.m17(T)
    return 100.0 * (1.0 - float(q["a"]) / float(q["b"]))


def by_regime(L: pd.DataFrame, h: int) -> dict:
    """Δ, % по режимам: {1: Δ при высоком состоянии, 0: при низком}; число дат без режима — `n_none`."""
    dates = np.sort(L["date"].unique())
    r = L.groupby("date")["rv"].mean().reindex(dates).to_numpy()
    lab = pd.Series(regime_labels(state_series(r, h)), index=dates)
    lr = L.assign(reg=L["date"].map(lab))
    out = {"n_none": int((lab < 0).sum())}
    for k in (0, 1):
        sub = lr[lr["reg"] == k]
        out[k] = _delta(m17.per_ticker(sub, ["a", "b"], sorted(sub["year"].unique()))) if len(sub) and sub["ticker"].nunique() == m17.N_TICKERS else float("nan")
    return out


def verdict(u0: bool, u1: bool, u2: bool, u3: bool) -> str:
    """Все четыре — подтверждена; У0 и ровно одно из У1–У3 не выполнено — частично; иначе не подтверждена."""
    if u0 and u1 and u2 and u3:
        return "подтверждена по принятому критерию"
    if u0 and (u1 + u2 + u3) == 2:
        return "подтверждена частично"
    return "не подтверждена"


def h18(L: pd.DataFrame, h: int) -> dict:
    """Критерии У0–У3 и вердикт на таблице потерь пары (full)."""
    years = sorted(L["year"].unique())
    yr, _ = m17.m17_by_year(L, ["a", "b"], years)
    years_win = int((yr["a"] < yr["b"]).sum())
    tk = m17.per_ticker(L, ["a", "b"], years)
    tick_win = int((tk["a"] < tk["b"]).sum())
    delta = _delta(tk)
    reg = by_regime(L, h)
    u1, u2 = years_win >= YEARS_MIN, tick_win >= TICKERS_MIN
    u3 = bool(reg[0] > 0 and reg[1] > 0)  # NaN > 0 — False
    return {"delta_pct": delta, "years_win": years_win, "years_n": len(years), "tickers_win": tick_win, "tickers_n": len(tk), "delta_high": reg[1],
            "delta_low": reg[0], "regime_none_dates": reg["n_none"], "u0": delta > 0, "u1": u1, "u2": u2, "u3": u3, "verdict": verdict(delta > 0, u1, u2, u3)}
