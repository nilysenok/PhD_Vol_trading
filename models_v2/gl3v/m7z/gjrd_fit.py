"""Дневной GJR(1,1) — проверка улучшения основной строки (Ж-312 Р2-M7, условие 5, толкование (21)): `docs/otchety/gl3v/M7/GJR_DAILY.md`.

Дневной ряд — сумма 10-минутных доходностей бумаги по датам панели; параметры и проверка сходимости — как у основной строки
(`gjr_close_fit.fit_checked`); прогноз σ²_{N+h} — рекурсия по дням. Всё, что считает параметры, видит только дни <= 31.12.(Y−1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..m7 import gjr
from . import gjr_close_fit as F

HORIZONS = gjr.spec.HORIZONS


def daily_returns(bars: pd.DataFrame, days) -> pd.Series:
    """r_d (б.п.) по датам панели `days` (отсортированный массив дат одной бумаги): сумма r баров с датой в (прежняя дата панели, d].

    Бары даты вне панели переходят к ближайшей следующей дате панели; бары до первой даты панели отбрасываются; день без баров — ValueError.
    """
    days = pd.DatetimeIndex(np.sort(np.asarray(days, dtype="datetime64[ns]")))
    pos = np.searchsorted(days.to_numpy(), bars["date"].to_numpy(dtype="datetime64[ns]"), side="left")
    take = (pos < len(days)) & (bars["date"].to_numpy() >= days[0].to_datetime64())
    s = bars.loc[take, "r"].groupby(days[pos[take]]).sum()
    miss = days.difference(s.index)
    if len(miss):
        raise ValueError(f"день панели без баров: {miss[0].date()} (всего {len(miss)})")
    return s.reindex(days)


def forecast_days(p, nxt, h: int) -> np.ndarray:
    """E σ²_{N+h} = V + π^{h−1}(σ²_{N+1} − V); π < 1 гарантирован проверкой сходимости."""
    pi = gjr.persistence(p)
    v = p["omega"] / (1.0 - pi)
    return v + pi ** (h - 1) * (np.asarray(nxt, dtype=float) - v)


def step_rows(r: pd.Series, tk: str, Y: int, last_p=None):
    """Шаг Y: (DataFrame date, ticker, step, f1, f5, f22 | None; dict флагов; параметры шага).

    Дни — до конца года Y включительно; подгонка — по дням <= 31.12.(Y−1). Отказ подгонки: `last_p` (status = fallback) или нет строк (status = none)."""
    r = r[r.index <= pd.Timestamp(Y, 12, 31)]
    tr = r[r.index <= pd.Timestamp(Y - 1, 12, 31)].to_numpy(dtype=float)
    flag = {"ticker": tk, "step": Y, "n_fit": len(tr), "status": "ok", "attempt": -1, "retries": ""}
    try:
        p, flag["attempt"], why = F.fit_checked(tr)
        flag["retries"] = "; ".join(why)
    except F.FitRefusal as e:
        flag.update(status="fallback" if last_p is not None else "none", retries=str(e))
        p = last_p
    if p is None:
        return None, flag, None
    x = r.to_numpy(dtype=float)
    nxt = gjr.sigma2_next(p, x, gjr.filtered_s2(x, p))
    ix = np.flatnonzero(r.index.year == Y)
    out = pd.DataFrame({"date": r.index[ix], "ticker": tk, "step": Y})
    for h in HORIZONS:
        out[f"f{h}"] = forecast_days(p, nxt[ix], h) / gjr.SCALE ** 2
    flag.update({"pi": gjr.persistence(p), **{k: float(p[k]) for k in gjr.NAMES}})
    return out, flag, (p if flag["status"] == "ok" else last_p)


def ticker_rows(r: pd.Series, tk: str, steps) -> tuple:
    """Все шаги бумаги: (строки прогнозов, таблица флагов); продолжение параметров по шагам — как у основной строки."""
    rows, flags, last = [], [], None
    for Y in steps:
        out, flag, last = step_rows(r, tk, Y, last)
        flags.append(flag)
        if out is not None:
            rows.append(out)
    return (pd.concat(rows) if rows else pd.DataFrame()), pd.DataFrame(flags)
