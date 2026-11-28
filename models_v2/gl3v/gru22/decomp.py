"""Ядро листа Р5-GRU: точное разложение QLIKE на уровень, наклон и остаток; PIT-смещение; PIT-терцили режима.

Только чтение рядов. r = y/F, e = ln r, QLIKE = r − e − 1. Разложение группы (бумага × окно), внутри группы, точное:
  уровень  = mean(r) − 1 − ln mean(r)          (QLIKE агрегата отношения: ошибка среднего уровня прогноза)
  форма    = ln mean(r) − mean(e)               (разброс отношения; уровень после оптимальной константы уже снят)
  остаток  = ln mean exp(res), res = ln y − a − b·ln F (МНК внутри группы; mean res = 0)
  наклон   = форма − остаток                    (то, что снимается линейным пересчётом ln F → a + b·ln F)
  QLIKE    = уровень + наклон + остаток.
a, b подогнаны на группе — «потолок» (в выборке), не прогноз.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CLOSED = 60  # меньше закрытых пар — смещение не определено (как MIN_PAIRS в kal/pit.py)
MIN_HIST = 250  # меньше прошлых дат — режим не определён
KEYS = ("q", "level", "slope", "resid", "bias", "corr", "b", "n")


def _lme(x: np.ndarray) -> float:
    """ln mean exp(x), устойчиво."""
    m = float(x.max())
    return m + float(np.log(np.mean(np.exp(x - m))))


def decompose(y, f) -> dict:
    """Разложение QLIKE группы; меньше 2 строк или не положительные y, F — NaN."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    if len(y) < 2 or not ((y > 0).all() and (f > 0).all()):
        return {k: np.nan for k in KEYS}
    r = y / f
    e = np.log(r)
    ly, lf = np.log(y), np.log(f)
    vf = float(lf.var())
    b = float(np.mean((lf - lf.mean()) * (ly - ly.mean())) / vf) if vf > 0 else 0.0
    res = ly - (ly.mean() - b * lf.mean()) - b * lf
    shape = float(np.log(r.mean()) - e.mean())
    resid = _lme(res)
    sd = float(ly.std() * lf.std())
    return {"q": float(np.mean(r - e - 1.0)), "level": float(r.mean() - 1.0 - np.log(r.mean())), "slope": shape - resid, "resid": resid,
            "bias": float(e.mean()), "corr": float(np.corrcoef(lf, ly)[0, 1]) if sd > 0 else np.nan, "b": b, "n": float(len(y))}


def decomp_groups(df: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Разложение по группам `keys` кадра со столбцами y, f; строка на группу."""
    rows = [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **decompose(g["y"], g["f"])} for k, g in df.groupby(keys)]
    return pd.DataFrame(rows)


def m17_mean(dg: pd.DataFrame, by: list) -> pd.DataFrame:
    """М17-свёртка: среднее компонент по бумагам (равный вес), группы `by` без бумаги; бумаг должно быть 17."""
    cnt = dg.groupby(by)["ticker"].nunique() if by else pd.Series([dg["ticker"].nunique()])
    if (cnt != 17).any():
        raise ValueError(f"бумаг не 17: {cnt[cnt != 17].to_dict()}")
    cols = [k for k in KEYS if k != "n"]
    out = dg.groupby(by)[cols].mean() if by else dg[cols].mean().to_frame().T
    out["n"] = dg.groupby(by)["n"].sum() if by else dg["n"].sum()
    return out.reset_index()


def pit_bias(df: pd.DataFrame, window: int = 252, lead_days: int = 0) -> np.ndarray:
    """Трейлинг-смещение mean ln(y/F) по последним `window` закрытым парам бумаги: пары с t⁺ ≤ d (+ lead_days — только для мутанта «будущее окно»).

    Кадр: date, ticker, tp, y, f. NaN, пока закрытых пар меньше MIN_CLOSED. Порядок результата — порядок строк."""
    out = np.full(len(df), np.nan)
    for _, ix in df.groupby("ticker").indices.items():
        g = df.iloc[ix]
        tp = g["tp"].to_numpy("datetime64[ns]")
        o = np.argsort(tp, kind="stable")
        cs = np.concatenate([[0.0], np.cumsum(np.log(g["y"].to_numpy(float) / g["f"].to_numpy(float))[o])])
        d = g["date"].to_numpy("datetime64[ns]") + np.timedelta64(lead_days, "D")
        n = np.searchsorted(tp[o], d, side="right")
        lo = np.maximum(n - window, 0)
        out[ix] = np.where(n >= MIN_CLOSED, (cs[n] - cs[lo]) / np.maximum(n - lo, 1), np.nan)
    return out


def pit_regime(x: pd.Series, ticker: pd.Series) -> np.ndarray:
    """Терцили x (ln rv_m0) по строго прошлым датам бумаги: 0 — нижний, 1 — средний, 2 — верхний, −1 — истории мало или x не определён.

    Порог на строке i — квантили 1/3 и 2/3 значений x строк до i (кадр отсортирован по бумаге и дате)."""
    out = np.full(len(x), -1)
    for _, ix in x.groupby(ticker).indices.items():
        s = x.iloc[ix].reset_index(drop=True)
        lo = s.expanding(min_periods=MIN_HIST).quantile(1 / 3).shift(1).to_numpy()
        hi = s.expanding(min_periods=MIN_HIST).quantile(2 / 3).shift(1).to_numpy()
        v = s.to_numpy()
        ok = np.isfinite(lo) & np.isfinite(v)
        out[ix] = np.where(ok, np.where(v <= lo, 0, np.where(v <= hi, 1, 2)), -1)
    return out
