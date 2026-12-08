"""Пакет Z11: ряды для стратегий — σ = √f и проверка сдвига (Д1, `dannye.md`).

`SIGMA_<имя>_h{h}.parquet`: ticker, date (дата прогноза: σ известна на закрытии date), tp (дата цели), f (прогноз RV), sigma = √f. Единицы σ — √RV (без годового масштаба), как у f.
Проверка сдвига: корреляция ln σ(d) с ln RV_{d+k} дневной (k = −2…+1 торговых дней, ряд дневной RV — rv ряда h1 на дату цели) пулом по бумагам и по приращениям (ln σ − ln σ предыдущей даты
против того же для ln RV_{d+k}); сдвиг k — по общему календарю дат всех бумаг (у бумаги без строки в день пара выпадает; при сдвиге по строкам бумаги h5 даёт разрыв 0,0093, а не 0,0084 — Z17); максимум должен быть на k = 0 — последнем известном дне — с допуском ε = 0,01 для плоских профилей (`testy.md` п. 4); для оконных рядов (h > 1) годится проверка по приращениям.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SDVIGI = (-2, -1, 0, 1)
EPS = 0.01


def sigma_ryad(R: pd.DataFrame) -> pd.DataFrame:
    """Ряд для стратегий из ряда цепочки (ticker, date, tp, f, rv, loss): σ = √f; прогноз ≤ 0 или не число — отказ."""
    if not (np.isfinite(R["f"]).all() and (R["f"] > 0).all()):
        raise ValueError("f не число или ≤ 0: σ не определена")
    return R[["ticker", "date", "tp", "f"]].assign(sigma=np.sqrt(R["f"].to_numpy(float))).sort_values(["ticker", "date"]).reset_index(drop=True)


def _lnrv_matrix(R1: pd.DataFrame):
    """(календарь, бумаги, матрица ln RV дневной): rv ряда h1 на дату цели; даты вне ряда — NaN."""
    cal = np.sort(pd.unique(np.concatenate([R1["date"].to_numpy("datetime64[ns]"), R1["tp"].to_numpy("datetime64[ns]")])))
    tick = sorted(R1["ticker"].unique())
    M = np.full((len(cal), len(tick)), np.nan)
    M[np.searchsorted(cal, R1["tp"].to_numpy("datetime64[ns]")), pd.Categorical(R1["ticker"], categories=tick).codes] = np.log(R1["rv"].to_numpy(float))
    return cal, tick, M


def _corr(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")


def _argmax(c: dict) -> int:
    return max(c, key=lambda k: -np.inf if np.isnan(c[k]) else c[k])


def proverka_sdvig(S: pd.DataFrame, R1: pd.DataFrame, h: int, imya: str) -> dict:
    """Одна строка `SDVIG_*.csv`: корреляции по уровню и приращениям при сдвигах −2…+1, максимумы, итог. S — ряд для стратегий горизонта h, R1 — ряд h1 (дневная RV)."""
    cal, tick, M = _lnrv_matrix(R1)
    S = S.sort_values(["ticker", "date"]).reset_index(drop=True)
    row, col = np.searchsorted(cal, S["date"].to_numpy("datetime64[ns]")), pd.Categorical(S["ticker"], categories=tick).codes
    a = np.log(S["sigma"].to_numpy(float))
    prev = np.r_[False, (S["ticker"].to_numpy()[1:] == S["ticker"].to_numpy()[:-1]) & (np.diff(row) == 1)]
    lvl, inc = {}, {}
    for k in SDVIGI:
        r = row + k
        b = np.where((r >= 0) & (r < len(cal)), M[np.clip(r, 0, len(cal) - 1), col], np.nan)
        lvl[k] = _corr(a, b)
        da, db = np.where(prev, a - np.r_[np.nan, a[:-1]], np.nan), np.where(prev, b - np.r_[np.nan, b[:-1]], np.nan)
        inc[k] = _corr(da, db)
    ok_l, ok_i = lvl[0] >= max(lvl.values()) - EPS, inc[0] >= max(inc.values()) - EPS
    out = dict(ryad=f"{imya}_h{h}", h=h, n_tikerov=len(tick), n_strok=len(S))
    out |= {f"corr_k{k:+d}": lvl[k] for k in SDVIGI} | dict(argmax_uroven=_argmax(lvl), uroven_ok=bool(ok_l))
    out |= {f"rho_prir_k{k:+d}": inc[k] for k in SDVIGI} | dict(argmax_prirascheniya=_argmax(inc), prir_ok=bool(ok_i))
    return out | dict(ok=bool(ok_l or (h > 1 and ok_i)), reshenie=reshenie(_argmax(lvl), ok_l, ok_i, h), eps=EPS)


def reshenie(argmax_uroven: int, ok_l: bool, ok_i: bool, h: int) -> str:
    """Как пройдена проверка: «по уровню» — максимум по уровню на k = 0; «по допуску» — максимум не на k = 0, но k = 0 в пределах ε от него; для h > 1 к допуску добавляется «и по приращениям»,
    если по приращениям максимум на k = 0 в пределах ε; «по приращениям» — по уровню не прошло; иначе «нет»."""
    pri = h > 1 and ok_i
    if ok_l:
        return "по уровню" if argmax_uroven == 0 else "по допуску" + (" и по приращениям" if pri else "")
    return "по приращениям" if pri else "нет"
