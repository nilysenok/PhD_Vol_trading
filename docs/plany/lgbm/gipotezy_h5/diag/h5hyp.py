"""В11-H5R1: поправки-гипотезы над готовым рядом GF175 (после КЛ1) — PIT, расширяющееся окно по закрытым парам (t⁺ ≤ d). Обучений нет.

Поправка строки (d, бумага) — множитель c(d) у строк типа mask; коэффициент — по строкам того же типа из пула с t⁺ ≤ d (того же зерна).
Усадка λ = m / (m + 1), m — число прошлых лет, в которых тип встречался (0 лет — c = 1). Варианты (первые три объявлены до счёта):
  log   — c = exp(λ · ē), ē — среднее ln(RV/F) прошлых строк типа;
  ratio — c = (среднее RV/F прошлых строк типа)^λ (оптимум QLIKE для постоянного множителя);
  lnorm — c = exp(λ · (ē + s²/2)), s² — дисперсия ln(RV/F) прошлых строк типа.
  *_rel — то же относительно всех прошлых строк (ē_тип − ē_все и т. д.). Добавлены после первого счёта: абсолютные варианты повторно снимают
          сдвиг КЛ1 (у всех строк ē ≈ −0,42, F намеренно выше медианы), т. е. смешивают тип даты с калибровкой уровня (своя ошибка, раскрыта в отчёте).
Календарный слой (cal) — как H22-9 на h5: категории t⁺ (суббота, квартальная экспирация, третий четверг, день недели);
c = exp(ē_кат − ē_все) по прошлым строкам, категория с < 60 строками — 1. Заморозка (тест 2019): коэффициенты — по пулу с t⁺ ≤ D_STAR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ("log", "ratio", "lnorm", "log_rel", "ratio_rel", "lnorm_rel")
MIN_CAT = 60


def _stat(r: np.ndarray, kind: str) -> float:
    """Логарифм множителя без усадки по отношениям r = RV/F."""
    e = np.log(r)
    if kind == "log":
        return float(e.mean())
    if kind == "ratio":
        return float(np.log(r.mean()))
    if kind == "lnorm":
        return float(e.mean() + e.var(ddof=1) / 2.0) if len(e) > 1 else 0.0
    raise ValueError(kind)


def coef_type(pool: pd.DataFrame, pmask: np.ndarray, d, kind: str, pall: np.ndarray | None = None) -> float:
    """Множитель на дату d по прошлым строкам типа (пул: rv, F, tp); pall — строки пула, допустимые как «все прошлые» (для *_rel)."""
    tp = pool["tp"].to_numpy("datetime64[ns]")
    past = tp <= np.datetime64(pd.Timestamp(d), "ns")
    sel = np.asarray(pmask) & past
    if not sel.any():
        return 1.0
    lam = (lambda m: m / (m + 1.0))(pd.DatetimeIndex(tp[sel]).year.nunique())
    rv, F = pool["rv"].to_numpy(float), pool["F"].to_numpy(float)
    ok = rv > 0
    base, rel = kind.replace("_rel", ""), kind.endswith("_rel")
    v = _stat(rv[sel & ok] / F[sel & ok], base)
    if rel:
        al = past & ok & (np.ones(len(tp), bool) if pall is None else np.asarray(pall))
        v -= _stat(rv[al] / F[al], base)
    return float(np.exp(lam * v))


def apply_type(frame: pd.DataFrame, mask: np.ndarray, pool: pd.DataFrame, pmask: np.ndarray, kind: str, pall: np.ndarray | None = None) -> tuple:
    """(кадр со столбцом G = F · c, {дата d: c}); строки вне mask — G = F побитно."""
    G = frame["F"].to_numpy(float).copy()
    dates = frame["date"].to_numpy("datetime64[ns]")
    mask = np.asarray(mask)
    cs = {}
    for d in np.unique(dates[mask]):
        cs[pd.Timestamp(d)] = coef_type(pool, pmask, d, kind, pall)
        G[mask & (dates == d)] *= cs[pd.Timestamp(d)]
    return frame.assign(G=G), cs


def cat_of(t: pd.DatetimeIndex, exp_q: set) -> np.ndarray:
    dow = np.asarray(t.dayofweek)
    third = (dow == 3) & (np.asarray(t.day) >= 15) & (np.asarray(t.day) <= 21)
    q = np.asarray(t.isin(list(exp_q)))
    return np.where(dow >= 5, 7, np.where(q, 6, np.where(third, 5, np.minimum(dow, 4))))


def _cat_coef(tp, e, cat, upto) -> np.ndarray | None:
    m = np.isfinite(e) & (tp <= upto)
    if m.sum() < MIN_CAT:
        return None
    cnt = np.bincount(cat[m], minlength=8)
    s = np.bincount(cat[m], weights=e[m], minlength=8)
    return np.where(cnt >= MIN_CAT, s / np.maximum(cnt, 1) - e[m].mean(), 0.0)


def apply_cal(frame: pd.DataFrame, exp_q: set, perm=None, pool: pd.DataFrame | None = None, d_fix=None) -> pd.DataFrame:
    """Календарный слой. pool = None — PIT по самому кадру (дата d, пары t⁺ ≤ d); иначе коэффициенты по пулу с t⁺ ≤ d_fix (заморожены).
    perm — контроль: категория строки заменена перестановкой (коэффициенты те же)."""
    cat = cat_of(pd.DatetimeIndex(frame["tp"]), exp_q)
    ccat = cat if perm is None else np.asarray(perm)[cat]
    G = frame["F"].to_numpy(float).copy()
    if pool is not None:
        coef = _cat_coef(pool["tp"].to_numpy("datetime64[ns]"), np.log(pool["rv"].to_numpy(float) / pool["F"].to_numpy(float)),
                         cat_of(pd.DatetimeIndex(pool["tp"]), exp_q), np.datetime64(pd.Timestamp(d_fix), "ns"))
        return frame.assign(G=G if coef is None else G * np.exp(coef[ccat]))
    tp = frame["tp"].to_numpy("datetime64[ns]")
    with np.errstate(divide="ignore"):
        e = np.log(frame["rv"].to_numpy(float) / frame["F"].to_numpy(float))
    dates = frame["date"].to_numpy("datetime64[ns]")
    for d in np.unique(dates):
        coef = _cat_coef(tp, e, cat, d)
        if coef is not None:
            rows = dates == d
            G[rows] *= np.exp(coef[ccat[rows]])
    return frame.assign(G=G)
