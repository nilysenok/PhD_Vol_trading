"""Опора круга 4 (карточка, запись «до счёта круга 4 (Т16, формы Т2с15, Т2с20)»): компоненты ДНЯ t и МНК на них плюс один регрессор круга 4.

Компоненты по строкам своей бумаги, по её торговым дням, по прошлым и текущему дню, ДО любой обрезки (окна обучения, фильтра целей), как в `st10_har`:
d0 = rv_t; w0 / m0 — среднее rv за 5 / 22 дня (t−4…t, t−21…t); q0 — среднее rv за 66 дней (t−65…t); при меньшей истории — по имеющимся, не меньше одного дня.
sn0 = rsv_neg_t / rv_t (rv_t ≤ 0, пропуск или нечисловое — 0,5). mk0 = RV индекса IMOEX дня t: столбец `rv_IMOEX` снимка (последний бар 18:50 дня t,
без запаздывания; проверено сдвигом, журнал); берётся из строки t как есть.

МНК: ln RV_{t+h} на 1, ln d0, ln w0, ln m0 и регрессор варианта: q — ln q0, s — sn0, r — ln mk0. Строка с d0, w0, m0 (у q — и q0) ≤ 0 / пропуском / inf в регрессию
не входит, её опора — `fallback` (среднее ln RV обучающей части модели). У r пропуск или mk0 ≤ 0 не выбрасывает строку: регрессор заменяется средним
ln mk0 по обучающим строкам модели (маска fit), а не по всем строкам. Коэффициенты — только по строкам маски (обучение той модели, что прогнозирует).
Чистые функции без чтения файлов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .st7_har import MIN_ROWS
from .st10_har import M_DAYS, W_DAYS

Q_DAYS = 66
SN_FALLBACK = 0.5
MKT_COL = "rv_IMOEX"
COMP = ("d0", "w0", "m0")
EXT = {"q": "q0", "s": "sn0", "r": "mk0"}  # регрессор варианта сверх 1, ln d0, ln w0, ln m0


def components(panel: pd.DataFrame) -> pd.DataFrame:
    """d0, w0, m0, q0, sn0, mk0 по всем строкам панели (индекс уникален; порядок строк результата — как в панели)."""
    if not panel.index.is_unique:
        raise ValueError("индекс панели не уникален")
    p = panel[["ticker", "date", "rv", "rsv_neg", MKT_COL]].sort_values(["ticker", "date"], kind="stable")
    g = p.groupby("ticker", sort=False)["rv"]
    rv = p["rv"].to_numpy(dtype=float)
    neg = p["rsv_neg"].to_numpy(dtype=float)
    mk = p[MKT_COL].to_numpy(dtype=float)
    ok = np.isfinite(rv) & (rv > 0) & np.isfinite(neg)
    with np.errstate(all="ignore"):
        sn = np.where(ok, neg / np.where(ok, rv, 1.0), SN_FALLBACK)
    out = pd.DataFrame({"d0": rv, "w0": g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean()),
                        "m0": g.transform(lambda s: s.rolling(M_DAYS, min_periods=1).mean()),
                        "q0": g.transform(lambda s: s.rolling(Q_DAYS, min_periods=1).mean()),
                        "sn0": np.where(np.isfinite(sn), sn, SN_FALLBACK), "mk0": mk}, index=p.index)
    return out.loc[panel.index]


def usable(df: pd.DataFrame, var: str) -> np.ndarray:
    """Строки, где d0, w0, m0 (у q — и q0) конечны и > 0; у s — ещё sn0 конечно; у r mk0 условием не является (заменяется средним)."""
    cols = list(COMP) + (["q0"] if var == "q" else [])
    x = df[cols].to_numpy(dtype=float)
    ok = np.isfinite(x).all(axis=1) & (x > 0).all(axis=1)
    return ok & np.isfinite(df["sn0"].to_numpy(dtype=float)) if var == "s" else ok


def _ln_mk(df: pd.DataFrame) -> np.ndarray:
    """ln mk0 там, где mk0 конечно и > 0, иначе NaN."""
    x = df["mk0"].to_numpy(dtype=float)
    good = np.isfinite(x) & (x > 0)
    return np.where(good, np.log(np.where(good, x, 1.0)), np.nan)


def mean_ln_mk(df: pd.DataFrame) -> float:
    """Среднее ln mk0 по строкам df с пригодным mk0 (нет таких строк — 0)."""
    v = _ln_mk(df)
    return float(np.nanmean(v)) if np.isfinite(v).any() else 0.0


def design(df: pd.DataFrame, var: str, mu: float) -> np.ndarray:
    """[1, ln d0, ln w0, ln m0, регрессор варианта]; на непригодных строках — заглушка (их отбрасывает вызывающий); пропуск ln mk0 → mu."""
    ok = usable(df, var)
    x = df[list(COMP)].to_numpy(dtype=float)
    cols = [np.ones(len(df))] + [np.log(np.where(ok, x[:, i], 1.0)) for i in range(3)]
    if var == "q":
        ext = np.log(np.where(ok, df["q0"].to_numpy(dtype=float), 1.0))
    elif var == "s":
        ext = np.where(ok, df["sn0"].to_numpy(dtype=float), 0.0)
    else:
        v = _ln_mk(df)
        ext = np.where(np.isfinite(v), v, mu)
    return np.column_stack(cols + [ext])


def fit(df: pd.DataFrame, y: np.ndarray, mask: np.ndarray, var: str) -> tuple:
    """(коэффициенты МНК по пригодным строкам маски или None, если их меньше MIN_ROWS; mu — среднее ln mk0 по строкам маски)."""
    d = df[mask]
    mu = mean_ln_mk(d) if var == "r" else 0.0
    ok = usable(d, var)
    if int(ok.sum()) < MIN_ROWS:
        return None, mu
    coef, *_ = np.linalg.lstsq(design(d, var, mu)[ok], np.asarray(y)[mask][ok], rcond=None)
    return coef, mu


def predict(df: pd.DataFrame, fitted: tuple, fallback: float, var: str) -> np.ndarray:
    """Опора строк df: x·coef на пригодных строках, иначе fallback; результат конечен."""
    coef, mu = fitted
    out = np.full(len(df), float(fallback))
    if coef is None:
        return out
    ok = usable(df, var)
    out[ok] = design(df, var, mu)[ok] @ coef
    return out
