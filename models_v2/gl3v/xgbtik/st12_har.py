"""Опора круга 5 (карточка, запись «до счёта круга 5 (Т17)»): опора Т16с (1, ln d0, ln w0, ln m0, sn0) с одним добавлением.

Компоненты — по строкам своей бумаги, по её торговым дням, по прошлым и текущему дню, ДО любой обрезки (окна, фильтр целей), как в `st10_har` / `st11_har`:
d0 = rv_t; w0 / m0 — среднее rv за 5 / 22 дня (t−4…t, t−21…t); sn0 = rsv_neg_t / rv_t (rv_t ≤ 0, пропуск, нечисловое — 0,5);
d1, d2 — rv дней t−1 и t−2 той же бумаги (сдвиг по строкам бумаги; в начале истории — пропуск);
v0 = ln(volume_t) − ln(среднее volume дней t−21…t, окно из 22 дней с днём t, по имеющимся; пропуски в среднее не входят); volume_t ≤ 0, пропуск
или среднее ≤ 0 / пропуск — v0 = 0.

Варианты: l — опора 1, ln d0, ln w0, ln m0, sn0, ln d1, ln d2; o — 1, ln d0, ln w0, ln m0, sn0, v0; p — состав Т16с, но d0, w0, m0 и ЦЕЛЬ ОЦЕНКИ опоры
ограничены снизу полом = 1-й процентиль (`numpy.percentile(·, 1.0)`, method по умолчанию — линейная интерполяция) значений rv (столбец d0 — rv дня t) ОБУЧАЮЩИХ строк
той модели, что прогнозирует (маска fit; конечные значения); тот же пол — к регрессорам строк валидации и прогноза; сверху не ограничивается; исходная цель
(по ней учатся деревья и считаются метрики) не меняется: пол — только внутри оценки опоры. Замена опоры (среднее ln RV обучающих строк, исходной цели) — для строки,
у которой хоть один логарифмируемый регрессор после пола (у p) ≤ 0 / пропуск / inf (правило Т13); пол ≤ 0 строку не спасает.
Чистые функции без чтения файлов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .consts import EPS
from .st7_har import MIN_ROWS
from .st10_har import M_DAYS, W_DAYS

VOL_DAYS = 22
SN_FALLBACK = 0.5
FLOOR_PCT = 1.0
VARS = ("l", "p", "o")
COMP = ("d0", "w0", "m0")
LOGS = {"l": COMP + ("d1", "d2"), "p": COMP, "o": COMP}  # логарифмируемые регрессоры варианта (после пола — у p)


def components(panel: pd.DataFrame) -> pd.DataFrame:
    """d0, w0, m0, sn0, d1, d2, v0 по всем строкам панели (индекс уникален; порядок строк результата — как в панели)."""
    if not panel.index.is_unique:
        raise ValueError("индекс панели не уникален")
    p = panel[["ticker", "date", "rv", "rsv_neg", "volume"]].sort_values(["ticker", "date"], kind="stable")
    g = p.groupby("ticker", sort=False)
    rv = p["rv"].to_numpy(dtype=float)
    neg = p["rsv_neg"].to_numpy(dtype=float)
    vol = p["volume"].to_numpy(dtype=float)
    ok = np.isfinite(rv) & (rv > 0) & np.isfinite(neg)
    vm = g["volume"].transform(lambda s: s.rolling(VOL_DAYS, min_periods=1).mean()).to_numpy(dtype=float)
    okv = np.isfinite(vol) & (vol > 0) & np.isfinite(vm) & (vm > 0)
    with np.errstate(all="ignore"):
        sn = np.where(ok, neg / np.where(ok, rv, 1.0), SN_FALLBACK)
        v0 = np.where(okv, np.log(np.where(okv, vol, 1.0)) - np.log(np.where(okv, vm, 1.0)), 0.0)
    out = pd.DataFrame({"d0": rv, "w0": g["rv"].transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean()),
                        "m0": g["rv"].transform(lambda s: s.rolling(M_DAYS, min_periods=1).mean()), "sn0": np.where(np.isfinite(sn), sn, SN_FALLBACK),
                        "d1": g["rv"].shift(1), "d2": g["rv"].shift(2), "v0": np.where(np.isfinite(v0), v0, 0.0)}, index=p.index)
    return out.loc[panel.index]


def floor_of(df: pd.DataFrame, var: str) -> float | None:
    """Пол варианта p: 1-й процентиль конечных d0 строк df (обучающих строк модели); у прочих вариантов None."""
    if var != "p":
        return None
    x = df["d0"].to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, FLOOR_PCT)) if len(x) else 0.0


def _x(df: pd.DataFrame, var: str, floor: float | None) -> np.ndarray:
    x = df[list(LOGS[var])].to_numpy(dtype=float)
    return x if floor is None else np.where(np.isfinite(x), np.maximum(x, floor), x)  # снизу; пропуск остаётся пропуском


def usable(df: pd.DataFrame, var: str, floor: float | None = None) -> np.ndarray:
    """Строки, где все логарифмируемые регрессоры (у p — после пола) конечны и > 0 и sn0 конечно."""
    x = _x(df, var, floor)
    return np.isfinite(x).all(axis=1) & (x > 0).all(axis=1) & np.isfinite(df["sn0"].to_numpy(dtype=float))


def design(df: pd.DataFrame, var: str, floor: float | None) -> np.ndarray:
    """[1, ln d0, ln w0, ln m0, sn0] + (l: ln d1, ln d2; o: v0); на непригодных строках — заглушка (их отбрасывает вызывающий)."""
    x, ok = _x(df, var, floor), usable(df, var, floor)
    ln = np.log(np.where(ok[:, None], x, 1.0))
    cols = [np.ones(len(df)), ln[:, 0], ln[:, 1], ln[:, 2], np.where(ok, df["sn0"].to_numpy(dtype=float), 0.0)]
    if var == "l":
        cols += [ln[:, 3], ln[:, 4]]
    if var == "o":
        cols += [df["v0"].to_numpy(dtype=float)]
    return np.column_stack(cols)


def fit(df: pd.DataFrame, y: np.ndarray, mask: np.ndarray, var: str) -> tuple:
    """(коэффициенты МНК по пригодным строкам маски или None, если их меньше MIN_ROWS; пол по строкам маски или None). y — исходный ln(RV + EPS)."""
    d = df[mask]
    floor = floor_of(d, var)
    ok = usable(d, var, floor)
    if int(ok.sum()) < MIN_ROWS:
        return None, floor
    yt = np.asarray(y, dtype=float)[mask]
    if floor is not None:  # пол цели оценки: ln(max(RV, пол) + EPS)
        yt = np.maximum(yt, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)
    coef, *_ = np.linalg.lstsq(design(d, var, floor)[ok], yt[ok], rcond=None)
    return coef, floor


def predict(df: pd.DataFrame, fitted: tuple, fallback: float, var: str) -> np.ndarray:
    """Опора строк df: x·coef на пригодных строках (пол — тот, что из обучения), иначе fallback; результат конечен."""
    coef, floor = fitted
    out = np.full(len(df), float(fallback))
    if coef is None:
        return out
    ok = usable(df, var, floor)
    out[ok] = design(df, var, floor)[ok] @ coef
    return out
