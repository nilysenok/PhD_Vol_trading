"""Опора круга 3 (карточка, запись «до счёта круга 3 (Т15)»): компоненты ДНЯ t и МНК на них.

Компоненты по строкам своей бумаги из признака `rv` (RV дня t) снимка матрицы; строки бумаги упорядочены по дате, окна — по торговым дням бумаги,
по прошлым и текущему дню, ДО любой обрезки (окна обучения, фильтра целей): d0 = rv_t; w0 = среднее rv дней t−4…t; m0 = среднее rv дней t−21…t
(при меньшей истории — по имеющимся, не меньше одного дня); j0 = jump_t / rv_t (rv_t ≤ 0, пропуск, нечисловое — 0).
Проверено на матрице: rv_d(t+1) = d0(t), rv_w(t+1) = w0(t), rv_m(t+1) = m0(t) побитно (тест `st10_real`).

МНК: ln RV_{t+h} на 1, ln d0, ln w0, ln m0 (+ j0 при `with_j`); строка с d0, w0 или m0 ≤ 0 / пропуском / inf в регрессию не входит, её опора —
`fallback` (среднее ln RV обучающей части модели). Коэффициенты — только по строкам маски (обучение той модели, что прогнозирует).
Чистые функции без чтения файлов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .st7_har import MIN_ROWS

W_DAYS, M_DAYS = 5, 22
COMP = ("d0", "w0", "m0")
EXTRA = ("w0", "m0")  # добавка к 23 собственным входам деревьев (d0 = rv уже входит в 23)


def components(panel: pd.DataFrame) -> pd.DataFrame:
    """d0, w0, m0, j0 по всем строкам панели (индекс панели, уникальный; порядок строк результата — как в панели)."""
    if not panel.index.is_unique:
        raise ValueError("индекс панели не уникален")
    p = panel[["ticker", "date", "rv", "jump"]].sort_values(["ticker", "date"], kind="stable")
    g = p.groupby("ticker", sort=False)["rv"]
    rv, jmp = p["rv"].to_numpy(dtype=float), p["jump"].to_numpy(dtype=float)
    ok = np.isfinite(rv) & (rv > 0) & np.isfinite(jmp)
    with np.errstate(all="ignore"):
        j0 = np.where(ok, jmp / np.where(ok, rv, 1.0), 0.0)
    out = pd.DataFrame({"d0": rv, "w0": g.transform(lambda s: s.rolling(W_DAYS, min_periods=1).mean()),
                        "m0": g.transform(lambda s: s.rolling(M_DAYS, min_periods=1).mean()), "j0": np.where(np.isfinite(j0), j0, 0.0)}, index=p.index)
    return out.loc[panel.index]


def _x(df: pd.DataFrame) -> np.ndarray:
    return df[list(COMP)].to_numpy(dtype=float)


def usable(df: pd.DataFrame) -> np.ndarray:
    """Строки, где d0, w0, m0 конечны и > 0."""
    x = _x(df)
    return np.isfinite(x).all(axis=1) & (x > 0).all(axis=1)


def design(df: pd.DataFrame, with_j: bool) -> np.ndarray:
    """[1, ln d0, ln w0, ln m0] и, при with_j, пятый столбец j0; на непригодных строках — заглушка (их отбрасывает вызывающий)."""
    x, ok = _x(df), usable(df)
    cols = [np.ones(len(df))] + [np.log(np.where(ok, x[:, i], 1.0)) for i in range(3)]
    return np.column_stack(cols + ([df["j0"].to_numpy(dtype=float)] if with_j else []))


def fit(df: pd.DataFrame, y: np.ndarray, mask: np.ndarray, with_j: bool):
    """Коэффициенты МНК по пригодным строкам маски; None, если их меньше MIN_ROWS."""
    d = df[mask]
    ok = usable(d)
    if int(ok.sum()) < MIN_ROWS:
        return None
    coef, *_ = np.linalg.lstsq(design(d, with_j)[ok], np.asarray(y)[mask][ok], rcond=None)
    return coef


def predict(df: pd.DataFrame, coef, fallback: float, with_j: bool) -> np.ndarray:
    """Опора строк df: x·coef на пригодных строках, иначе fallback; результат конечен."""
    out = np.full(len(df), float(fallback))
    if coef is None:
        return out
    ok = usable(df)
    out[ok] = design(df, with_j)[ok] @ coef
    return out
