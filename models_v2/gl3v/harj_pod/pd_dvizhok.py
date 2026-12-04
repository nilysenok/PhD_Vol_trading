"""HARJ-POD: движок клетки. По каждому тикеру своя регрессия (МНК lstsq): y^λ = α + β·(RV^d, RV^w, RV^m)^λ + γ·(скачки)^λ (λ = 0 — логарифмы, без поправки и фильтра); прогноз F = ŷ^(1/λ) после фильтра
формы (прогноз в шкале формы вне [min, max] цели обучения своей бумаги и своего якоря или не конечный → среднее этой цели). Якорь — дата начала периода D (1 января; 1 января и 1 июля; раз в квартал):
обучение — пары с датой строго раньше D − 1 год, окно — от этой границы назад `okno_let` (шаг 0,5 года) или с начала данных; цель обучающей пары закрыта до D; дефектные пары вне обучения (правило движка круга 3).
Отдельный прогон теста 2019: пары с датой 2014–2017 и целью ≤ 31.12.2017, одна оценка на 2018–2019, 2018 в оценку не входит. Строительные блоки `harj_k3.k3_dvizhok` только импортируются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.t1 import feat

from . import pd_spec as S


class SplitError(Exception):
    """Обучающая выборка отдельного прогона нарушает границы."""


def power(a, lam: float) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.sqrt(a) if lam == 0.5 else a if lam == 1 else a ** lam


def design(p: pd.DataFrame, c: S.Cell) -> tuple:
    """(X без константы, ok): λ-степень (RV^d, RV^w, RV^m) и скачков клетки (ln при λ = 0, сторож 1e-10). ok — окна и столбцы скачков конечны (без заполнения медианой)."""
    raw = D.rv_raw(p, c.nov)
    J = p[list(c.jcols)].to_numpy(dtype=float) if c.jcols else np.zeros((len(p), 0))
    ok = np.isfinite(raw).all(axis=1) & np.isfinite(J).all(axis=1)
    if c.lam == 0:
        return np.hstack([feat.lg(raw), feat.lg(J)]), ok
    return power(np.clip(np.nan_to_num(np.hstack([raw, J])), 0.0, None), c.lam), ok


def target(y, lam: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return np.log(y + S.EPS) if lam == 0 else power(np.clip(y, 0.0, None), lam)


def to_f(z, lam: float) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.clip(np.exp(z) if lam == 0 else np.power(np.clip(z, 0.0, None), 1.0 / lam), S.EPS, None)


def anchors(years, per: int) -> list:
    """[(D, конец периода)]: по `per` месяцев (12 → 1 января; 6 → 1 января, 1 июля; 3 → кварталы)."""
    return [(pd.Timestamp(y, m, 1), pd.Timestamp(y, m, 1) + pd.DateOffset(months=per)) for y in years for m in range(1, 13, per)]


def bounds(c: S.Cell, d: pd.Timestamp) -> tuple:
    """Обучение якоря D: lo ≤ дата < hi; hi = D − 1 год, lo = D − 1 год − окно (None — с начала данных)."""
    lo = None if c.okno_let is None else d - pd.DateOffset(months=12 + int(round(12 * c.okno_let)))
    return lo, d - pd.DateOffset(years=1)


def train_mask(c: S.Cell, d, date, base: np.ndarray) -> np.ndarray:
    lo, hi = bounds(c, d)
    m = base & (date < np.datetime64(hi))
    return m if lo is None else m & (date >= np.datetime64(lo))


def _lo_literal(c: S.Cell, d) -> pd.Timestamp | None:
    k = d.year * 12 + d.month - 1 - 12 - int(round(12 * c.okno_let)) if c.okno_let is not None else None
    return None if k is None else pd.Timestamp(k // 12, k % 12 + 1, 1)


def pit_check(c: S.Cell, d, date, tp, m: np.ndarray) -> dict:
    """Независимая от маски проверка (границы считаются арифметикой месяцев): дата обучения раньше D − 1 год, цель закрыта до D, окно не шире заявленного; иначе PitError."""
    if not m.any():
        return {"max_date": None, "max_tp": None}
    dmax, dmin, tmax = pd.Timestamp(date[m].max()), pd.Timestamp(date[m].min()), pd.Timestamp(tp[m].max())
    lo = _lo_literal(c, d)
    if dmax >= pd.Timestamp(d.year - 1, d.month, 1) or tmax >= d or (lo is not None and dmin < lo):
        raise D.PitError(f"{c.id} якорь {d.date()}: обучение {dmin.date()}…{dmax.date()} (t⁺ {tmax.date()}) нарушает границы")
    return {"max_date": str(dmax.date()), "max_tp": str(tmax.date())}


def _inputs(p: pd.DataFrame, c: S.Cell, h: int, excl: bool = True) -> tuple:
    X, ok = design(p, c)
    raw = p[f"y{h}"].to_numpy(dtype=float)
    yt = target(np.where(np.isfinite(raw), raw, 1.0), c.lam)
    date, tp, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy()
    base = ok & np.isfinite(raw) & np.isfinite(yt) & ~pd.isna(tp)
    if excl:
        base &= ~D.defect_flags(p, D.scan_days(p), c, h)
    return X, ok, yt, date, tp, tk, base


def fit_ticker(X, yt, tr, te, tk, t, c: S.Cell, label: str) -> tuple:
    """Регрессия бумаги t на обучающих строках tr; (строки te, прогноз в шкале формы после фильтра, флаг замены, ŷ до фильтра, сведения). Меньше n_min пар или вырожденная матрица — D.Inadmissible (подмены пулом нет)."""
    i = tr[tk[tr] == t]
    if len(i) < S.N_MIN:
        raise D.Inadmissible(f"{c.id}: {t} якорь {label}: {len(i)} пар < {S.N_MIN}")
    Z = np.column_stack([X[i], np.ones(len(i))])
    b, rank, cond = D.ols(Z, yt[i])
    if rank < Z.shape[1]:
        raise D.Inadmissible(f"{c.id}: {t} якорь {label}: ранг {rank} < {Z.shape[1]}")
    j = te[tk[te] == t]
    with np.errstate(all="ignore"):  # неконечный ŷ не ошибка: фильтр заменяет его средним
        zraw = np.column_stack([X[j], np.ones(len(j))]) @ b
    z, repl = (zraw, np.zeros(len(j), bool)) if c.lam == 0 else D.filt(zraw, float(yt[i].min()), float(yt[i].max()), float(yt[i].mean()))
    return j, z, repl, zraw, {"n": int(len(i)), "cond": cond, "rank": rank, "coef": b.tolist(), "repl": int(repl.sum())}


def frame(p, j, z, repl, zraw, meta, c, h, step, label, date, tp, tk) -> pd.DataFrame:
    f = to_f(z, c.lam)
    undo = repl & np.isfinite(zraw) & (zraw > 0)  # «без замен»: ŷ^(1/λ) там, где ŷ > 0 (строка с ŷ ≤ 0 или не конечным остаётся с заменой)
    nof = np.where(undo, to_f(np.where(undo, zraw, 0.0), c.lam), f)
    return pd.DataFrame({"date": date[j], "ticker": tk[j], "rv": p[f"y{h}"].to_numpy()[j], "f": f, "tp": tp[j], "repl": repl, "step": step, "n_train": meta["n"], "anchor": label, "f_nof": nof})


def forecast(p: pd.DataFrame, c: S.Cell, h: int, scope: str, tickers=None, excl: bool = True) -> tuple:
    """Кадр прогнозов (date, ticker, rv, f, tp, repl, step, n_train, anchor, f_nof) и сведения якорей {дата D: {бумага: …, '_pit': …}} за годы dev или full."""
    X, ok, yt, date, tp, tk, base = _inputs(p, c, h, excl)
    evalm = np.isfinite(p[f"y{h}"].to_numpy(dtype=float))
    years = S.DEV_YEARS if scope == "dev" else S.FULL_YEARS
    pdate, rows, info = p["date"], [], {}
    for d, end in anchors(years, c.pereocenka):
        te = np.flatnonzero((date >= np.datetime64(d)) & (date < np.datetime64(end)) & evalm)
        if not len(te):
            continue
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        m = train_mask(c, d, date, base)
        label = str(d.date())
        info[label] = {"_pit": pit_check(c, d, date, tp, m)}
        for t in tickers or S.TICKERS:
            j, z, repl, zraw, meta = fit_ticker(X, yt, np.flatnonzero(m), te, tk, t, c, label)
            info[label][t] = meta
            rows.append(frame(p, j, z, repl, zraw, meta, c, h, d.year, label, date, tp, tk))
    fr = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return fr, info


def split_check(c: S.Cell, date, tp, m: np.ndarray) -> dict:
    """Независимая проверка отдельного прогона (границы — литералы): иначе SplitError."""
    if not m.any():
        raise SplitError("пустое обучение")
    d0, d1, t1 = pd.Timestamp(date[m].min()), pd.Timestamp(date[m].max()), pd.Timestamp(tp[m].max())
    lo = _lo_literal(c, pd.Timestamp(S.TEST_YEAR, 1, 1))
    if d0 < pd.Timestamp(S.TRAIN_START) or d1 > pd.Timestamp("2017-12-31") or t1 > pd.Timestamp("2017-12-31") or (lo is not None and d0 < lo):
        raise SplitError(f"обучение вне границ: даты {d0.date()}…{d1.date()}, цель до {t1.date()}")
    return {"min_date": str(d0.date()), "max_date": str(d1.date()), "max_tp": str(t1.date())}


def run_test(p: pd.DataFrame, c: S.Cell, h: int, tickers=None) -> tuple:
    """Отдельный прогон теста 2019: обучение — дата в [01.01.2014, 31.12.2017], цель ≤ 31.12.2017, окно клетки от 31.12.2017 назад, без дефектных пар; кадр — прогнозы 2018 (валидация) и 2019 одной оценкой."""
    X, ok, yt, date, tp, tk, base = _inputs(p, c, h)
    m = train_mask(c, pd.Timestamp(S.TEST_YEAR, 1, 1), date, base) & (date >= np.datetime64(pd.Timestamp(S.TRAIN_START))) & (tp <= np.datetime64(pd.Timestamp(S.TRAIN_END)))
    lim = split_check(c, date, tp, m)
    tr, yr = np.flatnonzero(m), p["date"].dt.year.to_numpy()
    te = np.flatnonzero(np.isin(yr, (S.VAL_YEAR, S.TEST_YEAR)) & np.isfinite(p[f"y{h}"].to_numpy(dtype=float)))
    assert ok[te].all(), "в тесте есть строки с неполными окнами"
    rows, info = [], {"_train": lim}
    for t in tickers or S.TICKERS:
        j, z, repl, zraw, meta = fit_ticker(X, yt, tr, te, tk, t, c, "test2019")
        info[t] = meta
        rows.append(frame(p, j, z, repl, zraw, meta, c, h, yr[j], "test2019", date, tp, tk))
    fr = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return fr, info


def excluded_counts(p: pd.DataFrame, c: S.Cell, h: int) -> dict:
    """Число дефектных пар (с целью и полными окнами) и сколько их среди строк оценки 2017–2025 (обязано быть 0)."""
    X, ok = design(p, c)
    flag = D.defect_flags(p, D.scan_days(p), c, h) & ok & np.isfinite(p[f"y{h}"].to_numpy(dtype=float))
    return {"pairs": int(flag.sum()), "in_eval": int((flag & p["date"].dt.year.between(2017, 2025).to_numpy()).sum())}
