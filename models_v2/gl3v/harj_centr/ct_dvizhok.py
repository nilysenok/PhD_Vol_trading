"""HARJ-CENTR: движок клетки центрирования поверх `harj_pod` без его правки. Отличия от `pd_dvizhok`: (1) лаг k скачка — `jump` бумаги, сдвинутый на k её торговых строк (для k = 1, 5, 22 побитно равен готовым `jump_lag{k}`);
(2) верхняя граница фильтра — k_up · max цели обучения бумаги и якоря в шкале формы (k_up = 1 — как `D.filt`); нижняя прежняя; (3) окно оценки — месяцы; (4) охрана: панель с датой или целью позже 03.02.2026 — отказ ДО счёта.
Кадр прогнозов — столбцы `pd_dvizhok.frame` плюс `up` (замена сверху: ŷ > k_up · max). Всё остальное (степень, МНК по бумаге, границы обучения, дефектные пары, якоря) — функции `pd_dvizhok`/`k3_dvizhok`."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P

from . import ct_ohrana as OH, ct_spec as S


def lag_col(p: pd.DataFrame, k: int) -> np.ndarray:
    """`jump`, сдвинутый на k строк внутри бумаги (признак на дату t — из строк ≤ t)."""
    return p.groupby("ticker", sort=False)["jump"].shift(k).to_numpy(dtype=float)


def jump_matrix(p: pd.DataFrame, c: S.Kl) -> np.ndarray:
    return np.column_stack([p["jump"].to_numpy(dtype=float)] + [lag_col(p, k) for k in c.lagi])


def design(p: pd.DataFrame, c: S.Kl) -> tuple:
    """(X без константы, ok): λ-степень (RV^d, RV^w, RV^m) и скачков клетки; ok — окна и скачки конечны (без заполнения медианой)."""
    raw, J = D.rv_raw(p, False), jump_matrix(p, c)
    ok = np.isfinite(raw).all(axis=1) & np.isfinite(J).all(axis=1)
    return E.power(np.clip(np.nan_to_num(np.hstack([raw, J])), 0.0, None), c.lam), ok


def filt(z, lo: float, hi: float, mean: float, k_up: float) -> tuple:
    """Фильтр: ŷ не конечный, ниже min или выше k_up · max цели обучения → среднее цели. k_up = 1 — прежний фильтр. Возвращает (прогноз, флаг замены)."""
    z = np.asarray(z, dtype=float)
    bad = ~np.isfinite(z) | (z < lo) | (z > k_up * hi)
    return np.where(bad, mean, z), bad


def _inputs(p: pd.DataFrame, c: S.Kl, h: int, excl: bool = True) -> tuple:
    X, ok = design(p, c)
    raw = p[f"y{h}"].to_numpy(dtype=float)
    yt = E.target(np.where(np.isfinite(raw), raw, 1.0), c.lam)
    date, tp, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["ticker"].to_numpy()
    base = ok & np.isfinite(raw) & np.isfinite(yt) & ~pd.isna(tp)
    if excl:
        base &= ~D.defect_flags(p, D.scan_days(p), c, h)
    return X, ok, yt, date, tp, tk, base


def fit_ticker(X, yt, tr, te, tk, t, c: S.Kl, label: str) -> tuple:
    """Регрессия бумаги t на строках tr; (строки te, прогноз после фильтра, флаг замены, ŷ до фильтра, сведения). Меньше n_min пар или вырожденная матрица — D.Inadmissible."""
    i = tr[tk[tr] == t]
    if len(i) < P.N_MIN:
        raise D.Inadmissible(f"{c.id}: {t} якорь {label}: {len(i)} пар < {P.N_MIN}")
    Z = np.column_stack([X[i], np.ones(len(i))])
    b, rank, cond = D.ols(Z, yt[i])
    if rank < Z.shape[1]:
        raise D.Inadmissible(f"{c.id}: {t} якорь {label}: ранг {rank} < {Z.shape[1]}")
    j = te[tk[te] == t]
    with np.errstate(all="ignore"):
        zraw = np.column_stack([X[j], np.ones(len(j))]) @ b
    hi_k = c.k_up * float(yt[i].max())
    z, repl = filt(zraw, float(yt[i].min()), float(yt[i].max()), float(yt[i].mean()), c.k_up)
    return j, z, repl, zraw, {"n": int(len(i)), "cond": cond, "rank": rank, "coef": b.tolist(), "repl": int(repl.sum()), "hi_k": hi_k}


def frame(p, j, z, repl, zraw, meta, c, h, step, label, date, tp, tk) -> pd.DataFrame:
    fr = E.frame(p, j, z, repl, zraw, meta, c, h, step, label, date, tp, tk)
    fr["up"] = np.isfinite(zraw) & (zraw > meta["hi_k"])
    return fr


def forecast(p: pd.DataFrame, c: S.Kl, h: int, scope: str, tickers=None, excl: bool = True, years=None) -> tuple:
    """Кадр прогнозов (столбцы `pd_dvizhok.forecast` + `up`) и сведения якорей за годы dev или full (или явные `years`). Панель проверяется охраной до счёта."""
    OH.guard_panel(p)
    X, ok, yt, date, tp, tk, base = _inputs(p, c, h, excl)
    evalm = np.isfinite(p[f"y{h}"].to_numpy(dtype=float))
    yrs = years or (P.DEV_YEARS if scope == "dev" else P.FULL_YEARS)
    rows, info = [], {}
    for d, end in E.anchors(yrs, c.pereocenka):
        te = np.flatnonzero((date >= np.datetime64(d)) & (date < np.datetime64(end)) & evalm)
        if not len(te):
            continue
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        m = E.train_mask(c, d, date, base)
        label = str(d.date())
        info[label] = {"_pit": E.pit_check(c, d, date, tp, m)}
        for t in tickers or S.TICKERS:
            j, z, repl, zraw, meta = fit_ticker(X, yt, np.flatnonzero(m), te, tk, t, c, label)
            info[label][t] = meta
            rows.append(frame(p, j, z, repl, zraw, meta, c, h, d.year, label, date, tp, tk))
    fr = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return fr, info


def run_test(p: pd.DataFrame, c: S.Kl, h: int, tickers=None) -> tuple:
    """Отдельный прогон теста 2019: обучение — дата в [01.01.2014, 31.12.2017], цель ≤ 31.12.2017, окно клетки от 31.12.2017 назад, без дефектных пар; кадр — 2018 (валидация) и 2019 одной оценкой."""
    OH.guard_panel(p)
    X, ok, yt, date, tp, tk, base = _inputs(p, c, h)
    m = E.train_mask(c, pd.Timestamp(P.TEST_YEAR, 1, 1), date, base) & (date >= np.datetime64(pd.Timestamp(P.TRAIN_START))) & (tp <= np.datetime64(pd.Timestamp(P.TRAIN_END)))
    lim = E.split_check(c, date, tp, m)
    tr, yr = np.flatnonzero(m), p["date"].dt.year.to_numpy()
    te = np.flatnonzero(np.isin(yr, (P.VAL_YEAR, P.TEST_YEAR)) & np.isfinite(p[f"y{h}"].to_numpy(dtype=float)))
    assert ok[te].all(), "в тесте есть строки с неполными окнами"
    rows, info = [], {"_train": lim}
    for t in tickers or S.TICKERS:
        j, z, repl, zraw, meta = fit_ticker(X, yt, tr, te, tk, t, c, "test2019")
        info[t] = meta
        rows.append(frame(p, j, z, repl, zraw, meta, c, h, yr[j], "test2019", date, tp, tk))
    fr = pd.concat(rows, ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    return fr, info


def series_sha(fr: pd.DataFrame) -> str:
    """sha256 ряда: бумага, дата, прогноз `f` (побитно), признак замены."""
    hh = hashlib.sha256()
    hh.update("\n".join(fr["ticker"].astype(str)).encode())
    hh.update(pd.to_datetime(fr["date"]).to_numpy("datetime64[ns]").tobytes())
    hh.update(np.ascontiguousarray(fr["f"].to_numpy(dtype=float)).tobytes())
    hh.update(fr["repl"].to_numpy(dtype=np.uint8).tobytes())
    return hh.hexdigest()
