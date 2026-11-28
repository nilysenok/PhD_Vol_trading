"""Р5-C7A, K7-3: блоки новой информации дня для C7 h = 1 (карточка `C7_CARD_h1.md` разд. 3) — строго PIT: признак дня d — данные ≤ закрытия d. Без QLIKE.

Блоки (сырые; стандартизация — `standardize` по T_i бумаги, ddof = 1, обрезка ±4, NaN → 0, Д4 объявлено):
- ER — `xD` склада M10 (E_перест[D]/RV дня d); CMP — `z2`, `z3`; ROB — `xWs`; все — строка склада ТОЛЬКО даты d (`t4/c1_m10.py`);
- SUR — z1_d = ln(RV^О_d / F⁰_{d|d−1}) — по строке ядра, выпущенной в d − 1 (строка с t⁺ = d): ln y − ln F⁰ этой строки, дата признака = её t⁺;
- r — PIT-перцентиль RV^О_d среди сессий бумаги < d (доля строго меньших + ½ равных; меньше 250 прошлых сессий или нет RV — 0,5); в LIN r̃ = r − 0,5.
Контроли: `shift_block` — сдвиг на 252 сессии бумаги без переноса (без `np.roll`, первые 252 → NaN), `perm_block` — перестановка блоков по 22 сессии внутри бумаги.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_m10 as M

COLS = ("er", "z2", "z3", "z1", "ws", "rt")  # порядок столбцов матрицы блоков: ER, CMP (2), SUR, ROB, r̃
STORE = {"er": "xD", "z2": "z2", "z3": "z3", "ws": "xWs"}
MIN_HIST, SHIFT, BLK, CLIP = 250, 252, 22, 4.0


def load_store(end: pd.Timestamp) -> pd.DataFrame:
    """Склад M10 (r2): ticker, date, xD, z2, z3, xWs; только строки ≤ end."""
    d = pd.read_parquet(M.OUT, columns=["ticker", "date", "xD", "z2", "z3", "xWs"], filters=[("date", "<=", end)])
    d["date"] = pd.to_datetime(d["date"])
    return d


def surprise(fr: pd.DataFrame) -> pd.DataFrame:
    """z1: (ticker, date = t⁺ строки ядра) -> ln y − lk. Только h = 1: строка d − 1 выпущена на закрытии d − 1 для цели в день d."""
    if fr.attrs.get("h", 1) != 1:
        raise ValueError("SUR (z1) определён на h = 1")
    return pd.DataFrame({"ticker": fr["ticker"].to_numpy(), "date": fr["tp"].to_numpy(), "z1": np.log(fr["y"].to_numpy(float)) - fr["lk"].to_numpy(float)})


def pit_pct(v: np.ndarray, min_hist: int = MIN_HIST) -> np.ndarray:
    """Перцентиль v[i] среди v[j], j < i (строго меньших + ½ равных, доля); меньше `min_hist` прошлых значений или v[i] не число — 0,5. День i в окно сравнения не входит."""
    out, seen = np.full(len(v), 0.5), []
    for i, x in enumerate(np.asarray(v, float)):
        if not np.isfinite(x):
            continue
        n = len(seen)
        if n >= min_hist:
            lo, hi = bisect_left(seen, x), bisect_right(seen, x)
            out[i] = (lo + 0.5 * (hi - lo)) / n
        insort(seen, float(x))
    return out


def percentile_table(rv: pd.DataFrame) -> pd.DataFrame:
    """r по (ticker, date) из панели RV^О (столбцы date, ticker, rv); расширяющееся окно < d."""
    parts = []
    for t, g in rv.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        parts.append(pd.DataFrame({"ticker": t, "date": g["date"].to_numpy(), "r": pit_pct(g["rv"].to_numpy(float))}))
    return pd.concat(parts, ignore_index=True)


def blocks(fr: pd.DataFrame, store: pd.DataFrame, rv: pd.DataFrame) -> pd.DataFrame:
    """Сырые блоки на строках кадра `fr` (столбцы COLS + r): склад — строка даты d; z1 — из строки ядра с t⁺ = d; r — по панели RV^О."""
    key = fr[["ticker", "date"]]
    out = key.merge(store.rename(columns={v: k for k, v in STORE.items()})[["ticker", "date", *STORE]], on=["ticker", "date"], how="left", validate="one_to_one")
    out = out.merge(surprise(fr), on=["ticker", "date"], how="left", validate="one_to_one")
    out = out.merge(percentile_table(rv), on=["ticker", "date"], how="left", validate="one_to_one")
    out["r"] = out["r"].fillna(0.5)
    out["rt"] = out["r"] - 0.5
    out.index = fr.index
    return out[["ticker", "date", *COLS, "r"]]


def standardize(X: np.ndarray, tk: np.ndarray, mask_T: np.ndarray, n_std: int | None = None) -> np.ndarray:
    """x̃ = clip((x − μ)/s, ±4) по строкам T бумаги (μ, s — по mask_T строкам своей бумаги, ddof = 1); NaN, s = 0 или < 2 наблюдений → 0.
    Стандартизуются первые `n_std` столбцов (по умолчанию все, кроме последнего r̃); остальные только NaN → 0."""
    X = np.asarray(X, float)
    k = X.shape[1] - 1 if n_std is None else n_std
    out = np.where(np.isfinite(X), X, 0.0)
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        for j in range(k):
            x, m = X[i, j], mask_T[i] & np.isfinite(X[i, j])
            s = x[m].std(ddof=1) if m.sum() >= 2 else 0.0
            out[i, j] = np.where(np.isfinite(x), np.clip((x - x[m].mean()) / s, -CLIP, CLIP), 0.0) if s > 0 else 0.0
    return out


def shift_block(X: np.ndarray, tk: np.ndarray, k: int = SHIFT) -> np.ndarray:
    """Контроль LINk/GBMp: значение строки i — значение той же бумаги k сессий раньше; первые k сессий — NaN; без переноса с конца ряда (не `np.roll`).
    Строки кадра идут по возрастанию даты внутри бумаги."""
    X = np.asarray(X, float)
    out = np.full_like(X, np.nan)
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        if len(i) > k:
            out[i[k:]] = X[i[:-k]]
    return out


def perm_index(n: int, seed, blk: int = BLK) -> np.ndarray:
    """Индексы источника: порядок блоков по `blk` сессий переставлен (последний блок может быть короче); внутри блока порядок сохранён."""
    starts = np.arange(0, n, blk)
    order = np.random.default_rng(seed).permutation(len(starts))
    return np.concatenate([np.arange(s, min(s + blk, n)) for s in starts[order]]) if n else np.zeros(0, int)


def perm_block(X: np.ndarray, tk: np.ndarray, seed: int, blk: int = BLK) -> np.ndarray:
    """Контроль к2: блоки новой информации (все столбцы X вместе) переставлены блоками по 22 сессии внутри бумаги; seed бумаги = [seed, номер бумаги]."""
    X = np.asarray(X, float)
    out = np.empty_like(X)
    for c, t in enumerate(np.unique(tk)):
        i = np.flatnonzero(tk == t)
        out[i] = X[i[perm_index(len(i), [seed, c], blk)]]
    return out
