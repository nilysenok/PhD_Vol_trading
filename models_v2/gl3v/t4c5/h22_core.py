"""Р5-C5H22: ступени Z1, Z1t, Z1c гибрида h = 22 (карточка `T4/C5/C5_CARD_h22.md`, разд. 3; решения — `GATES_H22.md`).

Кадр fr: date, ticker, y, tp (y > 0, строка = пара (d, t⁺)); lf — ln F⁰ входного ряда (массив по строкам кадра); steps — месячные шаги
(`train`, `test`, `start`; как у `c1_stage.steps_of`). Обучение каждого шага — только закрытые пары (t⁺ ≤ минимальной даты теста), «закрыто + 1» запрещено.

- `anchor_pit` — ā_{i,d}: расширяющееся среднее ln F⁰ бумаги по строкам с датой ≤ d (прогноз известен на d), не меньше MIN_ANCH строк, иначе NaN;
- `shrink_walk` — ln F = lf − (1 − β)·(lf − якорь), β ∈ GRID по QLIKE закрытых пар пула, где якорь определён; меньше MIN_POOL закрытых сессий — β = 1 (вход побитно);
- Z1 — свой якорь; Z1c — среднее ā по бумагам на дату (вклад уровня бумаги);
- Z1t — контроль: якорь тот же, отклонение (lf − ā) блоками по BLOCK строк перемешано внутри бумаги (seed 1); разрушает остаточную динамику, уровень сохраняет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_fit as F, c1_stage as S

MIN_ANCH, MIN_POOL, BLOCK, SEED = 250, S.MIN_POOL, 22, 1
GRID = np.round(np.arange(0.0, 1.0001, 0.1), 1)


def closed(fr, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """Строки обучения шага, закрытые к началу теста: t⁺ ≤ минимальной даты теста."""
    if len(te) == 0:
        return tr
    return tr[fr["tp"].to_numpy("datetime64[ns]")[tr] <= fr["date"].to_numpy("datetime64[ns]")[te].min()]


def _by_ticker(fr) -> list:
    """Позиции строк каждой бумаги по возрастанию даты (бумаги по алфавиту); дубль даты бумаги — отказ."""
    date, out = fr["date"].to_numpy("datetime64[ns]"), []
    for _, ix in sorted(fr.groupby("ticker").indices.items()):
        ix = ix[np.argsort(date[ix], kind="stable")]
        if (np.diff(date[ix]) == np.timedelta64(0)).any():
            raise ValueError("кадр: дубль даты у бумаги")
        out.append(ix)
    return out


def expanding_mean(fr, v: np.ndarray, min_n: int) -> np.ndarray:
    """Среднее конечных значений v бумаги по строкам с датой ≤ даты строки; меньше min_n значений — NaN."""
    out = np.full(len(fr), np.nan)
    for ix in _by_ticker(fr):
        x = v[ix]
        f = np.isfinite(x)
        n = np.cumsum(f)
        out[ix] = np.where(n >= min_n, np.cumsum(np.where(f, x, 0.0)) / np.maximum(n, 1), np.nan)
    return out


def anchor_pit(fr, lf: np.ndarray) -> np.ndarray:
    return expanding_mean(fr, lf, MIN_ANCH)


def cross_anchor(fr, a: np.ndarray) -> np.ndarray:
    """Z1c: среднее ā по бумагам с определённым ā на дату; где свой ā не определён — NaN (те же строки, что у Z1)."""
    m = pd.Series(a).groupby(fr["date"].to_numpy()).transform("mean").to_numpy(float)
    return np.where(np.isfinite(a), m, np.nan)


def perm_dev(fr, dev: np.ndarray, block: int = BLOCK, seed: int = SEED) -> np.ndarray:
    """Блочная перестановка отклонений внутри бумаги (блоки по `block` строк с определённым dev; позиции NaN на месте)."""
    out, rng = dev.copy(), np.random.default_rng(seed)
    for ix in _by_ticker(fr):
        ix = ix[np.isfinite(dev[ix])]
        ch = [ix[i:i + block] for i in range(0, len(ix), block)]
        if ch:
            out[ix] = dev[np.concatenate([ch[k] for k in rng.permutation(len(ch))])]
    return out


def control_inputs(fr, lf: np.ndarray) -> tuple:
    """Z1t: (якорь ā, перемешанное отклонение, ln F контроля = ā + перемешанное отклонение; без ā — вход)."""
    a = anchor_pit(fr, lf)
    dp = perm_dev(fr, lf - a)
    return a, dp, np.where(np.isfinite(dp), a + dp, lf)


def fit_beta(y: np.ndarray, a: np.ndarray, dev: np.ndarray) -> float:
    """β ∈ GRID, минимум среднего QLIKE ln F = a + β·dev по закрытым парам (при равенстве — меньший β)."""
    return float(GRID[int(np.argmin([np.mean(F.qlike_ln(y, a + b * dev)) for b in GRID]))])


def shrink_walk(fr, steps, lf: np.ndarray, a: np.ndarray, dev: np.ndarray, fb: np.ndarray | None = None):
    """ln F = lf − (1 − β)·dev там, где якорь и dev определены; иначе fb (по умолчанию lf). -> (ln F, журнал с β по месяцам)."""
    y, ok = fr["y"].to_numpy(float), np.isfinite(a) & np.isfinite(dev)
    fb = lf if fb is None else fb

    def fn(tr, te):
        tr = closed(fr, tr, te)
        trm = tr[ok[tr]]
        beta = 1.0 if S.nses(fr, trm) < MIN_POOL else fit_beta(y[trm], a[trm], dev[trm])
        return np.where(ok[te], lf[te] - (1.0 - beta) * np.where(ok[te], dev[te], 0.0), fb[te]), {"beta": beta}
    return S.walk(fr, steps, fn)


def z1_walk(fr, steps, lf: np.ndarray):
    a = anchor_pit(fr, lf)
    return shrink_walk(fr, steps, lf, a, lf - a)


def z1t_walk(fr, steps, lf: np.ndarray):
    a, dp, lfc = control_inputs(fr, lf)
    return shrink_walk(fr, steps, lfc, a, dp)


def z1c_walk(fr, steps, lf: np.ndarray):
    ac = cross_anchor(fr, anchor_pit(fr, lf))
    return shrink_walk(fr, steps, lf, ac, lf - ac)
