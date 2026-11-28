"""Р4-T4C3: ступени A1–A6 карточки C3 как месячные прогоны (`c1_stage.walk`, шаги `wf.walk(freq='M')`: обучение — пары с t⁺ ≤ конца предыдущего месяца, «закрыто + 1» запрещено).

Компоненты смешивания: a = ln F_H, b = ln F_ML (ML = геометрическое среднее ln X и ln L). Вес w ∈ [0, 1] — один на всех (17 бумаг) по закрытым парам.
- `blend_walk` — A1 (арифметическое смешивание в уровнях, QLIKE по w), A2 (геометрическое, `fit_pi`), A3 (то же по последним `window` закрытым сессиям), A1e/A2e (w = ½);
- `regime_walk` — A6: три постоянных веса по терцилям режима r (пороги — по обучающим строкам, т. е. по закрытым датам; группа с < MIN_STATE строк и строки без r — общий w);
- `shift_walk` — A4 (c = медиана ln(y/F⁰) по закрытым парам), A4s (плацебо: медиана по случайному блоку из 22 закрытых сессий), A5 (оператор S над A4: ln A = clip(h) − ln mean_T e^h).
Для константной поправки S возвращает ln A = c − c = 0: A5 вырождена по построению (F = база до A4); ступень исполняется, чтобы слот не был пропущен молча (↺ 5 карточки C3).
До MIN_POOL (126) закрытых сессий w = ½; A4/A5 — до MIN_CORR (252) закрытых сессий поправки нет (база без изменений).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from models_v2.gl3v.t4 import c1_fit as F, c1_stage as S

MIN_POOL, MIN_CORR, MIN_STATE, BLOCK = S.MIN_POOL, S.MIN_CORR, S.MIN_STATE, 22
GRID = np.linspace(0.0, 1.0, 101)


def mix_geo(w, a, b):
    return (1.0 - w) * a + w * b


def mix_arith(w, a, b):
    return np.log((1.0 - w) * np.exp(a) + w * np.exp(b))


MIX = {"geo": mix_geo, "arith": mix_arith}


def _q_arith(w: float, y, ea, eb) -> float:
    f = (1.0 - w) * ea + w * eb
    return float(np.mean(y / f + np.log(f)))


def fit_w(form: str, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """w — минимум QLIKE по закрытым парам: geo — `fit_pi` (смешивание в ln), arith — сетка 101 точка + уточнение внутри соседних ячеек."""
    if form == "geo":
        return F.fit_pi(y, a, b)
    ea, eb = np.exp(a), np.exp(b)
    q = [_q_arith(w, y, ea, eb) for w in GRID]
    i = int(np.argmin(q))
    r = minimize_scalar(lambda w: _q_arith(w, y, ea, eb), bounds=(GRID[max(i - 1, 0)], GRID[min(i + 1, len(GRID) - 1)]), method="bounded", options=dict(xatol=1e-10))
    return float(r.x) if r.fun <= q[i] else float(GRID[i])


def last_sessions(fr, tr: np.ndarray, k: int | None) -> np.ndarray:
    """Строки обучения `tr` последних k закрытых сессий (по датам строк); k = None или сессий не больше k — все строки."""
    d = fr["date"].to_numpy()[tr]
    u = np.unique(d)
    return tr if k is None or len(u) <= k else tr[d >= u[-k]]


def blend_walk(fr, steps, a, b, form: str = "geo", window: int | None = None, equal: bool = False):
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if equal or S.nses(fr, tr) < MIN_POOL:
            w = 0.5
        else:
            ix = last_sessions(fr, tr, window)
            w = fit_w(form, y[ix], a[ix], b[ix])
        return MIX[form](w, a[te], b[te]), {"w": float(w)}
    return S.walk(fr, steps, fn)


def tercile_group(r: np.ndarray, q1: float, q2: float) -> np.ndarray:
    """0 — нижний терциль, 1 — средний, 2 — верхний, −1 — режим не определён."""
    g = np.where(r <= q1, 0, np.where(r <= q2, 1, 2))
    return np.where(np.isfinite(r), g, -1)


def regime_walk(fr, steps, a, b, r: np.ndarray):
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if S.nses(fr, tr) < MIN_POOL:
            return 0.5 * (a[te] + b[te]), {"w": [0.5] * 3}
        w_all = F.fit_pi(y[tr], a[tr], b[tr])
        rt, ws, q = r[tr], [w_all] * 3, (np.nan, np.nan)
        if np.isfinite(rt).sum() >= MIN_STATE:
            q = tuple(np.quantile(rt[np.isfinite(rt)], [1 / 3, 2 / 3]))
            gt = tercile_group(rt, *q)
            ws = [F.fit_pi(y[tr][gt == k], a[tr][gt == k], b[tr][gt == k]) if (gt == k).sum() >= MIN_STATE else w_all for k in range(3)]
        gs = tercile_group(r[te], *q) if np.isfinite(q[0]) else np.full(len(te), -1)
        w = np.where(gs >= 0, np.asarray(ws)[np.clip(gs, 0, 2)], w_all)
        return (1.0 - w) * a[te] + w * b[te], {"w": [float(x) for x in ws], "q": [float(x) for x in q]}
    return S.walk(fr, steps, fn)


def _block_rows(fr, tr: np.ndarray) -> np.ndarray:
    """Индексы (позиции в `tr`) строк одного случайного блока из BLOCK закрытых сессий; seed = число строк обучения (детерминированно)."""
    d = fr["date"].to_numpy()[tr]
    u = np.unique(d)
    nb = max(len(u) // BLOCK, 1)
    k = int(np.random.default_rng(len(tr)).integers(nb))
    lo, hi = u[k * BLOCK], u[min((k + 1) * BLOCK, len(u)) - 1]
    return np.flatnonzero((d >= lo) & (d <= hi))


def shift_walk(fr, steps, lf0: np.ndarray, kind: str = "median", use_s: bool = False):
    """kind: 'median' (A4) | 'block' (A4s); use_s — оператор S над поправкой (A5)."""
    y = fr["y"].to_numpy(float)

    def fn(tr, te):
        if S.nses(fr, tr) < MIN_CORR:
            return lf0[te], {"c": 0.0}
        res = np.log(y[tr]) - lf0[tr]
        c = float(np.median(res[_block_rows(fr, tr)] if kind == "block" else res))
        if use_s:
            lnA, _ = F.apply_s(np.full(len(tr), c), np.full(len(te), c))
            return lf0[te] + lnA, {"c": c, "s": True}
        return lf0[te] + c, {"c": c}
    return S.walk(fr, steps, fn)
