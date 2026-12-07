"""Круг 10 (лист К10-Л1): регрессия опоры «части K14 в логарифмической связи» — чистые функции, файлов не читают.

Цель — ln(RV_(t+h) + EPS); регрессоры — константа, ln RV_d, ln RV_w, ln RV_m (`st25_k14.rv_windows`: подстановка последнего положительного RV, средние 5 и 22 строк), J_t и лаги 5, 6, 8, 10, 12
в степени λ = 0,625 (`st25_k14.j_components`; скачок бывает нулём, поэтому степень, а не логарифм); «свои регрессоры» прежней опоры (`st12_har.components`): s — sn0 и v0, p — sn0, v0 и пол
(1-й процентиль RV дня t обучающих пар: к трём ln-регрессорам и к цели оценки). v0 при прогнозе ограничен [min, max] обучающих пар регрессии (как `st14_har.clipped`).
Две границы прогноза — в шкале RV: exp(ŷ) < min RV обучающих пар или > (max^λ · 1,25)^(1/λ) = max · 1,25^(1/λ), либо ŷ не конечен — замена средним ln цели обучения (как `st25_k14.predict`).
Строка с непригодным регрессором (окно или лаг не полны, RV ≤ 0 после пола) — то же среднее. Порог — 100 обучающих пар, иначе опоры нет.
Графики (карточка К10 п. 2): k — граница B = 01.01.(y−1), пара обучения: дата < B и цель закрыта до 01.01.y; g — граница B = 01.01.y, обучение: цель закрыта до B. Окно 62 — дата пары ≥ B − 62 мес.; e — без нижней границы.
Имена `jump_feat`, `window_lo`, `train_mask`, `floor_value`, `v0_bounds`, `target_stats`, `pit_check` вызываются через имена модуля (тесты подменяют их мутантами)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import st25_k14 as K
from .st12_har import components

LAM, N_MIN, EPS, K_UP, WIN_MONTHS = K.LAM, K.N_MIN, K.EPS, K.K_UP, K.WIN_MONTHS
OWN = ("0", "s", "p")  # свои регрессоры: нет / sn0 + v0 / sn0 + v0 + пол
WINS = ("62", "e")
GRAPHS = ("k", "g")


def jump_feat(j: np.ndarray) -> np.ndarray:
    """Скачок и его лаги: степень λ (не логарифм: скачок бывает нулём)."""
    return np.asarray(j, dtype=float) ** LAM


def prep(p: pd.DataFrame) -> SimpleNamespace:
    """Регрессоры панели (по строкам своей бумаги, по прошлым и текущему дню): R — три RV (n×3), J — степени скачков (n×6), okw — окна и лаги конечны, sn, v0, d0."""
    R = K.rv_windows(p)
    Jr = K.j_components(p).to_numpy(dtype=float)
    c = components(p)
    return SimpleNamespace(R=R, J=jump_feat(np.clip(np.nan_to_num(Jr), 0.0, None)), okw=np.isfinite(R).all(axis=1) & np.isfinite(Jr).all(axis=1),
                           sn=c["sn0"].to_numpy(dtype=float), v0=c["v0"].to_numpy(dtype=float), d0=c["d0"].to_numpy(dtype=float))


def design_rows(pr, own: str, floor: float | None, idx: np.ndarray) -> tuple:
    """(X строк idx, пригодность): [1, ln RV_d, ln RV_w, ln RV_m, J×6] + [sn0, v0] (s, p); пол — снизу к трём RV; непригодная строка — заглушка."""
    R = pr.R[idx]
    if floor is not None:
        R = np.where(np.isfinite(R), np.maximum(R, floor), R)
    ok = pr.okw[idx] & np.isfinite(R).all(axis=1) & (R > 0).all(axis=1)
    cols = [np.ones(len(idx))] + [np.log(np.where(ok, R[:, i], 1.0)) for i in range(3)] + [pr.J[idx, i] for i in range(pr.J.shape[1])]
    if own != "0":
        cols += [pr.sn[idx], pr.v0[idx]]
    return np.column_stack(cols), ok


def window_lo(b: pd.Timestamp, win: str):
    """Нижняя граница даты пары: B − 62 мес. (B — граница графика, не дата прогноза); окно e — нет."""
    return None if win == "e" else b - pd.DateOffset(months=WIN_MONTHS)


def boundary(d: pd.Timestamp, graph: str) -> pd.Timestamp:
    return d if graph == "g" else d - pd.DateOffset(years=1)


def train_mask(date, tp, base: np.ndarray, d: pd.Timestamp, graph: str, win: str) -> np.ndarray:
    """Пары обучения якоря D = 01.01.y: цель закрыта до D, дата пары раньше границы графика и (окно 62) не раньше B − 62 мес."""
    b, lo = boundary(d, graph), window_lo(boundary(d, graph), win)
    m = base & (tp < np.datetime64(d)) & (date < np.datetime64(b))
    return m if lo is None else m & (date >= np.datetime64(lo))


def pit_check(date, tp, tr: np.ndarray, d: pd.Timestamp, graph: str, win: str) -> None:
    """Независимая от масок проверка (арифметика месяцев): цель закрыта до D; дата пары раньше B (k: 01.01.(y−1)) и при окне 62 не раньше B − 62 мес."""
    if not len(tr):
        return
    b = pd.Timestamp(d.year - (graph == "k"), 1, 1)
    k = b.year * 12 + b.month - 1 - WIN_MONTHS
    lo = pd.Timestamp(k // 12, k % 12 + 1, 1)
    tmax, dmax, dmin = pd.Timestamp(tp[tr].max()), pd.Timestamp(date[tr].max()), pd.Timestamp(date[tr].min())
    if tmax >= d or dmax >= b or (win == "62" and dmin < lo):
        raise K.PitError(f"якорь {d.date()}, график {graph}, окно {win}: обучение {dmin.date()}…{dmax.date()}, цель до {tmax.date()} вне границ")


def floor_value(d0: np.ndarray, tr: np.ndarray, ix: np.ndarray) -> float:
    """Пол: 1-й процентиль конечных RV дня t ОБУЧАЮЩИХ пар (ix — все строки бумаги; здесь не нужны)."""
    x = d0[tr]
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 1.0)) if len(x) else 0.0


def v0_bounds(v0: np.ndarray, tr: np.ndarray, ix: np.ndarray) -> tuple:
    """(min, max) v0 обучающих пар регрессии."""
    return float(v0[tr].min()), float(v0[tr].max())


def target_stats(raw: np.ndarray, yln: np.ndarray, tr: np.ndarray, ix: np.ndarray) -> tuple:
    """(min RV, max RV, среднее ln цели) обучающих пар — только tr."""
    return float(raw[tr].min()), float(raw[tr].max()), float(yln[tr].mean())


def fit(pr, own: str, raw: np.ndarray, yln: np.ndarray, cand: np.ndarray, ix: np.ndarray):
    """Регрессия бумаги на парах cand → SimpleNamespace(b, floor, stats, v0b, n) или None (меньше 100 пригодных пар / вырожденная матрица)."""
    floor = floor_value(pr.d0, cand, ix) if own == "p" else None
    X, ok = design_rows(pr, own, floor, cand)
    tr = cand[ok]
    if len(tr) < N_MIN:
        return None
    y = yln[tr]
    if floor is not None and floor + EPS > 0:  # пол цели оценки: ln(max(RV, пол) + EPS)
        y = np.maximum(y, np.log(floor + EPS))
    b, _, rank, _ = np.linalg.lstsq(X[ok], y, rcond=None)
    if int(rank) < X.shape[1]:
        return None
    return SimpleNamespace(b=b, floor=floor, stats=target_stats(raw, yln, tr, ix), v0b=None if own == "0" else v0_bounds(pr.v0, tr, ix), n=len(tr), tr=tr)


def predict(pr, own: str, f, te: np.ndarray) -> tuple:
    """(ln-прогноз опоры после границ и замен, флаг замены) для строк te."""
    X, ok = design_rows(pr, own, f.floor, te)
    if f.v0b is not None:
        X[:, -1] = np.clip(X[:, -1], f.v0b[0], f.v0b[1])
    with np.errstate(all="ignore"):
        z = X @ f.b
        lo, hi = np.log(f.stats[0]), np.log(f.stats[1]) + np.log(K_UP) / LAM
        bad = ~ok | ~np.isfinite(z) | (z < lo) | (z > hi)
    return np.where(bad, f.stats[2], z), bad


def to_f(z) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.clip(np.exp(np.asarray(z, dtype=float)), EPS, None)
