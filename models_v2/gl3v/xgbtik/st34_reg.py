"""Круг 11 (лист К11-Л1): регрессия опор «логарифмическая связь + ограничение скачка» и «общие наклоны» — чистые функции, файлов не читают. Основа — `st31_reg` (круг 10), вызывается, не копируется.

Новшества карточки К11 п. 2:
1. Ограничение скачка «c»: при ПРОГНОЗЕ каждый из шести регрессоров скачка (J_t^λ и лаги 5, 6, 8, 10, 12) берётся не выше своего наибольшего значения среди обучающих пар ЭТОЙ регрессии (`jump_max`);
   обучающие пары не меняются. Там, где ни один скачок не превышает этого максимума, прогноз равен прогнозу круга 10 побитно (`np.minimum` не меняет значений, форма матрицы та же).
2. Общие наклоны «x»: одна МНК-регрессия на обучающие пары всех бумаг якоря с константой каждой бумаги (`const_block`) и общими коэффициентами при остальных регрессорах; свои регрессоры sn0, v0 и пол — как у `p`.
   Пол, границы v0, обучающий максимум скачков, границы прогноза и среднее для замены — по обучающим парам СВОЕЙ бумаги (`part`). Бумага с числом пригодных пар меньше 100 в регрессию не входит и опоры не имеет.
Столбцы матрицы: [1, ln RV_d, ln RV_w, ln RV_m, J×6] + [sn0, v0] (p, x); регрессоры скачка — столбцы 4…9. Две границы прогноза — как у `st31_reg.predict`.
Имена `jump_max`, `train_design`, `const_block`, `anchor_date`, `pit_check` вызываются через имена модуля (тесты подменяют их мутантами)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import st31_reg as G

N_MIN, EPS, K_UP, LAM, WIN_MONTHS = G.N_MIN, G.EPS, G.K_UP, G.LAM, G.WIN_MONTHS
JC = slice(4, 10)  # столбцы регрессоров скачка в матрице


def own_kind(own: str) -> str:
    """`x` (общие наклоны) строится на тех же регрессорах, что `p`."""
    return "p" if own == "x" else own


def jump_max(J: np.ndarray, tr: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """Наибольшие значения шести регрессоров скачка среди обучающих пар (tr; ix — все строки бумаги, здесь не нужны)."""
    return J[tr].max(axis=0)


def train_design(pr, own: str, floor, cand: np.ndarray) -> tuple:
    """Матрица ОБУЧАЮЩИХ строк: без ограничения скачка (оно только при прогнозе)."""
    return G.design_rows(pr, own, floor, cand)


def part(pr, own: str, raw: np.ndarray, yln: np.ndarray, cand: np.ndarray, ix: np.ndarray):
    """Обучающая часть бумаги: SimpleNamespace(X, y, floor, stats, v0b, jmax, n, tr) или None (меньше 100 пригодных пар). Всё — только по парам cand (пригодные — tr)."""
    kind = own_kind(own)
    floor = G.floor_value(pr.d0, cand, ix) if kind == "p" else None
    X, ok = train_design(pr, kind, floor, cand)
    tr = cand[ok]
    if len(tr) < N_MIN:
        return None
    y = yln[tr]
    if floor is not None and floor + EPS > 0:  # пол цели оценки: ln(max(RV, пол) + EPS)
        y = np.maximum(y, np.log(floor + EPS))
    return SimpleNamespace(X=X[ok], y=y, floor=floor, stats=G.target_stats(raw, yln, tr, ix), v0b=None if kind == "0" else G.v0_bounds(pr.v0, tr, ix),
                           jmax=jump_max(pr.J, tr, ix), n=len(tr), tr=tr)


def _fit_of(pt, b: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(b=b, floor=pt.floor, stats=pt.stats, v0b=pt.v0b, jmax=pt.jmax, n=pt.n, tr=pt.tr)


def fit_single(pt):
    """Регрессия бумаги на своих парах (как `st31_reg.fit`) или None (вырожденная матрица)."""
    b, _, rank, _ = np.linalg.lstsq(pt.X, pt.y, rcond=None)
    return None if int(rank) < pt.X.shape[1] else _fit_of(pt, b)


def const_block(sizes: list) -> np.ndarray:
    """Константы бумаг: столбец на бумагу, единицы на её строках (бумаги — в порядке sizes)."""
    Z = np.zeros((sum(sizes), len(sizes)))
    r = 0
    for k, n in enumerate(sizes):
        Z[r:r + n, k] = 1.0
        r += n
    return Z


def fit_common(parts: dict) -> dict:
    """{бумага: регрессия} для общих наклонов: одна МНК на пары всех бумаг (parts — {бумага: part}, None пропускаются); пустой словарь — вырождение или нет бумаг."""
    parts = {t: q for t, q in parts.items() if q is not None}
    if not parts:
        return {}
    ts = list(parts)
    Z = const_block([parts[t].n for t in ts])
    X = np.hstack([Z, np.vstack([parts[t].X[:, 1:] for t in ts])])
    b, _, rank, _ = np.linalg.lstsq(X, np.concatenate([parts[t].y for t in ts]), rcond=None)
    if int(rank) < X.shape[1]:
        return {}
    return {t: _fit_of(parts[t], np.concatenate([[b[k]], b[len(ts):]])) for k, t in enumerate(ts)}


def predict(pr, own: str, f, te: np.ndarray) -> tuple:
    """(ln-прогноз опоры, флаг замены, флаг «скачок ограничен») для строк te: скачки не выше обучающего максимума регрессии; v0 — в границах обучающих пар; затем две границы прогноза."""
    X, ok = G.design_rows(pr, own_kind(own), f.floor, te)
    over = ok & (X[:, JC] > f.jmax).any(axis=1)
    X[:, JC] = np.minimum(X[:, JC], f.jmax)
    if f.v0b is not None:
        X[:, -1] = np.clip(X[:, -1], f.v0b[0], f.v0b[1])
    with np.errstate(all="ignore"):
        z = X @ f.b
        lo, hi = np.log(f.stats[0]), np.log(f.stats[1]) + np.log(G.K_UP) / G.LAM
        bad = ~ok | ~np.isfinite(z) | (z < lo) | (z > hi)
    return np.where(bad, f.stats[2], z), bad, over


def anchor_date(y: int, mo: int | None) -> pd.Timestamp:
    """Граница графика: 01.01.y (g, k) или 1-е число месяца mo года y (m)."""
    return pd.Timestamp(y, 1 if mo is None else mo, 1)


def pit_check(date, tp, tr: np.ndarray, y: int, mo: int | None, graph: str, win: str) -> None:
    """Независимая от масок проверка (арифметика месяцев, граница считается заново из года и месяца): цель закрыта до D; дата пары раньше B
    (k: 01.01.(y−1); g и m: D) и при окне 62 не раньше B − 62 мес."""
    if not len(tr):
        return
    d = pd.Timestamp(y, 1 if mo is None else mo, 1)
    b = pd.Timestamp(y - 1, 1, 1) if graph == "k" else d
    k = b.year * 12 + b.month - 1 - WIN_MONTHS
    lo = pd.Timestamp(k // 12, k % 12 + 1, 1)
    tmax, dmax, dmin = pd.Timestamp(tp[tr].max()), pd.Timestamp(date[tr].max()), pd.Timestamp(date[tr].min())
    if tmax >= d or dmax >= b or (win == "62" and dmin < lo):
        raise G.K.PitError(f"якорь {d.date()}, график {graph}, окно {win}: обучение {dmin.date()}…{dmax.date()}, цель до {tmax.date()} вне границ")
