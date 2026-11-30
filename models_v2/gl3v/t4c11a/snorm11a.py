"""Р7-K11A, K11A-1: оператор нормировки S (W9, KARTA K50) для сырой поправки деревьев g — по бумаге, на строках пула подгонки T (карточка C11 h1, разд. 3).

S_i(g) = clip(g; min_{T,i} g, max_{T,i} g) − ln( (1/|T_i|) Σ_{T_i} e^{g} ).

Уровень по бумаге остаётся у гибрида: на строках T среднее множителя e^{S} равно 1 (`level_dev` считается по ПРИМЕНЁННОМУ ряду, не отдельным вызовом, урок № 205). S(0) ≡ 0 побитно.
Бумага с < 2 строками в T — отказ (SystemExit). Границы и нормировка берутся только по T (в блоках R — T_b, в итоговой подгонке — пул месяца или года), не по строкам прогноза. Ничего не пишет."""
from __future__ import annotations

import numpy as np

LEVEL_TOL = 1e-12


def _mask(n: int, T) -> np.ndarray:
    T = np.asarray(T)
    if T.dtype == bool:
        return T
    m = np.zeros(n, bool)
    m[T] = True
    return m


def fit_s(g, tk, T) -> dict:
    """{бумага: (min_T g, max_T g, ln mean_T e^g)} по строкам T (маска или индексы)."""
    g, tk = np.asarray(g, float), np.asarray(tk)
    m, sb = _mask(len(g), T), {}
    for t in np.unique(tk):
        r = (tk == t) & m
        if r.sum() < 2:
            raise SystemExit(f"S: у бумаги {t} в пуле подгонки {int(r.sum())} строк (< 2): отказ")
        gt = g[r]
        sb[t] = (float(gt.min()), float(gt.max()), float(np.log(np.mean(np.exp(gt)))))
    return sb


def apply_s(sb: dict, g, tk) -> np.ndarray:
    """ln A = clip(g; lo, hi) − c по бумаге; бумага вне словаря — отказ."""
    g, tk = np.asarray(g, float), np.asarray(tk)
    out = np.full(len(g), np.nan)
    for t, (lo, hi, c) in sb.items():
        r = tk == t
        out[r] = np.clip(g[r], lo, hi) - c
    if np.isnan(out).any():
        raise SystemExit("S: есть бумага без границ пула подгонки (нет в словаре)")
    return out


def level_dev(lna, tk, T) -> float:
    """max по бумагам |mean_T e^{ln A} − 1| на ПРИМЕНЁННОМ ряде."""
    lna, tk, m = np.asarray(lna, float), np.asarray(tk), _mask(len(lna), T)
    return float(max(abs(np.mean(np.exp(lna[(tk == t) & m])) - 1.0) for t in np.unique(tk)))


def s_op(g, tk, T) -> np.ndarray:
    """Оператор целиком: границы и нормировка по T, применение ко всем строкам; уровень на T проверяется по результату."""
    sb = fit_s(g, tk, T)
    out = apply_s(sb, g, tk)
    lev = level_dev(out, tk, T)
    if not lev <= LEVEL_TOL:
        raise RuntimeError(f"S: mean_T e^A ≠ 1 на применённом множителе, отклонение {lev:.3e}")
    return out
