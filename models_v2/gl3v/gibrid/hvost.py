"""Хвост величины (круг 14, карточка К17): превышение расширяющегося прошлого квантиля 95 % этой величины.

Порог τ на дату d — `numpy.quantile` (линейная интерполяция) значений по всем строкам всех бумаг с датой СТРОГО раньше d; значение строки — то, что было вычислено на её собственную дату (для Ог — x с b на дату строки, для Лх — v своей даты). Строки с нечисловым значением в квантиль не входят.
До 252 известных дат (`pravila_l.kalendar`, дат с минимальным `tp` ≤ d) слои не действуют: оценка копится, применение — нет. Уровень 95 % задан до счёта, других не считать.
Мутации — функция-крючок `konec_proshlogo` (граница прошлого: (а) — квантиль по всей выборке или с датой d).
"""
from __future__ import annotations

import numpy as np

Q, MIN_IZV = 0.95, 252


def konec_proshlogo(ds, T: int) -> np.ndarray:
    """Для каждой даты календаря j (0…T−1) число строк с номером даты строго меньше j; `ds` — номера дат строк по возрастанию (мутация (а): side="right" — с датой d, или len(ds) — вся выборка)."""
    return np.searchsorted(ds, np.arange(T), side="left")


def porog(dj, x, T: int, q: float = Q) -> np.ndarray:
    """τ по датам календаря (T,): квантиль уровня q значений `x` строк с номером даты `dj` строго раньше даты; NaN — прошлых строк нет."""
    dj, x = np.asarray(dj), np.asarray(x, float)
    if len(dj) != len(x) or not 0.0 < q < 1.0:
        raise ValueError("dj и x разной длины или q вне (0, 1)")
    ok = np.isfinite(x)
    o = np.argsort(dj[ok], kind="stable")
    xs, ds = x[ok][o], dj[ok][o]
    ends, out = konec_proshlogo(ds, T), np.full(T, np.nan)
    for j in range(T):
        if ends[j] > 0:
            out[j] = np.quantile(xs[: ends[j]], q)
    return out


def dejstvuet(nk) -> np.ndarray:
    """Слой действует на дату, если известных дат не меньше 252."""
    return np.asarray(nk) >= MIN_IZV


def prevyshenie(x, tau) -> np.ndarray:
    """max(0, x − τ) там, где x и τ числа; иначе 0 (порога ещё нет или значения нет): положительно только при x > τ."""
    x, tau = np.asarray(x, float), np.asarray(tau, float)
    ok = np.isfinite(x) & np.isfinite(tau)
    return np.where(ok, np.maximum(0.0, np.where(ok, x - tau, 0.0)), 0.0)
