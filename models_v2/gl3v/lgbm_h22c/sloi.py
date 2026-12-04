"""Слои H22-8 (потолок рыночной части после затухания всплеска) и H22-9 (поправка на тип даты цели): чистые функции над массивами.

PIT: β и γ даты d выбираются по парам, чья цель известна к d (t⁺ ≤ d) — `pairs()` над `lgbm_h22a.layers.Pairs`.
Вложение: β = «без потолка» (inf) и γ = 0 возвращают вход побитно; относительная часть (ln F − среднее ln F по дате) не меняется.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.lgbm_h22a import layers as Ly

GB = (np.inf, 4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25)  # сетка β; первое — «без потолка»; ничья — меньший номер
GG = (0.0, 0.5, 1.0)  # сетка доли γ календаря; первое — «без поправки»
MINP = Ly.MINP  # меньше 60 закрытых пар — слой выключен


def pairs(date: np.ndarray, tp: np.ndarray, y: np.ndarray) -> Ly.Pairs:
    """Закрытые пары: пара входит в выбор параметра даты d, только если её t⁺ ≤ d."""
    return Ly.Pairs(date, tp, y)


def mean_by_date(codes: np.ndarray, k: int, v: np.ndarray) -> np.ndarray:
    """Среднее v по бумагам даты, вынесенное на строки."""
    return (np.bincount(codes, weights=v, minlength=k) / np.bincount(codes, minlength=k))[codes]


def shift_ln(f: np.ndarray, sh: np.ndarray) -> np.ndarray:
    """f · exp(sh) там, где sh ≠ 0; иначе f без изменения (побитно)."""
    with np.errstate(invalid="ignore"):
        return np.where(sh != 0.0, np.exp(np.log(f) + sh), f)


def cap(f: np.ndarray, codes: np.ndarray, k: int, on_row: np.ndarray, lev_row: np.ndarray, beta) -> np.ndarray:
    """Потолок: в режиме (on_row) рыночная часть M = среднее ln f по дате заменяется на min(M, ln β + lev); все бумаги даты сдвигаются на одну величину.
    Где режима нет или уровень не определён — f без изменения."""
    mk = mean_by_date(codes, k, np.log(f))
    use = np.asarray(on_row, bool) & np.isfinite(lev_row)
    with np.errstate(invalid="ignore", divide="ignore"):
        new = np.where(use, np.minimum(mk, np.log(np.asarray(beta, float)) + lev_row), mk)
    return shift_ln(f, np.where(use, new - mk, 0.0))


def cap_pit(pr: Ly.Pairs, f: np.ndarray, codes: np.ndarray, k: int, on_row: np.ndarray, lev_row: np.ndarray, grid=GB) -> tuple:
    """β из сетки по минимуму QLIKE закрытых пар (t⁺ ≤ d); меньше 60 пар — «без потолка»."""
    beta = Ly.pit(pr, lambda b: cap(f, codes, k, on_row, lev_row, b), grid, default=np.inf)
    return cap(f, codes, k, on_row, lev_row, beta), beta


def calendar(f: np.ndarray, coef_row: np.ndarray, gamma) -> np.ndarray:
    """ln F' = ln F + γ · c; c = 0 (или γ = 0) — f без изменения."""
    return shift_ln(f, np.asarray(gamma, float) * coef_row)


def calendar_pit(pr: Ly.Pairs, f: np.ndarray, coef_row: np.ndarray, grid=GG) -> tuple:
    gam = Ly.pit(pr, lambda g: calendar(f, coef_row, g), grid, default=0.0)
    return calendar(f, coef_row, gam), gam
