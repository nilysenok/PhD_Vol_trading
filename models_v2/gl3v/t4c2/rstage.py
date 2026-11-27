"""Цикл 2 гибрида, слот R (робастные поправки, п. 9 блока) и слот N (нормировка поправки).

Трактовка автора (↺ 3 карточки): z̃ = (ln F_X − ln F⁰, ln F_L − ln F⁰, ln RV_d − ln F⁰), F⁰ — база слота; ln F = ln F⁰ + γ₀ + z̃γ;
гребень (λ = 1e-3, свободный член не штрафуется), стандартизация по обучению, обрезка ±4, NaN → 0; ядро — `t4.c1_stage.ridge`
(обучение — пары с t⁺ < начала месяца, ≥ 252 закрытых сессии, иначе база). R1 — без S; R2 — R1 + квадраты разрывов; R1s — разрывы сдвинуты на 252
сессии внутри бумаги (`groupby.shift`, первые 252 строки бумаги — NaN, без переноса). N1 — та же поправка (форма `over` = R1 | R2) над той же базой
с оператором S; N1n — без S (абляция, совпадает с принятой R).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_stage as S

SHIFT = 252
NAMES = ("R1", "R2", "R1s", "N1", "N1n")


def gaps(fr: pd.DataFrame, lx: np.ndarray, ll: np.ndarray, lf0: np.ndarray) -> np.ndarray:
    """Разрывы (n × 3): ln F_X − ln F⁰, ln F_L − ln F⁰, ln RV_d − ln F⁰. Все — известны на закрытии d."""
    return np.c_[np.asarray(lx, float) - lf0, np.asarray(ll, float) - lf0, fr["ln_rv0"].to_numpy(float) - lf0]


def shift_in_ticker(fr: pd.DataFrame, X: np.ndarray, k: int = SHIFT) -> np.ndarray:
    """Сдвиг столбцов X на k строк (сессий) назад внутри бумаги; первые k строк бумаги — NaN. Не `np.roll`: ничего не переносится с конца."""
    d = pd.DataFrame(X, index=fr.index).groupby(fr["ticker"].to_numpy()).shift(k)
    return d.to_numpy(float)


def build(name: str, fr, steps, lf0: np.ndarray, lx: np.ndarray, ll: np.ndarray, src: np.ndarray | None = None, over: str = "R1") -> tuple:
    """-> (ln F, журнал). src — индекс перестановки состояний (контроль к2): разрывы берутся из других строк (внутри бумаги)."""
    if name not in NAMES or over not in ("R1", "R2"):
        raise KeyError((name, over))
    form = over if name in ("N1", "N1n") else name
    X = gaps(fr, lx, ll, lf0)
    if src is not None:
        X = X[src]
    if form == "R1s":
        X = shift_in_ticker(fr, X)
    return S.ridge(fr, steps, lf0, X, use_s=name == "N1", squares=(0, 1, 2) if form == "R2" else ())
