"""Р8-K1: слой S-K1 (карточка `K1_CARD.md`, разд. 2 п. 4–5). ln F = ln(exp(ln F⁰) + g²) на строках с g² > 0; **на прочих строках ln F = ln F⁰ побитно** (копия, не `log(exp(x) + 0)` — мутант № 9);
слой — в уровнях F, не в ln F (мутант № 6). Параметров нет. Слой ставится поверх выпущенного ряда базы; внутри каналов гибрида не применяется (мутант № 10: гэп дня d + 5 попал бы в канал на чужой день)."""
from __future__ import annotations

import numpy as np


def apply(lnf0, g2) -> np.ndarray:
    """ln F = ln(F⁰ + g²) там, где g² > 0; иначе ln F⁰ без изменения (побитно). g² < 0 или нечисло — отказ."""
    lf, g = np.asarray(lnf0, float), np.asarray(g2, float)
    if lf.shape != g.shape or not np.isfinite(g).all() or (g < 0).any():
        raise ValueError("g²: другая форма, нечисло или отрицательное значение")
    out = lf.copy()
    m = g > 0
    out[m] = np.log(np.exp(lf[m]) + g[m])
    return out


def n_rows(g2) -> int:
    """Число строк, где слой действует (t⁺ = дата гэпа, announce_pit <= d)."""
    return int((np.asarray(g2, float) > 0).sum())
