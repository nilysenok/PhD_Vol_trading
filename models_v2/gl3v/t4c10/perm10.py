"""Р7-K10, K10-4: контроль к2 цикла 10 — N блочных перестановок источника информации принятой цепочки (блок 22 сессии внутри бумаги, seed бумаги = [seed, номер бумаги], без `np.roll`; ARH10 разд. 8).

h1 — строки матрицы признаков X переставляются ВМЕСТЕ (одна перестановка на бумагу, структура между признаками сохранена; опора B0, K не трогается), цепочка пересчитывается целиком под R;
h22 — переставляется ln DIR22 − ln HS22 (HS22 не трогается), κ выбирается заново. N = 99 для INT и h22, 19 для HG и F1 (GBM под R, время; ARH10 разд. 10). p = (1 + #{М17_перест ≤ М17_F})/(N + 1);
к2 в (а)–(е) не входит, печатается рядом. Перестановка — `perm9.perm_index/perm_block` (тот же генератор, что в C7/C8/C9)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c9 import perm9 as P9

BLOCK = P9.BLOCK
N_PERM = {1: {"INT": 99, "HG": 19, "F1": 19}, 22: {"HD22": 99}}


def n_perm(h: int, f: str) -> int:
    return N_PERM[h][f]


def perm_rows(X, tk, seed: int, blk: int = BLOCK) -> np.ndarray:
    """Матрица X, строки переставлены блоками по `blk` строк внутри каждой бумаги (одна перестановка на бумагу для всех столбцов)."""
    return P9.perm_block(np.asarray(X), np.asarray(tk), seed, blk)


def perm_diff(dirv, b0, tk, seed: int) -> np.ndarray:
    """ln DIR22 для к2 h22: ln HS22 + переставленная разность (NaN переставляются вместе со строками)."""
    return np.asarray(b0, float) + P9.perm_block(np.asarray(dirv, float) - np.asarray(b0, float), np.asarray(tk), seed)


def c2k(score_of_seed, f_score: dict, n: int) -> dict:
    return P9.c2k(score_of_seed, f_score, n)
