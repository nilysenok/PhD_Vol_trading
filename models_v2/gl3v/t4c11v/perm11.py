"""Р7-K11V, K11V1-3: контроль к2 угла В1 — N блочных перестановок ℓ5 = ln P5½ − ln M22 (блок 22 строки внутри бумаги, seed бумаги = [seed, номер бумаги], без `np.roll`; карточка разд. 6, ARH11_V1 разд. 8, V1-M11).
M22 не трогается; у DN κ выбирается заново на каждой перестановке (цепочка пересчитывается целиком). N = 99. p = (1 + #{М17_перест ≤ М17_F})/(N + 1); к2 в (а)–(е) не входит, печатается рядом.
Перестановка — `t4c9.perm9.perm_block` (тот же генератор и seed, что в C7/C8/C9/C10; числа к2 могут отличаться от просмотра `V1/diag/v4_ctl.py`, где поток перестановок один на все бумаги)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c9 import perm9 as P9

BLOCK = P9.BLOCK
N_PERM = {"ASY": 99, "DN": 99}


def n_perm(f: str) -> int:
    return N_PERM[f]


def perm_l5(l5, tk, seed: int, blk: int = BLOCK) -> np.ndarray:
    """ℓ5, переставленный блоками по `blk` строк внутри каждой бумаги."""
    return P9.perm_block(np.asarray(l5, float), np.asarray(tk), seed, blk)


def c2k(score_of_seed, f_score: dict, n: int) -> dict:
    return P9.c2k(score_of_seed, f_score, n)
