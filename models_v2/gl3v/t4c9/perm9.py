"""Р7-K9, K9-4: контроль к2 цикла 9 — N блочных перестановок источника информации ступени (блок 22 сессии внутри бумаги, seed бумаги = [seed, номер бумаги], без `np.roll`; ARH9 разд. 8).

Переставляется только проверяемая информация: h1 — класс перерыва c (HH½ не трогается); h5 — ln HH½ (P5½ не трогается); h22 — ln P5½ (M22 не трогается). Принятая цепочка пересчитывается целиком
на переставленном столбце. N = 99 для цепочек без процедуры R, 19 — для цепочки с F5cs (R, время; ARH9 разд. 10). p = (1 + #{М17_перест ≤ М17_F})/(N + 1); к2 в (а)–(е) не входит, печатается рядом.
Перестановка — копия `t4c7.feat_h1.perm_index/perm_block` (тот же генератор и seed, чтобы числа к2 были сопоставимы с C7/C8)."""
from __future__ import annotations

import numpy as np

BLOCK = 22
N_PERM = {"plain": 99, "R": 19}
SRC = {1: "cls", 5: "hh", 22: "p5"}                                    # столбец кадра, блоки которого переставляются


def perm_index(n: int, seed, blk: int = BLOCK) -> np.ndarray:
    """Индексы источника: порядок блоков по `blk` сессий переставлен (последний блок может быть короче); внутри блока порядок сохранён."""
    starts = np.arange(0, n, blk)
    order = np.random.default_rng(seed).permutation(len(starts))
    return np.concatenate([np.arange(s, min(s + blk, n)) for s in starts[order]]) if n else np.zeros(0, int)


def perm_block(x, tk, seed: int, blk: int = BLOCK) -> np.ndarray:
    """Столбец `x`, переставленный блоками по `blk` строк внутри каждой бумаги (строки кадра идут по возрастанию даты внутри бумаги)."""
    x = np.asarray(x)
    out = np.empty_like(x)
    for c, t in enumerate(np.unique(tk)):
        i = np.flatnonzero(tk == t)
        out[i] = x[i[perm_index(len(i), [seed, c], blk)]]
    return out


def permuted_frame(fr: dict, seed: int) -> dict:
    """Копия кадра с переставленным источником информации h."""
    col = SRC[fr["h"]]
    return {**fr, col: perm_block(fr[col], fr["tk"], seed)}


def c2k(score_of_seed, f_score: dict, n: int) -> dict:
    """`score_of_seed(seed)` -> {m17, d1} цепочки на переставленном кадре; p по М17 (решение) и по D1 (рядом)."""
    s = [score_of_seed(sd) for sd in range(1, n + 1)]
    m, d = [x["m17"] for x in s], [x["d1"] for x in s]
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (n + 1), p_d1=(1 + n_d) / (n + 1), block=BLOCK, seeds=list(range(1, n + 1)), n=n)
