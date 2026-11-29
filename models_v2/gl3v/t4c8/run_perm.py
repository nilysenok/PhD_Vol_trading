"""Р6-K8D, K8-4: контроль к2 цикла 8 (карточки C8: h1 разд. 6, h5 и h22 разд. 6) — 19 перестановок источника информации блоками по 22 сессии бумаги.

Переставляется только проверяемая информация — ln A_LIN (h1), ln(L/F⁰) (h5), ln X (h22); ядро F⁰ и B0 не трогаются. Seed 1…19 (бумаги — [seed, номер бумаги], `feat_h1.perm_index`), без `np.roll`
(класс № 174, 181). Принятая цепочка пересчитывается целиком (процедура R заново на переставленном ряду). p = (1 + #{М17_перест ≤ М17_F})/20, D1 рядом — `t4c7.perm.c2k`.
Файл назван `run_perm.py`, а не `perm.py`: `t4c8/reg.code_sha` включает все файлы пакета, кроме префиксов reg / run / rep, а новый `perm.py` изменил бы sha регистрации (↺)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c7 import feat_h1 as FE, perm as PM
from models_v2.gl3v.t4c8 import run_steps as ST

BLOCK, N_PERM = 22, PM.N_PERM


def permuted_col(ctx: dict, col: dict, seed: int) -> dict:
    """Копия `col` с переставленным источником информации (блоки по 22 сессии внутри бумаги)."""
    name, build, src = ST.PERM[ctx["h"]]
    p = FE.perm_block(np.asarray(src(col), float)[:, None], ctx["tk"], seed, BLOCK)[:, 0]
    return {**col, name: build(col, p)}


def c2k(ctx: dict, col: dict, s1: str, f: str, f_score: dict, strict: bool, chain_of) -> dict:
    """`chain_of(ctx, col, s1, f)` -> ряды цепочки на столбцах `col`; к2 — ряд `f`."""
    def one(seed: int) -> dict:
        return FN.scores(ctx["key"], chain_of(ctx, permuted_col(ctx, col, seed), s1, f)[f], strict)
    out = PM.c2k(one, f_score, N_PERM)
    out.update(block=BLOCK, seeds=list(range(1, N_PERM + 1)))
    return out
