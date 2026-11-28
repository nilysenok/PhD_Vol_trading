"""Р4-T4C4: цепочка принятых ступеней цикла 4 с нуля (ln F): лестница, абляции, контроль к2 — одна функция `chain_run`.

Порядок применения: ансамбль E1/E2 (без параметров; ln F⁰ — сразу ансамбль H, X, L; иначе канал B0) → D1 (только h1: принятая в C2 поправка по состоянию xD, переоценивается над своей базой) →
остальные ступени в порядке цепочки (E3, E4, E5, E6; контроли E3s, E4p, E5p, E6p — вместо своей ступени). E6 без E3 в цепочке игнорируется (смещения бумаг — над откалиброванным уровнем).
Входы `aux` — {lr, ls, xD}: массивы по строкам кадра; плацебо-контроли переставляют их блоками по 22 внутри бумаги (`c1_final.block_perm`, seed 1; без `np.roll`).
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4 import c1_final as FIN
from models_v2.gl3v.t4c3 import h1 as H1
from models_v2.gl3v.t4c4 import steps as SP

ENS = ("E1", "E2")
COMPLEX = {"E1": 1, "E2": 1, "D1": 4, "E3": 2, "E3s": 2, "E4": 2, "E4p": 2, "E5": 2, "E5p": 2, "E6": 3, "E6p": 3}
PERM_SEED = 1


def ensemble(comp: dict, nm: str) -> np.ndarray:
    """E1 — арифметическое среднее прогнозов H, X, L в уровнях; E2 — геометрическое (среднее ln). Равные веса, параметров нет."""
    a = np.vstack([comp["H"], comp["X"], comp["L"]])
    return np.log(np.exp(a).mean(axis=0)) if nm == "E1" else a.mean(axis=0)


def _drop(chain: list, drop: str | None) -> list:
    ch = [n for n in chain if n != drop]
    if drop in ("E3", "E3s") or not any(n in ("E3", "E3s") for n in ch):
        ch = [n for n in ch if n not in ("E6", "E6p")]
    return ch


def chain_run(fr, steps, comp: dict, b0: str, chain: list, aux: dict, drop: str | None = None) -> np.ndarray:
    """Цепочка с нуля: ln F. drop — исключённая ступень (E6/E6p уходят вместе с E3)."""
    ch = _drop(chain, drop)
    lf = comp[b0]
    for nm in ch:
        if nm in ENS:
            lf = ensemble(comp, nm)
    if "D1" in ch:
        lf = H1.d1_walk(fr, steps, lf, aux["xD"])
    perm = FIN.block_perm(fr, PERM_SEED)
    for nm in ch:
        if nm in ENS or nm == "D1":
            continue
        if nm in ("E3", "E3s"):
            lf = SP.level_walk(fr, steps, lf, placebo=nm == "E3s")[0]
        elif nm in ("E4", "E4p"):
            lf = SP.mix_walk(fr, steps, lf, aux["lr"] if nm == "E4" else aux["lr"][perm])[0]
        elif nm in ("E5", "E5p"):
            lf = SP.mix_walk(fr, steps, lf, aux["ls"] if nm == "E5" else aux["ls"][perm])[0]
        elif nm in ("E6", "E6p"):
            lf = SP.ticker_walk(fr, steps, lf, shifted=nm == "E6p")[0]
        else:
            raise KeyError(nm)
    return lf
