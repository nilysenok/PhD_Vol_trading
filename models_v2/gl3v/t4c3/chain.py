"""Р4-T4C3: цепочка принятых ступеней карточки C3 с нуля (ln F): абляции, контроль к2, лестница — одна функция `chain_run`.

Ступени двух видов. Смесь (BLEND): A1, A1e, A2, A2e, A3a, A3b, A6, A6p — каждая строит прогноз из компонент (H и ML) заново, поэтому следующая смесь в цепочке заменяет прежнюю
(A3 берёт форму предыдущей смеси: арифметическую после A1/A1e, иначе геометрическую; A6 — геометрическая). Поправка (SHIFT): A4, A4s, A5, A5n — применяется после смеси, всегда одна:
A4 — медиана, A4s — плацебо по случайному блоку, A5 — оператор S над A4, A5n — A4 без S. A5/A5n без A4/A4s в цепочке игнорируются (нечего нормировать).
Каналы `comp` — {H, X, L}: ln прогнозов шкалы О; режим r — `frame.regime`.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4 import c1_final as FIN
from models_v2.gl3v.t4c3 import steps as SP

BLEND = ("A1", "A1e", "A2", "A2e", "A3a", "A3b", "A6", "A6p")
WIN = {"A3a": 250, "A3b": 500}
COMPLEX = {"A1": 2, "A1e": 1, "A2": 2, "A2e": 1, "A3a": 3, "A3b": 3, "A3c": 2, "A4": 2, "A4s": 1, "A5": 3, "A5n": 2, "A6": 4, "A6p": 3}
PERM_SEED = 1


def ml_of(comp: dict) -> np.ndarray:
    return 0.5 * (comp["X"] + comp["L"])


def blend_of(fr, steps, comp: dict, b0: str, blends: list, r) -> np.ndarray:
    fh, fm = comp["H"], ml_of(comp)
    lf, form = comp[b0], "geo"
    for nm in blends:
        if nm in ("A1", "A1e", "A2", "A2e"):
            form = "arith" if nm.startswith("A1") else "geo"
            lf = SP.blend_walk(fr, steps, fh, fm, form, equal=nm.endswith("e"))[0]
        elif nm in WIN:
            lf = SP.blend_walk(fr, steps, fh, fm, form, window=WIN[nm])[0]
        else:  # A6 / A6p
            form = "geo"
            rr = r if nm == "A6" else r[FIN.block_perm(fr, PERM_SEED)]
            lf = SP.regime_walk(fr, steps, fh, fm, rr)[0]
    return lf


def form_of(chain: list) -> str:
    """Форма смеси цепочки: 'arith' после A1/A1e (A3 форму наследует), 'geo' после A2/A2e/A6 и в пустой цепочке."""
    form = "geo"
    for n in chain:
        form = "arith" if n in ("A1", "A1e") else ("geo" if n in ("A2", "A2e", "A6", "A6p") else form)
    return form


def chain_run(fr, steps, comp: dict, b0: str, chain: list, r=None, drop: str | None = None) -> np.ndarray:
    """Цепочка с нуля: ln F. drop — исключённая ступень (A5/A5n уходят вместе с A4)."""
    ch = [n for n in chain if n != drop]
    if not any(n in ("A4", "A4s") for n in ch):
        ch = [n for n in ch if n not in ("A5", "A5n")]
    lf = blend_of(fr, steps, comp, b0, [n for n in ch if n in BLEND], r)
    if "A4s" in ch:
        return SP.shift_walk(fr, steps, lf, "block")[0]
    if "A4" in ch:
        return SP.shift_walk(fr, steps, lf, "median", use_s="A5" in ch)[0]
    return lf
