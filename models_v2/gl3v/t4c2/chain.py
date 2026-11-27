"""Цикл 2 гибрида: сборка ступеней карточки по имени и цепочка принятых ступеней с нуля (абляции, контроль к2).

Порядок слотов — п. 9 блока: P → X → R → W → N → D → G. Каналы `ch` — {H, X, L}: ln прогнозов своей шкалы (шкала С — после множителя L1, `c1_ladder.make_channels`).
Ступени: P (`blend`), X (`c1_stage.xmix`), R, N (`rstage`), W, D (`c1_stage.ridge`), G (терциль RV истории). Слот N работает над принятой R:
N1 = форма R (R1 | R2) над базой ДО R с оператором S; если R не принята или принята W — слот пропускается (S уже внутри W1).
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4 import c1_stage as S
from models_v2.gl3v.t4c2 import blend, rstage as RS

SLOTS = [("P", ["P1"]), ("X", ["X1"]), ("R", ["R1", "R2"]), ("W", ["W1"]), ("N", ["N1"]), ("D", ["D1"]), ("G", ["G1"])]
CTRL = {"P1": ["P1e"], "X1": ["X1n"], "R1": ["R1s"], "R2": ["R1s"], "W1": ["W1s", "W1p"], "N1": ["N1n"], "D1": ["D1r"]}
VALID_CTRL = {"P1e", "X1n", "W1s", "D1r"}  # R1s, W1p — плацебо; N1n совпадает с базой: контроль, но не принимается
COMPLEX = {"P1": 2, "P1e": 1, "X1": 3, "X1n": 2, "R1": 3, "R2": 4, "R1s": 3, "W1": 4, "W1s": 3, "W1p": 3, "N1": 3, "N1n": 2, "D1": 4, "D1r": 3, "G1": 5}
R_NAMES = ("R1", "R2")


def build(name: str, fr, steps, ch: dict, lfB, top=None, lf_d=None, src=None, over: str = "R1"):
    """Ступень `name` на базе lfB (ln прогноза) с каналами ch. -> (ln F, журнал). src — перестановка разрывов R (контроль к2)."""
    g = lambda c: fr[c].to_numpy(float)  # noqa: E731
    if name in ("P1", "P1e"):
        return blend.walk_pool(fr, np.c_[ch["H"], ch["X"], ch["L"]], "fit" if name == "P1" else "equal", steps)
    if name in ("X1", "X1n"):
        return S.xmix(fr, steps, ch["H"], 0.5 * (ch["X"] + ch["L"]), fr["e"].to_numpy(int), name == "X1")
    if name in RS.NAMES:
        return RS.build(name, fr, steps, lfB, ch["X"], ch["L"], src, over)
    if name in ("W1", "W1s", "W1p"):
        return S.ridge(fr, steps, lfB, g({"W1": "xW", "W1s": "xWs", "W1p": "xWp"}[name])[:, None])
    if name in ("D1", "D1r"):
        return S.ridge(fr, steps, lfB, g("xD" if name == "D1" else "xDr")[:, None])
    if name == "G1":
        return np.where(top, lf_d, lfB), []
    raise KeyError(name)


def chain_run(fr, steps, ch: dict, b0: str, chain: list, top=None, drop: str | None = None, src=None) -> np.ndarray:
    """Цепочка принятых ступеней с нуля: ln F. drop — исключённая ступень; N1 без R в цепочке пропускается (нечего нормировать)."""
    base, pre_r, r_name, pre_d = ch[b0], None, None, None
    for nm in chain:
        if nm == drop:
            continue
        if nm in R_NAMES:
            pre_r, r_name = base, nm
        if nm == "N1":
            if r_name is None:
                continue
            base = build("N1", fr, steps, ch, pre_r, src=src, over=r_name)[0]
            continue
        if nm == "D1":
            pre_d = base
        if nm == "G1":  # G1 = D1 в верхнем терциле, иначе база до D1
            base = np.where(top, base, pre_d) if pre_d is not None else np.where(top, build("D1", fr, steps, ch, base)[0], base)
            continue
        base = build(nm, fr, steps, ch, base, src=src)[0]
    return base
