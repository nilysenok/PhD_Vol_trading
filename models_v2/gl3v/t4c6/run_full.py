"""Р5-T4C6R: full (шкала О, 2017–2025, ключи FIX, толкование (60)) только для принятого на dev — цепочка берётся из единицы dev, ничего не подбирается (Ж-315, (70)).

Пары full — `ladder.full_ids`: F, C1k, C2k, абляции по числу принятых ступеней. Пустая цепочка — новых пар нет (F ≡ B0, резерв по (47)). Справочные абляции и ряд КЛ1 в full не считаются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c6 import run_chain as RC, run_in as RI


def compute(ctx: dict, chain: list, strict: bool = True, with_c2: bool = True) -> dict:
    if ctx["scope"] != "full":
        raise ValueError("full: контекст окна full")
    ctx = {**ctx, "c1k": ctx["c1k"] if ctx["c1k"] is not None else RI.full_c1k(ctx["h"], ctx)}
    ser = {"H": ctx["comp"]["H"], "X": ctx["comp"]["X"], "L": ctx["comp"]["L"], "B0": ctx["b0"], "F": RC.chain_run(ctx, chain), "C1k": ctx["c1k"]}
    for k, nm in enumerate(chain, 1):
        ser[f"F.abl{k}"] = RC.chain_run(ctx, chain, drop=nm)
    sc = {k: RC.score(ctx, v, strict) for k, v in ser.items()}
    return dict(h=ctx["h"], scale="O", window="full", b0="B0", chain=list(chain), lam={"B0": None, "F": None}, series=ser, scores=sc,
                c2=RC.c2k(ctx, chain, sc["F"], strict) if (with_c2 and chain) else None, n_rows=len(ctx["key"]), key=pd.DataFrame(ctx["key"][["date", "ticker", "y", "tp"]]).copy())


def record_values(u: dict) -> dict:
    """id без префикса и суффикса `.full` -> D1 full посчитанных рядов."""
    sc = u["scores"]
    out = {i: sc[i]["d1"] for i in ("F", "C1k", *(f"F.abl{k}" for k in range(1, len(u["chain"]) + 1)))}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out
