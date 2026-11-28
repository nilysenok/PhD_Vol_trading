"""Р5-T4C5R: full (шкала О, 2017–2025, ключи FIX, толкование (60)) только для принятого на dev — цепочка и слои берутся из единицы dev, ничего не подбирается (Ж-315, (70)).

Пары full — `ladder.full_ids`: F, C1k, C2k, абляции по числу принятых ступеней, слои выбранные на dev (`{слой}.B0.full`, `{слой}.F.full`). Пустая цепочка и Λ0 — новых пар нет (F ≡ B0, резерв по (47)).
Выбор слоя на full не повторяется (`run_lam.select` отказывает вне dev); применяется `run_lam.layer` выбранного вида.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c5 import ladder as LD, run_chain as RC, run_lam as RL


def series_of(ctx: dict, chain: list, lam: dict) -> dict:
    ser = {"H": ctx["comp"]["H"], "X": ctx["comp"]["X"], "L": ctx["comp"]["L"], "B0": ctx["b0"], "F": RC.chain_run(ctx, chain), "C1k": ctx["c1k"]}
    for k, nm in enumerate(chain[: len(LD.steps(ctx["h"]))], 1):
        ser[f"F.abl{k}"] = RC.chain_run(ctx, chain, drop=nm)
    if lam.get("B0"):
        ser[f"{lam['B0']}.B0"] = RL.layer(ctx, lam["B0"], ctx["b0"])
    if lam.get("F"):
        ser[f"{lam['F']}.F"] = RL.layer(ctx, lam["F"], ser["F"])
    return ser


def compute(ctx: dict, chain: list, lam: dict, strict: bool = True, with_c2: bool = True) -> dict:
    if ctx["scope"] != "full":
        raise ValueError("full: контекст окна full")
    ser = series_of(ctx, chain, lam)
    sc = {k: RC.score(ctx, v, strict) for k, v in ser.items()}
    c2 = RC.c2k(ctx, chain, sc["F"], strict) if (with_c2 and chain) else None
    return dict(h=ctx["h"], scale="O", window="full", b0=ctx["b0_name"], chain=list(chain), lam=dict(lam), series=ser, scores=sc, c2=c2, n_rows=len(ctx["key"]),
                key=ctx["key"][["date", "ticker", "y", "tp"]].copy())


def record_values(u: dict) -> dict:
    """id без префикса и суффикса `.full` -> D1 full посчитанных рядов; в реестр идут только пары из `ladder.full_ids` (фильтр — `run.record_full`)."""
    sc, out = u["scores"], {}
    for i in ("F", "C1k", *(f"F.abl{k}" for k in range(1, len(u["chain"]) + 1))):
        out[i] = sc[i]["d1"]
    for side in ("B0", "F"):
        if u["lam"].get(side):
            out[f"{u['lam'][side]}.{side}"] = sc[f"{u['lam'][side]}.{side}"]["d1"]
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out
