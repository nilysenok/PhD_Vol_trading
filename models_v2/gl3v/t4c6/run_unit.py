"""Р5-T4C6R: единица h цикла 6 на dev (шкала О) — сборка рядов: B0, ступени, простые версии и контроли лестницы, F, абляции, к1, к2, справочные абляции. Решающий показатель — М17 dev, D1 рядом.

`compute` счёта не запускает: вызывается из `run.run_unit` после ворот «регистрация до счёта». Пустая цепочка: F ≡ B0 (побитно), абляций, к2 и справочных абляций нет.
Слоёв Λ нет (Λ = КЛ0 объявлен): `lam` пуст, чтобы таблица 2×2 `t4c5.rep_tab.grid_2x2` дала Λ(B0) ≡ B0, Λ(F) ≡ F.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c6 import ladder as LD, run_chain as RC


def compute(ctx: dict, strict: bool = True, with_c2: bool = True, ref=None) -> dict:
    key, h = ctx["key"], ctx["h"]
    ld = RC.ladder(ctx, strict)
    chain = ld["chain"]
    ser = {"H": ctx["comp"]["H"], "X": ctx["comp"]["X"], "L": ctx["comp"]["L"], "B0": ctx["b0"], "F": ld["final"], "C1k": ctx["c1k"], **ld["res"]}
    dg = RC.diag_series(ctx, chain)
    ser.update(dg)
    if ref is not None:
        ser["ref.KL1"] = ref(ctx)
    sc = {k: FN.scores(key, v, strict) for k, v in ser.items()}
    return dict(h=h, scale="O", b0="B0", chain=chain, rows=ld["rows"], lam={"B0": None, "F": None}, series=ser, scores=sc, f_score=sc["F"],
                c2=RC.c2k(ctx, chain, sc["F"], strict) if (with_c2 and chain) else None, abl=RC.ablations(ctx, chain, sc["F"], strict) if chain else [],
                diag=list(dg), n_rows=len(key), key=pd.DataFrame(key[["date", "ticker", "y", "tp"]]).copy(),
                power={s: LD.power_flag(s) for s in LD.POWER if s in {n for k in range(len(LD.SLOTS[h])) for n in LD.slot_names(h, k)}})


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev для пар, посчитанных в единице; не посчитанные (условные) отсутствуют."""
    sc, h = u["scores"], u["h"]
    out = {i: sc[i]["d1"] for i in LD.ids(h) if i in sc}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    for k, a in enumerate(u["abl"], 1):
        out[f"F.abl{k}"] = a["d1"]
    return out
