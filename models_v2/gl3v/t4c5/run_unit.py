"""Р5-T4C5R: единица h цикла 5 на dev (шкала О) — сборка рядов: B0, ступени и контроли лестницы, F, слои Λ на B0 и на F, абляции, к1, к2. Решающий показатель — М17 dev, D1 рядом.

`compute` счёта не запускает: вызывается из `run.run_unit` после ворот «регистрация до счёта». Ряды `{слой}.B0`, `{слой}.F` — применение слоя к ряду целиком; `L2s.F` — контроль слоя F (в реестре не заведён).
Пустая цепочка: F ≡ B0 (побитно); слои на F считаются отдельно и совпадают со слоями на B0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c5 import ladder as LD, run_chain as RC, run_lam as RL


def series_of(ctx: dict, ld: dict, lam_b0: dict, lam_f: dict) -> dict:
    s = {"H": ctx["comp"]["H"], "X": ctx["comp"]["X"], "L": ctx["comp"]["L"], "B0": ctx["b0"], "F": ld["final"], "C1k": ctx["c1k"], **ld["res"]}
    s.update({f"{k}.B0": v for k, v in lam_b0["series"].items()})
    s.update({f"{k}.F": v for k, v in lam_f["series"].items()})
    return s


def compute(ctx: dict, strict: bool = True, with_c2: bool = True, check=RL.check24) -> dict:
    key, h = ctx["key"], ctx["h"]
    ld = RC.ladder(ctx, strict)
    lam_b0 = RL.select(ctx, ctx["b0"], strict, check)
    lam_f = RL.select(ctx, ld["final"], strict, check) if ld["chain"] else lam_b0
    ser = series_of(ctx, ld, lam_b0, lam_f)
    sc = {k: FN.scores(key, v, strict) for k, v in ser.items()}
    chain = ld["chain"]
    return dict(h=h, scale="O", b0=ctx["b0_name"], chain=chain, rows=ld["rows"], lam_rows={"B0": lam_b0["rows"], "F": lam_f["rows"]},
                lam={"B0": lam_b0["pick"], "F": lam_f["pick"]}, series=ser, scores=sc, f_score=sc["F"],
                c2=RC.c2k(ctx, chain, sc["F"], strict) if (with_c2 and chain) else None, abl=RC.ablations(ctx, chain, sc["F"], strict) if chain else [],
                n_rows=len(key), key=pd.DataFrame(key[["date", "ticker", "y", "tp"]]).copy(), power={s: LD.power_flag(s, h) for s in (*LD.steps(h), *LD.LAYERS[h])})


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev для пар, посчитанных в единице; не посчитанные (условные) отсутствуют."""
    sc, h = u["scores"], u["h"]
    out = {i: sc[i]["d1"] for i in LD.ids(h) if i in sc}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    for k, a in enumerate(u["abl"], 1):
        out[f"F.abl{k}"] = a["d1"]
    return out
