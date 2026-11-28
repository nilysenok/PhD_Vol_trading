"""Р4-T4C4: единица h цикла 4 — лестница, итог F, контроли к1 (C1k) и к2 (C2k), абляции (до трёх); решающий показатель — М17 dev (шкала О), D1 dev рядом.

- C1k (к1): расширяющееся среднее ln RV бумаги (даты ≤ d) × L1 по закрытым парам (`t4.c1_final.c1_control`), без каналов;
- C2k (к2): 19 блочных перестановок входов цепочки (lr, ls, xD; блок 22 сессии внутри бумаги, seed 1…19, без `np.roll`); считается, если в цепочке есть E4, E5 или D1;
  p = (1 + #{М17_перест ≤ М17_F})/20 (решающий показатель — М17), по D1 рядом;
- абляции: цепочка без одной из первых трёх принятых ступеней (на h1 первая — D1 из C2).
`compute` счёта не запускает: вызывается из `run.run_unit` после ворот (регистрация пар до расчёта).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_final as FIN
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c4 import chain as C, ladder as LD

N_PERM = FIN.N_PERM
scores = FN.scores


def inputs_of(chain: list) -> bool:
    return any(n in ("E4", "E5", "D1") for n in chain)


def permuted(aux: dict, fr, seed: int) -> dict:
    src = FIN.block_perm(fr, seed)
    return {k: v[src] for k, v in aux.items()}


def c2k(fr, steps, comp, b0, chain, aux, f_score: dict, score, n_perm: int = N_PERM) -> dict:
    """n_perm прогонов цепочки на блочно перемешанных входах; `score(fr, lf)` -> {m17, d1} (dev или full)."""
    m, d = [], []
    for sd in range(1, n_perm + 1):
        s = score(fr, C.chain_run(fr, steps, comp, b0, chain, permuted(aux, fr, sd)))
        m.append(s["m17"])
        d.append(s["d1"])
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (n_perm + 1), p_d1=(1 + n_d) / (n_perm + 1))


def ablations(fr, steps, comp, b0, chain, aux, f_score: dict, score) -> list:
    rows = []
    for nm in chain[:3]:
        s = score(fr, C.chain_run(fr, steps, comp, b0, chain, aux, drop=nm))
        rows.append(dict(dropped=nm, m17=s["m17"], d1=s["d1"], delta_pct=100 * (s["m17"] / f_score["m17"] - 1), delta_pct_d1=100 * (s["d1"] / f_score["d1"] - 1)))
    return rows


def compute(fr, steps, ch: dict, h: int, hist: dict, aux: dict, strict: bool = True, with_c2: bool = True) -> dict:
    out = LD.ladder(fr, steps, ch, h, aux, strict)
    b0, chain, comp = out["b0"], out["chain"], ch["geo"]
    f_lf = out["final"]["geo"]
    f_s = scores(fr, f_lf, strict)
    sc = lambda fr_, lf: scores(fr_, lf, strict)  # noqa: E731
    series = {"H": comp["H"], "X": comp["X"], "L": comp["L"], "B0": comp[b0], "BD": C.chain_run(fr, steps, comp, b0, LD.BASE_CHAIN[h], aux), "F": f_lf,
              "C1k": FN.c1k(fr, steps, hist), **out["res"]["geo"]}
    return dict(h=h, scale="O", b0=b0, chain=chain, rows=out["rows"], series=series, scores={k: scores(fr, v, strict) for k, v in series.items()}, f_score=f_s,
                c2=c2k(fr, steps, comp, b0, chain, aux, f_s, sc) if (with_c2 and inputs_of(chain)) else None,
                abl=ablations(fr, steps, comp, b0, chain, aux, f_s, sc) if chain else [], m17_channels=out["m17_ch"], d1_channels=out["d1_ch"],
                b0_d1_differs=out["b0_d1_differs"], n_rows=len(fr), key=pd.DataFrame(fr[["date", "ticker", "y", "tp"]]).copy(), n_nan_ls=int(np.isnan(aux["ls"]).sum()),
                n_nan_lr=int(np.isnan(aux["lr"]).sum()))
