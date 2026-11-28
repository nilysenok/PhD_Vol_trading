"""Р4-T4C3: единица h цикла 3 — лестница, итог F, контроли к1 (C1k) и к2 (C2k), абляции (до трёх), F_min; решающий показатель — М17 dev (шкала О), D1 dev рядом.

- C1k (к1): расширяющееся среднее ln RV бумаги (даты ≤ d) × L1 по закрытым парам (`t4.c1_final.c1_control`), без каналов;
- C2k (к2): 19 блочных перестановок режима r (блок 22 сессии внутри бумаги, seed 1…19, без `np.roll`), цепочка зафиксирована; считается, если в цепочке есть A6
  (прочие ступени состояний не используют); p = (1 + #{М17_перест ≤ М17_F})/20;
- F_min: вычёркивать от самой сложной, пока М17 не хуже F более чем на 0,3 %.
`compute` счёта не запускает: вызывается из `run.run_unit` после ворот (регистрация 38 пар до расчёта).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_final as FIN, c1_r1 as R1
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c3 import chain as C, ladder as LD

N_PERM = FIN.N_PERM
scores = FN.scores


def c2k(fr, steps, comp, b0, chain, r, f_score: dict, strict: bool = True) -> dict:
    """19 прогонов цепочки на блочно перемешанном режиме; p по М17 (решение) и по D1 (рядом)."""
    m, d = [], []
    for sd in range(1, N_PERM + 1):
        s = scores(fr, C.chain_run(fr, steps, comp, b0, chain, r[FIN.block_perm(fr, sd)]), strict)
        m.append(s["m17"])
        d.append(s["d1"])
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (N_PERM + 1), p_d1=(1 + n_d) / (N_PERM + 1))


def ablations(fr, steps, comp, b0, chain, r, f_score: dict, strict: bool = True) -> list:
    rows = []
    for nm in chain[:3]:
        s = scores(fr, C.chain_run(fr, steps, comp, b0, chain, r, drop=nm), strict)
        rows.append(dict(dropped=nm, m17=s["m17"], d1=s["d1"], delta_pct=100 * (s["m17"] / f_score["m17"] - 1), delta_pct_d1=100 * (s["d1"] / f_score["d1"] - 1)))
    return rows


def f_min(fr, steps, comp, b0, chain, r, f_score: dict, strict: bool = True) -> list:
    keep = list(chain)
    for nm in sorted(chain, key=lambda k: (-C.COMPLEX[k], -chain.index(k))):
        trial = [k for k in keep if k != nm and not (k in ("A5", "A5n") and nm == "A4")]
        if trial == keep:
            continue
        if scores(fr, C.chain_run(fr, steps, comp, b0, trial, r), strict)["m17"] <= f_score["m17"] * (1 + R1.TIE):
            keep = trial
    return keep


def compute(fr, steps, ch: dict, h: int, hist: dict, r, strict: bool = True, with_c2: bool = True) -> dict:
    out = LD.ladder(fr, steps, ch, h, r, strict)
    b0, chain, comp = out["b0"], out["chain"], ch["geo"]
    f_lf = out["final"]["geo"]
    f_s = scores(fr, f_lf, strict)
    series = {"H": comp["H"], "X": comp["X"], "L": comp["L"], "B0": comp[b0], "F": f_lf, "C1k": FN.c1k(fr, steps, hist), **out["res"]["geo"]}
    return dict(h=h, scale="O", b0=b0, chain=chain, rows=out["rows"], series=series, scores={k: scores(fr, v, strict) for k, v in series.items()}, f_score=f_s,
                c2=c2k(fr, steps, comp, b0, chain, r, f_s, strict) if (with_c2 and "A6" in chain) else None,
                abl=ablations(fr, steps, comp, b0, chain, r, f_s, strict) if chain else [],
                f_min=f_min(fr, steps, comp, b0, chain, r, f_s, strict) if chain else [], m17_channels=out["m17_ch"], d1_channels=out["d1_ch"],
                b0_d1_differs=out["b0_d1_differs"], n_rows=len(fr), key=pd.DataFrame(fr[["date", "ticker", "y", "tp"]]).copy(), r=np.asarray(r))
