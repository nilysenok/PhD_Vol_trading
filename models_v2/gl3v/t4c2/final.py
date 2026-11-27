"""Цикл 2 гибрида: итог F, абляции, минимальная комбинация F_min, контроли к1 (C1k) и к2 (C2k), сборка единицы h (чистая функция `compute`).

Решающий показатель — М17 dev (↺ 1), D1 dev рядом. Контроли:
- C1k (к1): расширяющееся среднее ln RV бумаги (даты ≤ d) × L1 по закрытым парам, без каналов (`t4.c1_final.c1_control`);
- C2k (к2): 19 блочных перестановок состояний (блок 22 сессии внутри бумаги, seed 1…19, без `np.roll`; все столбцы состояний и разрывы R — одним индексом),
  спецификация цепочки зафиксирована; p = (1 + #{М17_перест ≤ М17_F})/20 (и по D1 рядом), порог p ≥ 0,05 — минимум при 19 перестановках.
- F_min: подмножество цепочки — вычёркиваются от самой сложной (`chain.COMPLEX`), пока М17 не хуже F более чем на 0,3 % (TIE); отчётная строка, не id.
`compute` счёта не запускает сама: вызывается только из `run.run_unit` после ворот старта (манифест + запись «h5 зафиксирован» + регистрация).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_data as D, c1_final as FIN, c1_r1 as R1
from models_v2.gl3v.t4c2 import chain as C, frame2, ladder as LD, rule as R

BLOCK, N_PERM = FIN.BLOCK, FIN.N_PERM


def scores(fr, lf, strict: bool = True) -> dict:
    """М17 dev и D1 dev одного ряда ln прогноза на кадре."""
    L = R._L(fr, {"s": lf})
    return {"m17": float(R.m17_dev(L, ["s"], strict)["s"]), "d1": float(D.d1_of(fr, lf))}


def c1k(fr, steps, hist: dict) -> np.ndarray:
    return FIN.c1_control(fr, steps, hist)


def c2k(fr, steps, ch, b0, chain, top, f_score: dict, strict: bool = True) -> dict:
    """19 прогонов цепочки на блочно перемешанных состояниях; p по М17 (решение) и по D1 (рядом)."""
    cols = [c for c in frame2.STATE_COLS + ["rvc", "ln_rv0"] if c in fr.columns]
    m, d = [], []
    for sd in range(1, N_PERM + 1):
        src = FIN.block_perm(fr, sd)
        fp = fr.copy()
        for c in cols:
            fp[c] = fr[c].to_numpy()[src]
        lf = C.chain_run(fp, steps, ch, b0, chain, None if top is None else top[src], src=src)
        s = scores(fr, lf, strict)
        m.append(s["m17"])
        d.append(s["d1"])
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (N_PERM + 1), p_d1=(1 + n_d) / (N_PERM + 1))


def ablations(fr, steps, ch, b0, chain, top, f_score: dict, strict: bool = True) -> list:
    rows = []
    for nm in chain[:6]:
        s = scores(fr, C.chain_run(fr, steps, ch, b0, chain, top, drop=nm), strict)
        rows.append(dict(dropped=nm, m17=s["m17"], d1=s["d1"], delta_pct=100 * (s["m17"] / f_score["m17"] - 1),
                         delta_pct_d1=100 * (s["d1"] / f_score["d1"] - 1)))
    return rows


def f_min(fr, steps, ch, b0, chain, top, f_score: dict, strict: bool = True) -> list:
    """Подмножество цепочки: от самой сложной вычёркивать, пока М17 не хуже F более чем на 0,3 %. Зависимая N1 уходит вместе с R."""
    keep = list(chain)
    for nm in sorted(chain, key=lambda k: (-C.COMPLEX[k], -chain.index(k))):
        trial = [k for k in keep if k != nm and not (k == "N1" and nm in C.R_NAMES)]
        if trial == keep:
            continue
        s = scores(fr, C.chain_run(fr, steps, ch, b0, trial, top), strict)
        if s["m17"] <= f_score["m17"] * (1 + R1.TIE):
            keep = trial
    return keep


def compute(fr, steps, ch: dict, h: int, scale: str, top, hist: dict, strict: bool = True, with_c2: bool = True) -> dict:
    """Единица h цикла 2: лестница, F, C1k, C2k, абляции, F_min. fr — кадр `frame2.with_states`, ch — `c1_ladder.make_channels`."""
    out = LD.ladder(fr, steps, ch, h, scale, top, strict=strict)
    b0, chain = out["b0"], out["chain"]
    f_lf = out["final"]["geo"]
    f_s = scores(fr, f_lf, strict)
    state = [c for c in chain if c in ("X1", "R1", "R2", "N1", "W1", "W1s", "D1", "D1r", "G1")]
    c1 = c1k(fr, steps, hist)
    series = {"H": ch["geo"]["H"], "X": ch["geo"]["X"], "L": ch["geo"]["L"], "B0": ch["geo"][b0], "F": f_lf, "C1k": c1, **out["res"]["geo"]}
    sc = {k: scores(fr, v, strict) for k, v in series.items()}
    return dict(h=h, scale=scale, b0=b0, chain=chain, rows=out["rows"], logs=out["logs"], series=series, scores=sc, f_score=f_s,
                c2=c2k(fr, steps, ch["geo"], b0, chain, top, f_s, strict) if (with_c2 and state) else None,
                abl=ablations(fr, steps, ch["geo"], b0, chain, top, f_s, strict) if chain else [],
                f_min=f_min(fr, steps, ch["geo"], b0, chain, top, f_s, strict) if chain else [],
                m17_channels=out["m17_ch"], d1_channels=out["d1_ch"], b0_d1_differs=out["b0_d1_differs"], n_rows=len(fr),
                key=pd.DataFrame(fr[["date", "ticker", "y", "tp"]]).copy())
