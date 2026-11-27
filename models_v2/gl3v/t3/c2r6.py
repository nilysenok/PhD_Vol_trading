"""T3, цикл 2: таблица F2 (D1/D2, по годам, бумагам, DM, R6, контроли). Только чтение рядов и реестра; пишет C2/F2_h<h>_table.json.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2r6 <h>. Чего нет (плато, тройки зёрен, к2) — «не посчитано», а не «пройдено».
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t3 import c2dart, c2final, c2stage, eng, fstage, post, stage

OUT, DOC, Y = eng.OUT, c2dart.DOC, list(post.YEARS)


def rd(name, h, s=0):
    p = OUT / f"{name}.h{h}.s{s}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def build(h):
    ch = c2stage.chain_get(h)
    fr = {"F2": rd("T3c2.AV", h), "S0": rd("T3.S0", h, 42), "C1c1": rd("T3.C1.r2", h), "C1c2": rd("T3c2.C1.c2", h), "C1b": rd("T3c2.C1b", h), "DB": rd("T3c2.DB", h, 42)}
    fr |= {f"F1_{s}": rd("T3.F", h, s) for s in stage.SEEDS3} | {f"S1a_{s}": rd(stage.S1A, h, s) for s in stage.SEEDS3}
    fr = {k: v for k, v in fr.items() if v is not None}
    L = evalq.align(fr)
    for n in ("F1", "S1a"):
        L[n] = L[[f"{n}_{s}" for s in stage.SEEDS3]].mean(axis=1)
    return ch, fr, L


def table(h):
    ch, fr, L = build(h)
    names = [n for n in ("F2", "F1", "S1a", "S0", "C1c1", "C1c2", "C1b", "DB") if n in L.columns]
    d1, d2 = evalq.d1(L, names, years=Y), evalq.d2(L, names, years=Y)
    by, bt = evalq.by_year(L, names).loc[Y], evalq.by_ticker(L, names, Y)
    r6 = {"better_than_S1a_years": int((by["F2"] < by["S1a"]).sum()), "better_than_S0_years": int((by["F2"] < by["S0"]).sum()),
          "better_than_S1a_tickers": int((bt["F2"] < bt["S1a"]).sum()), "better_than_S0_tickers": int((bt["F2"] < bt["S0"]).sum())}
    n2 = L[L["year"] != 2020]
    yy = [2017, 2018, 2019, 2021]
    r6 |= {"D1_no2020_F2": float(evalq.d1(n2, ["F2"], years=yy)["F2"]), "D1_no2020_S1a": float(evalq.d1(n2, ["S1a"], years=yy)["S1a"])}
    ref = fstage.d1_series(rd(ch["base_cfg"], h, 42))  # одно зерно ветки цепочки — как f_d1 в C1 (плато и к2 — 1 seed)
    nb = {p.name.split(".h")[0]: fstage.d1_series(pd.read_parquet(p)) for p in sorted(OUT.glob(f"T3c2.Fnb.*.h{h}.s42.parquet"))}
    r6["plateau_n"], r6["plateau_worst_pct"] = len(nb), (float(max((v / ref - 1) * 100 for v in nb.values())) if nb else None)
    tri = []
    for t in ((45, 46, 47), (48, 49, 50)):
        fs = [rd("T3c2.F2s", h, s) for s in t]
        tri.append(fstage.d1_series(c2final.geo(fs)) if all(f is not None for f in fs) else None)
    ds = [float(d1["F2"])] + [x for x in tri if x is not None]
    r6["seed_triples_D1"], r6["seed_range_pct"] = ds, (float((max(ds) - min(ds)) / np.mean(ds) * 100) if len(ds) == 3 else None)
    r6["C1c2_gain_pct"] = float(evalq.rel_adv(d1["F2"], d1["C1c2"])) if "C1c2" in d1 else None
    c2 = [fstage.d1_series(pd.read_parquet(OUT / f"T3c2.C2p{k}.h{h}.s42.parquet")) for k in range(1, 20) if (OUT / f"T3c2.C2p{k}.h{h}.s42.parquet").exists()]
    r6["C2_n"], r6["C2_p"] = len(c2), ((1 + sum(1 for v in c2 if v <= ref)) / 20 if len(c2) == 19 else None)
    dm = {b: stats.dm(L, b, "F2", h) for b in ("S1a", "S0", "F1")}
    f42 = rd("T3c2.AV", h).set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(L[["date", "ticker"]])).to_numpy()
    med = L.assign(r=L["rv"].to_numpy() / f42).groupby(["ticker", "year"])["r"].median()
    out = {"h": h, "branch": ch["branch"], "chain": [a.get("chosen") for a in ch["accepted"]], "D1": d1.to_dict(), "D2": d2.to_dict(),
           "by_year": by.round(4).to_dict(), "gain_vs_F1_pct": float(evalq.rel_adv(d1["F2"], d1["F1"])), "gain_vs_S1a_pct": float(evalq.rel_adv(d1["F2"], d1["S1a"])),
           "gain_vs_S0_pct": float(evalq.rel_adv(d1["F2"], d1["S0"])), "dm_nw_p1_vs": {b: dm[b]["nw"]["p1"] for b in dm},
           "R6": r6, "scale_share_outside_0.5_2": float(((med < 0.5) | (med > 2)).mean())}
    (DOC / f"F2_h{h}_table.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, ensure_ascii=False, default=float, indent=1))


if __name__ == "__main__":
    table(int(sys.argv[1]))
