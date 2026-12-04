"""G3: ряд ансамбля проверяющего против ряда автора (по зёрнам, геометрическое среднее, части chain / tr_raw / tr_es), М17 full своей функцией."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import pickle

import numpy as np
import pandas as pd

import pc

res, mine = {}, {}
for s in pc.SEEDS:
    parts = {Y: pickle.load(open(pc.step_paths("honest", s, Y), "rb")) for Y in pc.YEARS}
    mine[s] = pc.assemble(parts)
    for k, v in mine[s].items():
        v.to_parquet(pc.SCR / f"honest_{k}.s{s}.parquet")
    # сырые ряды TR и ES-блоки для сверки частей
    mine[s]["tr_raw"] = pd.concat([parts[Y]["tr"]["test"] for Y in pc.YEARS], ignore_index=True)
    mine[s]["tr_es"] = pd.concat([parts[Y]["tr"]["es"] for Y in pc.YEARS], ignore_index=True)
ens = pc.geo([mine[s]["ens"] for s in pc.SEEDS])
ens.to_parquet(pc.SCR / "honest_ens_geo.parquet")


def rd(p, cols=None):
    x = pd.read_parquet(p)
    x["date"] = pd.to_datetime(x["date"])
    assert x["date"].max() < pc.FWD
    return x.sort_values(["ticker", "date"]).reset_index(drop=True)


def dmax(a, b, col="f"):
    a, b = a.sort_values(["ticker", "date"]).reset_index(drop=True), b.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert len(a) == len(b) and a["date"].equals(b["date"]) and a["ticker"].equals(b["ticker"]), "ключи расходятся"
    assert np.allclose(a["rv"], b["rv"], rtol=1e-12, atol=0) if "rv" in a else True
    return float(np.abs(np.log(a[col].to_numpy()) - np.log(b[col].to_numpy())).max())


out = {}
for s in pc.SEEDS:
    out[f"ens s{s}"] = dmax(mine[s]["ens"], rd(pc.AUTH / f"H1-5.VOL.full.s{s}.parquet"))
au0 = rd(pc.AUTH / "H1-5.VOL.full.s0.parquet")
out["ens s0 (гео-среднее зёрен)"] = dmax(ens, au0)
P = pd.read_parquet(pc.AUTH / "H1-5.VOL.full.parts.parquet")
P["date"] = pd.to_datetime(P["date"])
assert P["date"].max() < pc.FWD
print("parts автора: part =", sorted(P["part"].unique()), "seeds", sorted(P["seed"].unique()))
for part, key in (("chain", "chain"), ("tr_k1p", "tr")):
    for s in pc.SEEDS:
        a = P[(P["part"] == part) & (P["seed"] == s)]
        if len(a):
            out[f"{part} s{s}"] = dmax(mine[s][key], a)
for s in pc.SEEDS:
    a = P[(P["part"] == "tr_raw") & (P["seed"] == s)]
    if len(a):
        out[f"tr_raw s{s}"] = dmax(mine[s]["tr_raw"], a)
    a = P[(P["part"] == "tr_es") & (P["seed"] == s)]
    if len(a):
        e1 = mine[s]["tr_es"].sort_values(["step", "ticker", "date"]).reset_index(drop=True)
        e2 = a.sort_values(["step", "ticker", "date"]).reset_index(drop=True)
        assert len(e1) == len(e2) and (e1["date"].to_numpy() == e2["date"].to_numpy()).all() and (e1["ticker"].to_numpy() == e2["ticker"].to_numpy()).all() \
            and (e1["step"].to_numpy().astype(int) == e2["step"].to_numpy().astype(int)).all(), "ключи ES расходятся"
        out[f"tr_es s{s}"] = float(np.abs(np.log(e1["f_es"]) - np.log(e2["f_es"])).max())
for k, v in out.items():
    print(f"max|Δ ln|  {k:32s} = {v:.3e}")
worst_ens = max(v for k, v in out.items() if k.startswith("ens"))

L_m, L_a, L_b = pc.losses(ens), pc.losses(au0), pc.losses(pc.f2f_base())
print("строк (rv>0): мои", len(L_m), "автора", len(L_a), "F2f", len(L_b))
m_m, m_a, m_b = pc.m17(L_m), pc.m17(L_a), pc.m17(L_b)
print(f"М17 full: проверяющий {m_m:.6f}  автор(ряд) {m_a:.6f}  Δ {m_m - m_a:+.2e};  F2f {m_b:.6f}  (известно 0,373668);  ворота: {m_m:.6f} ≤ 0,370: {m_m <= 0.370}")
dev = lambda L: pc.m17(L[L["date"] <= "2021-12-31"])
print(f"М17 dev (дата ≤ 2021-12-31, по t⁺ окно автора — другое): мой {dev(L_m):.6f}")
ok = worst_ens <= 1e-9 and abs(m_m - m_a) <= 5e-7 and abs(m_m - 0.364666) <= 5e-7
print("worst ens |Δ ln F| =", f"{worst_ens:.3e}", "G3", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
