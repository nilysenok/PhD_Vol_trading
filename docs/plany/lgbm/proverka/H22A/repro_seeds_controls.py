"""G2/G8: зёрна (д), контроли, R2 (а)-(д) своим кодом."""
import sys, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22A")
import h22a_own as O
from repro_main import metrics, SCR, OUT

AUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/h22a/"
d = pickle.load(open(SCR + "own.pkl", "rb"))
D, f = d["D"], d["f"]
D = D.copy()


def seed_series(s):
    n = O.read_f(f"T3c3.NOES.h22.s{s}.parquet").set_index(["date", "ticker"])["f"]
    return n.reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy()


NO = {s: seed_series(s) for s in (42, 43, 44)}
assert all(np.isfinite(v).all() for v in NO.values())


def r2(m):
    return dict(a=m["gain"] >= 1.0, b=(m["years"] >= 3 and m["worst"] >= -5.0), c=m["tick"] >= 10, g=m["p"] < 0.10)


def neighbor(col, shift=1):
    W = D.pivot(index="date", columns="ticker", values=col).reindex(columns=O.TICK)
    j = (np.array([O.TICK.index(t) for t in D["ticker"]]) + shift) % 17
    return W.to_numpy()[W.index.get_indexer(D["date"]), j]


out = []
for name, fn in (("S1", lambda x: O.S1(D, x)[0]), ("S2", lambda x: O.S2(D, x)[0]), ("S3", lambda x: O.S3(D, x)[0])):
    gs = []
    for s in (42, 43, 44):
        m = metrics(D, NO[s], fn(NO[s]))
        gs.append(m["gain"])
    out.append((name, gs))
    print(name, "по зёрнам %", [round(g, 4) for g in gs], "все >0:", all(g > 0 for g in gs))

# контроли
lan = np.log(neighbor("am")); ng = neighbor("ag")
Dn = D.copy(); Dn["la_n"] = lan
def flat_la():
    lf = np.log(f)
    return pd.Series(lf).groupby(D["date"].to_numpy()).transform("mean").to_numpy()
Dn["la_flat"] = flat_la()
C = {}
C["S1.sosed"] = O.S1(D, f, ng)[0]
mk = np.exp(pd.Series(np.log(D["ag"].to_numpy())).groupby(D["date"].to_numpy()).transform(lambda s: s[np.isfinite(s)].mean() if np.isfinite(s).any() else np.nan).to_numpy())
C["S1.rynok"] = O.S1(D, f, mk)[0]
s2n, _ = O.S2(Dn, f, "la_n"); C["S2.sosed"] = s2n
C["S2.flat"] = O.S2(Dn, f, "la_flat")[0]
C["S2.x09"] = O.slice_(Dn, f, 0.1, "la_flat")
C["S2.x08"] = O.slice_(Dn, f, 0.2, "la_flat")
C["S3.sosed"] = O.S1(D, s2n, ng)[0]
for k, v in C.items():
    m = metrics(D, f, v)
    print("контроль", k, "эффект %", round(m["gain"], 4), "лет", m["years"], "бумаг", m["tick"], "p", round(m["p"], 4))

# R2 по ступеням
for name, s in (("S1", d["s1"]), ("S2", d["s2"]), ("S3", d["s3"])):
    m = metrics(D, f, s)
    print(name, "R2", r2(m), "gain", round(m["gain"], 4))
    # S3 контроль «сам не проходит R2»
m = metrics(D, f, C["S3.sosed"])
print("S3.sosed R2:", r2(m), {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items() if k != "yg"})
