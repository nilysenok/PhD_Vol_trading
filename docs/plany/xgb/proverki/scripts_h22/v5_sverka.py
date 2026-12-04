"""Сверка происхождения прежних утверждений (T2S4.Kc, T2-FULL, T2U.Kv) своим кодом из parquet + stat.boot.resample проекта (B = 2000 и 9999)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
sys.path.insert(0, str(Path(__file__).parent))
import vlib as V
from models_v2.gl3v.stat import boot

R = V.ROOT / "data/regen/gl3v"
SP = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/e4bfa5d9-529c-4705-a3f5-d82cc04223f3/scratchpad")


def share_proj(L, B):
    X = L[["date", "ticker", "year", "a"]].assign(b=1.0)
    lam = np.concatenate([la for _, la in boot.resample(X, 22, B, 2811)])
    return float(((1 + lam / 100) >= 1.1).mean())


Kc = V.losses({42: V.read(R / "U/T2S4/Kc_h22_s42.parquet")})
FULL = V.losses({s: V.read(R / f"T2/T2-FULL_h22_s{s}.parquet") for s in (42, 43, 44)})
KV = V.losses({s: V.read(R / f"U/T2U.Kv_h22_s{s}.parquet") for s in (42, 43, 44)})
L6 = pd.read_pickle(SP / "L_l6.pkl")
rows = []


def add(k, mine, prior):
    rows.append({"item": k, "prior_or_author": prior, "mine": mine, "diff": mine - prior})
    print(f"{k:45s} прежнее/автор {prior:.4f} моё {mine:.4f} diff {mine-prior:+.1e}")


def without(L, t):
    return V.m17_of(L[L.ticker != t].assign()) if False else float(L.groupby("ticker")["a"].mean().drop(t).mean())


add("Kc M17 full (1.0532)", V.m17_of(Kc), 1.0531987221)
add("Kc D1", V.d1_of(Kc), 1.09914801495)
add("Kc share B=2000 (0.3795)", share_proj(Kc, 2000), 0.3795)
add("L6 share B=2000 (S2: 0.3810)", share_proj(L6, 2000), 0.3810)
add("Kc share B=9999 (S3 0.3766)", share_proj(Kc, 9999), 0.3766)
add("T2-FULL M17 (1.0755)", V.m17_of(FULL), 1.0755)
add("T2-FULL без HYDR (1.1031)", without(FULL, "HYDR"), 1.1031)
add("T2-FULL seed 43 (1.1063)", V.m17_of(FULL, "l43"), 1.1063)
add("T2-FULL seed 42 (1.0479)", V.m17_of(FULL, "l42"), 1.0479)
add("T2-FULL seed 44 (1.0724)", V.m17_of(FULL, "l44"), 1.0724)
add("T2-FULL без выходных (1.0959)", V.m17_of(V.nowk(FULL)), 1.0959)
add("T2U.Kv M17 (1.0750)", V.m17_of(KV), 1.0750)
add("T2U.Kv без HYDR (1.1028)", without(KV, "HYDR"), 1.1028)
add("Kc без HYDR (S7: 1.0792)", without(Kc, "HYDR"), 1.0792277)
add("Kc nowk (S12: 1.0718)", V.m17_of(V.nowk(Kc)), 1.0717938)
pd.DataFrame(rows).to_csv(Path(__file__).parent.parent / "V22_SVERKA.csv", index=False)
