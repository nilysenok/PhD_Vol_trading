"""Точная сверка с функцией проекта stat/boot: boot_m17 (seed 2811, B = 9999, блок 44) и resample.
Чтобы получить М17* одного ряда, подаётся пара a = потери ряда, b ≡ 1: Λ* = 100·(М17_a*/М17_b* − 1) = 100·(М17* − 1) => М17* = 1 + Λ*/100.
Импортируется только stat.boot проекта (не xgbfix)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
sys.path.insert(0, str(Path(__file__).parent))
import vlib as V
from models_v2.gl3v.stat import boot

SP = Path("/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/e4bfa5d9-529c-4705-a3f5-d82cc04223f3/scratchpad")
L = pd.read_pickle(SP / "L_l6.pkl")
P = L[["date", "ticker", "year", "a"]].copy()
P["b"] = 1.0
out = []
for nm, X, blk_h in (("osn", P, 22), ("strict", V.strict_L(L).assign(b=1.0), 22), ("nowk", V.nowk(L).assign(b=1.0), 22)):
    X = X[["date", "ticker", "year", "a", "b"]]
    lam = np.concatenate([la for _, la in boot.resample(X, blk_h, 9999, 2811)])
    mstar = 1 + lam / 100
    r = boot.boot_m17(X, blk_h, 9999, 2811)
    row = {"window": nm, "share_proj": float((mstar >= 1.1).mean()), "p05": float(np.percentile(mstar, 5)), "p50": float(np.percentile(mstar, 50)),
           "p95": float(np.percentile(mstar, 95)), "n_nan": int((~np.isfinite(mstar)).sum()), "block": r["block"], "p10_via_boot_m17": 1 + r["lam_p10"] / 100,
           "p90_via_boot_m17": 1 + r["lam_p90"] / 100}
    out.append(row)
    print(row, flush=True)
# стандартные 2000 выборок на T2S4.Kc не воспроизводились (ряд зерна 42 не в владении проверки)
pd.DataFrame(out).to_csv(Path(__file__).parent.parent / "V22_BOOT_PROJ.csv", index=False)
