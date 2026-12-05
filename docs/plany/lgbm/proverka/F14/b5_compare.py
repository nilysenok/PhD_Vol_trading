"""G9: ряд H1-5.OBA full, воспроизведённый обучением (b4_train.py, tag oba), против ряда автора: max |Δ ln F| по зёрнам / частям / гео-среднему, М17 full и dev.
Работает с теми зёрнами, шаги которых готовы (все 9 шагов зерна); гео-среднее и М17 — только если готовы все три зерна. Аргумент: tag (по умолчанию oba)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import pickle

import numpy as np
import pandas as pd

import pc14 as pc

tag = sys.argv[1] if len(sys.argv) > 1 else "oba"
AUTH = pc.AUTH.parent / "h1g"
ready = [s for s in pc.SEEDS if all(pc.step_paths(tag, s, Y).exists() for Y in pc.YEARS)]
print(f"{tag}: зёрна с готовыми 9 шагами: {ready}; шагов готово всего: {sum(pc.step_paths(tag, s, Y).exists() for s in pc.SEEDS for Y in pc.YEARS)} из 27")
mine = {}
for s in ready:
    parts = {Y: pickle.load(open(pc.step_paths(tag, s, Y), "rb")) for Y in pc.YEARS}
    mine[s] = pc.assemble(parts)
    mine[s]["tr_raw"] = pd.concat([parts[Y]["tr"]["test"] for Y in pc.YEARS], ignore_index=True)
    mine[s]["tr_es"] = pd.concat([parts[Y]["tr"]["es"] for Y in pc.YEARS], ignore_index=True)
    for k in ("chain", "tr", "ens"):
        mine[s][k].to_parquet(pc.SCR / f"{tag}_{k}.s{s}.parquet")


def rd(p):
    x = pd.read_parquet(p, filters=[("date", "<", pc.FWD)])
    x["date"] = pd.to_datetime(x["date"])
    assert x["date"].max() < pc.FWD
    return x.sort_values(["ticker", "date"]).reset_index(drop=True)


def dmax(a, b, col="f"):
    a, b = a.sort_values(["ticker", "date"]).reset_index(drop=True), b.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert len(a) == len(b) and a["date"].equals(b["date"]) and a["ticker"].equals(b["ticker"]), "ключи расходятся"
    return float(np.abs(np.log(a[col].to_numpy()) - np.log(b[col].to_numpy())).max())


out = {}
P = rd(AUTH / "H1-5.OBA.full.parts.parquet")
for s in ready:
    out[f"ens s{s}"] = dmax(mine[s]["ens"], rd(AUTH / f"H1-5.OBA.full.s{s}.parquet"))
    for part, key in (("chain", "chain"), ("tr_k1p", "tr"), ("tr_raw", "tr_raw")):
        out[f"{part} s{s}"] = dmax(mine[s][key], P[(P["part"] == part) & (P["seed"] == s)])
    e1 = mine[s]["tr_es"].sort_values(["step", "ticker", "date"]).reset_index(drop=True)
    e2 = P[(P["part"] == "tr_es") & (P["seed"] == s)].sort_values(["step", "ticker", "date"]).reset_index(drop=True)
    assert len(e1) == len(e2) and (e1["date"].to_numpy() == e2["date"].to_numpy()).all() and (e1["ticker"].to_numpy() == e2["ticker"].to_numpy()).all()
    out[f"tr_es s{s}"] = float(np.abs(np.log(e1["f_es"]) - np.log(e2["f_es"])).max())
for k, v in out.items():
    print(f"max|Δ ln|  {k:20s} = {v:.3e}")
worst = max(out.values()) if out else float("nan")
res = {"seeds_ready": ready, "worst": worst}
ok = bool(ready) and worst <= 1e-9
if len(ready) == 3:
    ens = pc.geo([mine[s]["ens"] for s in pc.SEEDS])
    ens.to_parquet(pc.SCR / f"{tag}_ens_geo.parquet")
    au0 = rd(AUTH / "H1-5.OBA.full.s0.parquet")
    d0 = dmax(ens, au0)
    print(f"max|Δ ln F| гео-среднее зёрен (ряд s0) = {d0:.3e}")
    L_m, L_a, L_b = pc.losses(ens), pc.losses(au0), pc.losses(pc.f2f_base())
    m_m, m_a, m_b = pc.m17(L_m), pc.m17(L_a), pc.m17(L_b)
    print(f"строк (rv>0): мои {len(L_m)}, автора {len(L_a)}, F2f {len(L_b)}; М17 full: проверяющий {m_m:.9f}, автор(ряд) {m_a:.9f}, Δ {m_m - m_a:+.2e}; F2f {m_b:.6f} (известно 0,373668); ворота {m_m:.6f} ≤ 0,370: {m_m <= 0.370}")
    inp, _ = pc.inputs()
    tp = inp[0][["date", "ticker", "tp"]]
    for nm, L in (("проверяющий", L_m), ("автор", L_a), ("F2f", L_b)):
        x = L.drop(columns=[c for c in ("tp",) if c in L]).merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")
        print(f"М17 dev (t⁺ ≤ 2021-12-31), {nm}: {pc.m17(x[x['tp'] <= '2021-12-31']):.9f}  (строк {int((x['tp'] <= '2021-12-31').sum())})")
        res[f"m17_dev_{nm}"] = pc.m17(x[x["tp"] <= "2021-12-31"])
    res.update({"max_ens_geo": d0, "m17_full_mine": m_m, "m17_full_author": m_a, "m17_full_f2f": m_b})
    ok = ok and d0 <= 1e-9 and abs(m_m - 0.360250) <= 5e-7 and abs(res["m17_dev_проверяющий"] - 0.267819) <= 5e-7
else:
    print(f"НЕ все три зерна готовы — гео-среднее и М17 ряда не считаются; это частичная сверка ({len(ready)} зерно(а)).")
pd.Series(res, dtype=object).to_json(pc.SCR / f"{tag}_compare.json")
print("G9", "OK" if ok else "FAIL / ЧАСТИЧНО")
sys.exit(0 if ok else 1)
