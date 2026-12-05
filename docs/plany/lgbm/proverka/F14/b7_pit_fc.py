"""G11: PIT прогноза H1-5.OBA при усечении панели и баров (зерно 42; шаги и точки: 2019 — T = 2019-12-31, т.е. тест 2019 отдельным усечением на 2019-12-30; 2022 — T = 2022-09-16;
2025 — T = 2025-07-01, с выходными сессиями). Для каждой точки: панель, F_PIT и бары читаются только с датой < T; признаки (объём, диапазон) строятся заново на усечённом; шаг Y
обучается заново (цепочка + TR); прогнозы ТЕСТОВЫХ строк с датой < T и ES-блока сравниваются с честным полным счётом (G9, те же ключи) побитно, число деревьев — тоже.
Аргумент: номер точки (0, 1, 2) или all. Лимит одной команды — 8 минут (возобновление по json в scratch)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

import bars14 as B
import pc14 as pc

POINTS = [(2019, pd.Timestamp("2019-12-31")), (2022, pd.Timestamp("2022-09-16")), (2025, pd.Timestamp("2025-07-01"))]
S, NAMES = 42, ("vol20", "vol60", "lx", "lx5")
arg = sys.argv[1] if len(sys.argv) > 1 else "all"
sel = range(len(POINTS)) if arg == "all" else [int(arg)]
out_path = pc.SCR / "pit_fc_oba.json"
res = json.loads(out_path.read_text()) if out_path.exists() else {}
sp = pc.spec_full()
t0 = time.time()
for i in sel:
    Y, T = POINTS[i]
    if str(i) in res:
        continue
    if time.time() - t0 > float(os.environ.get("LIMIT", 450)):
        break
    inp, calls = pc.inputs(T)
    pr, X = inp[0], inp[1]
    assert max(pr["date"].max(), pr["tp"].max()) < T
    F0 = pc.vol_feats(pc.read_panel(T))
    feats = []
    for t in B.TICKERS:
        tab = B.day_table(B.load_bars(t, T), B.TICKERS.index(t))
        feats.append(B.feats_of(tab).assign(ticker=t))
    F = F0.merge(pd.concat(feats, ignore_index=True), on=["date", "ticker"], how="left", validate="one_to_one")
    X2 = np.hstack([X, pc.attach(pr, F, NAMES)])
    r = pc.run_step(inp, X2, sp, S, Y, int(os.environ.get("THREADS", pc.THREADS)))
    f = pickle.load(open(pc.step_paths("oba", S, Y), "rb"))
    row = {"Y": Y, "T": str(T.date()), "pairs": len(pr), "бары: пакетов макс": max(x[2] for x in B.READS)}
    for part in ("chain", "tr"):
        d = {}
        for what, ca, cb in (("test", "f", "f"), ("es", "f_es", "f_es")):
            a, b = r[part][what], f[part][what]
            m = a.merge(b, on=["date", "ticker"], suffixes=("_t", "_f"), validate="one_to_one")
            d[what] = {"n": len(m), "bad": int((m[ca + "_t"].to_numpy() != m[ca + "_f"].to_numpy()).sum()), "max_dln": float(np.abs(np.log(m[ca + "_t"]) - np.log(m[ca + "_f"])).max()),
                       "max_date": str(m["date"].max().date())}
        d["trees_same"] = r[part]["meta"]["n_trees"] == f[part]["meta"]["n_trees"]
        row[part] = d
    res[str(i)] = row
    out_path.write_text(json.dumps(res, indent=1, default=str))
    print(i, json.dumps(row, ensure_ascii=False, default=str), flush=True)
if len(res) == len(POINTS):
    bad = sum(v[p][w]["bad"] for v in res.values() for p in ("chain", "tr") for w in ("test", "es"))
    n = sum(v[p][w]["n"] for v in res.values() for p in ("chain", "tr") for w in ("test", "es"))
    trees = all(v[p]["trees_same"] for v in res.values() for p in ("chain", "tr"))
    mx = max(v[p][w]["max_dln"] for v in res.values() for p in ("chain", "tr") for w in ("test", "es"))
    print(f"сравнено прогнозов {n}, расхождений (побитно) {bad}, max|Δ ln| {mx:.2e}, число деревьев совпало: {trees}")
    ok = bad == 0 and trees
    print("G11", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
print(f"готово точек {len(res)} из {len(POINTS)}")
sys.exit(2)
