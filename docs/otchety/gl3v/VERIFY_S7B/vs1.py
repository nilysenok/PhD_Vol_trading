"""VERIFY_S7B, часть 1 (G1, G10): ряды HAR-J h5 и h1 своей реализацией против рядов автора (T1S7.*, T1c10.E1, T1s5.Z.K1E1).
Допуск объявлен до сверки: max abs Δ ln F <= 1e-10. Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore vs1.py"""
import json
import pickle
import time

import numpy as np
import pandas as pd

from slib import *  # noqa: F401,F403

t0 = time.time()
RAW = raw_file()
log, rows = [], []
SER = {}


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


H5 = {  # имя: (регрессоры, het, ng)
    "E1": ("E1", "fe", 0), "E2": ("E2", "fe", 0), "P6": ("E1", "grp", 6), "P3": ("E1", "grp", 3), "Z.E2P6": ("E2", "grp", 6),
    "G94": ("G94", "fe", 0), "G80": ("G80", "fe", 0), "HARRV": ("E1nj", "fe", 0)}
H1 = {"BASE": ("E1", "pool", 0), "E2": ("E2", "pool", 0), "G94": ("G94", "pool", 0), "G80": ("G80", "pool", 0), "HARRV": ("E1nj", "pool", 0)}

for scope in ("dev", "full"):
    pr(f"=== {scope} ===")
    df = load(scope, RAW)
    F = feats(df)
    pr(f"панель {scope}: строк {len(df)}, последняя дата {df['date'].max().date()}")
    # точная h5 (FINAL h5 + КЛ1) и h1 (FINAL h1 + КЛ1) — свой расчёт
    for h in (5, 1):
        fb = forecast(df, "B0", h, scope, F=F)
        SER[("B0", "KL0", scope, h)] = fb
        SER[("B0", "KL1", scope, h)] = calibrated(fb, "KL1")
    ex5 = read_author(f"KAL/KAL.HARJ.KL1.{scope}.h5.parquet").rename(columns={"f_s0": "f"})
    ex1 = read_author(f"KAL/KAL.HARJ.KL1.{scope}.h1.parquet").rename(columns={"f_s0": "f"})
    if scope == "full":
        ex5, ex1 = ex5[ex5["date"].dt.year <= 2025], ex1[ex1["date"].dt.year <= 2025]
    cmp_author(SER[("B0", "KL1", scope, 5)], ex5, f"точная h5 (FINAL + КЛ1) {scope} против KAL.HARJ.KL1", rows)
    cmp_author(SER[("B0", "KL1", scope, 1)], ex1, f"точная h1 (FINAL + КЛ1) {scope} против KAL.HARJ.KL1", rows)
    # h5 кандидаты
    for nm, (dn, het, ng) in H5.items():
        if scope == "full" and nm not in ("E1", "E2", "P6", "Z.E2P6"):
            continue
        X = design_of(F, df, dn)
        fr = forecast2(df, F, X, 5, scope, het=het, ng=ng, k=1)
        SER[(nm, "KL0", scope, 5)] = fr
        SER[(nm, "KL1", scope, 5)] = calibrated(fr, "KL1")
        if nm == "E1":
            if scope == "dev":
                cmp_author(fr, read_author("T1/T1c10.E1.KL0.dev.h5.parquet"), "E1 KL0 dev h5", rows)
            cmp_author(SER[(nm, "KL1", scope, 5)], read_author(f"T1/T1c10.E1.KL1.{scope}.h5.parquet"), f"E1 KL1 {scope} h5", rows)
            continue
        if scope == "dev":
            cmp_author(fr, read_author(f"T1/T1S7.h5.{nm}.KL0.dev.parquet"), f"{nm} KL0 dev h5", rows)
        if nm in ("E2", "P6", "P3", "Z.E2P6", "HARRV"):
            if scope == "dev" or nm in ("E2", "P6", "Z.E2P6"):
                cmp_author(SER[(nm, "KL1", scope, 5)], read_author(f"T1/T1S7.h5.{nm}.KL1.{scope}.parquet"), f"{nm} KL1 {scope} h5", rows)
    # h1
    for nm, (dn, het, ng) in H1.items():
        if scope == "full" and nm != "BASE":
            continue
        X = design_of(F, df, dn)
        fr = forecast2(df, F, X, 1, scope, het=het, ng=ng, sig=True, k=2)
        SER[(nm, "KL0", scope, 1)] = fr
        if nm == "BASE":
            cmp_author(fr, read_author(f"T1/T1s5.Z.K1E1.KL0.{scope}.h1.parquet"), f"основа h1 Z.K1E1 {scope}", rows)
        elif scope == "dev":
            cmp_author(fr, read_author(f"T1/T1S7.h1.{nm}.KL0.dev.parquet"), f"{nm} KL0 dev h1", rows)

# М17 моих рядов (общие ключи с точной)
pr("--- М17 моих рядов ---")
m17r = {}
for (nm, kl, scope, h), fr in SER.items():
    if nm == "B0":
        continue
    base = SER[("B0", "KL1", scope, h)]
    L = common_L({"a": fr, "b": base}, scope)
    m17r[f"{nm} {kl} {scope} h{h}"] = {"m17": m17(L, "a"), "m17_exact": m17(L, "b"), "n": len(L)}
    pr(f"  {nm} {kl} {scope} h{h}: М17 {m17(L, 'a'):.12f}  точная {m17(L, 'b'):.12f}  n {len(L)}")

ok_tol = all(r["max_dlnF"] <= 1e-10 and r["only_mine"] == 0 and r["only_auth"] == 0 for r in rows)
pr(f"ВСЕГО сверок {len(rows)}; все в допуске 1e-10 и с одинаковыми ключами: {ok_tol}; максимум Δ ln F: {max(r['max_dlnF'] for r in rows):.3e}")
pickle.dump(SER, open("_ser_s7.pkl", "wb"))
json.dump({"cmp": rows, "m17": m17r}, open("vs1_res.json", "w"), indent=1, default=float)
open("vs1_log.txt", "w").write("\n".join(log))
pr(f"готово за {time.time() - t0:.0f} с")
