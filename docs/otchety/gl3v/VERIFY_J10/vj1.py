"""VERIFY_J10, часть 1: ряды (G1–G4). Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore vj1.py"""
import json
import pickle
import time

import numpy as np
import pandas as pd

from vlib import *

t0 = time.time()
RAW = raw_file()
log = []


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def cmp(mine, auth, name):
    m = mine.merge(auth.rename(columns={"f": "fa", "rv": "rva"})[["date", "ticker", "fa", "rva"]], on=["date", "ticker"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    dl = np.abs(np.log(both["f"]) - np.log(both["fa"]))
    r = {"name": name, "n_mine": len(mine), "n_auth": len(auth), "n_both": len(both), "only_mine": int((m["_merge"] == "left_only").sum()),
         "only_auth": int((m["_merge"] == "right_only").sum()), "max_dlnF": float(dl.max()), "max_drv": float(np.abs(both["rv"] - both["rva"]).max())}
    pr(f"  {name}: мои {r['n_mine']}, автор {r['n_auth']}, общих {r['n_both']}, только мои {r['only_mine']}, только автора {r['only_auth']}, max|dlnF| {r['max_dlnF']:.3e}, max|drv| {r['max_drv']:.1e}")
    return r


res = {"cmp": [], "m17": {}}
SER = {}
for scope in ("dev", "full"):
    pr(f"=== {scope} ===")
    df = load(scope, RAW)
    F = feats(df)
    pr(f"панель {scope}: строк {len(df)}, последняя дата {df['date'].max().date()}, rv<=0: {(df['rv'] <= 0).sum()}")
    # h22
    for v in ("J1a", "J1b"):
        for way in ("lstsq", "within"):
            fr = forecast(df, v, 22, scope, F=F, way=way)
            if way == "lstsq":
                SER[(v, "KL0", scope, 22)] = fr
                res["cmp"].append(cmp(fr, read_author(f"T1/T1c10.{v}.KL0.{scope}.h22.parquet"), f"{v} KL0 {scope} h22"))
            else:
                d0 = SER[(v, "KL0", scope, 22)]
                pr(f"    {v} {scope}: второй путь МНК (внутригрупповой) против первого: max|dlnF| {np.abs(fr['lnf'].to_numpy() - d0['lnf'].to_numpy()).max():.2e}")
    fr = forecast(df, "B0", 22, scope, F=F)
    SER[("B0", "KL0", scope, 22)] = fr
    fin = read_author("T1/T1-FULL-FINAL_h22.parquet").rename(columns={"y": "rv", "t_plus": "tp"})
    fin = fin[fin["date"].dt.year.between(2017, 2025)]
    if scope == "dev":
        fin = fin[fin["tp"] <= CUT["dev"]]
    res["cmp"].append(cmp(fr, fin, f"B0 (FINAL h22 КЛ0) {scope} против T1-FULL-FINAL"))
    # h5
    fb = forecast(df, "B0", 5, scope, F=F)
    SER[("B0", "KL0", scope, 5)] = fb
    fb1 = calibrated(fb, "KL1")
    SER[("B0", "KL1", scope, 5)] = fb1
    ex = read_author(f"KAL/KAL.HARJ.KL1.{scope}.h5.parquet").rename(columns={"f_s0": "f"})
    if scope == "full":
        ex = ex[ex["date"].dt.year <= 2025]
    res["cmp"].append(cmp(fb1, ex, f"точная h5 (FINAL h5 + КЛ1 свой) {scope} против KAL.HARJ.KL1"))
    for v in ("E1", "K1", "Cjfe"):
        if v == "Cjfe" and scope == "full":
            continue
        for way in ("lstsq", "within") if v == "E1" else ("lstsq",):
            fr = forecast(df, v, 5, scope, F=F, sig=(v == "K1"), way=way)
            if way == "within":
                pr(f"    E1 {scope}: второй путь МНК против первого: max|dlnF| {np.abs(fr['lnf'].to_numpy() - SER[('E1', 'KL0', scope, 5)]['lnf'].to_numpy()).max():.2e}")
                continue
            SER[(v, "KL0", scope, 5)] = fr
        if v == "E1":
            if scope == "dev":
                res["cmp"].append(cmp(SER[("E1", "KL0", scope, 5)], read_author("T1/T1c10.E1.KL0.dev.h5.parquet"), "E1 KL0 dev h5"))
            SER[("E1", "KL1", scope, 5)] = calibrated(SER[("E1", "KL0", scope, 5)], "KL1")
            res["cmp"].append(cmp(SER[("E1", "KL1", scope, 5)], read_author(f"T1/T1c10.E1.KL1.{scope}.h5.parquet"), f"E1 KL1 {scope} h5"))
        if v == "K1" and scope == "dev":
            res["cmp"].append(cmp(SER[("K1", "KL0", scope, 5)], read_author("T1/T1c10.K1.KL0.dev.h5.parquet"), "K1 KL0 dev h5"))
        if v == "Cjfe" and scope == "dev":
            a4 = G / "T1/T1s4.Cjfe.KL0.dev.h5.parquet"
            if a4.exists():
                res["cmp"].append(cmp(SER[("Cjfe", "KL0", scope, 5)], read_author("T1/T1s4.Cjfe.KL0.dev.h5.parquet"), "Cjfe KL0 dev h5 (S4)"))

    # М17
    pr(f"--- М17 {scope} (общие ключи с базой; 'свой'/'автор') ---")
    for (v, kl, h, base_key) in [("J1a", "KL0", 22, ("B0", "KL0", 22)), ("J1b", "KL0", 22, ("B0", "KL0", 22)), ("E1", "KL1", 5, ("B0", "KL1", 5)), ("E1", "KL0", 5, ("B0", "KL1", 5)), ("K1", "KL0", 5, ("B0", "KL1", 5))]:
        if (v, kl, scope, h) not in SER:
            continue
        a, b = SER[(v, kl, scope, h)], SER[(*base_key[:2], scope, base_key[2])]
        L = common_L({"a": a, "b": b}, scope)
        qa, qb = m17(L, "a"), m17(L, "b")
        res["m17"][f"{v} {kl} {scope} h{h}"] = {"m17": qa, "m17_base": qb, "n": len(L), "loss_pct": 100 * (qa / qb - 1)}
        pr(f"  {v} {kl} {scope} h{h}: М17 {qa:.15f}  база {qb:.15f}  n {len(L)}  потеря {100 * (qa / qb - 1):+.6f} %")

pickle.dump(SER, open("_ser.pkl", "wb"))
for k in [("J1a", "KL0", "dev", 22), ("J1b", "KL0", "dev", 22), ("J1a", "KL0", "full", 22), ("J1b", "KL0", "full", 22), ("E1", "KL1", "dev", 5), ("E1", "KL1", "full", 5)]:
    SER[k].drop(columns=["max_tp_train"]).to_parquet(f"mine_{k[0]}_{k[1]}_{k[2]}_h{k[3]}.parquet")
json.dump(res, open("vj1_res.json", "w"), indent=1, default=float)
open("vj1_log.txt", "w").write("\n".join(log))
pr(f"готово за {time.time() - t0:.0f} с")
