"""VERIFY_B6 (Р7-VB6b): мои переобучения (в памяти) против рядов авторов под актуальными именами; детерминизм по числу потоков.

LightGBM h5 (T3S3): S1 (зерно 42, 2017–2025: dev `T3S3.h5.S1.h5.s42` + добавка `T3S3.h5.S1.full.h5.s42`), G250 и ABL (зёрна 42–44, 2017–2021); n_jobs 2 (все) и 1 (S1, G250 s42, ABL s42);
вложение: `T3S2.R2.h5.s42` = S1 (dev) и `T3S2.R2.full.h5.s42` = S1 (add) побитно; деревья, листья и число обучающих строк моделей — против меты автора (JSON побайтно = `HEAD`).
XGBoost (T2S4 Kc h22, T2S3 S1 h1): мой код `b6_xgb.run` (в памяти), n_jobs 2 — против рядов автора (до этого — sha256 в `b6b_files.py`).
Допуск объявлен заранее: побитно (float64 для LightGBM, float32 для XGBoost). Ряды на диск не пишутся. Запуск: PYTHONPATH=<корень> python3 -W ignore b6b_cmp.py → cmp_b6b.csv, models_b6b.csv
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(ROOT))
import b6_xgb as BX  # noqa: E402  (мой код, прежняя проверка; пути U/T2S3, U/T2S4 не менялись)
import b6b_lgb as BL  # noqa: E402

RG = ROOT / "data/regen/gl3v"
T3 = RG / "T3"
rd = lambda p: pd.read_parquet(p)  # noqa: E731
rows, mrows = [], []


def cmp(a, b, label, fa="f", ya="rv", dtype="float64", extra=None):
    m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"), validate="one_to_one")
    x, z = m[f"{fa}_a"].astype(dtype).to_numpy(), m[f"{fa}_b"].astype(dtype).to_numpy()
    rel = np.abs(x.astype("float64") / z.astype("float64") - 1)
    r = {"сравнение": label, "строк_a": len(a), "строк_b": len(b), "общих": len(m), "полнота": len(a) == len(b) == len(m), "макс_отн_разн": float(rel.max()), "побитно": bool((x == z).all()),
         "макс_разн_цели": float(np.abs(m[f"{ya}_a"] - m[f"{ya}_b"]).max())}
    r.update(extra or {})
    rows.append(r)
    print(r, flush=True)
    return r


def author(k: str, seed: int, stages=("dev", "add")):
    names = {"dev": f"T3S3.h5.{k}.h5.s{seed}", "add": f"T3S3.h5.{k}.full.h5.s{seed}"}
    df = pd.concat([rd(T3 / f"{names[s]}.parquet") for s in stages], ignore_index=True)
    ms = {}
    for s in stages:
        for m in json.loads((T3 / f"{names[s]}.json").read_text())["models"]:
            ms[m["model_year"]] = (m["n_trees"], m["leaves"], m["n_fit"])
    return df, ms


t0 = time.perf_counter()
ctx = BL.load()
print("матрица загружена", round(time.perf_counter() - t0, 1), "с", flush=True)

# ---------- LightGBM h5
for mode, seeds, stages, years in (("S1", (42,), ("dev", "add"), range(2017, 2026)), ("G250", (42, 43, 44), ("dev",), range(2017, 2022)), ("ABL", (42, 43, 44), ("dev",), range(2017, 2022))):
    for seed in seeds:
        au, ameta = author(mode, seed, stages)
        for nj in ((2, 1) if seed == 42 else (2,)):
            t1 = time.perf_counter()
            df, log = BL.run(mode, seed, nj, years=years, ctx=ctx)
            mine = {int(r.anchor): (int(r.trees), int(r.leaves), int(r.n_train)) for r in log.itertuples()}
            meta_ok = all(mine[a] == ameta[a] for a in mine if a in ameta) and all(a in mine for a in ameta if a in (2017, 2019, 2021, 2023, 2025))
            cmp(au, df, f"LightGBM h5 {mode} s{seed}: автор vs моё n_jobs={nj}", extra={"деревья_листья_nfit_как_в_мете": bool(meta_ok), "es_строк_в_обучении": int(log["es_rows_in_train"].sum()), "сек": round(time.perf_counter() - t1, 1)})
            for r in log.itertuples():
                mrows.append({"mode": mode, "seed": seed, "n_jobs": nj, **r._asdict()})
            if mode == "S1" and nj == 2:
                S1_mine = df
# вложение R2 -> S1 (автор против автора) и моё S1 против R2
r2d, r2f = rd(T3 / "T3S2.R2.h5.s42.parquet"), rd(T3 / "T3S2.R2.full.h5.s42.parquet")
s1d, s1f = rd(T3 / "T3S3.h5.S1.h5.s42.parquet"), rd(T3 / "T3S3.h5.S1.full.h5.s42.parquet")
cmp(r2d, s1d, "вложение: R2 s42 (dev) автор = S1 (dev) автор")
cmp(r2f, s1f, "вложение: R2 s42 (add) автор = S1 (add) автор")
cmp(pd.concat([r2d, r2f], ignore_index=True), S1_mine, "вложение: R2 s42 автор (dev+add) vs моё S1")

# ---------- XGBoost
for kind, au_paths, fa, ya in (("h22kc", ["U/T2S4/Kc_h22_s42.parquet"], "F", "y"), ("h1s1", ["U/T2S3/S1_h1_dev_s42.parquet", "U/T2S3/S1_h1_add_s42.parquet"], "F", "y")):
    t1 = time.perf_counter()
    df, log, _ = BX.run(kind, 2, 42)
    au = pd.concat([rd(RG / p) for p in au_paths], ignore_index=True)
    au = au[(au["date"].dt.year >= 2017) & (au["date"].dt.year <= 2025)]
    t = au.merge(df, on=["date", "ticker"], suffixes=("_a", "_b"))
    cmp(au, df, f"XGBoost {kind}: автор vs моё n_jobs=2", fa=fa, ya=ya, dtype="float32", extra={"деревья_равны": bool((t["trees_a"] == t["trees_b"]).all()), "листья_среднее": float(log["leaves"].mean()),
                                                                                              "строк_блока_ES_макс": int(log["n_val"].max()), "сек": round(time.perf_counter() - t1, 1)})
pd.DataFrame(rows).to_csv(OUT / "cmp_b6b.csv", index=False)
pd.DataFrame(mrows).to_csv(OUT / "models_b6b.csv", index=False)
print(pd.DataFrame(rows)[["сравнение", "общих", "полнота", "побитно", "макс_отн_разн"]].to_string(index=False))
