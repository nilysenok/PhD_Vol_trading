"""VERIFY_S7B (G6, G7): сверка моих рядов LightGBM h5 с рядами автора + мутанты + потоки. Запуск: python3 -W ignore vl1c.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RG = HERE.parents[3] / "data/regen/gl3v"
rows = []


def rd(p):
    d = pd.read_parquet(RG / "T3" / p)
    d["date"] = pd.to_datetime(d["date"])
    return d


def mine(tag):
    d = pd.read_parquet(HERE / f"mine_l1_{tag}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def cmp(a, b, label):
    m = a.merge(b[["date", "ticker", "f"]], on=["date", "ticker"], how="outer", suffixes=("", "_a"), indicator=True)
    both = m[m["_merge"] == "both"]
    x, z = both["f"].to_numpy(np.float64), both["f_a"].to_numpy(np.float64)
    r = {"сравнение": label, "строк_моих": len(a), "строк_автора": len(b), "общих": len(both), "только_мои": int((m["_merge"] == "left_only").sum()), "только_автора": int((m["_merge"] == "right_only").sum()),
         "побитно": bool((x == z).all()), "макс_отн_разн": float(np.max(np.abs(x / z - 1))), "макс_abs_dlnF": float(np.max(np.abs(np.log(x) - np.log(z))))}
    rows.append(r)
    print({k: (round(v, 18) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


def au(stem_dev, stem_add):
    return pd.concat([rd(stem_dev), rd(stem_add)], ignore_index=True)


for s in (42, 43, 44):
    cmp(mine(f"R2_s{s}"), au(f"T3S2.R2.h5.s{s}.parquet", f"T3S2.R2.full.h5.s{s}.parquet"), f"LightGBM h5 R2 (база решений) зерно {s}: моё vs автор")
cmp(mine("ABL_s42"), au("T3S3.h5.ABL.h5.s42.parquet", "T3S4.h5.GF250.full.h5.s42.parquet"), "LightGBM h5 ABL (= GF250: 23 входа, 250 деревьев, без ES; dev — ряд T3S3.h5.ABL, 2022–2025 — T3S4.h5.GF250.full) зерно 42: моё vs автор")
cmp(mine("F15_s42"), au("T3S4.h5.F15.h5.s42.parquet", "T3S4.h5.F15.full.h5.s42.parquet"), "LightGBM h5 F15 (15 входов, ES) зерно 42: моё vs автор")
cmp(mine("S1_s42"), au("T3S4.h5.S1.h5.s42.parquet", "T3S4.h5.S1.full.h5.s42.parquet"), "LightGBM h5 S1 (T3S4.h5.S1: 15 входов, 250 деревьев без ES) зерно 42: моё vs автор")
for s in (43, 44):
    try:
        cmp(mine(f"S1_s{s}"), au(f"T3S4.h5.K2.h5.s{s}.parquet", f"T3S4.h5.K2.full.h5.s{s}.parquet"), f"LightGBM h5 K2 (сочетание вершин) зерно {s}: моё S1-конфигурация vs автор")
    except Exception as e:  # noqa: BLE001
        print("K2 зерно", s, "ряд автора недоступен:", repr(e)[:150])
for nj in (1, 4):
    cmp(mine(f"S1_s42_nj{nj}"), au("T3S4.h5.S1.h5.s42.parquet", "T3S4.h5.S1.full.h5.s42.parquet"), f"LightGBM h5 S1: мой n_jobs={nj} vs автор (n_jobs=2)")
for mut, lab in (("year_of_date", "обучение по году даты вместо t⁺ (№ 228)"), ("es_in_train", "обучение на всех закрытых парах (G250, блок ES в обучении, № 99)")):
    cmp(mine(f"S1_s42_{mut}"), au("T3S4.h5.S1.h5.s42.parquet", "T3S4.h5.S1.full.h5.s42.parquet"), f"МУТАНТ S1 {lab}: vs автор S1")
cmp(mine("R2_s42_es_in_train"), au("T3S2.R2.h5.s42.parquet", "T3S2.R2.full.h5.s42.parquet"), "МУТАНТ R2: блок ES добавлен в обучение (№ 99): vs автор R2")
cmp(mine("R2_s42_es_block_wrong"), au("T3S2.R2.h5.s42.parquet", "T3S2.R2.full.h5.s42.parquet"), "МУТАНТ R2: блок ES только год A−1: vs автор R2")
# журнал моделей
for case, stem in (("S1_s42", "T3S4.h5.S1"),):
    a = json.loads((RG / f"T3/{stem}.h5.s42.json").read_text())["models"] + json.loads((RG / f"T3/{stem}.full.h5.s42.json").read_text())["models"]
    am = {m["model_year"]: m for m in a}
    mm = {m["anchor"]: m for m in json.loads((HERE / f"mine_l1_{case}.json").read_text())}
    print("S1 мета: деревья, листья, n_fit по якорям совпали:", all(am[A]["n_trees"] == mm[A]["trees"] and am[A]["leaves"] == mm[A]["leaves"] and am[A]["n_fit"] == mm[A]["n_fit"] for A in mm))
fm = json.load(open(HERE / "mine_l1_S1_s42_features.json"))
am = json.loads((RG / "T3/T3S4.h5.S1.h5.s42.json").read_text())
print("входы S1:", fm == am["features"], len(fm), am["cfg"])
lv = {c: float(np.mean([m["leaves"] for m in json.loads((HERE / f"mine_l1_{c}.json").read_text())])) for c in ("S1_s42", "S1_s43", "S1_s44", "R2_s42", "R2_s43", "R2_s44", "ABL_s42", "F15_s42")}
print("листьев на модель:", lv)
pd.DataFrame(rows).to_csv(HERE / "cmp_l1.csv", index=False)
json.dump({"leaves": lv}, open(HERE / "vl1c_res.json", "w"))
