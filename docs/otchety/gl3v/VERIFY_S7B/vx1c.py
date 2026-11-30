"""VERIFY_S7B (G4, G7): сверка моих рядов XGBoost h1 с рядами автора + мутанты + детерминизм по потокам. Запуск: python3 -W ignore vx1c.py"""
import json

import numpy as np
import pandas as pd

from vxlib import *  # noqa: F401,F403

rows = []


def mine(tag):
    d = pd.read_parquet(HERE / f"mine_x1_{tag}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def add(r):
    rows.append(r)
    print({k: (round(v, 18) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


# базы и кандидаты, зёрна 42, 43, 44; автор: G120 — U/T2S3, D4 — T2/T2S5
for s in (42, 43, 44):
    au = author_series(f"U/T2S3/G120_h1_dev_s{s}.parquet", f"U/T2S3/G120_h1_add_s{s}.parquet")
    add(cmp(mine(f"G120_s{s}"), au, f"XGB h1 G120 (база решений) зерно {s}: моё vs автор"))
    au = author_series(f"T2/T2S5.D4_h1_dev_s{s}.parquet", f"T2/T2S5.D4_h1_add_s{s}.parquet")
    add(cmp(mine(f"D4_s{s}"), au, f"XGB h1 D4 зерно {s}: моё vs автор"))
# S1 = одно зерно 42 вершины принятых (D4)
s1 = author_series("T2/T2S5.S1_h1_dev_s42.parquet", "T2/T2S5.S1_h1_add_s42.parquet")
add(cmp(mine("D4_s42"), s1, "XGB h1 S1 (T2S5.S1): моё D4 зерно 42 vs автор S1"))
au_d4 = author_series("T2/T2S5.D4_h1_dev_s42.parquet", "T2/T2S5.D4_h1_add_s42.parquet")
add(cmp(au_d4, s1, "вложение (автор против автора): D4 зерно 42 = S1"))
# действующая рекомендованная T2S3.S1 = G120 зерно 42
rec = author_series("U/T2S3/S1_h1_dev_s42.parquet", "U/T2S3/S1_h1_add_s42.parquet")
add(cmp(mine("G120_s42"), rec, "XGB h1 T2S3.S1 (действующая рекомендованная): моё G120 зерно 42 vs автор"))
# детерминизм по числу потоков
for nj in (1, 4):
    add(cmp(mine(f"D4_s42_nj{nj}"), s1, f"XGB h1 S1: мой расчёт n_jobs={nj} vs автор (n_jobs=2)"))
# мутанты
for mut, lab in (("year_of_date", "обучение по году даты вместо t⁺ (№ 228)"), ("shuffle", "порядок строк по (дата, бумага) вместо порядка оригинала")):
    r = cmp(mine(f"D4_s42_{mut}"), s1, f"МУТАНТ {lab}: vs автор S1")
    add(r)
# листья и деревья: моя мета против меты автора
am = json.loads((RG / "T2/T2S5.S1_h1_dev_s42.json").read_text())["models"]
mm = json.loads((HERE / "mine_x1_D4_s42.json").read_text())
ok_leaves = all(a["leaves"] == m["leaves"] and a["trees"] == m["trees"] for a, m in zip(am, mm) if a["anchor"] <= 2021)
print("листья и деревья якорей 2017–2021 совпали с метой автора:", ok_leaves)
leaves_all = {c: float(np.mean([m["leaves"] for m in json.loads((HERE / f"mine_x1_{c}.json").read_text())])) for c in ("D4_s42", "D4_s43", "D4_s44", "G120_s42", "G120_s43", "G120_s44")}
print("листьев на модель (среднее по 9 якорям):", leaves_all)
pd.DataFrame(rows).to_csv(HERE / "cmp_x1.csv", index=False)
json.dump({"meta_ok": bool(ok_leaves), "leaves": leaves_all}, open(HERE / "vx1c_res.json", "w"))
