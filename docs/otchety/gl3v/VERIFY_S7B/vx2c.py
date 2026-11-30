"""VERIFY_S7B (G5, G7): сверка моих рядов XGBoost h5 с рядами автора + мутанты + потоки. Запуск: python3 -W ignore vx2c.py"""
import json

import numpy as np
import pandas as pd

from vxlib import *  # noqa: F401,F403

rows = []


def mine(tag):
    d = pd.read_parquet(HERE / f"mine_x2_{tag}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def add(r):
    rows.append(r)
    print({k: (round(v, 18) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


for s in (42, 43, 44):
    au = author_series(f"T2/T2S5.K2_h5_dev_s{s}.parquet", f"T2/T2S5.K2_h5_add_s{s}.parquet")
    add(cmp(mine(f"K2_s{s}"), au, f"XGB h5 K2 зерно {s}: моё vs автор (dev + 2022–2025)"))
    au = read(f"U/T2S2/D1_h5_s{s}.parquet")
    add(cmp(mine(f"D1_s{s}"), au, f"XGB h5 D1 (база решений, действующая рекомендованная) зерно {s}: моё vs автор"))
au = author_series("T2/T2S5.K2_h5_dev_s42.parquet", "T2/T2S5.K2_h5_add_s42.parquet")
add(cmp(mine("K2_s42_nj1"), au, "XGB h5 K2 зерно 42: мой n_jobs=1 vs автор (n_jobs=2)"))
for mut, lab in (("year_of_date", "обучение и ES по году даты вместо t⁺ (№ 228)"), ("es_in_train", "блок ES добавлен в обучение (№ 99)"), ("shuffle", "порядок строк по (дата, бумага)")):
    add(cmp(mine(f"K2_s42_{mut}"), au, f"МУТАНТ {lab}: vs автор K2 зерно 42"))
# деревья и листья
for s in (42, 43, 44):
    a = json.loads((RG / f"T2/T2S5.K2_h5_dev_s{s}.json").read_text())["models"]
    b = json.loads((RG / f"T2/T2S5.K2_h5_add_s{s}.json").read_text())["models"]
    allm = {m["anchor"]: m for m in a + b}
    mm = {m["anchor"]: m for m in json.loads((HERE / f"mine_x2_K2_s{s}.json").read_text())}
    ok = all(allm[A]["trees"] == mm[A]["trees"] and allm[A]["leaves"] == mm[A]["leaves"] for A in mm if A in allm)
    print(f"K2 зерно {s}: деревья и листья по якорям совпали с метой автора: {ok}; деревья {[mm[A]['trees'] for A in sorted(mm)]}")
lv = {c: float(np.mean([m["leaves"] for m in json.loads((HERE / f"mine_x2_{c}.json").read_text())])) for c in ("K2_s42", "K2_s43", "K2_s44", "D1_s42", "D1_s43", "D1_s44")}
print("листьев на модель:", lv)
pd.DataFrame(rows).to_csv(HERE / "cmp_x2.csv", index=False)
json.dump({"leaves": lv}, open(HERE / "vx2c_res.json", "w"))
