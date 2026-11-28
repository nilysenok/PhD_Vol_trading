"""Р4-V2 п.2: метаданные US.L4 и U5 (листья), строки рядов."""
import json
import pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
for n in ["U/Us.L4.h5.s42", "U/Us.L4.h5.s43", "U/Us.L4.h5.s44"]:
    d = pd.read_parquet(R + n + ".parquet"); print(n, d.shape, list(d.columns), d.date.min(), d.date.max())
m = json.load(open(R + "U/Us.L4.h5.s42.json"))
print({k: v for k, v in m.items() if k not in ("features", "spec")})
sp = m["spec"]; print({k: v for k, v in sp.items() if k != "hp_by_year"}); print("годы", sorted(sp["hp_by_year"]))
print("листья L4:", {y: v["num_leaves"] for y, v in sp["hp_by_year"].items()})
import glob
print([p.split("/")[-1] for p in glob.glob(R + "T3/T3c5.U5*json")][:10], [p.split("/")[-1] for p in glob.glob(R + "T3/T3c6.U5s*json")][:10])
