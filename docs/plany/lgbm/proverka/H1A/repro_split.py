"""G6: утечки обучения. Своя проверка разбиений make_split (№ 99, № 142), поправки K1p, диапазона дат рядов и метаданных 52 рядов автора."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import c2core
from models_v2.gl3v.t3 import eng

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
data.FEATURES_PIT_V3 = EXT / "data/regen/features_pit_v3.parquet"
SPEC = json.loads(Path("docs/otchety/gl3v/T3/C2/chain_h1.json").read_text())["spec"]
pr = c2core.matrix2(1, SPEC["feat"], "ln", "dev")[0]
bad = []
for Y in range(2017, 2022):
    fit, es, test, ref = eng.make_split(pr, Y, SPEC)
    tp, dt = pr["tp"], pr["date"]
    if set(fit) & set(es):
        bad.append(f"{Y}: fit ∩ ES ≠ ∅ (№ 99)")
    if set(fit) & set(test) or set(es) & set(test):
        bad.append(f"{Y}: тест пересекается с fit/ES")
    if tp[fit].max() > pd.Timestamp(Y - 2, 12, 31):
        bad.append(f"{Y}: fit содержит t⁺ > 31.12.{Y-2} (№ 142)")
    if tp[es].max() > pd.Timestamp(Y - 1, 12, 31) or dt[es].min() < pd.Timestamp(Y - 1, 1, 1):
        bad.append(f"{Y}: ES-блок вне года Y−1 / t⁺ за границей")
    if dt[test].min() < pd.Timestamp(Y, 1, 1) or dt[test].max() > pd.Timestamp(Y, 12, 31):
        bad.append(f"{Y}: тест вне года")
    if dt[fit].max() >= pd.Timestamp(Y - 1, 1, 1):  # d fit в годах < Y−1
        bad.append(f"{Y}: d из fit в годе ≥ Y−1")
    # пары fit по d ≤ D: у пары с d в конце года Y−2 t⁺ может зайти в Y−1 — они не должны быть в fit
    late = pr.index[(dt.dt.year == Y - 2) & (tp > pd.Timestamp(Y - 2, 12, 31))]
    if set(late) & set(fit):
        bad.append(f"{Y}: пара с d в Y−2 и t⁺ в Y−1 попала в fit")
    print(f"{Y}: fit {len(fit)} (max d {dt[fit].max().date()}, max t⁺ {tp[fit].max().date()}), ES {len(es)} ({dt[es].min().date()}..{dt[es].max().date()}, "
          f"max t⁺ {tp[es].max().date()}), test {len(test)}, пар «d в Y−2, t⁺ в Y−1» отсечено из fit: {len(late)}")
# ряды автора: шаги, t⁺, число обучений, ключи
steps, tpm, n = set(), [], 0
for js in sorted(glob.glob("data/regen/gl3v_lgbm/h1a/*.json")):
    j = json.loads(Path(js).read_text())
    for s in j["steps"]:
        steps.add(s["year"])
        n += 1
        if s["max_tp_fit"] > f"{s['year'] - 2}-12-31":
            bad.append(f"{Path(js).name}: fit t⁺ {s['max_tp_fit']} позже 31.12.{s['year'] - 2}")
    tpm.append(j["t_plus_max"])
print("шаги во всех рядах:", sorted(steps), " обучений в метаданных:", n, " max t_plus_max:", max(tpm))
for p in glob.glob("data/regen/gl3v_lgbm/h1a/*.parquet"):
    d = pd.read_parquet(p)
    if "date" in d and pd.to_datetime(d["date"]).max() > pd.Timestamp("2021-12-31"):
        bad.append(f"{p}: дата > 2021-12-31")
print("замечаний:", len(bad))
for b in bad:
    print(" -", b)
