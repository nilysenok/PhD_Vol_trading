"""Проверка проекта таблицы 2.8: ячейки (все h, исходная и итоговая) против источников, диапазоны, флаги «в диапазоне», сноска 10 из 24,
число деревьев / листьев / входов по служебным json (с дублями и по уникальным (якорь, зерно)). Пишет V_R_T28.csv.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parents[1]
RG = ROOT / "data/regen/gl3v"
T = pd.read_csv(ROOT / "docs/plany/xgb/tabl28/TABL_2_8_PROEKT.csv")

# диапазоны docx 2.6 (столбец XGBoost) из ISHODNYE.csv
ish = pd.read_csv(ROOT / "docs/otchety/gl3v/DISS/ISHODNYE.csv")
ish = ish[(ish["таблица"] == "Таблица 2.6") & (ish["столбец"] == "XGBoost")]
rng = {}
for _, r in ish.iterrows():
    name = re.search(r"строка \d+: (.+)$", r["строка"]).group(1).split(" /")[0].split(" (")[0].strip()
    rng[name] = r["значение"]
print("диапазоны docx:", rng)


def inrange(v: float, s: str) -> bool:
    lo, hi = [float(x) for x in s.split("-")]
    return lo <= v <= hi


NUM = ["max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda", "n_estimators"]
FIN = {1: "UPR8/UPR8.XG1.I120", 5: "LEST/XG5/LEST.XG5.XL6", 22: "UPR8/UPR8.XG22.L6"}
rows, bad = [], []
out_of_range = []
for h in (1, 5, 22):
    orig = json.load(open(ROOT / f"moex_volatility/models/xgboost/params_h{h}.json"))
    dev = json.load(open(RG / f"{FIN[h]}_dev_s42.json"))
    add = json.load(open(RG / f"{FIN[h]}_add_s42.json"))
    assert dev["hp"] == add["hp"], f"h{h}: hp dev != add"
    hp = dev["hp"]
    sub = T[T["h"] == h].set_index("параметр")
    for p in NUM:
        if p == "n_estimators":
            fin_ref = dev["cfg"]["fixed"] or dev["cfg"]["cap"]
            fin_shown = sub.loc[p, "итоговая: значение"]
            ok_fin = str(fin_ref) in fin_shown
            ov = orig[p]
            ok_o = str(ov) in sub.loc[p, "исходная: значение"]
            fv = float(fin_ref)
        else:
            fv = float(hp[p])
            ov = float(orig[p])
            ok_fin = abs(float(sub.loc[p, "итоговая: значение"]) - fv) <= 1e-5 * max(abs(fv), 1e-12)
            ok_o = abs(float(sub.loc[p, "исходная: значение"]) - ov) <= 1e-5 * max(abs(ov), 1e-12)
        r_in_o = inrange(float(ov), rng[p])
        r_in_f = inrange(fv, rng[p])
        flag_o = sub.loc[p, "исходная в диапазоне docx"]
        flag_f = sub.loc[p, "итоговая в диапазоне docx"]
        ok_flag = (flag_o == ("да" if r_in_o else "нет")) and (flag_f == ("да" if r_in_f else "нет"))
        ok_rng = sub.loc[p, "диапазон поиска в диссертации (docx 2.6)"] == rng[p]
        rows.append(dict(h=h, параметр=p, исходная_моя=ov, исходная_автор=sub.loc[p, "исходная: значение"], итог_моя=fv, итог_автор=sub.loc[p, "итоговая: значение"],
                         исх_ок=ok_o, итог_ок=ok_fin, диапазон_ок=ok_rng, флаги_ок=ok_flag))
        if not (ok_o and ok_fin and ok_flag and ok_rng):
            bad.append((h, p))
        if not r_in_o and p in NUM:
            out_of_range.append((h, p, ov, rng[p]))
R = pd.DataFrame(rows)
R.to_csv(OUT / "V_R_T28.csv", index=False)
print(R.to_string())
print("ячеек сверено:", len(R) * 4, "(исходная, итоговая, диапазон, флаги) × 24; расхождений:", bad)
print("исходных вне диапазона (мои):", len(out_of_range), out_of_range)

# модели: деревья, листья, входы
print()
for h in (1, 5, 22):
    ms = []
    for part in ("dev", "add"):
        for s in (42, 43, 44):
            d = json.load(open(RG / f"{FIN[h]}_{part}_s{s}.json"))
            for m in d["models"]:
                ms.append(dict(part=part, **m))
    M = pd.DataFrame(ms)
    U = M.drop_duplicates(["anchor", "seed"])
    print(f"h{h}: записей {len(M)}, уникальных (якорь, зерно) {len(U)}; деревья: все {M.trees.mean():.2f} ({M.trees.min()}–{M.trees.max()}), уникальные {U.trees.mean():.2f}; листья: все {M.leaves.mean():.1f}, уникальные {U.leaves.mean():.1f}; зёрна {sorted(M.seed.unique())}; refit {json.load(open(RG / f'{FIN[h]}_dev_s42.json'))['cfg']['refit']}")
# входы I120: общие для всех якорей / вместе
d = json.load(open(RG / "UPR8/UPR8.XG1.I120_dev_s42.json"))
add_ = json.load(open(RG / "UPR8/UPR8.XG1.I120_add_s42.json"))
allc = d["features_all"]
sets = []
for s in (42, 43, 44):
    for part in ("dev", "add"):
        dd = json.load(open(RG / f"UPR8/UPR8.XG1.I120_{part}_s{s}.json"))
        for m in dd["models"]:
            sets.append(frozenset(allc[i] for i in m["cols"]))
print("I120: общих для всех (якорь × зерно) моделей:", len(frozenset.intersection(*sets)), "; вместе:", len(frozenset.union(*sets)), "; число наборов:", len(sets))
sets42 = []
for part in ("dev", "add"):
    dd = json.load(open(RG / f"UPR8/UPR8.XG1.I120_{part}_s42.json"))
    for m in dd["models"]:
        sets42.append(frozenset(allc[i] for i in m["cols"]))
print("I120, только зерно 42: общих", len(frozenset.intersection(*sets42)), "вместе", len(frozenset.union(*sets42)))
print("XL6 features:", json.load(open(RG / "LEST/XG5/LEST.XG5.XL6_dev_s42.json"))["features"])
