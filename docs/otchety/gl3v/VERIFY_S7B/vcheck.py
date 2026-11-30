"""VERIFY_S7B (G3, G8, G10): числовая сверка моих решений (42) и М17 с decisions*.json авторов (полная точность). Запуск: python3 -W ignore vcheck.py -> chk_s7b.csv"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
D = ROOT / "docs/otchety/gl3v"
dec = pd.read_csv(HERE / "dec_s7b.csv").set_index("объект")
rows = []


def add(obj, key, who, a, mine_row):
    r = dec.loc[mine_row]
    rows.append({"объект": obj, "сравнение": who, "потеря_авт": a["loss_pct"], "потеря_моя": r["потеря_%"], "Δпотери": abs(a["loss_pct"] - r["потеря_%"]),
                 "верх_авт": a["upper90_pct"], "верх_моя_поток_авт": r["верх_replica_%"], "Δверх": abs(a["upper90_pct"] - r["верх_replica_%"]),
                 "М17_кандидат_авт": a["m17_simple"], "М17_кандидат_моя": r["М17_dev_кандидат"], "ΔМ17": abs(a["m17_simple"] - r["М17_dev_кандидат"]),
                 "М17_база_авт": a["m17_exact"], "М17_база_моя": r["М17_dev_база"], "ΔМ17_база": abs(a["m17_exact"] - r["М17_dev_база"]),
                 "(а)(б)_авт": bool(a["cond_a"] and a["cond_b"]), "(а)(б)_моя": bool(r["(а)"] and r["(б)_replica"])})


def pick(f, i):
    return next(x for x in json.loads((D / f).read_text())["decisions"] if x["id"] == i)


x = pick("T2/S5/decisions_h1.json", "S1")
add("XGB h1 S1", "ni", "против базы G120", x["ni"], "XGB h1 S1 (T2S5.S1) против базы решений G120")
add("XGB h1 S1", "vs_rec", "против рекомендованной T2S3.S1", x["vs_rec"], "XGB h1 S1 против действующей рекомендованной T2S3.S1 (зерно 42)")
x = pick("T2/S5/decisions_h5.json", "K2")
add("XGB h5 K2", "ni", "против базы D1", x["ni"], "XGB h5 K2 (T2S5.K2) против базы решений D1")
x = pick("T2/S5/decisions_h5.json", "S1")
add("XGB h5 S1 (не принята)", "ni", "против базы D1", x["ni"], "XGB h5 S1 (одно зерно 42 на K2; по карточке не принята)")
x = pick("T3/S4/decisions.json", "S1")
add("LightGBM h5 S1", "ni", "против базы R2", x["ni"], "LightGBM h5 S1 (T3S4.h5.S1) против базы решений R2")
add("LightGBM h5 S1", "vs_rec", "против рекомендованной T3S3.h5.S1", x["vs_rec"], "LightGBM h5 S1 против действующей рекомендованной T3S3.h5.S1 (зерно 42)")
x = pick("T3/S4/decisions.json", "K2")
add("LightGBM h5 K2", "ni", "против базы R2", x["ni"], "LightGBM h5 K2 (T3S4.h5.K2, 3 зерна, та же конфигурация)")
T = pd.DataFrame(rows)
# HAR-J h5/h1 — из vs2_res.json
J = json.loads((HERE / "vs2_res.json").read_text())
A = json.loads((D / "T1/S7/decision.json").read_text())
auth = {(h, s["cand"]): s for h in (1, 5) for s in A[f"h{h}"]["steps"]}
auth[(5, "HARRV")] = A["h5"]["controls"][0]
auth[(1, "HARRV")] = A["h1"]["controls"][0]
hj = []
for r in J["decisions"]:
    a = auth[(r["h"], r["cand"])]
    for tag, ak in (("exact", ("loss_pct", "upper90_pct")), ("rec", ("r_loss_pct", "r_upper90_pct"))):
        m = r[tag]
        hj.append({"объект": f"HAR-J h{r['h']} {r['cand']}", "сравнение": "против точной (FINAL+КЛ1)" if tag == "exact" else "против прежней рекомендованной", "потеря_авт": a[ak[0]], "потеря_моя": m["loss"], "Δпотери": abs(a[ak[0]] - m["loss"]),
                   "верх_авт": a[ak[1]], "верх_моя_поток_авт": m["p90_stream"], "Δверх": abs(a[ak[1]] - m["p90_stream"])})
H = pd.DataFrame(hj)
T.to_csv(HERE / "chk_s7b.csv", index=False)
H.to_csv(HERE / "chk_harj_s7b.csv", index=False)
pd.set_option("display.width", 250)
print(T[["объект", "сравнение", "Δпотери", "Δверх", "ΔМ17", "ΔМ17_база", "(а)(б)_авт", "(а)(б)_моя"]].to_string())
print("max по бустингам: Δпотери %.2e Δверх %.2e ΔМ17 %.2e ΔМ17_база %.2e" % (T["Δпотери"].max(), T["Δверх"].max(), T["ΔМ17"].max(), T["ΔМ17_база"].max()))
print(H[["объект", "сравнение", "Δпотери", "Δверх"]].to_string())
print("max по HAR-J: Δпотери %.2e Δверх %.2e" % (H["Δпотери"].max(), H["Δверх"].max()))
