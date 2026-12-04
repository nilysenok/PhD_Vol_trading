"""G1/G2: таблица «автор — проверяющий — Δ» по DEV_STUPENI.csv, DEV_KONTROLI.csv и DEV_SOBYTIYA.csv автора против repro_stupeni.csv / repro_kontroli.csv."""
import re

import pandas as pd

H = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/"
A = pd.read_csv(H + "rezultat/H22K/DEV_STUPENI.csv").set_index("id")
M = pd.read_csv(H + "proverka/H22K/repro_stupeni.csv").set_index("id")
K = pd.read_csv(H + "rezultat/H22K/DEV_KONTROLI.csv")
Mk = pd.read_csv(H + "proverka/H22K/repro_kontroli.csv")
rows = []
for aid, mid in (("H22-16.S4K1", "S4"), ("H22-18.ENSK1", "ENS")):
    a, m = A.loc[aid], M.loc[mid]
    seeds_a = [float(x) for x in re.findall(r"[+-]\d+\.\d+", a["зёрна_%"])]
    seeds_m = [float(x) for x in re.findall(r"[+-]\d+\.\d+", m["seeds"])]
    for nm, va, vm, tol in (("М17 база", a["M17_база"], m["m17_base"], 5e-7), ("М17 с K1", a["M17_dev"], m["m17"], 5e-7), ("эффект, п.п.", a["эффект_%"], m["eff"], 5e-6),
                            ("лет лучше", a["лет_лучше"], m["years"], 0), ("худший год, п.п.", a["худший_год_%"], m["worst"], 5e-6), ("бумаг лучше", a["бумаг_лучше"], m["tick"], 0),
                            ("p DM", a["p_DM"], m["p"], 5e-7), ("без 2020-02…04, п.п.", a["эффект_без_t+_2020-02…04_%"], m["eff_no2020"], 5e-6),
                            ("строк гэпа", 111, m["rows_gap"], 0)):
        rows.append(dict(ступень=aid, показатель=nm, автор=va, проверяющий=vm, delta=float(vm) - float(va), допуск=tol, ok=abs(float(vm) - float(va)) <= tol))
    for i, (x, y) in enumerate(zip(seeds_a, seeds_m)):
        rows.append(dict(ступень=aid, показатель=f"зерно {i}", автор=x, проверяющий=y, delta=y - x, допуск=5e-3, ok=abs(y - x) <= 5e-3))
    rows.append(dict(ступень=aid, показатель="max |Δ ln F|", автор=0.0, проверяющий=m["max_dlnF_vs_author"], delta=m["max_dlnF_vs_author"], допуск=1e-9, ok=m["max_dlnF_vs_author"] <= 1e-9))
    rows.append(dict(ступень=aid, показатель="max |Δ g2|", автор=0.0, проверяющий=m["max_dg2"], delta=m["max_dg2"], допуск=1e-12, ok=m["max_dg2"] <= 1e-12))
T = pd.DataFrame(rows)
print(T.to_string())
print("все в допуске:", bool(T["ok"].all()), "строк", len(T))
T.to_csv(H + "proverka/H22K/compare_table.csv", index=False)
print("--- контроли")
for _, r in Mk.iterrows():
    tag = ("H22-16: " if r["base"] == "S4" else "H22-18: ")
    pat = {"gap-1": "дата гэпа -1", "gap+1": "дата гэпа +1", "gap+10": "дата гэпа +10", "perm19": "19 перестановок", "ann+5": "объявление на 5", "ann+10": "объявление на 10", "ann+22": "объявление на 22"}[r["ctrl"]]
    a = K[K["контроль"].str.startswith(tag + pat)].iloc[0]
    print(f"{r['base']:3s} {r['ctrl']:7s} автор {a['эффект_%']:+.4f} (строк {a['строк_с_поправкой']:.0f})  проверяющий {r['eff']:+.4f} (строк {r['rows']:.0f})  Δ {r['eff'] - a['эффект_%']:+.4f}")
