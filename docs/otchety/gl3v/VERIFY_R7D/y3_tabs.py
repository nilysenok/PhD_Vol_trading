"""Р5-VER7: изменённые таблицы (3.5 md, 3.6 csv/md, 3.7 md, 3.8 csv/md, 3.8_63, B8_TICKERS) и FIG_ITOG_3.8.csv против пересчёта из рядов (y2_result.pkl).
Гибрид h5 — мой ряд C7 ANC (y1_c7anc.py). Запуск: python3 -W ignore y3_tabs.py [--mutant N]
Мутанты (подложены в памяти): 1 — 3.6 гибрид h5 прежний (резерв HAR-C 0.6106 → итоговый 0.6193 заменён на 0.6136 = резерв на общих ключах);
2 — 3.8_63 гибрид h5 RMSE подменён; 3 — B8 гибрид h5 SBER +0.01; 4 — FIG 3.8 гибрид 2021 +0.01; 5 — 3.8.md гибрид h5 MAE прежний."""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
sys.path.insert(0, str(H.parent / "VERIFY_R6B"))
import w1_core as C  # noqa: E402
import x1_build as XB  # noqa: E402  (hyb19, slice19 — мои функции R6B)

out, s19y, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
CNT, BAD = {}, []
T4, TM = 5.1e-5, 6e-7


def chk(tab, key, pub, mine, tol):
    c = CNT.setdefault(tab, [0, 0])
    c[0] += 1
    if not (abs(pub - mine) <= tol):
        c[1] += 1
        BAD.append((tab, key))
        print("РАСХ", tab, key, "в файле", pub, "мой", mine)


def eq(tab, key, a, b):
    c = CNT.setdefault(tab, [0, 0])
    c[0] += 1
    if a != b:
        c[1] += 1
        BAD.append((tab, key))
        print("РАСХ", tab, key, "в файле", repr(a), "мой", repr(b))


def md(path):
    L = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.startswith("|")]
    hd = [c.strip() for c in L[0].strip().strip("|").split("|")]
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in L[2:]]
    return hd, rows


def hof(c):
    return int(re.search(r"=\s*(\d+)", c).group(1))


def dec(s):
    """число из md и число знаков после запятой"""
    s = s.replace(",", ".").replace("−", "-")
    return float(s), (len(s.split(".")[1]) if "." in s else 0)


def mdnum(tab, key, cell, mine):
    v, d = dec(cell)
    chk(tab, key, v, round(mine, d), 1e-9 + 0.5 * 10 ** -d * 1e-6)


MAP = {"Гибридная": "Гибрид"}
ex = {}
for h in (1, 5, 22):
    for m in ("HAR-J", "XGBoost", "LightGBM"):
        ex[(m, h)] = C.m17(C.loss_frame(*C.load_ver(C.exact(h, m))))
TG = {"HAR-J": {1: .48, 5: .74, 22: .9}, "XGBoost": {1: .39, 5: .93, 22: 1.1}, "LightGBM": {1: .37, 5: .8, 22: .85}}

# ---------------- 3.6 csv
t = pd.read_csv(C.TAB / "TAB_ITOG_3.6.csv")
if MUT == 1:
    t.loc[(t["строка"] == "Гибрид") & (t["столбец"] == "H = 5"), "итоговый"] = 0.6136
for _, r in t.iterrows():
    s, h = r["строка"], hof(r["столбец"])
    o = out[(s, h)]
    chk("3.6 csv итог (М17 full, общие ключи)", (s, h), C.num(r["итоговый"]), o["m17"], TM)
    chk("3.6 csv n", (s, h), float(r["n"]), float(o["n"]), 0)
    if not pd.isna(r["исправленный"]):
        chk("3.6 csv исправленный (точная, свои ключи)", (s, h), C.num(r["исправленный"]), ex[(s, h)], T4 * 1.01)
    g = re.search(r"цель (не )?достигнута \(([+-][\d,]+) %; цель ([\d,]+)\)", str(r["объяснение"]))
    if g:
        tgt = C.num(g.group(3))
        eq("3.6 csv цель: знак", (s, h), g.group(1) is None, o["m17"] <= tgt)
        eq("3.6 csv цель: Δ %", (s, h), g.group(2), f"{100 * (o['m17'] / tgt - 1):+.1f}".replace(".", ","))
    if s == "Гибрид":
        want = {1: "D1 (цикл 2) на ключах FIX_h1", 5: "C7 ANC", 22: "резерв = LightGBM T3c3.F3 (KL0)"}[h]
        eq("3.6 csv подпись гибрида", h, want in str(r["объяснение"]), True)
        if h == 5:
            eq("3.6 csv h5: «резерв» только как справочно", h, ("резерв HAR-C — справочно" in r["объяснение"]) and ("достижен" not in r["объяснение"].replace("не достижение", "")), True)
# ---------------- 3.6 md == csv по моим числам
hd, rows = md(C.TAB / "TAB_ITOG_3.6.md")
for r in rows:
    s, h = r[0], hof(r[1])
    mdnum("3.6 md итог", (s, h), r[hd.index("итоговый")], out[(s, h)]["m17"])
    eq("3.6 md n", (s, h), int(r[hd.index("n")]), out[(s, h)]["n"])
    if r[hd.index("исправленный")]:
        mdnum("3.6 md исправленный", (s, h), r[hd.index("исправленный")], ex[(s, h)])

# ---------------- 3.8 csv / md / 63 / B8
for fn, pre in (("TAB_ITOG_3.8.csv", "3.8 csv"),):
    t = pd.read_csv(C.TAB / fn)
    for _, r in t.iterrows():
        s = r["строка"]
        key, mod = ("m17", s[6:]) if s.startswith("QLIKE") else (("rmse", s.split(") ", 1)[1]) if s.startswith("RMSE") else ("mae", s.split(") ", 1)[1]))
        mod, h = MAP.get(mod, mod), hof(r["столбец"])
        v = C.num(r["итоговый"])
        if MUT == 5 and mod == "Гибрид" and h == 5 and key == "mae":
            v = 4.5047
        chk(pre, (s, h), v, out[(mod, h)][key], 2e-6)
        chk(pre + " n", (s, h), float(r["n"]), out[(mod, h)]["n"], 0)
hd, rows = md(C.TAB / "TAB_ITOG_3.8.md")
for r in rows:
    s = r[0]
    if not s.startswith(("QLIKE", "RMSE", "MAE")):
        print("  (md 3.8: строка вне схемы, пропущена):", r[:3])
        continue
    key, mod = ("m17", s[6:]) if s.startswith("QLIKE") else (("rmse", s.split(") ", 1)[1]) if s.startswith("RMSE") else ("mae", s.split(") ", 1)[1]))
    mod, h = MAP.get(mod, mod), hof(r[1])
    mdnum("3.8 md итог", (s, h), r[hd.index("итоговый")], out[(mod, h)][key])
t = pd.read_csv(C.TAB / "TAB_ITOG_3.8_63.csv")
KEY = {"QLIKE (М17)": "m17", "RMSE ×10⁴": "rmse", "MAE ×10⁴": "mae"}
for _, r in t.iterrows():
    m, h = r["модель"], int(r["h"])
    v = float(r["значение"])
    if MUT == 2 and m == "Гибрид" and h == 5 and r["метрика"].startswith("RMSE"):
        v += 0.5
    chk("3.8_63 значение", (m, h, r["метрика"]), v, out[(m, h)][KEY[r["метрика"]]], 2e-6)
    chk("3.8_63 n_ключей", (m, h), float(r["n_ключей"]), out[(m, h)]["n"], 0)
    if m in ("HAR-J", "XGBoost", "LightGBM"):
        vv = C.rec(h, m)
        eq("3.8_63 версия (ряд, КЛ)", (m, h), (r["ряд"], r["кл"]), (vv["series_id"], vv["kl"]))
    if m == "Гибрид" and h == 5:
        eq("3.8_63 h5 ряд", h, (r["ряд"], "C7 ANC" in r["версия"], "резерв" in r["версия"]), ("T4C7H5.ANC", True, False))
    if m == "Гибрид" and h == 22:
        eq("3.8_63 h22 резерв", h, ("резерв" in r["версия"], r["ряд"]), (True, C.rec(22, "LightGBM")["series_id"]))
eq("3.8_63 число строк", 0, len(t), 63)
t = pd.read_csv(C.TAB / "TAB_ITOG_B8_TICKERS.csv")
for _, r in t.iterrows():
    v = float(r["QLIKE"])
    if MUT == 3 and r["модель"] == "Гибрид" and r["h"] == 5 and r["бумага"] == "SBER":
        v += 0.01
    chk("B8 по бумагам", (r["модель"], r["h"], r["бумага"]), v, out[(r["модель"], int(r["h"]))]["tick"][r["бумага"]], 2e-6)
eq("B8 число строк", 0, len(t), 7 * 3 * 17)

# ---------------- FIG 3.8 csv
d = pd.read_csv(C.FIG / "FIG_ITOG_3.8.csv")
if MUT == 4:
    d.loc[(d["ряд"] == "Гибрид") & (d.x == 2021), "итоговая"] += 0.01
for _, r in d.iterrows():
    m, y = r["ряд"], int(r["x"])
    o = out[(m, 5)]
    chk("рис. 3.8 итоговая (год)", (m, y), float(r["итоговая"]), o["own_yr_m17"][y] if y == 2017 else o["yr_m17"][y], TM)
    chk("рис. 3.8 полная М17", (m, y), float(r["полная_М17_табл_3.6"]), o["m17"], TM)
    eq("рис. 3.8 статус", (m, y), (y == 2017), str(r["статус"]).startswith("свои ключи"))
for m in ("HAR-J", "XGBoost", "LightGBM"):
    vv = C.rec(5, m)
    eq("рис. 3.8 версия", m, d[d["ряд"] == m]["версия"].iloc[0].startswith(f"{vv['series_id']} ({vv['kl']})"), True)
eq("рис. 3.8 подпись гибрида", 0, d[d["ряд"] == "Гибрид"]["версия"].iloc[0].startswith("C7 ANC"), True)
eq("рис. 3.8 число точек", 0, len(d), 36)
tb6 = pd.read_csv(C.TAB / "TAB_ITOG_3.6.csv")
for _, r in d.iterrows():   # связь с таблицей 3.6 (полная М17 = итог 3.6)
    v = tb6[(tb6.строка == r["ряд"]) & (tb6.столбец == "H = 5")]["итоговый"].iloc[0]
    chk("рис. 3.8 = таблица 3.6", (r["ряд"], r["x"]), float(r["полная_М17_табл_3.6"]), float(v), 1e-9)

# ---------------- 3.5: csv не менялся, md — одна фраза; значения csv/md против среза 2019 (R6B-пересчёт)
h19 = {}
for h in (1, 5, 22):
    b, fs = XB.hyb19(h)
    h19[h] = XB.slice19(b, fs)[0]
s19 = {}
for h in (1, 5, 22):
    for m in ("HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"):
        b, fs = XB.get(m, h)
        s19[(m, h)] = XB.slice19(b, fs)[0]
    s19[("Гибрид", h)] = h19[h]
t5 = pd.read_csv(C.TAB / "TAB_ITOG_3.5.csv")
for _, r in t5.iterrows():
    if r["строка"] == "первое место":
        continue
    h = hof(r["столбец"])
    chk("3.5 csv итог (срез 2019)", (r["строка"], h), C.num(r["итоговый"]), s19[(r["строка"], h)], T4)
hd, rows = md(C.TAB / "TAB_ITOG_3.5.md")
for r in rows:
    if r[0] == "первое место":
        continue
    mdnum("3.5 md итог (срез 2019)", (r[0], r[1]), r[hd.index("итоговый")], s19[(r[0], hof(r[1]))])
txt = (C.TAB / "TAB_ITOG_3.5.md").read_text(encoding="utf-8")
eq("3.5 md фраза о h5: C7 ANC на тесте 2019 не считался, строка h5 — резерв", 0, ("на тесте 2019 он не считался: строка h5 — резерв HAR-C, справочно" in txt), True)
eq("3.5 md гибрид h5 = резерв HAR-C (2019 срез резерва)", 0, abs(h19[5] - XB.slice19(*C.load_ver(C.rec(5, "HAR-C")))[0]) < 1e-12, True)

# ---------------- 3.8.md: три таблицы «модель × h» (QLIKE, RMSE, MAE) с подписями рядов и блок чувствительности (39488 ключей)
L8 = (C.TAB / "TAB_ITOG_3.8.md").read_text(encoding="utf-8").splitlines()
blocks, cur = {}, None
for ln in L8:
    g = re.match(r"\*\*(QLIKE \(М17\)|RMSE ×10⁴|MAE ×10⁴)\*\*", ln)
    if g:
        cur = g.group(1)
        continue
    if cur and ln.startswith("| ") and not ln.startswith("| модель") and not ln.startswith("|---"):
        blocks.setdefault(cur, []).append([c.strip() for c in ln.strip().strip("|").split("|")])
KEY2 = {"QLIKE (М17)": "m17", "RMSE ×10⁴": "rmse", "MAE ×10⁴": "mae"}
for nm, rws in blocks.items():
    for r in rws:
        m = r[0]
        for j, h in enumerate((1, 5, 22)):
            mdnum("3.8 md таблицы 63 значения", (nm, m, h), r[2 + 2 * j], out[(m, h)][KEY2[nm]])
            lab = r[1 + 2 * j]
            if m in ("HAR-J", "XGBoost", "LightGBM"):
                vv = C.rec(h, m)
                eq("3.8 md подпись ряда (63)", (nm, m, h), lab, f"{vv['series_id']} ({vv['kl']}), рекомендованная")
            if m == "Гибрид":
                want = {1: "D1 (цикл 2) на ключах FIX_h1", 5: "C7 ANC (ядро HAR-C+якорь ML), на dev (109)", 22: "резерв = LightGBM T3c3.F3 (KL0), (47)"}[h]
                eq("3.8 md подпись гибрида (63)", (nm, h), lab, want)
eq("3.8 md число значений в трёх таблицах", 0, sum(len(v) for v in blocks.values()) * 3, 63)
for ln in L8:
    g = re.match(r"- h=(\d+), ключей (\d+): (.*)", ln)
    if not g:
        continue
    h = int(g.group(1))
    eq("3.8 md чувствительность: число ключей", h, int(g.group(2)), len(frames[h]["HAR-J"]))
    for part in g.group(3).split("; "):
        m, rm, ma = re.match(r"([\w\-]+): RMSE ([\d,]+), MAE ([\d,]+)", part).groups()
        f = frames[h][m]
        mdnum("3.8 md чувствительность RMSE", (m, h), rm, 1e4 * float(np.sqrt(f.se.mean())))
        mdnum("3.8 md чувствительность MAE", (m, h), ma, 1e4 * float(f.ae.mean()))

print()
for k, (a, b) in CNT.items():
    print(f"{k:60s} проверено {a:4d} расхождений {b}")
print("ВСЕГО", sum(a for a, b in CNT.values()), "расхождений", sum(b for a, b in CNT.values()))
