"""Р5-VER6: таблицы 3.2, 3.3, 3.8, 3.9 против пересчёта из рядов (w2_result.pkl)."""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

import w1_core as C

H = Path(__file__).parent
res, s19 = pickle.load(open(H / "w2_result.pkl", "rb"))
num = C.num
CNT = {}


def chk(tab, key, pub, mine, tol, bad):
    CNT[tab] = CNT.get(tab, [0, 0])
    CNT[tab][0] += 1
    if not (abs(pub - mine) <= tol):
        CNT[tab][1] += 1
        bad.append((tab, key, pub, mine))
        print("РАСХ", tab, key, "таблица", pub, "моё", mine)


def hof(c):
    return int(re.search(r"=\s*(\d+)", c).group(1))


bad = []
# ---------------- 3.2: HAR-J по годам
t = pd.read_csv(C.TAB / "TAB_ITOG_3.2.csv")
for _, r in t.iterrows():
    h = hof(r["столбец"])
    o = res[("HAR-J", h)]
    sid = re.search(r"HAR-J ([\w.\-]+) \((KL\d)\)", r["источник"])
    v = C.rec(h, "HAR-J")
    CNT.setdefault("3.2 подпись версии", [0, 0])
    CNT["3.2 подпись версии"][0] += 1
    if not sid or sid.group(1) != v["series_id"] or sid.group(2) != v["kl"]:
        CNT["3.2 подпись версии"][1] += 1
        bad.append(("3.2 подпись", h, r["источник"], v["series_id"]))
        print("РАСХ подпись версии", r["строка"], h, r["источник"], v["series_id"], v["kl"])
    row = str(r["строка"])
    if row.startswith("Среднее"):
        chk("3.2", ("Среднее D1", h), num(r["итоговый"]), o["d1"], 6e-7, bad)
        chk("3.2", ("Среднее М17 свои", h), num(r["исправленный"]), o["own_m17"], 6e-7, bad)
        chk("3.2", ("Среднее n", h), float(r["n"]), o["n"], 0, bad)
        continue
    if not row.isdigit():
        continue   # 2026*: окно М17 full кончается 2025 — не пересчитывается (цель 2026 запрещена)
    y = int(row)
    if not pd.isna(r["итоговый"]):
        chk("3.2", (y, h, "итог"), num(r["итоговый"]), o["yr_m17"][y], 6e-7, bad)
        chk("3.2", (y, h, "вклад"), num(re.search(r"([\d,]+)$", r["объяснение"]).group(1)), round(o["yr_m17"][y] / 9, 4), 6e-5, bad)
    if not pd.isna(r["исправленный"]):
        chk("3.2", (y, h, "испр"), num(r["исправленный"]), o["own_yr_m17"][y], 6e-7, bad)
    chk("3.2", (y, h, "n"), float(r["n"]), o["yr_n"][y], 0, bad)
    if y == 2017:   # на общих ключах в 2017 меньше 17 бумаг: годовая М17 по общим ключам не определена
        CNT.setdefault("3.2 2017 бумаг на общих ключах", [0, 0])
        CNT["3.2 2017 бумаг на общих ключах"][0] += 1
        if o["n_tickers_year"][2017] >= 17:
            CNT["3.2 2017 бумаг на общих ключах"][1] += 1
            bad.append(("3.2", "2017 бумаг", o["n_tickers_year"][2017]))
        print(f"  3.2 h{h} 2017: бумаг на общих ключах {o['n_tickers_year'][2017]} (<17 — М17 года на общих ключах не определена, в таблице итог пуст)")

# ---------------- 3.3: тест 2019
t = pd.read_csv(C.TAB / "TAB_ITOG_3.3.csv")
for _, r in t.iterrows():
    s, c = r["строка"], r["столбец"]
    h = hof(c)
    if "преимущество" in c:
        a, b = (num(t[(t.строка == m) & (t.столбец == f"H = {h}")]["итоговый"].iloc[0]) for m in ("HAR-J", s))
        chk("3.3", ("Δ% из округлённых ячеек", s, h), num(r["итоговый"]), 100 * (a - b) / a, 2e-6, bad)
        chk("3.3", ("Δ% из моих рядов (шум округления 4 зн.)", s, h), num(r["итоговый"]), 100 * (s19[("HAR-J", h)][0] - s19[(s, h)][0]) / s19[("HAR-J", h)][0], 0.03, bad)
        continue
    chk("3.3", (s, h, "итог"), num(r["итоговый"]), s19[(s, h)][0], 6e-5, bad)
    chk("3.3", (s, h, "испр"), num(r["исправленный"]), s19[(s + "-exact", h)][0], 6e-5, bad)
    chk("3.3", (s, h, "n"), float(r["n"]), s19[(s, h)][1], 0, bad)
    chk("3.3", (s, h, "бумаг"), 17, s19[(s, h)][2], 0, bad)

# ---------------- 3.8
t = pd.read_csv(C.TAB / "TAB_ITOG_3.8.csv")
MAP = {"Гибридная": "Гибрид"}
for _, r in t.iterrows():
    s = r["строка"]
    if s.startswith("QLIKE"):
        key, mod = "m17", s[6:]
    elif s.startswith("RMSE"):
        key, mod = "rmse", s.split(") ", 1)[1]
    else:
        key, mod = "mae", s.split(") ", 1)[1]
    mod = MAP.get(mod, mod)
    h = hof(r["столбец"])
    chk("3.8", (s, h), num(r["итоговый"]), res[(mod, h)][key], 2e-6, bad)
    chk("3.8", (s, h, "n"), float(r["n"]), res[(mod, h)]["n"], 0, bad)

# ---------------- 3.9
t = pd.read_csv(C.TAB / "TAB_ITOG_3.9.csv")
for _, r in t.iterrows():
    h = hof(r["строка"])
    chk("3.9", h, num(r["итоговый"]), res[("HAR-J", h)]["m17"], 6e-7, bad)
    chk("3.9", (h, "n"), float(r["n"]), res[("HAR-J", h)]["n"], 0, bad)

print()
for k, (n, b) in CNT.items():
    print(f"{k}: проверено {n}, расхождений {b}")
print("всего расхождений:", len(bad))
