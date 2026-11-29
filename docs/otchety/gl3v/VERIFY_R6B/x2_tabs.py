"""Р5-VER6B: таблицы 3.1, 3.4, 3.5, 3.6 и CSV рисунков 3.1, 3.2, 3.4, 3.5, 3.6 против пересчёта (x1_result.pkl).
Допуск для четырёх знаков — 5.1e-5 (округление печати), для шести знаков — 6e-7. Запуск: python3 -W ignore x2_tabs.py [--mutant N]
Мутанты (подложенные ошибки в таблицах, в памяти): 1 — HAR-J h1 итог 3.5 +0.0005; 2 — XGBoost h5 итог 3.4 вернуть прежнее 0.4194;
3 — 3.6 XGBoost h22 итог 1.0561 -> 1.0823 (прежнее); 4 — Δ к XGBoost LSTM h5 прежнее «-11,3»; 5 — FIG 3.5 Бустинг h5 прежнее 0.40775; 6 — 3.1 GJR − HAR-J h5 абс. прежнее 0.3575."""
import pickle
import re
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

s19, full = pickle.load(open(H / "x1_result.pkl", "rb"))
MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
num = C.num
CNT = {}
BAD = []
T4, TM = 5.1e-5, 6e-7


def chk(tab, key, pub, mine, tol):
    c = CNT.setdefault(tab, [0, 0])
    c[0] += 1
    if not (abs(pub - mine) <= tol):
        c[1] += 1
        BAD.append((tab, key))
        print("РАСХ", tab, key, "таблица", pub, "мой", mine)


def eq(tab, key, a, b):
    c = CNT.setdefault(tab, [0, 0])
    c[0] += 1
    if a != b:
        c[1] += 1
        BAD.append((tab, key))
        print("РАСХ", tab, key, "таблица", repr(a), "мой", repr(b))


def hof(c):
    return int(re.search(r"=\s*(\d+)", c).group(1))


def V(m, h):
    return s19[(m, h)][0]


def csvr(name):
    return pd.read_csv(name if isinstance(name, Path) else C.TAB / name)


def fmt1(x):
    return f"{x:+.1f}".replace(".", ",")


def mutate(t, tabid):
    if MUT == 1 and tabid == "3.5":
        t.loc[(t["строка"] == "HAR-J") & (t["столбец"] == "H = 1"), "итоговый"] = "0.2902"
    if MUT == 2 and tabid == "3.4":
        t.loc[(t["строка"] == "XGBoost") & (t["столбец"].str.startswith("H = 5")), "итоговый"] = 0.4194
    if MUT == 3 and tabid == "3.6":
        t.loc[(t["строка"] == "XGBoost") & (t["столбец"] == "H = 22"), "итоговый"] = 1.082308
    if MUT == 4 and tabid == "3.4":
        t.loc[(t["строка"] == "LSTM") & (t["столбец"].str.startswith("H = 5: Δ")), "итоговый"] = "-11,3 / -9,7"
    if MUT == 6 and tabid == "3.1":
        t.loc[(t["столбец"].str.startswith("GJR − HAR-J")) & (t["строка"] == "H=5"), "итоговый"] = 0.3575
    return t


# ---------------- 3.1
t = mutate(csvr("TAB_ITOG_3.1.csv"), "3.1")
for _, r in t.iterrows():
    h, c = hof(r["строка"]), r["столбец"]
    if c in ("HAR-J", "GJR-GARCH"):
        chk("3.1 итог", (c, h), num(r["итоговый"]), V(c, h), T4)
        chk("3.1 испр", (c, h), num(r["исправленный"]), V(c + "-exact", h) if c == "HAR-J" else V(c, h), T4)
    elif c.startswith("GJR − HAR-J"):
        # посчитано из округлённых до 4 знаков ячеек таблицы
        a, b = round(V("GJR-GARCH", h), 4), round(V("HAR-J", h), 4)
        chk("3.1 абс", h, num(r["итоговый"]), a - b, 1e-9)
        chk("3.1 абс (из неокруглённых)", h, num(r["итоговый"]), V("GJR-GARCH", h) - V("HAR-J", h), 1.1e-4)
    else:
        a, b = round(V("GJR-GARCH", h), 4), round(V("HAR-J", h), 4)
        chk("3.1 %", h, num(r["итоговый"]), 100 * (a / b - 1), 1e-5)
        chk("3.1 % (из неокруглённых)", h, num(r["итоговый"]), 100 * (V("GJR-GARCH", h) / V("HAR-J", h) - 1), 0.03)
        if h == 1:
            pass

# ---------------- 3.4
t = mutate(csvr("TAB_ITOG_3.4.csv"), "3.4")
for _, r in t.iterrows():
    s, c = r["строка"], r["столбец"]
    if "Δ к XGBoost" in c:
        h = hof(c)
        ab = str(r["итоговый"]).split(" / ")
        for lab, ref, pub in (("к XGBoost", "XGBoost", ab[0]), ("к HAR-J", "HAR-J", ab[1])):
            r4 = 100 * (round(V(s, h), 4) / round(V(ref, h), 4) - 1)
            eq("3.4 Δ (строка из округлённых)", (s, h, lab), pub, fmt1(r4))
            chk("3.4 Δ (из неокруглённых)", (s, h, lab), num(pub), 100 * (V(s, h) / V(ref, h) - 1), 0.0501)
    else:
        h = hof(c)
        chk("3.4 итог", (s, h), num(r["итоговый"]), V(s, h), T4)
        if not pd.isna(r["исправленный"]):
            chk("3.4 испр", (s, h), num(r["исправленный"]), V(s + "-exact", h) if s + "-exact" in {k[0] for k in s19} else V(s, h), T4)
# вывод «бустинги лучше сетей»: сохраняется / НЕ сохраняется — по Δ каждой сети к XGBoost (больше 0 = сеть хуже)
txt = {(r["строка"], hof(r["столбец"])): str(r["объяснение"]) for _, r in t.iterrows() if "Δ к XGBoost" in r["столбец"]}
for (s, h), x in txt.items():
    boost_better = V(s, h) > min(V("XGBoost", h), V("LightGBM", h))
    claim = "НЕ сохраняется" not in x
    eq("3.4 вывод «бустинги лучше сетей»", (s, h), claim, boost_better)

# ---------------- 3.5
t = mutate(csvr("TAB_ITOG_3.5.csv"), "3.5")
models6 = ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"]
for _, r in t.iterrows():
    s = r["строка"]
    if s == "первое место":
        h = hof(r["столбец"])
        cand = {m: V(m, h) for m in models6 + (["Гибрид"] if h == 1 else [])}
        eq("3.5 первое место", h, r["итоговый"], min(cand, key=cand.get))
        continue
    h = hof(r["столбец"])
    chk("3.5 итог", (s, h), num(r["итоговый"]), V(s, h), T4)
    if not pd.isna(r["исправленный"]):
        ex = s + "-exact" if (s + "-exact", h) in s19 else s
        chk("3.5 испр", (s, h), num(r["исправленный"]), V(ex, h), T4)

# ---------------- 3.6
t = mutate(csvr("TAB_ITOG_3.6.csv"), "3.6")
for _, r in t.iterrows():
    s, h = r["строка"], hof(r["столбец"])
    o = full[(s, h)]
    chk("3.6 итог (М17 full, общие ключи)", (s, h), num(r["итоговый"]), o["m17"], TM)
    chk("3.6 n", (s, h), float(r["n"]), float(o["n"]), 0)
    if not pd.isna(r["исправленный"]) and (s + "-exact", h) in full:
        e = full[(s + "-exact", h)]
        chk("3.6 испр (точная, свои ключи)", (s, h), num(r["исправленный"]), e["m17"], T4 * 1.01)
    g = re.search(r"цель (не )?достигнута \(([+-][\d,]+) %; цель ([\d,]+)\)", str(r["объяснение"]))
    if g:
        tgt = num(g.group(3))
        d = 100 * (o["m17"] / tgt - 1)
        eq("3.6 цель: знак и достигнута", (s, h), (g.group(1) is None), o["m17"] <= tgt)
        eq("3.6 цель: Δ %", (s, h), g.group(2), f"{d:+.1f}".replace(".", ","))
# гибрид: подпись
for _, r in t[t["строка"] == "Гибрид"].iterrows():
    h = hof(r["столбец"])
    want = {1: "D1 (цикл 2) на ключах FIX_h1", 5: "резерв = HAR-C T1-C3B-HARC-F (KL1)", 22: "резерв = LightGBM T3c3.F3 (KL0)"}[h]
    eq("3.6 подпись гибрида", h, want in str(r["объяснение"]), True)

# ---------------- рисунки (CSV)
def figchk(n, fn):
    d = pd.read_csv(C.FIG / f"FIG_ITOG_3.{n}.csv")
    if MUT == 5 and n == 5:
        d.loc[(d["ряд"] == "Бустинг") & (d.x == 5), "итоговая"] = 0.40775
    for _, rr in d.iterrows():
        chk(f"рис. 3.{n}", (rr["ряд"], rr["x"]), float(rr["итоговая"]), fn(rr["ряд"], int(rr["x"])), T4)


single = lambda m, h: V(m, h)  # noqa: E731
for n in (1, 2, 4, 6):
    figchk(n, single)
CL = {"Гибридная": ["Гибрид"], "Бустинг": ["XGBoost", "LightGBM"], "RNN": ["LSTM", "GRU"], "Классическая": ["HAR-J", "GJR-GARCH"]}
figchk(5, lambda m, h: sum(V(x, h) for x in CL[m]) / len(CL[m]))
# среднее по классу из округлённых итоговых ячеек таблицы 3.5 (как на рисунке) — точное совпадение
t5 = csvr("TAB_ITOG_3.5.csv")
d5 = pd.read_csv(C.FIG / "FIG_ITOG_3.5.csv")
for _, rr in d5.iterrows():
    vals = [float(t5[(t5["строка"] == x) & (t5["столбец"] == f"H = {int(rr['x'])}")]["итоговый"].iloc[0]) for x in CL[rr["ряд"]]]
    chk("рис. 3.5 (среднее ячеек таблицы 3.5)", (rr["ряд"], rr["x"]), float(rr["итоговая"]), sum(vals) / len(vals), 1e-9)
# рисунки 3.1/3.2/3.4/3.6 равны итоговым ячейкам таблиц 3.1 / 3.5
t1 = csvr("TAB_ITOG_3.1.csv")
for n in (1, 2, 4):
    d = pd.read_csv(C.FIG / f"FIG_ITOG_3.{n}.csv")
    for _, rr in d.iterrows():
        v = t1[(t1["строка"] == f"H={int(rr['x'])}") & (t1["столбец"] == rr["ряд"])]["итоговый"].iloc[0]
        chk(f"рис. 3.{n} = таблица 3.1", (rr["ряд"], rr["x"]), float(rr["итоговая"]), float(v), 1e-9)
d6 = pd.read_csv(C.FIG / "FIG_ITOG_3.6.csv")
for _, rr in d6.iterrows():
    v = t5[(t5["строка"] == rr["ряд"]) & (t5["столбец"] == f"H = {int(rr['x'])}")]["итоговый"].iloc[0]
    chk("рис. 3.6 = таблица 3.5", (rr["ряд"], rr["x"]), float(rr["итоговая"]), float(v), 1e-9)

print()
for k, (a, b) in CNT.items():
    print(f"{k:45s} проверено {a:3d} расхождений {b}")
tot = sum(a for a, b in CNT.values())
bad = sum(b for a, b in CNT.values())
print("ВСЕГО", tot, "расхождений", bad)
