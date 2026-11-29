"""Р5-VER7: TAB_ITOG_BLOCKS.md (блоки В2–В7, В11, В12, Е1–Е8) против пересчёта из рядов (y2_result.pkl, гибрид h5 — мой ряд C7 ANC).
Определения восстановлены по тексту блока и проверены на числах HAR-J (не менявшихся). Запуск: python3 -W ignore y4_blocks.py [--mutant N]
Мутанты: 1 — В4 гибрид h5 прежнее (резерв HAR-C на общих ключах); 2 — Е5 гибрид h5 «6 из 9»; 3 — Е8 гибрид h5 без влиятельных +0.01."""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

out, _, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
MOD = ["HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"]
CNT, BAD = {}, []
txt = (C.TAB / "TAB_ITOG_BLOCKS.md").read_text(encoding="utf-8")


def rec(tab, key, ok):
    c = CNT.setdefault(tab, [0, 0])
    c[0] += 1
    if not ok:
        c[1] += 1
        BAD.append((tab, key))
        print("РАСХ", tab, key)


def dn(s):
    s = s.replace(",", ".").replace("−", "-").strip()
    return float(s), (len(s.split(".")[1]) if "." in s else 0)


def cmpn(tab, key, cell, mine):
    v, d = dn(cell)
    rec(tab, key, abs(v - round(mine, d)) < 1e-9)


def table(after, n=None):
    """строки таблицы сразу после маркера"""
    i = txt.index(after)
    L = txt[i:].splitlines()
    rows = []
    started = False
    for ln in L[1:]:
        if ln.startswith("|"):
            started = True
            if not ln.startswith("|---") and not ln.startswith("| модель") and not ln.startswith("| год"):
                rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif started:
            break
    return rows


com = {h: C.common_keys(list(frames[h].values())) for h in (1, 5, 22)}
fc = {(m, h): C.restrict(frames[h][m], com[h]) for h in (1, 5, 22) for m in MOD}
# ---- В2–В6
for tag, key in (("**В2**", "m17"), ("**В3**", "d1"), ("**В4**", "m17"), ("**В5**", "rmse"), ("**В6**", "mae")):
    for r in table(tag):
        m = r[0]
        for j, h in enumerate((1, 5, 22)):
            cell = r[1 + j]
            if MUT == 1 and tag == "**В4**" and m == "Гибрид" and h == 5:
                cell = "0,6136"
            if tag == "**В2**":
                a, b = re.match(r"([\d,]+) \(([\d,]+)\)", cell).groups()
                cmpn("В2 (общие)", (m, h), a, out[(m, h)]["m17"])
                cmpn("В2 (свои)", (m, h), b, out[(m, h)]["own_m17"])
            else:
                cmpn(tag.strip("*"), (m, h), cell, out[(m, h)][key])
# ---- В7 по годам
for h in (1, 5, 22):
    rows = table(f"**В7**" if h == 1 else f"\nh = {h}\n", None) if h == 1 else None
seg = txt[txt.index("**В7**"):txt.index("**В8**")]
for h, part in zip((1, 5, 22), re.split(r"\nh = \d+\n", seg)[1:]):
    for ln in part.splitlines():
        if re.match(r"\| 20\d\d \|", ln):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            y = int(c[0])
            for m, cell in zip(MOD, c[1:]):
                if cell == "—":
                    rec("В7 «—» только 2017", (m, h, y), y == 2017)
                else:
                    cmpn("В7 по годам", (m, h, y), cell, out[(m, h)]["yr_m17"][y])
# ---- В11
TG = {("HAR-J", 1): .48, ("HAR-J", 5): .74, ("HAR-J", 22): .9, ("XGBoost", 1): .39, ("XGBoost", 5): .93, ("XGBoost", 22): 1.1,
      ("LightGBM", 1): .37, ("LightGBM", 5): .8, ("LightGBM", 22): .85, ("Гибрид", 1): .3, ("Гибрид", 5): .6, ("Гибрид", 22): .7}
for r in table("**В11**"):
    m, h = r[0], int(r[1])
    cmpn("В11 М17", (m, h), r[3], out[(m, h)]["m17"])
    rec("В11 цель", (m, h), abs(float(r[2].replace(",", ".")) - TG[(m, h)]) < 1e-9)
    rec("В11 итог «достигнута»", (m, h), (r[4] == "достигнута") == (out[(m, h)]["m17"] <= TG[(m, h)]))
    if m == "Гибрид" and h == 5:
        rec("В11 подпись h5: C7 ANC, резерв — справочно", h, "C7 ANC" in r[5] and "справочно" in r[5])
# ---- В12
for ln in txt[txt.index("**В12**"):].splitlines():
    g = re.match(r"h=(\d+), (.*)", ln)
    if not g:
        continue
    h = int(g.group(1))
    for part in g.group(2).rstrip(" ").split(", "):
        m, v = part.split(": ")
        v = float(v.replace(" %", "").replace(",", "."))
        mine = 100 * (1 - out[(m, h)]["m17"] / out[("HAR-J", h)]["m17"])
        rec("В12 преимущество к HAR-J, %", (m, h), abs(v - round(mine, 1)) < 1e-9)
# ---- Е1–Е8
yrs = list(range(2017, 2026))
for h in (1, 5, 22):
    sec = txt[txt.index(f"### h = {h}\n"):]
    sec = sec.split("### h = ")[1] if False else sec
    nxt = re.search(r"\n### h = ", sec[5:])
    sec = sec[: nxt.start() + 5] if nxt else sec
    f7 = {m: fc[(m, h)] for m in MOD}
    tk = {m: f7[m].groupby("ticker").q.mean() for m in MOD}
    yr = {m: f7[m].groupby([f7[m].date.dt.year, "ticker"]).q.mean().groupby(level=0).mean() for m in MOD}
    # Е1–Е5
    for ln in sec.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 6 and c[0] in MOD and " / " in c[1] and "(" in c[2]:
            m = c[0]
            s = tk[m]
            a, b = c[1].split(" / ")
            cmpn("Е1 М17", (m, h), a, s.mean())
            cmpn("Е1 медиана", (m, h), b, s.median())
            mn, mx = re.match(r"([\d,]+) \((\w+)\) / ([\d,]+) \((\w+)\)", c[2]).group(1, 3), re.match(r"([\d,]+) \((\w+)\) / ([\d,]+) \((\w+)\)", c[2]).group(2, 4)
            cmpn("Е2 мин", (m, h), mn[0], s.min())
            cmpn("Е2 макс", (m, h), mn[1], s.max())
            rec("Е2 бумаги мин/макс", (m, h), (mx[0], mx[1]) == (s.idxmin(), s.idxmax()))
            v3 = dn(c[3])[0]
            rec("Е3 std (ddof=1)", (m, h), abs(v3 - round(float(s.std(ddof=1)), 4)) < 1e-9 or abs(v3 - round(float(s.std(ddof=0)), 4)) < 1e-9)
            if c[4] != "—":
                b_, w_, e_ = (int(x) for x in c[4].split("/"))
                d = tk[m] - tk["HAR-J"]
                rec("Е4 лучше/хуже/равно HAR-J", (m, h), (int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())) == (b_, w_, e_))
                n5 = int(re.match(r"(\d+) из 9", c[5]).group(1))
                if MUT == 2 and m == "Гибрид" and h == 5:
                    n5 = 6
                rec("Е5 лет лучше HAR-J", (m, h), n5 == int(sum(yr[m][y] < yr["HAR-J"][y] for y in yrs if y in yr[m].index and y in yr["HAR-J"].index)) or
                    n5 == int(sum(yr[m][y] < yr["HAR-J"][y] for y in yrs[1:])))
    # Е6, Е7
    tkq = {m: f7[m] for m in MOD}
    for ln in sec.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 6 and c[0] in MOD and "–" in c[1]:
            m = c[0]
            f = tkq[m]
            loto = {t: f[f.ticker != t].groupby("ticker").q.mean().mean() for t in f.ticker.unique()}
            lo, hi = min(loto, key=loto.get), max(loto, key=loto.get)
            g = re.match(r"([\d,]+) \((\w+)\) – ([\d,]+) \((\w+)\)", c[1])
            cmpn("Е6 LOTO мин", (m, h), g.group(1), loto[lo])
            cmpn("Е6 LOTO макс", (m, h), g.group(3), loto[hi])
            rec("Е6 бумаги", (m, h), (g.group(2), g.group(4)) == (lo, hi))
            for j, (lab, sel) in enumerate((("без 2020", f.date.dt.year != 2020), ("без 2022", f.date.dt.year != 2022), ("только 2020", f.date.dt.year == 2020), ("только 2022", f.date.dt.year == 2022))):
                cmpn("Е7 " + lab, (m, h), c[2 + j], f[sel].groupby("ticker").q.mean().mean())
    # Е8
    qm = np.max([f7[m].sort_values(["date", "ticker"]).q.to_numpy() for m in MOD], axis=0)
    base = f7["HAR-J"].sort_values(["date", "ticker"]).reset_index(drop=True)
    k = int(np.ceil(0.01 * len(base)))
    drop = np.zeros(len(base), bool)
    drop[np.argsort(-qm, kind="stable")[:k]] = True
    m8 = re.search(r"удалено (\d+) из (\d+) ключей", sec)
    rec("Е8 число удалённых", h, (int(m8.group(1)), int(m8.group(2))) == (k, len(base)))
    for ln in sec.split("Е8")[1].splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 3 and c[0] in MOD:
            m = c[0]
            f = f7[m].sort_values(["date", "ticker"]).reset_index(drop=True)
            v = f[~drop].groupby("ticker").q.mean().mean()
            cell = c[1]
            if MUT == 3 and m == "Гибрид" and h == 5:
                cell = "0,3488"
            cmpn("Е8 без влиятельных", (m, h), cell, v)
            cmpn("Е8 полная", (m, h), c[2], out[(m, h)]["m17"])
print()
for k_, (a, b) in CNT.items():
    print(f"{k_:42s} проверено {a:4d} расхождений {b}")
print("ВСЕГО", sum(a for a, b in CNT.values()), "расхождений", sum(b for a, b in CNT.values()))
