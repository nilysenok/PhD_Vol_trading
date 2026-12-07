"""П4, G8: строки сравнения — PRILOZHENIE/P_e_sravnenie.md, раздел 7 ITOG2/ITOG.md, PERIOD_SRAVNENIE.csv, USTOJCH_SRAVNENIE.csv.

Числа строк пересчитываю из файлов их пакетов (это готовые ряды, новых прогонов нет):
  K11.Jl15 — SRAVN_K11/ryady, SRAVN_K11/ryady_2026 (и копии в ITOG2/ryady — sha равны);
  вторая клетка — KANDIDAT2/ryady, KANDIDAT2/ryady_2026;
  формула 2.6 — data/regen/gl3v/HARJ/K3/K3.S1.h*.full.parquet и data/regen/gl3v/HARJ/ITOG/K3.S1.T2019_h*.parquet;
  точные версии — только сверка записей (ITOG/SVOD.csv, OTCHET_R14.md), ряды не открываю.
Тест Дибольда — Мариано K14.W62 против K11.Jl15 повторён своим кодом по файлам потерь (оба варианта).
Имена точной версии — docs/otchety/gl3v/OTCHET_R14.md, строки, названные в P_e.
"""
import hashlib
import math
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore", message=".*encountered in log")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moj as M
import tabl as T

H = M.ROOT + "/docs/plany/harj"
osh = []


def bad(s):
    osh.append(s)
    print("РАСХОЖДЕНИЕ:", s)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def planka(d):
    return "2" if d <= 1 else "1" if d <= 1.5 else "0" if d <= 2 else "нет"


def versiya(kat, kat26, pref):
    """Строки потерь версии из файлов её пакета: full (ticker, god, loss), тест 2019 по бумагам."""
    o = {}
    for h in M.GORIZONTY:
        p = pd.read_parquet(f"{kat}/{pref}_POTERI_full_h{h}.parquet")
        a = p[p["v_m17"]][["ticker", "date", "god", "loss"]]
        t = pd.read_parquet(f"{kat}/{pref}_POTERI_T2019_h{h}.parquet")
        t = t[t["v_m17"]][["ticker", "date", "god", "loss"]]
        y = pd.read_parquet(f"{kat26}/{pref}_Y2026_h{h}.parquet")
        assert y["tp"].max() <= M.KONEC
        y = y[y["rv"] > 0]
        y = pd.DataFrame({"ticker": y["ticker"].to_numpy(), "date": y["date"].to_numpy(), "god": 2026, "loss": M.qlike(y["rv"], y["f"])})
        o[h] = {"a": a, "t": t, "vse": pd.concat([a, y], ignore_index=True)}
    return o


def m17(d):
    s = d.groupby("ticker")["loss"].mean()
    assert len(s) == 17
    return float(s.mean())


def chisla(v):
    r = {}
    for h in M.GORIZONTY:
        r[f"F{h}"], r[f"G{h}"], r[f"T{h}"] = m17(v[h]["a"]), m17(v[h]["vse"]), m17(v[h]["t"])
    ot = [M.otkl(r[f"T{h}"], M.CEL_TEST[h]) for h in M.GORIZONTY]
    r["D"] = max(abs(x) for x in [M.otkl(r[f"F{h}"], M.CEL_FULL[h]) for h in M.GORIZONTY] + ot)
    r["DG"] = max(abs(x) for x in [M.otkl(r[f"G{h}"], M.CEL_FULL[h]) for h in M.GORIZONTY] + ot)
    return r


def ustojch(v):
    """Счётчики устойчивости, строка «с фильтром», период до 2025: (без бумаги D ≤ 2, ≤ 3; без года D ≤ 5)."""
    m17_16 = lambda d: float(d.groupby("ticker")["loss"].mean().mean())

    def D(a_f, t_f):
        return max(abs(x) for x in [M.otkl(m17_16(a_f(v[h]["a"])), M.CEL_FULL[h]) for h in M.GORIZONTY] + [M.otkl(m17_16(t_f(v[h]["t"])), M.CEL_TEST[h]) for h in M.GORIZONTY])

    db = [D(lambda d, b=b: d[d["ticker"] != b], lambda d, b=b: d[d["ticker"] != b]) for b in M.BUMAGI]
    dg = [D(lambda d, g=g: d[d["god"] != g], lambda d: d) for g in range(2017, 2026)]
    return sum(x <= 2 for x in db), sum(x <= 3 for x in db), sum(x <= 5 for x in dg)


# ---------- файлы K11.Jl15 в ITOG2/ryady равны пакету SRAVN_K11
ne = [n for n in sorted(os.listdir(f"{H}/SRAVN_K11/ryady")) if n.startswith("HARJ_") and sha(f"{H}/SRAVN_K11/ryady/{n}") != sha(f"{M.ITOG2}/ryady/{n}")]
ne += [n for n in sorted(os.listdir(f"{H}/SRAVN_K11/ryady_2026")) if n.startswith("HARJ_") and sha(f"{H}/SRAVN_K11/ryady_2026/{n}") != sha(f"{M.ITOG2}/ryady_2026/{n}")]
print(f"файлы K11.Jl15: SRAVN_K11/ryady* против ITOG2/ryady* — не равных по sha256: {len(ne)}")
if ne:
    bad(f"файлы K11.Jl15 в двух каталогах разные: {ne}")

V = {"K14.L6250.J5-6-8-10-12.W62.U125": versiya(f"{M.ITOG2}/ryady", f"{M.ITOG2}/ryady_2026", f"HARJ_{M.VERSIYA}"),
     "K11.Jl15": versiya(f"{H}/SRAVN_K11/ryady", f"{H}/SRAVN_K11/ryady_2026", "HARJ_K11.Jl15"),
     "K15.L6250.J1-5-6-8-10-12.W62.U125": versiya(f"{H}/KANDIDAT2/ryady", f"{H}/KANDIDAT2/ryady_2026", "HARJ_K15.L6250.J1-5-6-8-10-12.W62.U125")}
CH = {k: chisla(v) for k, v in V.items()}
# формула 2.6
f26 = {}
for h in M.GORIZONTY:
    a = pd.read_parquet(f"{M.ROOT}/data/regen/gl3v/HARJ/K3/K3.S1.h{h}.full.parquet")
    t = pd.read_parquet(f"{M.ROOT}/data/regen/gl3v/HARJ/ITOG/K3.S1.T2019_h{h}.parquet")
    for d in (a, t):
        d["date"] = pd.to_datetime(d["date"])
        assert d["date"].max() <= pd.Timestamp("2025-12-31")
    f26[f"F{h}"], f26[f"T{h}"] = M.m17(a, range(2017, 2026)), M.m17(t, [2019])
f26["D"] = max(abs(x) for x in [M.otkl(f26[f"F{h}"], M.CEL_FULL[h]) for h in M.GORIZONTY] + [M.otkl(f26[f"T{h}"], M.CEL_TEST[h]) for h in M.GORIZONTY])
CH["K3.S1"] = f26
# точные версии: записи ITOG/SVOD.csv
sv = pd.read_csv(f"{H}/ITOG/SVOD.csv", comment="#")
ex = sv[sv["версия"] == "точная версия"].set_index("h")
toch = {f"F{h}": float(ex.loc[h, "М17_full"]) for h in M.GORIZONTY}
toch["D"] = max(abs(M.otkl(toch[f"F{h}"], M.CEL_FULL[h])) for h in M.GORIZONTY)
TOCH_ID = "по горизонтам: " + " / ".join(ex.loc[h, "id"] for h in M.GORIZONTY)
CH[TOCH_ID] = toch
for k, r in CH.items():
    print(f"{k[:40]:<40} full {r['F1']:.6f} / {r['F5']:.6f} / {r['F22']:.6f}; " + (f"до 03.02.2026 {r['G1']:.6f} / {r['G5']:.6f} / {r['G22']:.6f}; " if "G1" in r else "") +
          (f"тест {r['T1']:.6f} / {r['T5']:.6f} / {r['T22']:.6f}; " if "T1" in r else "") + f"D {r['D']:.6f}" + (f"; D до 03.02.2026 {r['DG']:.6f}" if "DG" in r else ""))

# ---------- PERIOD_SRAVNENIE.csv и PERIOD_CHISLA.csv пакетов
ps = pd.read_csv(f"{M.ITOG2}/PERIOD_SRAVNENIE.csv", comment="#").set_index("id")
hud = 0.0
for k, r in CH.items():
    z = ps.loc[k]
    pary = [(r[f"F{h}"], z[f"F{h}_до_2025"]) for h in M.GORIZONTY] + [(r["D"], z["D_до_2025_%"])]
    if "G1" in r:
        pary += [(r[f"G{h}"], z[f"F{h}_до_03.02.2026"]) for h in M.GORIZONTY] + [(r["DG"], z["D_до_03.02.2026_%"])]
        if str(z["планка_до_03.02.2026"]) != planka(r["DG"]):
            bad(f"PERIOD_SRAVNENIE.csv: планка до 03.02.2026 у {k}")
    elif not all(pd.isna(z[f"F{h}_до_03.02.2026"]) for h in M.GORIZONTY):
        bad(f"PERIOD_SRAVNENIE.csv: у {k} заполнен период до 03.02.2026")
    if "T1" in r:
        pary += [(r[f"T{h}"], z[f"T{h}"]) for h in M.GORIZONTY]
    if str(z["планка_до_2025"]) != planka(r["D"]):
        bad(f"PERIOD_SRAVNENIE.csv: планка до 2025 у {k}: {z['планка_до_2025']} против {planka(r['D'])}")
    hud = max(hud, max(abs(float(a) - float(b)) for a, b in pary))
print(f"PERIOD_SRAVNENIE.csv: 5 строк, наибольшее расхождение с пересчётом из пакетов {hud:.1e}")
if hud > 1e-9:
    bad(f"PERIOD_SRAVNENIE.csv расходится с пакетами версий: {hud:.1e}")
for k, kat in (("K11.Jl15", "SRAVN_K11"), ("K15.L6250.J1-5-6-8-10-12.W62.U125", "KANDIDAT2")):
    pc = pd.read_csv(f"{H}/{kat}/PERIOD_CHISLA.csv", comment="#")
    d = 0.0
    for h in M.GORIZONTY:
        f = pc[(pc["h"] == h) & (pc["число"] == "full")].iloc[0]
        t = pc[(pc["h"] == h) & (pc["число"] != "full")].iloc[0]
        d = max(d, abs(f["до_2025"] - CH[k][f"F{h}"]), abs(f["до_03.02.2026"] - CH[k][f"G{h}"]), abs(t["до_2025"] - CH[k][f"T{h}"]))
    print(f"{kat}/PERIOD_CHISLA.csv: расхождение с её файлами потерь {d:.1e}")
    if d > 1e-9:
        bad(f"{kat}/PERIOD_CHISLA.csv не равен её файлам потерь")

# ---------- устойчивость строк сравнения (с фильтром) и USTOJCH_SRAVNENIE.csv
us = pd.read_csv(f"{M.ITOG2}/USTOJCH_SRAVNENIE.csv", comment="#")
us = us[us["фильтр"].isin(["с фильтром", "ряд как есть"])].set_index("id")
UST = {}
for k in V:
    UST[k] = ustojch(V[k])
    z = us.loc[k]
    if UST[k] != (int(z["бумага_D_не_выше_2%"]), int(z["бумага_D_не_выше_3%"]), int(z["год_D_не_выше_5%"])):
        bad(f"USTOJCH_SRAVNENIE.csv: счётчики {k}: файл {(z['бумага_D_не_выше_2%'], z['бумага_D_не_выше_3%'], z['год_D_не_выше_5%'])}, моё {UST[k]}")
    print(f"{k[:40]:<40} без бумаги D ≤ 2 / ≤ 3: {UST[k][0]} / {UST[k][1]} из 17; без года D ≤ 5: {UST[k][2]} из 9")
for k in ("K3.S1", TOCH_ID):
    z = us.loc[k]
    UST[k] = (int(z["бумага_D_не_выше_2%"]), int(z["бумага_D_не_выше_3%"]), int(z["год_D_не_выше_5%"]))
BOOT = {k: (float(us.loc[k, "буст_доля_D_не_выше_2%"]), float(us.loc[k, "буст_доля_D_не_выше_3%"])) for k in CH}
print("не пересчитывались (взяты из USTOJCH_SRAVNENIE.csv): счётчики формулы 2.6 и точных версий; доли бутстрапа всех версий")


# ---------- тест Дибольда — Мариано K14.W62 против K11.Jl15, свой код
def lrv(x, lag):
    T_, xc = len(x), x - x.mean()
    v = float(xc @ xc) / T_
    for k in range(1, min(lag, T_ - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T_
    return v


def dm(d, h, lag):
    T_ = len(d)
    st = d.mean() / math.sqrt(lrv(d, lag) / T_) * math.sqrt((T_ + 1 - 2 * h + h * (h - 1) / T_) / T_)
    return st, 2.0 * sps.t.sf(abs(st), T_ - 1)


DM = {}
for okno, kl in (("full", "a"), ("т2019", "t")):
    for h in M.GORIZONTY:
        m = V[M.VERSIYA][h][kl].merge(V["K11.Jl15"][h][kl], on=["ticker", "date"], suffixes=("_a", "_b"))
        raz = m["loss_b"] - m["loss_a"]
        d_k = raz.groupby(m["date"]).mean().sort_index().to_numpy()
        n = m.groupby("ticker")["loss_a"].transform("size")
        d_p = (raz / (17 * n)).groupby(m["date"]).sum().sort_index().to_numpy()
        T_ = len(d_p)
        lp = h - 1 + math.ceil(4 * (T_ / 100.0) ** (2.0 / 9.0))
        DM[(okno, h, "карточка")] = dm(d_k, h, h - 1) + (h - 1,)
        DM[(okno, h, "проект")] = dm(d_p, h, lp) + (lp,)
        g = m.groupby(["god_a", "ticker"])[["loss_a", "loss_b"]].mean().groupby("god_a").mean()
        DM[(okno, h, "разн")] = (float(d_p.sum()), T_, len(m), int((g["loss_a"] < g["loss_b"]).sum()))
dmc = pd.read_csv(f"{M.ITOG2}/DM_S_K11.csv", comment="#")
hd = 0.0
for _, r in dmc.iterrows():
    okno = "full" if r["окно"].startswith("full") else "т2019"
    st, p, lag = DM[(okno, int(r["h"]), r["вариант"])]
    rz = DM[(okno, int(r["h"]), "разн")]
    hd = max(hd, abs(st - r["DM_HLN"]), abs(p - r["p"]))
    gody_ne = okno == "full" and int(r["версия_лучше_в_годах"]) != rz[3]  # у теста 2019 столбец пуст
    if int(r["лаг"]) != lag or int(r["дат"]) != rz[1] or int(r["общих_строк"]) != rz[2] or gody_ne:
        bad(f"DM_S_K11.csv: {r['окно']} h{r['h']} {r['вариант']}: лаг, даты, строки или годы")
print(f"DM_S_K11.csv: {len(dmc)} строк, наибольшее расхождение статистики и p с моим счётом {hd:.1e}")
if hd > 1e-9:
    bad(f"DM_S_K11.csv расходится с моим счётом: {hd:.1e}")
print("годы, где М17 года у K14.W62 ниже, чем у K11.Jl15 (h1 / h5 / h22): " + " / ".join(str(DM[("full", h, "разн")][3]) for h in M.GORIZONTY) + " из 9")

# ---------- таблицы ITOG.md, раздел 7
S = T.Sverka()
ID = {"K14.W62 (база)": M.VERSIYA, "K11.Jl15": "K11.Jl15", "K15 (2-я)": "K15.L6250.J1-5-6-8-10-12.W62.U125", "ф. 2.6": "K3.S1", "точные": TOCH_ID}
OSNOVA = {k: "три числа full" if k == "точные" else "шесть чисел" for k in ID}
PARAM = {"K14.W62 (база)": 10, "K11.Jl15": 7, "K15 (2-я)": 11, "ф. 2.6": 9}
fi = "ITOG2/ITOG.md"
txt = open(f"{M.ITOG2}/ITOG.md", encoding="utf-8").read().split("\n")
n7 = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 7. "))
n8 = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 8. "))
nF = nP = 0


def stroka_F(fajl, n, y, sh, period):
    r = CH[ID[y[0]]]
    pr = "F" if period == 1 else "G"
    est = pr + "1" in r
    for k, c in enumerate(sh[1:], 1):
        if c in ("F1", "F5", "F22"):
            S.chislo(fajl, n, f"{y[0]} {c} период {period}", y[k], r[pr + c[1:]] if est else None)
        elif c == "D, %":
            S.chislo(fajl, n, f"{y[0]} D период {period}", y[k], (r["D"] if period == 1 else r["DG"]) if est else None)
        elif c in ("пл.", "планка"):
            S.tekst(fajl, n, f"{y[0]} планка период {period}", y[k], planka(r["D"] if period == 1 else r["DG"]) if est else "—")
        elif c == "основа D":
            S.tekst(fajl, n, f"{y[0]} основа D", y[k], OSNOVA[y[0]])
        else:
            raise SystemExit(f"{fajl}:{n}: столбец {c}")


for t in T.tablicy(f"{M.ITOG2}/ITOG.md"):
    if not n7 <= t["stroka"] < n8:
        continue
    sh = t["shapka"]
    if sh == ["версия", "F1", "F5", "F22", "D, %"]:
        nF += 1
        for n, y in t["stroki"]:
            stroka_F(fi, n, y, sh, nF)
    elif sh == ["версия", "планка", "основа D"]:
        nP += 1
        for n, y in t["stroki"]:
            stroka_F(fi, n, y, sh, nP)
    elif sh == ["версия", "T1", "T5", "T22"]:
        for n, y in t["stroki"]:
            r = CH[ID[y[0]]]
            for k, h in enumerate(M.GORIZONTY, 1):
                S.chislo(fi, n, f"{y[0]} T{h}", y[k], r.get(f"T{h}"))
    elif sh == ["версия", "D, %", "бум. ≤2", "бум. ≤3", "год ≤5"]:
        for n, y in t["stroki"]:
            u = UST[ID[y[0]]]
            S.chislo(fi, n, f"{y[0]} D", y[1], CH[ID[y[0]]]["D"])
            for k, v in ((2, f"{u[0]} из 17"), (3, f"{u[1]} из 17"), (4, f"{u[2]} из 9")):
                S.tekst(fi, n, f"{y[0]} {sh[k]}", y[k], v)
    elif sh == ["версия", "буст ≤2 %", "буст ≤3 %"]:
        for n, y in t["stroki"]:
            for k in (1, 2):
                S.chislo(fi, n, f"{y[0]} {sh[k]} (из csv)", y[k], BOOT[ID[y[0]]][k - 1])
    elif sh == ["окно", "h", "вариант", "DM", "p", "лаг"]:
        for n, y in t["stroki"]:
            st, p, lag = DM[(y[0], int(y[1]), y[2])]
            S.chislo(fi, n, f"DM {y[0]} h{y[1]} {y[2]}", y[3], st)
            S.chislo(fi, n, f"p {y[0]} h{y[1]} {y[2]}", y[4], p)
            S.chislo(fi, n, f"лаг {y[0]} h{y[1]} {y[2]}", y[5], lag)
    elif sh == ["окно", "h", "разн. М17", "дат", "общих строк"]:
        for n, y in t["stroki"]:
            rz = DM[(y[0], int(y[1]), "разн")]
            for k in (2, 3, 4):
                S.chislo(fi, n, f"{sh[k]} {y[0]} h{y[1]}", y[k], rz[k - 2])
    else:
        raise SystemExit(f"{fi}:{t['stroka']}: неизвестная таблица {sh}")
assert nF == 2 and nP == 2

# ---------- P_e_sravnenie.md
fe = "PRILOZHENIE/P_e_sravnenie.md"
tt = T.tablicy(f"{H}/{fe}")
assert len(tt) == 5
for n, y in tt[0]["stroki"]:
    stroka_F(fe, n, y, tt[0]["shapka"], 1)
for n, y in tt[1]["stroki"]:
    stroka_F(fe, n, y, tt[1]["shapka"], 2)
for n, y in tt[2]["stroki"]:
    for k, h in enumerate(M.GORIZONTY, 1):
        S.chislo(fe, n, f"{y[0]} T{h}", y[k], CH[ID[y[0]]].get(f"T{h}"))
for n, y in tt[3]["stroki"]:
    if y[0] == "точные":
        pa = [int(re.match(r"(\d+)", str(ex.loc[h, "параметров"])).group(1)) for h in M.GORIZONTY]
        S.tekst(fe, n, "точные: параметров", " | ".join(y[1:]), "— | " + "/".join(map(str, pa)) + " | " + "/".join(str(int(ex.loc[h, "оценок_full"])) for h in M.GORIZONTY))
    else:
        for k, v in enumerate((PARAM[y[0]], PARAM[y[0]] * 17, PARAM[y[0]] * 17 * 9), 1):
            S.chislo(fe, n, f"{y[0]} параметров", y[k], v)
# имена точной версии по OTCHET_R14.md
r14 = open(f"{M.ROOT}/docs/otchety/gl3v/OTCHET_R14.md", encoding="utf-8").read().split("\n")
for (n, y), h, n_ver, n_sl in zip(tt[4]["stroki"], M.GORIZONTY, (20, 22, 24), (152, 153, 154)):
    a = T.yach(r14[n_ver - 1])
    b = T.yach(r14[n_sl - 1])
    assert a[0] == "HAR-J" and int(a[1]) == h and b[0] == "HAR-J" and int(b[1]) == h, (a, b)
    m = re.match(r"(\S+): ([\d,]+) \((KL\d), входов (\d+)\)", b[4])
    S.tekst(fe, n, f"h{h} имя в пакете", y[1], ex.loc[h, "id"])
    S.tekst(fe, n, f"h{h} имя в R14 (строка {n_ver})", y[2], a[2])
    S.tekst(fe, n, f"h{h} имя в R14 (строка {n_sl})", y[2], m.group(1))
    S.tekst(fe, n, f"h{h} слой", y[3], m.group(3))
    S.chislo("OTCHET_R14.md", n_ver, f"h{h} М17 точной версии в R14", a[3], toch[f"F{h}"])
    print(f"R14 h{h}: строка {n_ver} — {a[2]} {a[3]}; строка {n_sl} — {b[4]}; в пакете {ex.loc[h, 'id']}, параметров {ex.loc[h, 'параметров']}")
src = open(f"{M.ROOT}/models_v2/gl3v/harj_itog/it_spec.py", encoding="utf-8").read()
if 'EXACT_ID = {1: "T1-FULL-FINAL+КЛ1", 5: "T1c10.E1+КЛ1", 22: "UPR8.HJ22.N1"}' not in src:
    bad("it_spec.EXACT_ID не равен именам в P_e")
o1 = S.itog("ITOG.md раздел 7 и P_e_sravnenie.md")
print(f"расхождений: {len(osh) + o1}")
if osh or o1:
    print("G8 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G8 OK")
