"""П4, G7: устойчивость — PRILOZHENIE/P_d_ustojchivost.md, раздел 6 ITOG2/ITOG.md, USTOJCH_DO2025.csv, PERIOD_USTOJCH.csv.

А. Соседи: состав 15 соседей вывожу сам из определения карточки круга 12, п. 6; каждый сосед есть в реестре и в STUPENI.csv
   своего круга; отклонения SOSEDI_*.csv равны STUPENI.csv; флаги ±2 и ±3 пересчитаны. Соседей не пересчитываю (не новые
   прогоны): их числа проверены в CENTR/PROVERKA_K16.md своим счётом прошлого проверяющего.
Б. «Без каждой бумаги» и «без каждого года», строка «с фильтром» — из файлов потерь пакета (ryady/, ryady_2026/).
   Строка «без фильтра» — из моих рядов (в файлах пакета прогноза без замен нет).
Бутстрап не повторяется.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakty as FK
import moj as M
import tabl as T

H = M.ROOT + "/docs/plany/harj"
C = H + "/CENTR"
osh = []


def bad(s):
    osh.append(s)
    print("РАСХОЖДЕНИЕ:", s)


# ================= А. Соседи
RYAD_K = (0.8, 0.9, 1.0, 1.05, 1.1, 1.25, 1.5)


def imya(lam, lagi, okno, k):
    return f"L{round(lam * 10000):04d}.J{'-'.join(map(str, lagi)) if lagi else '0'}.W{okno}.U{round(k * 100):03d}"


def sosedi(lam, lagi, okno, k):
    """Определение карточки круга 12, п. 6: ровно одна ось на один шаг."""
    o = [("λ+", imya(lam + 0.0125, lagi, okno, k)), ("λ−", imya(lam - 0.0125, lagi, okno, k)), ("окно+", imya(lam, lagi, okno + 3, k)), ("окно−", imya(lam, lagi, okno - 3, k))]
    i = RYAD_K.index(k)
    o += [(m, imya(lam, lagi, okno, RYAD_K[j])) for m, j in (("k−", i - 1), ("k+", i + 1)) if 0 <= j < len(RYAD_K)]
    o += [(f"+л{x}", imya(lam, tuple(sorted(lagi + (x,))), okno, k)) for x in (1, 2, 3, 5, 10, 22) if x not in lagi]
    o += [(f"−л{x}", imya(lam, tuple(y for y in lagi if y != x), okno, k)) for x in lagi]
    return o


reg = pd.read_csv(f"{C}/REESTR.csv", dtype=str)
v_reestre = set(reg.loc[reg["kind"] == "reg", "id"])
stup = pd.concat([pd.read_csv(f"{C}/K{k}/STUPENI.csv", dtype={"lagi": str}) for k in (12, 13, 14, 15, 16)], ignore_index=True)
print(f"STUPENI.csv кругов 12–16: строк {len(stup)}, разных клеток {stup['id'].nunique()}")
OT = [f"otkl_{k}_h{h}_%" for k in ("full", "test2019") for h in (1, 5, 22)]
VERS = {"K14.W62 (база)": ("SOSEDI_KANDIDAT", (0.625, (5, 6, 8, 10, 12), 62, 1.25), "K14.L6250.J5-6-8-10-12.W62.U125"),
        "K11.Jl15": ("SOSEDI_BAZOVAYA", (0.625, (1, 5), 66, 1.0), "K12.L6250.J1-5.W66.U100"),
        "K15 (2-я)": ("SOSEDI_KANDIDAT2", (0.625, (1, 5, 6, 8, 10, 12), 62, 1.25), "K15.L6250.J1-5-6-8-10-12.W62.U125")}
doli = {}
for ver, (fa, kl, cid) in VERS.items():
    s = pd.read_csv(f"{C}/{fa}.csv")
    moi = sosedi(*kl)
    hv = [i.split(".", 1)[1] for i in s["id"][1:]]
    if s["id"][0] != cid or sorted(hv) != sorted(x[1] for x in moi) or list(s["os"][1:]) != [x[0] for x in moi]:
        bad(f"{fa}.csv: состав соседей не равен определению карточки: файл {list(zip(s['os'][1:], hv))}, моё {moi}")
    hud = 0.0
    for _, r in s.iterrows():
        if r["id"] not in v_reestre or r["id"] + ".T2019" not in v_reestre:
            bad(f"{fa}.csv: {r['id']} нет в реестре")
        z = stup[stup["id"] == r["id"]]
        if len(z) < 1 or int(str(r["id"])[1:3]) != int(r["krug"]):
            bad(f"{fa}.csv: {r['id']} нет в STUPENI.csv круга {r['krug']}")
            continue
        hud = max(hud, max(abs(float(r[c]) - float(z.iloc[0][c])) for c in OT))
        six = [abs(float(z.iloc[0][c])) for c in OT]
        if bool(r["v_2"]) != (max(six) <= 2) or bool(r["v_3"]) != (max(six) <= 3) or not bool(r["poschitano"]):
            bad(f"{fa}.csv: флаги {r['id']}")
    doli[ver] = (len(s) - 1, int(s["poschitano"][1:].sum()), int(s["v_2"][1:].sum()), int(s["v_3"][1:].sum()))
    print(f"{ver}: соседей {doli[ver][0]}, посчитано {doli[ver][1]}, в ±2 % — {doli[ver][2]}, в ±3 % — {doli[ver][3]}; состав равен определению; расхождение отклонений с STUPENI.csv {hud:.1e}")
    if hud > 1e-9:
        bad(f"{fa}.csv: отклонения не равны STUPENI.csv ({hud:.1e})")
if doli["K14.W62 (база)"] != (15, 15, 2, 4):
    bad(f"доли соседей базовой {doli['K14.W62 (база)']}, заявлено 15, 15, 2, 4")

S = T.Sverka()
fajl = "PRILOZHENIE/P_d_ustojchivost.md"
tt = T.tablicy(f"{H}/{fajl}")
assert len(tt) == 5
sk = pd.read_csv(f"{C}/SOSEDI_KANDIDAT.csv")
OSI = {"центр": "центр"}
for t, kols in ((tt[0], OT[:3]), (tt[1], OT[3:])):
    assert len(t["stroki"]) == 16
    for (n, y), (_, r) in zip(t["stroki"], sk.iterrows()):
        S.chislo(fajl, n, "№", y[0], int(r["nomer"]))
        S.tekst(fajl, n, "ось", y[1], r["os"])
        for k, c in enumerate(kols, 2):
            S.chislo(fajl, n, f"{r['os']} {c}", y[k], float(r[c]))
        if len(y) == 7:
            S.tekst(fajl, n, "±2", y[5], "да" if r["v_2"] else "нет")
            S.tekst(fajl, n, "±3", y[6], "да" if r["v_3"] else "нет")
for n, y in tt[2]["stroki"]:
    for k, v in enumerate(doli[y[0]], 1):
        S.chislo(fajl, n, f"{y[0]} доли", y[k], v)
maxT = float(sk.loc[1:, OT[3:]].abs().to_numpy().max())
print(f"наибольшее по модулю отклонение теста 2019 у 15 соседей: {maxT:.4f} % (в файле: «не выходит за ±2,12 %»)")

# ================= Б. Без бумаги, без года
P = f"HARJ_{M.VERSIYA}"
pot = {h: pd.read_parquet(f"{M.ITOG2}/ryady/{P}_POTERI_full_h{h}.parquet") for h in M.GORIZONTY}
pt = {h: pd.read_parquet(f"{M.ITOG2}/ryady/{P}_POTERI_T2019_h{h}.parquet") for h in M.GORIZONTY}
y26 = {h: pd.read_parquet(f"{M.ITOG2}/ryady_2026/{P}_Y2026_h{h}.parquet") for h in M.GORIZONTY}
moi = {h: M.moi_ryady(h) for h in M.GORIZONTY}


def stroki_poter(h, period, filtr):
    """Кадр (ticker, god, loss) строк периода: с фильтром — из файлов пакета, без фильтра — из моих рядов."""
    if filtr:
        a = pot[h][pot[h]["v_m17"]][["ticker", "god", "loss"]]
        if period == "do0302":
            y = y26[h][y26[h]["rv"] > 0]
            a = pd.concat([a, pd.DataFrame({"ticker": y["ticker"], "god": 2026, "loss": M.qlike(y["rv"], y["f"])})], ignore_index=True)
        return a
    mf, my, _ = moi[h]
    d = pd.concat([mf, my], ignore_index=True) if period == "do0302" else mf
    d = d[d["rv"] > 0]
    return pd.DataFrame({"ticker": d["ticker"].to_numpy(), "god": d["date"].dt.year.to_numpy(), "loss": M.qlike(d["rv"], d["f_bez"])})


def test_bumagi(h, filtr):
    if filtr:
        return pt[h][pt[h]["v_m17"]].groupby("ticker")["loss"].mean()
    t = moi[h][2]
    t = t[(t["date"].dt.year == 2019) & (t["rv"] > 0)]
    return pd.Series(M.qlike(t["rv"], t["f_bez"]), index=t["ticker"].to_numpy()).groupby(level=0).mean()


def shest(period, filtr, vid, iskl):
    o = {}
    for h in M.GORIZONTY:
        a = stroki_poter(h, period, filtr)
        tb = test_bumagi(h, filtr)
        if vid == "год":
            a = a[a["god"] != int(iskl)]
        else:
            a, tb = a[a["ticker"] != iskl], tb.drop(iskl)
        o[f"F{h}"], o[f"T{h}"] = float(a.groupby("ticker")["loss"].mean().mean()), float(tb.mean())
    ot = [M.otkl(o[f"F{h}"], M.CEL_FULL[h]) for h in M.GORIZONTY] + [M.otkl(o[f"T{h}"], M.CEL_TEST[h]) for h in M.GORIZONTY]
    o["D"] = max(abs(x) for x in ot)
    return o


MOE, hud = {}, 0.0
for period, fa in (("do2025", "USTOJCH_DO2025.csv"), ("do0302", "PERIOD_USTOJCH.csv")):
    c = pd.read_csv(f"{M.ITOG2}/{fa}", comment="#", dtype={"исключено": str})
    for _, r in c.iterrows():
        filtr = r["фильтр"] == "с фильтром"
        m = shest(period, filtr, r["вид"], r["исключено"])
        MOE[(period, r["фильтр"], r["исключено"])] = m
        d = max(abs(m[k] - float(r[k])) / abs(float(r[k])) for k in ("F1", "F5", "F22", "T1", "T5", "T22"))
        dd = abs(m["D"] - float(r["D_%"]))
        hud = max(hud, d, dd / 100)
        if d > 1e-9 or dd > 1e-7:
            bad(f"{fa}: {r['фильтр']}, без {r['исключено']}: расхождение чисел {d:.1e}, D {dd:.1e} (моё D {m['D']:.4f}, файл {float(r['D_%']):.4f})")
    print(f"{fa}: строк {len(c)} — сверены все (с фильтром — из файлов потерь пакета; без фильтра — из моих рядов)")
print(f"наибольшее относительное расхождение с csv устойчивости: {hud:.1e}")

# таблицы ITOG, раздел 6
fi = "ITOG2/ITOG.md"
txt = open(f"{M.ITOG2}/ITOG.md", encoding="utf-8").read().split("\n")
n6 = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 6. "))
n7 = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 7. "))
nper = next(i + 1 for i, s in enumerate(txt) if s.startswith("**Период до 03.02.2026**"))
nboot = next(i + 1 for i, s in enumerate(txt) if s.startswith("**Бутстрап**"))
BUM, GOD = set(M.BUMAGI), {str(g) for g in range(2017, 2027)}


def schet(period, filtr, vid):
    kl = [k for k in MOE if k[0] == period and k[1] == filtr and ((k[2] in BUM) if vid == "бумага" else (k[2] in GOD and k[2] != "2026"))]
    ds = [MOE[k]["D"] for k in kl]
    return [sum(d <= 2 for d in ds), sum(d <= 3 for d in ds), sum(d <= 5 for d in ds), len(ds)]


n_tab = 0
for t in T.tablicy(f"{M.ITOG2}/ITOG.md"):
    if not n6 <= t["stroka"] < nboot:
        continue
    period = "do0302" if t["stroka"] > nper else "do2025"
    sh = t["shapka"]
    n_tab += 1
    for n, y in t["stroki"]:
        if sh[1] == "исключения":
            for k, v in enumerate(schet(period, y[0], y[1]), 2):
                S.chislo(fi, n, f"{period} {y[0]} {y[1]} {sh[k]}", y[k], v)
        else:
            m = MOE[(period, y[0], y[1])]
            for k, kl in ((2, "F1"), (3, "F5"), (4, "F22"), (5, "D")):
                S.chislo(fi, n, f"{period} {y[0]} без {y[1]} {sh[k]}", y[k], m[kl])
assert n_tab == 6, n_tab

# P_d таблицы 4 и 5
F3 = {h: FK.fakty(h) for h in M.GORIZONTY}
for t, period in ((tt[3], "do2025"), (tt[4], "do0302")):
    for n, y in t["stroki"]:
        if y[0] == "все 17":
            fz = {f"F{h}": float(stroki_poter(h, period, True).groupby("ticker")["loss"].mean().mean()) for h in M.GORIZONTY}
            ot = [M.otkl(fz[f"F{h}"], M.CEL_FULL[h]) for h in M.GORIZONTY] + [M.otkl(float(test_bumagi(h, True).mean()), M.CEL_TEST[h]) for h in M.GORIZONTY]
            m = dict(fz, D=max(abs(x) for x in ot))
        else:
            m = MOE[(period, "с фильтром", y[0])]
        for k, kl in ((1, "F1"), (2, "F5"), (3, "F22"), (4, "D")):
            S.chislo(fajl, n, f"{period} без {y[0]} {t['shapka'][k]}", y[k], m[kl])
o1 = S.itog("P_d_ustojchivost.md и ITOG.md раздел 6 (без бутстрапа)")
for period in ("do2025", "do0302"):
    print(f"{period}: без бумаги, с фильтром — D ≤ 2 / 3 / 5 %: {schet(period, 'с фильтром', 'бумага')}; без года: {schet(period, 'с фильтром', 'год')}; наибольшая D без бумаги: " +
          max(((MOE[(period, 'с фильтром', b)]['D'], b) for b in M.BUMAGI))[1])
ns = next(i + 1 for i, s in enumerate(txt) if s.startswith("**Соседние клетки**"))
if "в ±2 % — 2 из 15, в ±3 % — 4 из 15" not in txt[ns - 1]:
    bad(f"ITOG.md:{ns}: доли соседей")
print(f"расхождений: {len(osh) + o1}")
if osh or o1:
    print("G7 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G7 OK")
