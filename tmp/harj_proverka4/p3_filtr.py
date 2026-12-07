"""П4, G6: фильтр больших прогнозов — раздел 5 ITOG2/ITOG.md, PRILOZHENIE/P_g_filtr.md, PERIOD_FILTR.csv, PERIOD_FILTR_GODA.csv.

Мои числа — из моих рядов (главный скрипт): число строк, замен, доля замен, М17 с фильтром и без замен (вариант «А»:
замена остаётся только там, где прогноз в шкале формы не конечный или не положительный).
Правило: мои флаги замен равны флагам рядов пакета (G4), значит правило пакета = правило моего кода:
ниже min или выше 1,25 * max цели обучения бумаги и якоря -> среднее цели обучения (в шкале формы, степень 0,625).
Дополнительно печатается разбивка замен по причинам (выше верхней границы / ниже нижней) — у меня ряд до фильтра сохранён.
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
F = {h: FK.fakty(h) for h in M.GORIZONTY}
S = T.Sverka()


def stroka(h, metka):
    f = F[h]
    m = metka.strip()
    if re.fullmatch(r"20\d\d", m):
        return f["god"][int(m)]
    if m.startswith("янв–фев"):
        return f["god"][2026]
    if m.startswith("до 2025"):
        return f["do2025"]
    if m.startswith("до 03.02"):
        return f["do0302"]
    raise SystemExit(f"неизвестная строка «{metka}»")


KARTA = {"строк": "strok", "замен": "zamen", "замен, %": "dolya", "rv≤0": "rv0", "М17 с": "m17", "М17 без": "bez", "с ф.": "m17", "без": "bez"}

# ---- ITOG.md, раздел 5
fajl = "ITOG2/ITOG.md"
txt = open(f"{M.ITOG2}/ITOG.md", encoding="utf-8").read().split("\n")
n5 = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 5. "))
n6 = next(i + 1 for i, s in enumerate(txt) if s.startswith("## 6. "))
nt = 0
for t in T.tablicy(f"{M.ITOG2}/ITOG.md"):
    if not n5 <= t["stroka"] < n6:
        continue
    nt += 1
    sh = t["shapka"]
    for n, y in t["stroki"]:
        if sh[0] == "h":
            h, r, k0 = int(y[0]), stroka(int(y[0]), y[1]), 2
        else:
            h = {"h1": 1, "h5": 5, "h22": 22}[sh[0]]
            r, k0 = stroka(h, y[0]), 1
        for k in range(k0, len(sh)):
            S.chislo(fajl, n, f"h{h} {y[k0 - 1]} {sh[k]}", y[k], r[KARTA[sh[k]]])
assert nt == 5, nt

# ---- P_g_filtr.md
fajl = "PRILOZHENIE/P_g_filtr.md"
tt = T.tablicy(f"{H}/{fajl}")
assert len(tt) == 4
for n, y in tt[0]["stroki"]:
    m = re.fullmatch(r"h(\d+) (.+)", y[0])
    r = stroka(int(m.group(1)), m.group(2))
    for k in range(1, len(y)):
        S.chislo(fajl, n, f"{y[0]} {tt[0]['shapka'][k]}", y[k], r[KARTA[tt[0]["shapka"][k]]])
for t, h in zip(tt[1:], M.GORIZONTY):
    assert f"горизонт h{h}" in t["pered"][-1][1]
    for n, y in t["stroki"]:
        r = stroka(h, y[0])
        for k in range(1, len(y)):
            S.chislo(fajl, n, f"h{h} {y[0]} {t['shapka'][k]}", y[k], r[KARTA[t["shapka"][k]]])
o1 = S.itog("ITOG.md раздел 5 и P_g_filtr.md")

# ---- csv полной точности
hud = 0.0
c1 = pd.read_csv(f"{M.ITOG2}/PERIOD_FILTR.csv", comment="#")
for _, r in c1.iterrows():
    m = stroka(int(r["h"]), r["период"])
    assert (int(r["прогнозов"]), int(r["замен"]), int(r["строк_rv_не_больше_0"])) == (m["strok"], m["zamen"], m["rv0"]), r.to_dict()
    hud = max(hud, abs(r["доля_замен_%"] - m["dolya"]), abs(r["М17_с_фильтром"] - m["m17"]), abs(r["М17_без_замен_А"] - m["bez"]))
c2 = pd.read_csv(f"{M.ITOG2}/PERIOD_FILTR_GODA.csv", comment="#")
for _, r in c2.iterrows():
    m = stroka(int(r["h"]), str(r["год"]))
    assert (int(r["строк"]), int(r["замен"])) == (m["strok"], m["zamen"]), r.to_dict()
    hud = max(hud, abs(r["доля_замен_%"] - m["dolya"]), abs(r["М17_с_фильтром"] - m["m17"]), abs(r["М17_без_замен_А"] - m["bez"]))
print(f"PERIOD_FILTR.csv ({len(c1)} строк) и PERIOD_FILTR_GODA.csv ({len(c2)} строк): счётчики равны, наибольшее расхождение чисел {hud:.2e}")

# ---- правило: что видно по моему ряду до фильтра
print("разбивка замен (мой ряд до фильтра z сохранён): h / период / всего / выше 1,25·max / ниже min / не конечных")
for h in M.GORIZONTY:
    for im, d in (("2017–2025", F[h]["a"]), ("янв–фев 2026", F[h]["y"]), ("тест 2019 (2018–2019)", F[h]["t"])):
        v, nz, nk = int(d["verh"].sum()), int(d["niz"].sum()), int((~np.isfinite(d["z"])).sum())
        assert v + nz + nk == int(d["repl"].sum())
        print(f"  h{h} {im}: {int(d['repl'].sum())} / {v} / {nz} / {nk}")
    a = F[h]["a"]
    zm = a[a["repl"]]
    # значение замены: одно на бумагу и якорь, равно (среднее цели обучения в шкале формы)^(1/0,625)
    ob = pd.read_csv(f"{M.OUT}/moj_obuchenie_full_h{h}.csv").set_index(["ticker", "Y"])
    mu = ob.loc[list(zip(zm["ticker"], zm["step"])), "mu"].to_numpy()
    assert np.allclose(zm["f"].to_numpy(), mu ** (1.0 / M.LAM), rtol=1e-12)
    koren = np.abs(zm["f"].to_numpy() / mu ** 2 - 1.0).min() if len(zm) else float("nan")
    print(f"  h{h}: у всех {len(zm)} замен F = (среднее цели обучения в шкале формы)^(1/0,625); от формулы «F = mu²» (форма «корень») отличается не менее чем на {100 * koren:.0f} %")
niz_ot = sum(int((F[h]["a"]["niz"] & (F[h]["a"]["z"] <= 0)).sum()) for h in M.GORIZONTY)
print(f"замен «ниже min» при неположительном прогнозе (2017–2025, три горизонта): {niz_ot}")
if o1 or hud > 1e-9:
    print("G6 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G6 OK (числа); формулировка правила — см. отчёт")
