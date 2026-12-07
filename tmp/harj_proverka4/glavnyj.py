"""П4 (блок 12), G1: девять чисел базовой HAR-J своим кодом от панели и расхождение с пакетом.

Запуск из корня копии: OMP_NUM_THREADS=2 python3 tmp/harj_proverka4/glavnyj.py
Один запуск = 3 прогона full (2017–2025 и якорь 2026 в одном проходе, по горизонту) + 3 акта теста 2019.
Сверка: ITOG2/PERIOD_CHISLA.csv (полная точность), первая строка ITOG2/ITOG.md (6 знаков).
Ряды сохраняются в tmp/harj_proverka4/out/ — вход остальных скриптов.

Предупреждения numpy «encountered in matmul» (сборка numpy на Accelerate выдаёт их на конечных данных) отключены;
вместо них скрипт сам считает и печатает число не конечных прогнозов до фильтра (должно быть 0).
"""
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*encountered in matmul")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moj as M

os.makedirs(M.OUT, exist_ok=True)
df = M.panel()
print(f"панель: {len(df)} строк, 17 бумаг, даты {df['date'].min().date()} — {df['date'].max().date()} (позже 03.02.2026 не читалось)")

moi, nekon = {}, 0
for h in M.GORIZONTY:
    vse, s1 = M.full(df, h, range(2017, 2027))
    t19, s2 = M.test2019(df, h)
    a = vse[vse["step"] <= 2025].reset_index(drop=True)
    y26 = vse[vse["step"] == 2026].reset_index(drop=True)
    nekon += int((~np.isfinite(vse["z"])).sum() + (~np.isfinite(t19["z"])).sum())
    assert (vse["tp"] <= M.KONEC).all() and (vse["date"] <= M.KONEC).all()
    # обучение якоря Y не видит дат после конца Y-2; цель обучения закрыта до 01.01.Y
    assert (s1["obuch_do"].dt.year <= s1["Y"] - 2).all() and (s1["cel_do"].dt.year <= s1["Y"] - 1).all()
    assert (s2["obuch_do"] <= pd.Timestamp("2017-12-31")).all() and (s2["cel_do"] <= pd.Timestamp("2017-12-31")).all()
    a.to_parquet(f"{M.OUT}/moj_full_h{h}.parquet", index=False)
    y26.to_parquet(f"{M.OUT}/moj_y2026_h{h}.parquet", index=False)
    t19.to_parquet(f"{M.OUT}/moj_t2019_h{h}.parquet", index=False)
    s1.to_csv(f"{M.OUT}/moj_obuchenie_full_h{h}.csv", index=False)
    s2.to_csv(f"{M.OUT}/moj_obuchenie_t2019_h{h}.csv", index=False)
    moi[("full", h)] = M.m17(a, range(2017, 2026))
    moi[("test", h)] = M.m17(t19, [2019])
    moi[("do0302", h)] = M.m17(vse, range(2017, 2027))
    y17 = s1[s1["Y"] == 2017]["n"]
    print(f"h{h}: якорь 2017 — пар на регрессию {int(y17.min())}–{int(y17.max())}; тест 2019 учится {s2['obuch_ot'].min().date()} — {s2['obuch_do'].max().date()}; якорь 2026 учится до {s1[s1['Y'] == 2026]['obuch_do'].max().date()}")
print(f"не конечных прогнозов до фильтра: {nekon}")

# пакет: csv полной точности
pc = pd.read_csv(f"{M.ITOG2}/PERIOD_CHISLA.csv", comment="#")
paket = {}
for h in M.GORIZONTY:
    f = pc[(pc["h"] == h) & (pc["число"] == "full")].iloc[0]
    paket[("full", h)], paket[("do0302", h)] = float(f["до_2025"]), float(f["до_03.02.2026"])
    t = pc[(pc["h"] == h) & (pc["число"] != "full")]
    assert len(t) == 1, list(pc["число"].unique())
    paket[("test", h)] = float(t.iloc[0]["до_2025"])

# пакет: первая строка ITOG.md и таблица периода до 03.02.2026 (6 знаков)
txt = open(f"{M.ITOG2}/ITOG.md", encoding="utf-8").read()
perv = txt.splitlines()[0]
m1 = re.search(r"full h1 / h5 / h22 = ([\d.]+) / ([\d.]+) / ([\d.]+); тест 2019 \(отдельный прогон\) = ([\d.]+) / ([\d.]+) / ([\d.]+)", perv)
assert m1, "первая строка ITOG.md не разобрана"
itog = {("full", 1): m1.group(1), ("full", 5): m1.group(2), ("full", 22): m1.group(3), ("test", 1): m1.group(4), ("test", 5): m1.group(5), ("test", 22): m1.group(6)}
blok = txt.split("Чтение А, период 2017 — 03.02.2026")[1].split("D и планки")[0]
for h in M.GORIZONTY:
    itog[("do0302", h)] = re.search(rf"\| h{h} full \| [\d.]+ \| ([\d.]+) \|", blok).group(1)

zayav = {("full", 1): "0.482459", ("full", 5): "0.729579", ("full", 22): "0.901400", ("test", 1): "0.298536", ("test", 5): "0.407206", ("test", 22): "0.462513",
         ("do0302", 1): "0.483852", ("do0302", 5): "0.728382", ("do0302", 22): "0.901050"}
imya = {"full": "full 2017–2025", "test": "тест 2019", "do0302": "full до 03.02.2026"}
print()
print("ДЕВЯТЬ ЧИСЕЛ (моё / пакет csv / ITOG.md / расхождение с csv)")
hudshee, oshibok = 0.0, 0
for k in ("full", "test", "do0302"):
    for h in M.GORIZONTY:
        d = moi[(k, h)] - paket[(k, h)]
        hudshee = max(hudshee, abs(d))
        ok6 = f"{moi[(k, h)]:.6f}" == itog[(k, h)] == zayav[(k, h)]
        oshibok += (not ok6) + (abs(d) > 1e-9)
        cel = M.CEL_TEST[h] if k == "test" else M.CEL_FULL[h]
        print(f"{imya[k]:<19} h{h:<2} {moi[(k, h)]:.6f} | {paket[(k, h)]:.6f} | {itog[(k, h)]} | {d:+.2e} | откл. от цели {M.otkl(moi[(k, h)], cel):+.2f} % | {'равно' if ok6 else 'РАСХОЖДЕНИЕ'}")
D25 = max(abs(M.otkl(moi[("full", h)], M.CEL_FULL[h])) for h in M.GORIZONTY)
DT = max(abs(M.otkl(moi[("test", h)], M.CEL_TEST[h])) for h in M.GORIZONTY)
D26 = max(abs(M.otkl(moi[("do0302", h)], M.CEL_FULL[h])) for h in M.GORIZONTY)
print(f"D до 2025: {max(D25, DT):.6f} %; D до 03.02.2026: {max(D26, DT):.6f} % (пакет: 1.428205 и 1.570017)")
print(f"наибольшее расхождение с PERIOD_CHISLA.csv: {hudshee:.2e}; расхождений: {oshibok}")
print("прогонов full за запуск: 3 (по горизонту; якоря 2017–2026); актов теста 2019: 3")
if oshibok or nekon or f"{max(D25, DT):.6f}" != "1.428205" or f"{max(D26, DT):.6f}" != "1.570017":
    print("G1 НЕ ЗАКРЫТ")
    sys.exit(1)
print("G1 OK")
