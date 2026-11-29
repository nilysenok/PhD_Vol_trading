"""Р5-VER7 (б): резерв (HAR-C на h5, LightGBM на h22) нигде не подписан достижением гибрида. Просмотр всех 21 изменённых файлов + FINAL_ZH7/FINAL.md.
Строки с «резерв», «HAR-C», 0,6106, 0,4050 разбираются: допустимы с маркером (справочно / не достижение / не входит / расчёта нет / (47) / резерв = модель);
остальные печатаются для чтения глазами. Отдельно: числа резерва (0,6106 full; 0,4050 тест 2019; 0,3708 dev) не стоят в столбце гибрида 3.6/3.8/рис. 3.8.
Запуск: python3 -W ignore y8_reserve.py"""
import re
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

OT = C.OT
FILES = """FIG/FIG_ITOG_3.8.csv PRES/PRES_INDEX.md PRES/SLAJD_13.md PRES/SLAJD_14.md PRES/SLAJD_16.md PRES/SLAJD_25.md PRES/SLAJD_3.md PRES/SLAJD_4.md PRES/SLAJD_5.md PRES/SLAJD_7.md
TAB/TAB_ITOG_3.5.md TAB/TAB_ITOG_3.6.csv TAB/TAB_ITOG_3.6.md TAB/TAB_ITOG_3.7.csv TAB/TAB_ITOG_3.7.md TAB/TAB_ITOG_3.8.csv TAB/TAB_ITOG_3.8.md TAB/TAB_ITOG_3.8_63.csv TAB/TAB_ITOG_B8_TICKERS.csv TAB/TAB_ITOG_BLOCKS.md""".split()
OKM = re.compile(r"справочно|не достижени|в достижения не входит|в достижение целей не входит|не входит|расчёта нет|\(47\)|резерв = LightGBM|резерв = HAR-C|не подтверждён|не построен|не подавать", re.I)
TRIG = re.compile(r"резерв|HAR-C|0[,.]6106|0[,.]4050", re.I)
tot = flagged = 0
for f in FILES:
    for i, ln in enumerate((OT / f).read_text(encoding="utf-8").splitlines(), 1):
        if TRIG.search(ln):
            tot += 1
            if not OKM.search(ln):
                flagged += 1
                print(f"[без маркера] {f}:{i}: {ln[:230]}")
print(f"строк с упоминанием резерва: {tot}; без маркера: {flagged}")
# числа резерва в столбце «Гибрид»
t6 = pd.read_csv(OT / "TAB/TAB_ITOG_3.6.csv")
v = float(t6[(t6.строка == "Гибрид") & (t6.столбец == "H = 5")]["итоговый"].iloc[0])
print("3.6 гибрид h5 итог", v, "— это не 0,6106 (резерв на своих ключах) и не 0,6136 (резерв на общих ключах)")
f8 = pd.read_csv(OT / "FIG/FIG_ITOG_3.8.csv")
print("FIG 3.8 гибрид: полная_М17", sorted(set(f8[f8["ряд"] == "Гибрид"]["полная_М17_табл_3.6"])), "версия:", f8[f8["ряд"] == "Гибрид"]["версия"].iloc[0])
# 3.5 (тест 2019): h5 — резерв HAR-C; в «первое место» не входит (первое место h5 = LSTM)
t5 = pd.read_csv(OT / "TAB/TAB_ITOG_3.5.csv")
r = t5[(t5.строка == "первое место") & (t5.столбец == "H = 5")].iloc[0]
print("3.5 первое место h5:", r["итоговый"], "| пояснение:", r["объяснение"][:120])
r = t5[(t5.строка == "Гибрид") & (t5.столбец == "H = 5")].iloc[0]
print("3.5 гибрид h5 статус:", r["статус"], "| объяснение:", r["объяснение"][:140])
# В11: цель гибрида h5 не достигнута, и подпись без «достигнута»
txt = (OT / "TAB/TAB_ITOG_BLOCKS.md").read_text(encoding="utf-8")
print([ln for ln in txt.splitlines() if ln.startswith("| Гибрид | 5 |")])
