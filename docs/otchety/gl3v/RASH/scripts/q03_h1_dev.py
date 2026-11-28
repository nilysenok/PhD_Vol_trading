"""Вопрос 3: почему М17 dev гибрида h1 — 0,2809 (STAT/DM_TEKUSHCHIE.csv) и 0,2725 (STAT/FINAL_ZH1.csv).

Ответ проверяется по рядам: DM_TEKUSHCHIE берёт `T4.F.h1.parquet` (цикл 1), FINAL_ZH1 — столбец `f_F` файла `T4C4K.full_h1.parquet` (цикл 2/4, D1 над B0 = L).
Выход: RASH/Q03_H1_DEV.csv. Код возврата 0 — все утверждения подтверждены.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import rash_common as C  # noqa: E402

T4 = C.R / "T4"
k = C.keys_fix()
c4 = C.read(C.KEYS_FIX)
dev4 = c4[pd.to_datetime(c4["tp"]).dt.year <= C.DEV_END]
a = C.frame(T4 / "T4.F.h1.parquet")  # ряд DM_TEKUSHCHIE (stat/tek_rows.py:35)
b0 = C.frame(T4 / "T4.B0.h1.parquet")  # B0 цикла 1
rows, fails = [], []


def row(label, d, col, src):
    rows.append({"ряд": label, "файл": src, "строк": len(d), "бумаг": d["ticker"].nunique(), "М17 dev": round(C.m17(d, col), 6)})


row("T4.F.h1 (DM_TEKUSHCHIE «гибрид»)", a, "f", "data/regen/gl3v/T4/T4.F.h1.parquet")
row("T4.B0.h1 (B0 цикла 1)", b0, "f", "data/regen/gl3v/T4/T4.B0.h1.parquet")
for col, lab in (("f_F", "T4C4K f_F (FINAL_ZH1 «гибрид»)"), ("f_B0", "T4C4K f_B0 = L рекомендованной версии"), ("f_H", "T4C4K f_H"),
                 ("f_X", "T4C4K f_X"), ("f_L", "T4C4K f_L")):
    row(lab, dev4, col, "data/regen/gl3v/T4/T4C4K.full_h1.parquet, t+ <= 2021")
# те же ключи, что у T4.F.h1: пересечение по (date, ticker)
m = a.merge(dev4[["date", "ticker", "f_F", "f_B0", "rv"]], on=["date", "ticker"], suffixes=("", "_k"))
same_keys = len(m) == len(a) == len(dev4)
mb = a.merge(b0, on=["date", "ticker"], suffixes=("", "_b0"))
ident = float(np.abs(mb["f"] - mb["f_b0"]).max()) if len(mb) == len(a) else float("nan")
rows.append({"ряд": "проверка: ключи T4.F.h1 = dev-ключи FIX (1 = да)", "файл": "", "строк": len(m), "бумаг": 17, "М17 dev": float(same_keys)})
rows.append({"ряд": "проверка: max |T4.F.h1 - T4.B0.h1|", "файл": "", "строк": len(mb), "бумаг": 17, "М17 dev": ident})
rows.append({"ряд": "проверка: max |f(T4.F.h1) - f_F(C4K)| / f_F", "файл": "", "строк": len(m), "бумаг": 17,
             "М17 dev": float((np.abs(m["f"] - m["f_F"]) / m["f_F"]).max())})
if not same_keys:
    fails.append("ключи разные")
if ident != 0.0:
    fails.append("T4.F.h1 не равен T4.B0.h1")
if abs(C.m17(a, "f") - 0.28090988) > 1e-6 or abs(C.m17(dev4, "f_F") - 0.27254310) > 1e-6:
    fails.append("числа 0,2809 / 0,2725 не воспроизведены")
out = pd.DataFrame(rows)
print(out.to_string(index=False))
C.write_csv(out, "Q03_H1_DEV.csv")
print("FAIL " + "; ".join(fails) if fails else "OK: 0,2809 = F цикла 1 (≡ B0 цикла 1, цепочка пуста); 0,2725 = F цикла 2/4 (D1 над B0 = L рекомендованной версии)")
sys.exit(1 if fails else 0)
