"""Р4-V3 (повтор 14:4x): табл. 3.7 — М17 гибрида и базы, Δ %, база (id, КЛ) против FINAL_ZH1.csv/ТАБ; T1S.S1 h1 (DM_TEKUSHCHIE): dev и full.
Запуск: python3 -W ignore v14_t37m17.py (из каталога скрипта)."""
import re

import numpy as np
import pandas as pd

import v3_core as C
import v8_dm as V

TAB = C.TAB
t = pd.read_csv(TAB / "TAB_ITOG_3.7.csv")
zh = pd.read_csv(C.R / "docs/otchety/gl3v/STAT/FINAL_ZH1.csv")
MAP = {"GJR-GARCH (M7-GJRZ)": "GJR-GARCH", "GRU (M7)": "GRU", "LSTM (M7)": "LSTM"}


def num(x):
    return float(x.replace(",", "."))


bad = tot = 0
for _, r in t.iterrows():
    if "DM (HLN" not in r["столбец"]:
        continue
    h = int(r["строка"].split("=")[1].split(":")[0])
    m = MAP.get(r["строка"].split(": ", 1)[1], r["строка"].split(": ", 1)[1])
    note = r["объяснение"]
    mm = re.search(r"М17 гибрида ([\d,]+), базы ([\d,]+), Δ (-?[\d,]+) %", note)
    ta, tb, td = (num(x) for x in mm.groups())
    hb, hf = V.hybrid(h)
    fh = C.loss_frame(hb, hf)
    bb, bf = V.base_series(m, h)
    fb = C.loss_frame(bb, bf)
    k = C.common_keys([fh, fb])
    a, b = C.m17(C.restrict(fh, k)), C.m17(C.restrict(fb, k))
    d = (b - a) / b * 100
    ok = abs(a - ta) < 6e-4 * max(1, ta) and abs(b - tb) < 6e-4 * max(1, tb) and abs(d - td) < 6e-3 * max(1, abs(td))
    # база (id, КЛ) из заметки против FINAL_ZH1 (только основное семейство) и моей карты EXACT
    bn = re.search(r"база: ([^;]+?)(?:;|$)", note).group(1)
    extra = ""
    if m in ("HAR-J", "XGBoost", "LightGBM"):
        z = zh[(zh.h == h) & (zh.window == "full") & zh.base.str.startswith(m)].iloc[0]
        sid, kl = V.EXACT[(h, m)]
        okid = z.base_id == sid and bn.startswith(f"{m}: {sid} ({z.base_kl})") and (kl is None or z.base_kl == kl)
        extra = f" id {z.base_id}/{z.base_kl} карта {sid}/{kl} -> {okid}"
        ok = ok and okid
        # FINAL_ZH1 числа
        ok = ok and abs(z.m17_base - b) < 6e-4 * max(1, b) and abs(z.m17_new - a) < 6e-4 * max(1, a)
    tot += 1
    bad += not ok
    print(("OK  " if ok else "РАСХ"), f"h{h} {m}: таблица {ta}/{tb}/{td}; моё {a:.4f}/{b:.4f}/{d:.3f}{extra}")
print("строк", tot, "расхождений", bad)

# T1S.S1 h1: dev и full М17
v = C.ver(1, "T1S.S1", "KL1")
bb, bf = C.load_ver(v)
fb = C.loss_frame(bb, bf)
hb, hf = V.hybrid(1)
fh = C.loss_frame(hb, hf)
for name, lo, hi in (("dev 2017-2021", "2017-01-01", "2021-12-31"), ("full 2017-2025", "2017-01-01", "2025-12-31")):
    x = fb[(fb.date >= lo) & (fb.date <= hi)]
    y = fh[(fh.date >= lo) & (fh.date <= hi)]
    k = C.common_keys([x, y])
    print(name, "T1S.S1 М17 свои", round(C.m17(x), 6), "общие с гибридом", round(C.m17(C.restrict(x, k)), 6),
          "гибрид общие", round(C.m17(C.restrict(y, k)), 6), "дат", x.date.nunique(), "строк", len(x))
