"""Вопрос 4: какой ряд стоит в столбце «Текущий результат: full 2017–2025 (М17)» сводки SVOD.md, и какой ряд — «М17 старой (печатной) модели».

Для каждой пары (модель, h): id ряда, откуда взято число, число в SVOD.md, число пересчёта из файлов (M17_ALL.csv, FIX_h*.json, ряд T4C4K) и печатный ряд
старой программы (`har_pr`, `xgb_pr`, `lgb_pr`, `hyb_pr`: `moex_volatility/results/final/data/predictions_walkforward/*_annual.parquet`) с его М17 из M17_ALL.csv.
Выход: RASH/Q04_M17_IDS.csv; rc 0 — число SVOD совпало с пересчётом (до трёх знаков) во всех 21 ячейке.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

G = C.ROOT / "docs/otchety/gl3v"
M = pd.read_csv(G / "M17/M17_ALL.csv")
M = M[M["window"] == "full"].set_index(["model", "h"])
FIX = {h: {v["series_id"]: v for v in json.loads((G / f"FIX/FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]} for h in (1, 5, 22)}
c4 = C.read(C.KEYS_FIX)
HYB1 = C.m17(c4, "f_F")  # гибрид h1: T4C4K.full_h1, столбец f_F, 39 488 ключей FIX
C2F = pd.read_csv(G / "T4/C2/C2_FULL.csv").set_index("series")["m17_full"]
# (модель SVOD, h) -> (id ряда, источник числа, функция числа, печатный ряд)
SRC = {}
for h in (1, 5, 22):
    SRC[("GJR-GARCH", h)] = ("gjrz", "M17_ALL.csv model=gjrz", lambda h=h: M.loc[("gjrz", h), "M17"], None)
    SRC[("LSTM", h)] = ("lstm", "M17_ALL.csv model=lstm", lambda h=h: M.loc[("lstm", h), "M17"], None)
    SRC[("GRU", h)] = ("gru", "M17_ALL.csv model=gru", lambda h=h: M.loc[("gru", h), "M17"], None)
    SRC[("HAR-J", h)] = ("T1-FULL-FINAL", "M17_ALL.csv model=t1_final", lambda h=h: M.loc[("t1_final", h), "M17"], "har_pr")
SRC[("HAR-C (модификация HAR-J)", 5)] = ("T1-C3-HARC-F", "M17_ALL.csv model=T1-C3-HARC-F", lambda: M.loc[("T1-C3-HARC-F", 5), "M17"], None)
SRC[("XGBoost", 1)] = ("T2-FULL", "M17_ALL.csv model=t2", lambda: M.loc[("t2", 1), "M17"], "xgb_pr")
SRC[("XGBoost", 5)] = ("T2U.Kv.r2", "M17_ALL.csv model=T2U.Kv.r2", lambda: M.loc[("T2U.Kv.r2", 5), "M17"], "xgb_pr")
SRC[("XGBoost", 22)] = ("T2U.Kv", "M17_ALL.csv model=T2U.Kv", lambda: M.loc[("T2U.Kv", 22), "M17"], "xgb_pr")
SRC[("LightGBM", 1)] = ("T3c5.F2f", "FIX_h1.json m17_full_raw", lambda: FIX[1]["T3c5.F2f"]["numbers"]["m17_full_raw"], "lgb_pr")
SRC[("LightGBM", 5)] = ("US.L4", "FIX_h5.json m17_full_raw", lambda: FIX[5]["US.L4"]["numbers"]["m17_full_raw"], "lgb_pr")
SRC[("LightGBM", 22)] = ("T3c3.F3", "M17_ALL.csv model=T3c3.F3", lambda: M.loc[("T3c3.F3", 22), "M17"], "lgb_pr")
SRC[("Гибрид", 1)] = ("T4C4K.full_h1 столбец f_F (D1 над B0 = L)", "ряд T4C4K.full_h1.parquet, пересчёт скриптом", lambda: HYB1, "hyb_pr")
SRC[("Гибрид", 5)] = ("резерв = HAR-C + КЛ1 (T1-C3-HARC, F цикла 4 ≡ B0)", "T4/C2/C2_FULL.csv series=F", lambda: C2F["F"], "hyb_pr")
SRC[("Гибрид", 22)] = ("резерв = LightGBM T3c3.F3 (F цикла 4 ≡ B0)", "M17_ALL.csv model=T3c3.F3", lambda: M.loc[("T3c3.F3", 22), "M17"], "hyb_pr")
rows, fails = [], []
text = (G / "SVOD/SVOD.md").read_text(encoding="utf-8")
for ln in text.splitlines():
    c = [x.strip() for x in ln.split("|")]
    mm = re.match(r"h=(\d+)", c[2]) if len(c) > 8 else None
    if not mm or (c[1], int(mm.group(1))) not in SRC:
        continue
    h = int(mm.group(1))
    sid, src, fn, pr = SRC[(c[1], h)]
    val = float(fn())
    svod = float(c[6].replace(",", "."))
    pm17 = float(M.loc[(pr, h), "M17"]) if pr else None
    pd1 = float(M.loc[(pr, h), "D1"]) if pr else None
    ok = abs(round(val, 3) - svod) < 5e-4
    rows.append({"модель": c[1], "h": h, "id ряда «текущий результат»": sid, "источник числа": src, "М17 full пересчёт": round(val, 4), "SVOD.md": svod,
                 "совпало": ok, "печатный ряд": pr or "—", "М17 печатного ряда": None if pm17 is None else round(pm17, 4),
                 "D1 печатного ряда": None if pd1 is None else round(pd1, 4), "печать диссертации (SVOD)": c[3]})
    if not ok:
        fails.append((c[1], h, val, svod))
out = pd.DataFrame(rows)
print(out.drop(columns=["источник числа", "печать диссертации (SVOD)"]).to_string(index=False))
C.write_csv(out, "Q04_M17_IDS.csv")
print(f"строк {len(out)} из 22 ячеек SVOD (GJR, LSTM, GRU, HAR-J, XGBoost, LightGBM, Гибрид × 3 h + HAR-C h5)")
print(f"FAIL расхождения {fails}" if fails or len(out) != 22 else "OK: число каждой ячейки SVOD «Текущий результат: full (М17)» воспроизведено из указанного ряда")
sys.exit(1 if fails or len(out) != 22 else 0)
