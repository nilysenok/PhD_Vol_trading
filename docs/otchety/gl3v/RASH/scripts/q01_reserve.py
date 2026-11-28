"""Вопрос 1: почему резерв гибрида h22 — LightGBM T3c3.F3 (М17 full 0,9280), а не HAR-J FINAL (0,9137).

Считает М17 dev (t+ <= 2021) и full, по годам даты прогноза, для трёх каналов h22 цикла 4: H = HAR-J T1-FULL-FINAL, X = XGBoost T2U.Kv (3 зерна),
L = LightGBM T3c3.F3 (геом. среднее зёрен, один файл). Правило выбора B0 — толкование (57): по М17 dev (C4_CARD.md, разд. 1), не по full.
Выход: RASH/Q01_RESERVE_H22.csv; rc 0 — dev выбирает L, full выбирает H, числа совпали с FIX_h22.json до четырёх знаков.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

G = C.ROOT / "docs/otchety/gl3v"
FIX = {v["series_id"]: v for v in json.loads((G / "FIX/FIX_h22.json").read_text(encoding="utf-8"))["versions"]}
raw = C.read(C.R / "T1/T1-FULL-FINAL_h22.parquet")  # t_plus h22 — столбец файла HAR-J
H = raw.rename(columns={"y": "rv", "F": "F_", "f": "f"})[["date", "ticker", "rv", "f", "t_plus"]]
H = H[(H["date"] >= "2017-01-01") & (H["rv"] > 0)]  # 2016 — прогрев; RV(h22) = 0 — QLIKE не определён
keys = H[["date", "ticker", "t_plus"]].rename(columns={"t_plus": "tp"}).assign(tp=lambda d: pd.to_datetime(d["tp"]))
L = C.frame(C.R / "T3/T3c3.F3.full.h22.s0.parquet")
L = L.merge(keys[["date", "ticker"]], on=["date", "ticker"])
H = H[["date", "ticker", "rv", "f"]]
rows, fails = [], []


def block(name, d):
    d = d.merge(keys, on=["date", "ticker"])
    dev = d[d["tp"].dt.year <= C.DEV_END]
    r = {"канал": name, "строк full": len(d), "строк dev": len(dev), "М17 dev": round(C.m17(dev), 4), "М17 full": round(C.m17(d), 4)}
    for y in range(2017, 2026):
        s = d[d["date"].dt.year == y]
        r[f"М17 {y}"] = round(C.m17(s), 4)
    return r


rows.append(block("H: HAR-J T1-FULL-FINAL", H))
rows.append(block("L: LightGBM T3c3.F3", L))
out = pd.DataFrame(rows)
print(out.T.to_string(header=False))
h, l = rows[0], rows[1]
fix_h = FIX["T1-FULL-FINAL"]["numbers"]
fix_l = FIX["T3c3.F3"]["numbers"]
print(f"FIX_h22.json: HAR-J m17_dev {fix_h['m17_dev']:.4f} m17_full_raw {fix_h['m17_full_raw']:.4f}; LightGBM m17_dev {fix_l['m17_dev']:.4f} m17_full_raw {fix_l['m17_full_raw']:.4f}")
if not (l["М17 dev"] < h["М17 dev"]):
    fails.append("на dev L не лучше H")
if not (h["М17 full"] < l["М17 full"]):
    fails.append("на full H не лучше L")
for a, b, lab in ((h["М17 dev"], fix_h["m17_dev"], "H dev"), (l["М17 dev"], fix_l["m17_dev"], "L dev"), (h["М17 full"], fix_h["m17_full_raw"], "H full"),
                  (l["М17 full"], fix_l["m17_full_raw"], "L full")):
    if abs(a - b) > 6e-5:
        fails.append(f"{lab}: пересчёт {a} против FIX {b:.4f}")
diff = {y: round(l[f"М17 {y}"] - h[f"М17 {y}"], 4) for y in range(2017, 2026)}
print("М17(L) − М17(H) по годам:", diff)
rows.append({"канал": "L − H", **{k: round(l[k] - h[k], 4) for k in l if k.startswith("М17")}})
C.write_csv(pd.DataFrame(rows), "Q01_RESERVE_H22.csv")
print("FAIL " + "; ".join(fails) if fails else "OK: по dev (2017–2021) L лучше H, по full H лучше L; B0 выбран по dev (57), резерв = F цикла 4 ≡ B0 = L (67)")
sys.exit(1 if fails else 0)
