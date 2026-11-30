"""VERIFY_S7B (G9, дополнение): регистрация до счёта — время строки reg против времени решения (decisions*.json) и времени файла ряда; реестр только дополняется (дубли id). Запуск: python3 -W ignore vreg.py -> reg_order_s7b.csv"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
D = ROOT / "docs/otchety/gl3v"
RG = ROOT / "data/regen/gl3v"
R = pd.read_csv(D / "REESTR.csv", dtype=str, keep_default_na=False)
R["t"] = pd.to_datetime(R["time"])
rows = []
for f, pref, h, files in (("T2/S5/decisions_h1.json", "T2S5", "1", lambda i: [RG / f"T2/T2S5.{i}_h1_dev_s42.parquet"]),
                          ("T2/S5/decisions_h5.json", "T2S5", "5", lambda i: [RG / f"T2/T2S5.{i}_h5_dev_s42.parquet"]),
                          ("T3/S4/decisions.json", "T3S4", "5", lambda i: [RG / f"T3/T3S4.h5.{i}.h5.s42.parquet"])):
    for x in json.loads((D / f).read_text())["decisions"]:
        i = x["id"]
        rid = f"{pref}.{i}" if pref == "T2S5" else f"{pref}.h5.{i}"
        reg = R[(R["kind"] == "reg") & (R["id"] == rid) & (R["h"] == h)]
        res = R[(R["kind"] == "res") & (R["id"] == rid) & (R["h"] == h)]
        fm = [datetime.fromtimestamp(p.stat().st_mtime) for p in files(i) if p.exists()]
        td = pd.Timestamp(x["time"])
        rows.append({"решение": f"{f.split('/')[-1]}:{i}", "reg_время": str(reg["t"].min())[:19] if len(reg) else "—", "res_время": str(res["t"].min())[:19] if len(res) else "—", "решение_время": str(td)[:19],
                     "файл_ряда_mtime": str(min(fm))[:19] if fm else "—", "reg_до_решения": bool(len(reg) and reg["t"].min() <= td), "reg_до_файла": bool(len(reg) and fm and reg["t"].min() <= pd.Timestamp(min(fm))), "строк_reg": len(reg)})
T = pd.DataFrame(rows)
T.to_csv(HERE / "reg_order_s7b.csv", index=False)
pd.set_option("display.width", 250)
print(T.to_string())
dup = R[R["kind"].isin(["reg", "res"])].groupby(["kind", "id", "h"]).size()
print("дубли (kind,id,h) среди T2S5/T3S4/T1-S7:", int((dup[[i for i in dup.index if i[1].startswith(("T2S5", "T3S4", "T1-S7"))]] > 1).sum()))
