"""В2, d0: кадр dev h22 и сверка М17 баз с опубликованными (HS22 0,4958 — C10_DEV 22.1; M22 0,5109 — C8_DEV 22).
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d0_frame.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import v2_common as V

L = V.Log("d0_frame.txt")
k = V.frame()
y = k["y"].to_numpy()
L("строк", len(k), "дат", k["date"].nunique(), "бумаг", k["ticker"].nunique())
L("date", k["date"].min().date(), "…", k["date"].max().date(), "; tp max", k["tp"].max().date(), "<= 2021-12-31:", k["tp"].max() <= V.END)
for c in ("HS22", "M22", "P5", "K"):
    L(f"М17 {c}", round(V.C.m17(k, V.C.qlike(y, k[c].to_numpy())), 4), "NaN", int(np.isnan(k[c]).sum()))
miss = {c: int(k[c].isna().sum()) for c in ("rv22", "rv252", "mf22", "mfL", "close_RVI", "rv_IMOEX", "rv_RVI")}
L("пропуски состояния:", miss)
L("RVI close: min", float(k["close_RVI"].min()), "max", float(k["close_RVI"].max()))
yr = k["date"].dt.year
L("строк по годам d:", yr.value_counts().sort_index().to_dict())
# сессий между d и t⁺ по бумаге: всегда 22 строки бумаги
L("t⁺ − d, календарных дней: медиана", float((k["tp"] - k["date"]).dt.days.median()), "min", int((k["tp"] - k["date"]).dt.days.min()),
  "max", int((k["tp"] - k["date"]).dt.days.max()))
ok = abs(V.C.m17(k, V.C.qlike(y, k["HS22"].to_numpy())) - 0.4958) < 6e-5 and abs(V.C.m17(k, V.C.qlike(y, k["M22"].to_numpy())) - 0.5109) < 6e-5
L("OK d0" if ok else "РАСХОЖДЕНИЕ d0")
L.save()
pd.set_option("display.width", 200)
