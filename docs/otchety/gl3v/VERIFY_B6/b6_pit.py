"""VERIFY_B6: PIT-проверки входа XGBoost (h1: 234 признака, h22: rv_m0).

(1) цель и t+ матрицы пар против независимого пересчёта из features_all (rv, date) со сдвигом на h сессий бумаги;
(2) признаки на дату t не зависят от данных после 31.12.2021: матрица scope=dev против строк scope=full на общих (date, ticker);
(3) rv_m0 против независимого скользящего среднего rv за 22 сессии (с днём t).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.t2 import ctx as C  # noqa: E402

OUT = Path(__file__).parent
rows = []
fa = pd.read_parquet(ROOT / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"], filters=[("date", "<=", pd.Timestamp("2026-02-27"))])
fa["date"] = pd.to_datetime(fa["date"])
fa = fa.sort_values(["ticker", "date"]).reset_index(drop=True)
g = fa.groupby("ticker", sort=False)
for h, c8 in ((1, False), (22, True)):
    full = C.Ctx(h, "mix", False, c8, scope="full")
    d = pd.DataFrame({"date": full.date, "ticker": full.ticker, "y": full.y, "tp": full.tp, "m0": full.m0})
    tr = pd.DataFrame({"date": fa["date"], "ticker": fa["ticker"], "y_i": g["rv"].shift(-h), "tp_i": g["date"].shift(-h), "m0_i": g["rv"].transform(lambda s: s.rolling(22).mean())})
    m = d.merge(tr, on=["date", "ticker"], how="left", validate="one_to_one")
    rows.append({"проверка": f"h{h} цель y = rv(t+{h})", "строк": len(m), "макс_отклонение": float(np.abs(m["y"] - m["y_i"]).max()), "нарушений": int((np.abs(m["y"] - m["y_i"]) > 1e-12).sum())})
    rows.append({"проверка": f"h{h} t+ = дата t+{h}", "строк": len(m), "макс_отклонение": 0.0, "нарушений": int((m["tp"] != m["tp_i"]).sum())})
    k = m["m0_i"].notna()
    rel = np.abs(m.loc[k, "m0"] / m.loc[k, "m0_i"] - 1)
    rows.append({"проверка": f"h{h} rv_m0 = среднее rv за 22 сессии (с t)", "строк": int(k.sum()), "макс_отклонение": float(rel.max()), "нарушений": int((rel > 1e-9).sum())})
    dev = C.Ctx(h, "mix", False, c8, scope="dev")
    kf = pd.MultiIndex.from_arrays([full.date, full.ticker])
    kd = pd.MultiIndex.from_arrays([dev.date, dev.ticker])
    ix_f = pd.Series(np.arange(len(kf)), index=kf)
    ix_d = pd.Series(np.arange(len(kd)), index=kd)
    com = kd.intersection(kf)
    a, b = dev.X[ix_d.loc[com].to_numpy()], full.X[ix_f.loc[com].to_numpy()]
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    rel = np.where(same, 0.0, np.abs(a - b) / np.maximum(np.abs(b), 1e-300))
    rows.append({"проверка": f"h{h} признаки dev-панели = признаки full-панели на dev-строках", "строк": len(com), "макс_отклонение": float(np.nanmax(rel)), "нарушений": int((~same).any(axis=0).sum())})
    print(rows[-4:], flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / "pit_inputs.csv", index=False)
print(df.to_string())
