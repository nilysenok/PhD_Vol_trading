"""Р5-VER7 (а), дополнение: файл T4C7H5.ANC.full_h5.parquet (производный ряд гибрида h5) против моего ряда C7 ANC (y1_result.pkl) и ключей FIX_h5.
Проверяется: f = exp(мой ln F) (макс. отн. разность), f_B0 = HAR-C КЛ1 из FIX, множество ключей = ключи FIX (39 488), даты < 2026-03-02, rv = цели FIX.
Запуск: python3 -W ignore y1b_parquet.py"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

r = pickle.load(open(H / "y1_result.pkl", "rb"))
k = r["key"]
d = pd.read_parquet(C.G / "T4/T4C7H5.ANC.full_h5.parquet")
d["date"] = pd.to_datetime(d["date"])
mine = pd.DataFrame({"date": pd.to_datetime(k.date.to_numpy()), "ticker": k.ticker.to_numpy(), "rv": k.y.to_numpy(), "f_m": np.exp(r["Fm"]), "fb_m": np.exp(r["lc"])})
m = d.merge(mine, on=["date", "ticker"], how="outer", indicator=True, suffixes=("", "_m"))
print("строк в файле:", len(d), "| ключи совпали:", bool((m["_merge"] == "both").all()), "| дубли ключа:", int(d.duplicated(["date", "ticker"]).sum()))
print("макс. отн. разность f (файл против моего exp ln F):", float(np.max(np.abs(m.f / m.f_m - 1))))
print("макс. отн. разность f_B0 (файл против HAR-C КЛ1 из FIX):", float(np.max(np.abs(m.f_B0 / m.fb_m - 1))))
print("макс. |rv файла − rv FIX|:", float(np.max(np.abs(m.rv - m.rv_m))), "| дат: от", d.date.min().date(), "до", d.date.max().date(), "| tp максимум:", pd.to_datetime(d.tp).max().date())
b = C.load_ver(C.rec(5, "HAR-C"))[0]
kb = set(zip(pd.to_datetime(b.date), b.ticker))
kd = set(zip(pd.to_datetime(d.date), d.ticker))
print("множество ключей = ключи FIX_h5 (HAR-C):", kb == kd, "| только в HAR-C:", len(kb - kd), "| только в файле:", len(kd - kb))
