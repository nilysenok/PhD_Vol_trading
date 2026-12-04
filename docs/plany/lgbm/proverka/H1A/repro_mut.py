"""G7 (числа): мутанты признаков, переобучение «+ оба» s42 с подложенной ошибкой; эффект к базе s42 автора. Мутанты — только в scratch/в памяти.
M1 признак со сдвигом +1 день (строка d получает признаки d+1); M2 медиана окна с днём d; M3 диапазон с вечерними/утренними барами;
M5 признак со строки t⁺ (подключение по tp). M4 (лаг 0 в контроле) — арифметика p в конце."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd

import repro_feats as RF
import repro_refit as RR
from models_v2.gl3v.common import data

SCR = RR.SCR
F = pd.read_parquet(SCR / "mine_features.parquet")
base42 = pd.read_parquet("data/regen/gl3v_lgbm/h1a/BASE.s42.parquet")
base42["date"] = pd.to_datetime(base42["date"])
honest = pd.read_parquet("data/regen/gl3v_lgbm/h1a/BOTH.s42.parquet")
print(f"честный «+ оба» s42 (ряд автора): эффект {RR.m17_effect(honest, base42):+.3f}%")


def run(name, Fm, by="date"):
    fc, _ = RR.refit(Fm, by=by)
    print(f"{name}: эффект к базе s42 {RR.m17_effect(fc, base42):+.3f}%", flush=True)


Fs = F.sort_values(["ticker", "date"]).reset_index(drop=True)
M1 = Fs.copy()
for c in RR.NAMES:
    M1[c] = Fs.groupby("ticker")[c].shift(-1)
run("M1 сдвиг +1 день (признаки d+1)", M1)

panel = data.load("dev", "diss").sort_values(["ticker", "date"]).reset_index(drop=True)
M2 = Fs.copy()
for name, w in (("vol20", 20), ("vol60", 60)):
    v = panel["volume"].where(panel["volume"] > 0)
    med = v.groupby(panel["ticker"]).transform(lambda s: s.rolling(w, min_periods=10).median())  # окно включает d
    M2[name] = (np.log(v) - np.log(med)).to_numpy()
run("M2 медиана окна с днём d", M2)

L = pd.concat([RF.lx_feats(t, k, include_evening=True) for k, t in enumerate(data.TICKERS)], ignore_index=True)
M3 = Fs.drop(columns=["lx", "lx5"]).merge(L, on=["date", "ticker"], how="left")
print("M3: доля строк, где lx изменился:", float((np.abs(M3["lx"] - Fs["lx"]) > 1e-9).mean()))
run("M3 диапазон со всеми барами (вечер, утро)", M3)

run("M5 признак со строки t⁺ (подключение по tp)", F, by="tp")
n, k_real = 20, 1
print("M4 лаг 0 как одна из 20 реализаций контроля: p =", (1 + 1 + 0) / 21, "(0,10 — порог): вердикт (е) не изменился, ловит только тест")
