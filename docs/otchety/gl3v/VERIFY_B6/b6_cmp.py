"""VERIFY_B6: сверка моих переобучений с рядами авторов и детерминизм (n_jobs 4 дважды и 1). Только чтение; CSV в VERIFY_B6/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
SP = Path(sys.argv[1])  # каталог с моими parquet (scratchpad)
RG = ROOT / "data/regen/gl3v"


def load_author(kind):
    if kind == "h22kc":
        return pd.read_parquet(RG / "U/T2S4/Kc_h22_s42.parquet").rename(columns={"y": "y"})
    return pd.concat([pd.read_parquet(RG / f"U/T2S3/S1_h1_{s}_s42.parquet") for s in ("dev", "add")], ignore_index=True)


def cmp(a, b, label, ya="y", fa="F"):
    m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"), validate="one_to_one")
    fa_, fb_ = m[f"{fa}_a"].astype("float64").to_numpy(), m[f"{fa}_b"].astype("float64").to_numpy()
    rel = np.abs(fa_ / fb_ - 1)
    return {"сравнение": label, "строк_a": len(a), "строк_b": len(b), "общих": len(m), "макс_отн_разн": float(rel.max()), "побитно_F32": bool((m[f"{fa}_a"].astype("float32").to_numpy() == m[f"{fa}_b"].astype("float32").to_numpy()).all()),
            "доля_строк_с_разн": float((rel > 0).mean()), "макс_разн_y": float(np.abs(m["y_a"] - m["y_b"]).max())}


rows = []
for kind in ("h22kc", "h1s1"):
    au = load_author(kind)
    au = au[(au["date"].dt.year >= 2017) & (au["date"].dt.year <= 2025)]
    j4, j4b, j1 = (pd.read_parquet(SP / f"{kind}_j{x}.parquet") for x in ("4", "4b", "1")) if kind == "h1s1" else (pd.read_parquet(SP / f"{kind}_j4.parquet"), None, pd.read_parquet(SP / f"{kind}_j1.parquet"))
    rows.append(cmp(au, j4, f"{kind}: автор vs моё n_jobs=4"))
    rows.append(cmp(au, j1, f"{kind}: автор vs моё n_jobs=1"))
    rows.append(cmp(j4, j1, f"{kind}: моё n_jobs=4 vs n_jobs=1"))
    if j4b is not None:
        rows.append(cmp(j4, j4b, f"{kind}: моё n_jobs=4 повтор"))
    t = au.merge(j4, on=["date", "ticker"], suffixes=("_a", "_b"))
    rows.append({"сравнение": f"{kind}: деревья автор/моё", "общих": len(t), "макс_отн_разн": float((t["trees_a"] != t["trees_b"]).sum())})
    # по бумагам и годам: максимум разницы
    t["rel"] = np.abs(t["F_a"].astype(float) / t["F_b"].astype(float) - 1)
    t.groupby("ticker")["rel"].max().rename("max_rel").to_csv(OUT / f"cmp_{kind}_by_ticker.csv")
# LightGBM h5 S1 (столбцы date, ticker, rv, f)
au = pd.concat([pd.read_parquet(RG / f"T3/T3S3.h5.S1.{s}.s42.parquet") for s in ("dev", "add")], ignore_index=True)
au = au[(au["date"].dt.year >= 2017) & (au["date"].dt.year <= 2025)].rename(columns={"rv": "y", "f": "F"})
l4, l4b, l1 = (pd.read_parquet(SP / f"lgb_j{x}.parquet").rename(columns={"rv": "y", "f": "F"}) for x in ("4", "4b", "1"))
rows.append(cmp(au, l4, "lgb h5 S1: автор vs моё n_jobs=4"))
rows.append(cmp(au, l1, "lgb h5 S1: автор vs моё n_jobs=1"))
rows.append(cmp(l4, l1, "lgb h5 S1: моё n_jobs=4 vs n_jobs=1"))
rows.append(cmp(l4, l4b, "lgb h5 S1: моё n_jobs=4 повтор"))
df = pd.DataFrame(rows)
df.to_csv(OUT / "cmp_retrain.csv", index=False)
print(df.to_string())
