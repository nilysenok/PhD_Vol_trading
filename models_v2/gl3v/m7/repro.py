"""Воспроизведение «как печатано»: GJR v2b (garch_10min_v2b.py): основная сессия 10:00–18:40, подгонка по <= 2018, Σσ² баров дня t.

python3 -m models_v2.gl3v.m7.repro → data/regen/gl3v/M7/M7R_repro_v2b.csv (сверка с сохранённым рядом 2019 по ключам).
Не регистрируется: сверка печатного ряда, не кандидат (ряд тот же, что в M7_gjr_versions.csv). LSTM/GRU — не воспроизводятся (карточка 1.3).
"""
from __future__ import annotations

import warnings
from datetime import time as dtime

import numpy as np
import pandas as pd

from . import spec

CANDLES = spec.ROOT / "moex_discovery/data/final_v6/candles_10m/stocks"
SAVED = spec.ROOT / "moex_volatility/results/garch_10min_v2b"
SCALE = 1e4


def one(tk: str) -> pd.DataFrame:
    from arch import arch_model
    df = pd.read_parquet(CANDLES / f"{tk}.parquet")
    t = df["timestamp"].dt.time
    df = df[(t >= dtime(10, 0)) & (t <= dtime(18, 40))].copy()
    df["date"] = pd.to_datetime(df["timestamp"].dt.date)
    df["r"] = np.log(df["close"] / df["close"].shift(1)) * SCALE
    df = df.dropna(subset=["r"]).reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mk = lambda r: arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="normal")  # noqa: E731
        prm = mk(df.loc[df["date"] <= "2018-12-31", "r"].values).fit(disp="off").params
        cv2 = np.asarray(mk(df["r"].values).fix(prm).conditional_volatility) ** 2 / SCALE ** 2
    d = pd.Series(cv2).groupby(df["date"].values).sum()
    d = d[(d.index >= "2019-01-01") & (d.index <= "2019-12-31")]
    return pd.DataFrame({"date": d.index, "ticker": tk, "f_repro": d.values})


def main() -> None:
    s = pd.read_parquet(SAVED / "garch_10min_v2b_h1.parquet")
    s["date"] = pd.to_datetime(s["date"])
    parts = [one(tk) for tk in sorted(s["ticker"].unique())]
    m = s.merge(pd.concat(parts), on=["date", "ticker"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    r = both["rv_actual"] / both["f_repro"]
    q = lambda f: float((both["rv_actual"] / f - np.log(both["rv_actual"] / f) - 1).mean())  # noqa: E731
    out = pd.DataFrame([{"n_saved": len(s), "n_both": len(both), "n_only_saved": int((m["_merge"] == "left_only").sum()),
                         "n_only_repro": int((m["_merge"] == "right_only").sum()), "qlike_saved": q(both["rv_pred"]),
                         "qlike_repro": q(both["f_repro"]), "max_rel_diff": float((both["f_repro"] / both["rv_pred"] - 1).abs().max()),
                         "median_rel_diff": float((both["f_repro"] / both["rv_pred"] - 1).abs().median())}])
    out.to_csv(spec.OUT / "M7R_repro_v2b.csv", index=False)
    print(out.T.to_string(), float(r.mean()))


if __name__ == "__main__":
    main()
