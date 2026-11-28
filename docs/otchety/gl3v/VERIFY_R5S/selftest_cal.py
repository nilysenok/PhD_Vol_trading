"""Самопроверка моей калибровки: (1) против сохранённых рядов KAL (HAR-J FINAL, XGB-T2U) и (2) против наивного пересчёта по определению."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5S")
import vlib as V  # noqa: E402


def naive(df, variant, d):
    """Множитель на дату d прямо по определению (цикл по закрытым парам) — для сверки векторной версии."""
    g = df[(df["tp"] <= d) & (df["rv"] > 0) & (df["f"] > 0)]
    if len(g) < 60:
        return 1.0
    r = (g["rv"] / g["f"]).to_numpy()
    if variant == "KL1":
        return float(np.exp(np.var(np.log(r), ddof=1) / 2))
    if variant in ("KL2", "KL3"):
        return float(r.mean())
    grid = np.unique(np.concatenate([df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]")]))
    kd = np.searchsorted(grid, np.datetime64(d, "ns"))
    kt = np.searchsorted(grid, g["tp"].to_numpy("datetime64[ns]"))
    w = 0.5 ** ((kd - kt) / 126.0)
    return float((w * r).sum() / w.sum()) if variant == "KL6b" else float(np.exp((w * np.log(r)).sum() / w.sum()))


def main():
    bad = 0
    for h in (1, 5):
        raw = pd.read_parquet(V.RG + f"T1/T1-FULL-FINAL_h{h}.parquet")
        fr = V.frame(raw, h, rv="y", f="f")
        for v in ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b"):
            mine = V.factor(fr, v)
            ref = pd.read_parquet(V.RG + f"KAL/KAL.HARJ.{v}.full.h{h}.parquet")
            m = fr.assign(c=mine).merge(ref[["date", "ticker", "c_s0"]], on=["date", "ticker"], how="inner")
            dmax = float((m["c"] - m["c_s0"]).abs().max())
            print(f"HARJ h{h} {v}: строк {len(m)} из {len(fr)}, max|c - c_KAL| = {dmax:.2e}")
            bad += dmax > 1e-9
    # наивная сверка на случайных датах (цикл по определению)
    raw = pd.read_parquet(V.RG + "T1/T1-FULL-FINAL_h5.parquet")
    fr = V.frame(raw, 5, rv="y", f="f")
    rng = np.random.default_rng(1)
    for v in ("KL1", "KL3", "KL6", "KL6b"):
        c = V.factor(fr, v)
        idx = rng.choice(len(fr), 40, replace=False)
        dm = max(abs(c[i] - naive(fr, v, fr["date"].iloc[i])) for i in idx)
        print(f"наивно {v}: max отклонение {dm:.2e}")
        bad += dm > 1e-9
    k4 = V.factor(fr, "KL4")
    i = int(np.flatnonzero(fr["ticker"].to_numpy() == "SBER")[900])
    sub = fr[fr["ticker"] == "SBER"].reset_index(drop=True)
    print("KL4 наивно:", abs(k4[i] - naive(sub, "KL3", fr["date"].iloc[i])))
    print("ИТОГ", "ОК" if not bad else "РАСХОЖДЕНИЕ")


if __name__ == "__main__":
    main()
