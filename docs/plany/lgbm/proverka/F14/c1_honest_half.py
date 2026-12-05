"""Честная половина (описательно): окно 2022–2025 (даты после dev; версии выбирались на dev 2017–2021) — М17, эффект, DM (проект), бутстрап по датам P(версия ≤ база), число бумаг лучше,
вклад каждого года окна. Версия h5 против GF175; версия h1 против VOL и против F2f. Ряды: h5 — мои (G3), h1 — автора (воспроизведены G9)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

import h5lib as H
import pc14 as pc

A = pc.AUTH.parent


def dmf(D, h):
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100.0) ** (2 / 9))
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(xc[k:] @ xc[:-k]) / T
    t = D.mean() / math.sqrt(v / T) * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return t, float(sps.t.sf(t, T - 1))


def half(name, Lb, Lc, h, lo=2022):
    """Lb, Lc — кадры с date, ticker, yr, L (потеря базы / версии)."""
    w = Lb["yr"] >= lo
    b, c = Lb[w].reset_index(drop=True), Lc[w].reset_index(drop=True)
    n = b.groupby("ticker")["L"].transform("size").to_numpy(float)
    D = (b["L"].to_numpy() - c["L"].to_numpy()) / (17 * n)
    mb, mc = b.groupby("ticker")["L"].mean().mean(), c.groupby("ticker")["L"].mean().mean()
    x = pd.Series(D).groupby(b["date"].to_numpy()).sum().sort_index().to_numpy()
    t, p = dmf(x, h)
    row = {"сравнение": name, "окно": f"{lo}–2025", "строк": len(b), "М17_база": mb, "М17_версия": mc, "эффект_%": 100 * (1 - mc / mb), "DM_HLN": t, "p_односторонний": p}
    for blk in (1, 5):
        r = H.boot(x, B=4000, block=blk) * len(x)
        row[f"P(версия ≤ база), блок {blk}"] = float((r >= 0).mean())
    tk = b.assign(D=D).groupby("ticker")["D"].sum()
    row["бумаг лучше базы"] = int((b.groupby("ticker")["L"].mean() > c.groupby("ticker")["L"].mean()).sum())
    yy = pd.Series(D).groupby(b["yr"].to_numpy()).sum()
    for y, v in yy.items():
        row[f"вклад {y}"] = float(v)
    row["Σ вкладов − разность"] = float(yy.sum() - (mb - mc))
    return row


rows = []
M = pd.read_parquet(H.SCR / "h5_mine.parquet")
rows.append(half("h5: SREZ против GF175", H.lossy(M, [M[f"F_s{s}"].to_numpy() for s in H.SEEDS]), H.lossy(M, [M[f"G_s{s}"].to_numpy() for s in H.SEEDS]), 5))
rd = lambda p: pd.read_parquet(p, filters=[("date", "<", pc.FWD)])
Ls = {k: pc.losses(v).rename(columns={"q": "L", "year": "yr"})[["date", "ticker", "yr", "L"]] for k, v in
      (("OBA", rd(A / "h1g/H1-5.OBA.full.s0.parquet")), ("VOL", rd(A / "h1f/H1-5.VOL.full.s0.parquet")), ("F2f", pc.f2f_base()))}
rows.append(half("h1: OBA против VOL", Ls["VOL"], Ls["OBA"], 1))
rows.append(half("h1: OBA против F2f", Ls["F2f"], Ls["OBA"], 1))
rows.append(half("h1: OBA против VOL, окно 2023–2025", Ls["VOL"], Ls["OBA"], 1, lo=2023))
R = pd.DataFrame(rows)
R.to_csv("docs/plany/lgbm/proverka/F14/CHESTNAYA_POLOVINA.csv", index=False)
pd.set_option("display.width", 250)
print(R.T.to_string())
ok = bool((R["Σ вкладов − разность"].abs() < 1e-12).all())
print("тождество Σ вкладов лет окна = разность М17 окна:", ok)
sys.exit(0 if ok else 1)
