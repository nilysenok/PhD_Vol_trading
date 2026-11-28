"""Р4-V2 п.2: М17 dev/full US.L4 с КЛ1 по (61): КЛ1 применяется к каждому зерну отдельно, потери зёрен усредняются.
Сверка с S_DEV/S_FULL: dev 0.3742, full 0.6328, по годам. Также: другие определения (первое зерно, среднее ln) — чувствительность."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
G = R + "data/regen/gl3v/"
TK = "AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
raw = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
raw["date"] = pd.to_datetime(raw["date"])
raw = raw[raw.ticker.isin(TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
raw["tp"] = raw.groupby("ticker").date.shift(-5)
raw["y5"] = raw.groupby("ticker").rv.shift(-5)


def kl1(d):
    g = d[(d.rv > 0) & (d.f > 0)]
    o = np.argsort(g.tp.to_numpy(), kind="stable")
    tps = g.tp.to_numpy()[o]; e = np.log(g.rv.to_numpy() / g.f.to_numpy())[o]
    k = np.searchsorted(tps, d.date.to_numpy(), side="right")
    cs, cs2 = np.r_[0, np.cumsum(e)], np.r_[0, np.cumsum(e * e)]
    n = np.maximum(k, 2).astype(float)
    var = np.maximum((cs2[k] - cs[k] ** 2 / n) / (n - 1), 0)
    return np.where(k >= 60, np.exp(var / 2), 1.0)


def load(seed, pref="U/Us.L4.h5.s%d.parquet"):
    d = pd.read_parquet(G + pref % seed); d["date"] = pd.to_datetime(d["date"])
    d = d.merge(raw[["date", "ticker", "tp", "y5"]], on=["date", "ticker"], how="left", validate="1:1")
    assert d.tp.notna().all() and np.allclose(d.rv, d.y5, rtol=1e-9)
    return d


def m17s(frames, lo, hi, tpmax=None, mode="loss"):
    """frames: список кадров (по зёрнам) с fc. mode loss — среднее потерь зёрен; s0 — первое зерно; lnmean — среднее ln f."""
    base = frames[0][["date", "ticker", "rv", "tp"]].copy()
    if mode == "loss":
        q = np.mean([f.rv / f.fc - np.log(f.rv / f.fc) - 1 for f in frames], axis=0)
    elif mode == "s0":
        f = frames[0]; q = (f.rv / f.fc - np.log(f.rv / f.fc) - 1).to_numpy()
    else:
        fm = np.exp(np.mean([np.log(f.fc) for f in frames], axis=0)); q = (base.rv / fm - np.log(base.rv / fm) - 1).to_numpy()
    base["q"] = q
    m = (base.date >= lo) & (base.date <= hi) & (base.rv > 0)
    if tpmax is not None:
        m &= base.tp <= tpmax
    b = base[m]
    return float(b.groupby("ticker").q.mean().mean()), len(b), b


def run(pref, name):
    fr = []
    for s in (42, 43, 44):
        d = load(s, pref); d["c"] = kl1(d); d["fc"] = d.f * d.c; fr.append(d)
    out = {}
    for mode in ("loss", "s0", "lnmean"):
        out[mode] = (m17s(fr, "2017-01-01", "2021-12-31", pd.Timestamp("2021-12-31"), mode)[:2], m17s(fr, "2017-01-01", "2025-12-31", None, mode)[:2])
    print(name, "dev/full М17 [(значение, n) …]:", out)
    _, _, b = m17s(fr, "2017-01-01", "2025-12-31", None, "loss")
    print("  по годам (М17 года):", b.groupby([b.date.dt.year, "ticker"]).q.mean().groupby(level=0).mean().round(3).to_dict())
    # КЛ0 dev
    fr0 = [f.assign(fc=f.f) for f in fr]
    print("  КЛ0 dev:", m17s(fr0, "2017-01-01", "2021-12-31", pd.Timestamp("2021-12-31"), "loss")[0], " снижение КЛ1 против КЛ0, %:", 100 * (1 - m17s(fr, "2017-01-01", "2021-12-31", pd.Timestamp("2021-12-31"))[0] / m17s(fr0, "2017-01-01", "2021-12-31", pd.Timestamp("2021-12-31"))[0]))
    return fr


if __name__ == "__main__":
    fl4 = run("U/Us.L4.h5.s%d.parquet", "US.L4")
    run("T3/T3c5.U5.full.h5.s%d.parquet", "T3c5.U5 (справочно)")
