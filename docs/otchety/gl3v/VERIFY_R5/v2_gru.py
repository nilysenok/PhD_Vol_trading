"""G2: КЛ1 у GRU h22 (1,0236 -> 0,7737 full; dev 0,7668 -> 0,6044) и PIT множителя; мутант «пул +31 день». Свой код. Один процесс."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5")
import vr5  # noqa: E402

R = vr5.ROOT


def raw_gru():
    d = pd.read_parquet(R + "data/regen/gl3v/M7/M7-GRU-full_h22.parquet", columns=["date", "ticker", "y", "t_plus", "f"], filters=[("date", "<=", vr5.LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d["t_plus"] = pd.to_datetime(d["t_plus"])
    d = d[(d["date"].dt.year >= 2017) & (d["date"] <= vr5.LAST) & (d["y"] > 0)].sort_values(["date", "ticker"]).reset_index(drop=True)
    return d.rename(columns={"t_plus": "tp"})


def raw_harj():
    d = pd.read_parquet(R + "data/regen/gl3v/T1/T1-FULL-FINAL_h22.parquet", columns=["date", "ticker", "y", "t_plus", "f"], filters=[("date", "<=", vr5.LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d["t_plus"] = pd.to_datetime(d["t_plus"])
    d = d[(d["date"].dt.year >= 2017) & (d["date"] <= vr5.LAST) & (d["y"] > 0)].sort_values(["date", "ticker"]).reset_index(drop=True)
    return d.rename(columns={"t_plus": "tp"})


def kl1_mult(d, shift_days=0, min_n=60):
    """c(d) = exp(s²/2), s² — дисперсия (ddof=1) e = ln(y/F) по парам со сроком tp <= d (+shift_days); < min_n пар -> 1. Возвращает c на строку."""
    e = np.log(d["y"].to_numpy(float) / d["f"].to_numpy(float))
    order = np.argsort(d["tp"].to_numpy())
    tps = d["tp"].to_numpy()[order]
    cs1, cs2 = np.cumsum(e[order]), np.cumsum(e[order] ** 2)
    lim = (d["date"] + pd.Timedelta(days=shift_days)).to_numpy()
    n = np.searchsorted(tps, lim, side="right")
    c = np.ones(len(d))
    ok = n >= min_n
    nn = n[ok].astype(float)
    s1, s2 = cs1[n[ok] - 1], cs2[n[ok] - 1]
    var = (s2 - s1 ** 2 / nn) / (nn - 1)
    c[ok] = np.exp(var / 2)
    return c


def m17(d, lnf, mask=None):
    lnrv = np.log(d["y"].to_numpy(float))
    tk = d["ticker"].to_numpy()
    if mask is not None:
        lnrv, lnf, tk = lnrv[mask], lnf[mask], tk[mask]
    return vr5.m17_of(lnrv, lnf, tk)


def report(name, d, kal=None):
    dev = pd.MultiIndex.from_frame(d[["date", "ticker"]]).isin(vr5.dev_keys(22))
    lnf = np.log(d["f"].to_numpy(float))
    c = kl1_mult(d)
    res = {"name": name, "raw_dev": m17(d, lnf, dev), "raw_full": m17(d, lnf), "kl1_dev": m17(d, lnf + np.log(c), dev), "kl1_full": m17(d, lnf + np.log(c)),
           "mean_c_dev": float(c[dev].mean()), "mean_c_full": float(c.mean())}
    cm = kl1_mult(d, 31)
    res["mut31_dev"] = m17(d, lnf + np.log(cm), dev)
    res["mut31_full"] = m17(d, lnf + np.log(cm))
    if kal is not None:
        k = kal.merge(d[["date", "ticker", "f"]], on=["date", "ticker"], how="inner", suffixes=("_kal", ""))
        res["kal_rows"] = len(k)
        res["max|f_kal - f_raw*c_kal|/f"] = float(np.max(np.abs(k["f_s0"] / (k["f"] * k["c_s0"]) - 1)))
        m = d[["date", "ticker"]].merge(kal[["date", "ticker", "c_s0"]], on=["date", "ticker"], how="left")
        res["max|c_mine - c_file|"] = float(np.nanmax(np.abs(c - m["c_s0"].to_numpy())))
    return res, c


def pit_check(d, c_full, n_dates=60):
    """PIT: множитель даты d из кадра, усечённого до строк date <= d (пары t⁺ <= d целиком в нём), равен множителю полного кадра."""
    dates = np.array(sorted(d["date"].unique()))[::25][:n_dates * 4:4]
    worst = 0.0
    for dt in dates:
        sub = d[d["date"] <= dt].reset_index(drop=True)
        cs = kl1_mult(sub)
        full = c_full[(d["date"] == dt).to_numpy()]
        worst = max(worst, float(np.max(np.abs(cs[(sub["date"] == dt).to_numpy()] - full))))
    return len(dates), worst


def main():
    pd.set_option("display.width", 250)
    kal = vr5.rd("data/regen/gl3v/KAL/KAL.GRU.KL1.full.h22.parquet", ["date", "ticker", "rv", "f_s0", "c_s0"])
    g = raw_gru()
    res, c = report("GRU h22", g, kal)
    n, w = pit_check(g, c)
    res["pit_dates"], res["pit_max_diff"] = n, w
    for k, v in res.items():
        print(k, v)
    h = raw_harj()
    res2, c2 = report("HAR-J h22 (диагностика)", h)
    n, w = pit_check(h, c2)
    res2["pit_dates"], res2["pit_max_diff"] = n, w
    for k, v in res2.items():
        print(k, v)
    pd.DataFrame([res, res2]).to_csv(vr5.OUT + "v2_result.csv", index=False)


if __name__ == "__main__":
    main()
