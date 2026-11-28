"""Р4-V2 п.1: независимый пересчёт T1S.S1 (HAR-J, общий свободный член, 3 наклона) по S_CARD.md, h = 1 и 5.
Свой код: numpy МНК (нормальные уравнения через lstsq), свои окна rolling, свой КЛ1. Без импорта gl3v."""
import sys
import numpy as np, pandas as pd

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
G = R + "data/regen/gl3v/"
TK = ("AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR").split()
raw = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
raw["date"] = pd.to_datetime(raw["date"])
raw = raw[raw.ticker.isin(TK)].sort_values(["ticker", "date"]).reset_index(drop=True)


def build(cut, h):
    p = raw[raw.date <= cut].copy()                       # отсечка до целей
    g = p.groupby("ticker", sort=False)
    # Д4 (C1_CARD 3.1): RV <= 0 в ПРИЗНАКАХ заменяется последним положительным значением бумаги; цель y — сырой rv
    p["rvp"] = p.rv.where(p.rv > 0).groupby(p.ticker, sort=False).ffill()
    gp = p.groupby("ticker", sort=False)
    p["d"] = p.rvp
    p["w"] = gp.rvp.transform(lambda s: s.rolling(5).mean())
    p["m"] = gp.rvp.transform(lambda s: s.rolling(22).mean())
    p["y"] = g.rv.shift(-h)
    p["tp"] = g.date.shift(-h)
    p = p[p.y.notna()].reset_index(drop=True)
    return p


def feats(p):
    X = np.column_stack([p.d, p.w, p.m]).astype(float)
    ok = np.isfinite(X).all(1)
    X = np.log(np.clip(X, 1e-10, None))
    X[~ok] = 0.0
    return X, ok


def forecast(cut, steps, h):
    p = build(cut, h)
    X, ok = feats(p)
    yr = p.date.dt.year.to_numpy()
    out = []
    for Y in [2016] + list(steps):
        tr = np.flatnonzero((yr < Y - 1) & ok)
        te = np.flatnonzero(yr == Y)
        if not len(te):
            continue
        assert ok[te].all()
        A = np.column_stack([np.ones(len(tr)), X[tr]])
        beta = np.linalg.lstsq(A, np.log(p.y.to_numpy()[tr] + 1e-10), rcond=None)[0]
        lnf = np.column_stack([np.ones(len(te)), X[te]]) @ beta
        out.append(pd.DataFrame({"date": p.date.to_numpy()[te], "ticker": p.ticker.to_numpy()[te], "rv": p.y.to_numpy()[te],
                                 "f": np.clip(np.exp(lnf), 1e-10, None), "tp": p.tp.to_numpy()[te], "step": Y, "beta": [beta] * len(te)}))
    r = pd.concat(out, ignore_index=True)
    return r[r.date.dt.year >= 2017].reset_index(drop=True)


def kl1(d, tpmax=None):
    d = d.copy()
    if tpmax is not None:
        d = d[d.tp <= tpmax]
    d = d[d.rv > 0].reset_index(drop=True)
    e = np.log(d.rv / d.f).to_numpy()
    o = np.argsort(d.tp.to_numpy(), kind="stable")
    tps = d.tp.to_numpy()[o]; es = e[o]
    c = np.ones(len(d))
    dates = d.date.to_numpy()
    for i in range(len(d)):                               # прямой счёт (медленно, но без кумулятивных сумм)
        pass
    k = np.searchsorted(tps, dates, side="right")
    cs, cs2 = np.cumsum(es), np.cumsum(es ** 2)
    for u in np.unique(k):
        if u >= 60:
            x = es[:u]
            c[k == u] = np.exp(x.var(ddof=1) / 2)         # прямая дисперсия на каждом уникальном числе пар
    d["c"] = c; d["fc"] = d.f * c
    return d


def m17(d, col, lo, hi):
    s = d[(d.date >= lo) & (d.date <= hi) & (d.rv > 0)]
    q = s.rv / s[col] - np.log(s.rv / s[col]) - 1
    return float(q.groupby(s.ticker).mean().mean()), len(s)


def cmp(mine, ref, col_m, col_r):
    j = mine.merge(ref, on=["date", "ticker"], suffixes=("_m", "_r"), validate="1:1", how="outer", indicator=True)
    both = j[j._merge == "both"]
    rel = (both[col_m] / both[col_r] - 1).abs()
    return dict(n_mine=len(mine), n_ref=len(ref), left_only=int((j._merge == "left_only").sum()), right_only=int((j._merge == "right_only").sum()),
                maxrel=float(rel.max()), n_gt_1e9=int((rel > 1e-9).sum()), n_gt_1e6=int((rel > 1e-6).sum()))


if __name__ == "__main__":
    for h, scope in [(1, "dev"), (5, "dev"), (1, "full")]:
        cut = pd.Timestamp("2021-12-31") if scope == "dev" else pd.Timestamp("2026-02-27")
        steps = range(2017, 2022) if scope == "dev" else range(2017, 2027)
        f0 = forecast(cut, steps, h)
        ref0 = pd.read_parquet(G + "T1/T1s.S1.KL0.dev.h%d.parquet" % h) if scope == "dev" else None
        if ref0 is not None:
            ref0["date"] = pd.to_datetime(ref0["date"])
            print(f"h{h} {scope} KL0 vs хранимый ряд:", cmp(f0, ref0, "f_m", "f_r") if False else cmp(f0.rename(columns={"f": "fm"}), ref0.rename(columns={"f": "fr"}), "fm", "fr"))
        k1 = kl1(f0, None if scope == "full" else pd.Timestamp("2021-12-31"))
        ref1 = pd.read_parquet(G + "T1/T1s.S1.KL1.%s.h%d.parquet" % (scope, h)) if not (scope == "full" and h == 5) else None
        if ref1 is not None:
            ref1["date"] = pd.to_datetime(ref1["date"])
            print(f"h{h} {scope} KL1 f:", cmp(k1.rename(columns={"fc": "fm"}), ref1.rename(columns={"f": "fr"}), "fm", "fr"))
            print(f"h{h} {scope} c  :", cmp(k1.rename(columns={"c": "fm"}), ref1.rename(columns={"c": "fr"}), "fm", "fr"),
                  " хранимый f = f_KL0*c ?", float(((ref1.f / ref0.merge(ref1[["date", "ticker"]], on=["date", "ticker"]).f.to_numpy()) / ref1.c - 1).abs().max()) if ref0 is not None else "")
        if scope == "dev":
            print(f"h{h} dev M17 мой KL0/KL1:", m17(k1, "f", "2017-01-01", "2021-12-31"), m17(k1, "fc", "2017-01-01", "2021-12-31"))
            if ref1 is not None:
                print("   хранимый KL1:", m17(ref1.assign(fc=ref1.f), "fc", "2017-01-01", "2021-12-31"))
        else:
            print(f"h{h} full M17 мой KL1 (даты ≤ 2025):", m17(k1, "fc", "2017-01-01", "2025-12-31"), " (≤ 2026):", m17(k1, "fc", "2017-01-01", "2026-12-31"))
            print("   хранимый KL1 (≤ 2025):", m17(ref1.assign(fc=ref1.f), "fc", "2017-01-01", "2025-12-31"))
        # 2-3 шага: коэффициенты
        b = f0.drop_duplicates("step").set_index("step").beta
        for Y, v in b.items():
            print(f"   шаг {Y}: свободный, ln d, ln w, ln m =", np.round(v, 6))
        f0.to_pickle(R + "docs/otchety/gl3v/VERIFY_R4/scripts2/_s1_h%d_%s.pkl" % (h, scope)) if False else None
