"""G1+G2: слой K1 своим кодом над сохранёнными dev-рядами S4 и ансамбля; сверка рядов с автором; М17, R2, зёрна, контроли. Только dev."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K")
import h22k_own as K  # noqa: E402

C, O = K.C, K.O
OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K/"
AUT = K.LGB + "data/regen/gl3v_lgbm/"


def aut(name):
    a = pd.read_parquet(AUT + name)
    a["date"] = pd.to_datetime(a["date"])
    return a.sort_values(["date", "ticker"]).reset_index(drop=True)


def shift_sessions(dates, cal, k):
    """Дата + k сессий календаря панели (дата вне сессий — от последней сессии ≤ неё)."""
    i = np.searchsorted(cal, pd.DatetimeIndex(dates).to_numpy("datetime64[ns]"), side="right") - 1
    j = i + k
    out = pd.DatetimeIndex(cal[np.clip(j, 0, len(cal) - 1)]).to_series().reset_index(drop=True)
    out[(j < 0) | (j >= len(cal))] = pd.NaT  # за пределами календаря панели — события нет
    return pd.DatetimeIndex(out)


def eff(D, fb, fc, mask=None):
    m = C.metrics(D, fb, fc, mask)
    return m


def rowinfo(D, g2):
    return int((g2 > 0).sum())


def main():
    S, D, days, cal, px = K.setup()
    ev = K.with_gap(K.events(), cal)
    g2, nev = K.g2_rows(D, None, ev, px)
    mask20 = ~((D["tp"] >= "2020-02-01") & (D["tp"] <= "2020-04-30")).to_numpy()
    res = {}
    base = {"S4": aut("h22c/S4.h22.dev.parquet"), "ENS": aut("h22c/MON_ALL.h22.dev.parquet")}
    seeds = {"S4": [S["S"][f"S4.{s}"] for s in C.SEEDS], "ENS": [S["S"][f"MON.ALL.{s}"] for s in C.SEEDS]}
    auth = {"S4": aut("h22k/H22-16.S4K1.h22.dev.parquet"), "ENS": aut("h22k/H22-18.ENSK1.h22.dev.parquet")}
    rows = []
    for nm in ("S4", "ENS"):
        b = base[nm]
        assert (b["date"].to_numpy() == D["date"].to_numpy()).all() and (b["ticker"].to_numpy() == D["ticker"].to_numpy()).all()
        fb = b["f"].to_numpy()
        fc = K.layer(fb, g2)
        d_ln = np.abs(np.log(fc) - np.log(auth[nm]["f"].to_numpy()))
        dg = np.abs(g2 - auth[nm]["g2"].to_numpy()) if "g2" in auth[nm] else np.array([np.nan])
        m = eff(D, fb, fc)
        mm = eff(D, fb, fc, mask20)
        sd = [(1 - eff(D, sb, K.layer(sb, g2))["m17"] / eff(D, sb, K.layer(sb, g2))["m17_base"]) * 100 for sb in seeds[nm]]
        rows.append(dict(id=nm, rows_gap=int((g2 > 0).sum()), max_dlnF_vs_author=d_ln.max(), n_dlnF_gt_1e9=int((d_ln > 1e-9).sum()),
                         max_dg2=float(np.nanmax(dg)), n_g2_pattern_diff=int(((g2 > 0) != (auth[nm]["g2"].to_numpy() > 0)).sum()),
                         m17_base=m["m17_base"], m17=m["m17"], eff=m["eff"], years=m["years"], worst=m["worst"], yg=m["yg"], tick=m["tick"], p=m["p"],
                         seeds=" / ".join(f"{v:+.3f}" for v in sd), eff_no2020=mm["eff"]))
        res[nm] = dict(fb=fb, fc=fc)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(R.drop(columns=["yg"]).T.to_string())
    print("годы", [list(np.round(r, 3)) for r in R["yg"]])
    # справочно: K1 над F3; ансамбль+K1 к S4+K1
    f3 = D["f"].to_numpy()
    mf = eff(D, f3, K.layer(f3, g2))
    print("K1/F3 M17", mf["m17_base"], mf["m17"], mf["eff"], "p", mf["p"])
    mx = eff(D, res["S4"]["fc"], res["ENS"]["fc"], None)
    print("ENSK1 vs S4K1", mx["m17_base"], mx["m17"], mx["eff"], mx["years"], mx["worst"], mx["tick"], mx["p"], "no2020", eff(D, res["S4"]["fc"], res["ENS"]["fc"], mask20)["eff"])
    # контроли
    out = []
    for nm in ("S4", "ENS"):
        fb = res[nm]["fb"]
        e0 = eff(D, fb, res[nm]["fc"])["eff"]
        half = e0 / 2
        for k in (-1, 1, 10):
            e2 = ev.copy()
            e2["gap"] = shift_sessions(ev["gap"], cal, k)
            g, _ = K.g2_rows(D, None, e2, px)
            out.append(dict(base=nm, ctrl=f"gap{k:+d}", eff=eff(D, fb, K.layer(fb, g))["eff"], rows=int((g > 0).sum()), thr=half))
        pe = []
        for sd in range(1, 20):
            rng = np.random.default_rng(sd)
            e2 = ev.copy()
            ng = []
            for t, gdt in zip(ev["ticker"], ev["gap"]):
                yr = cal[pd.DatetimeIndex(cal).year == gdt.year]
                ng.append(pd.Timestamp(yr[rng.integers(len(yr))]))
            e2["gap"] = ng
            g, _ = K.g2_rows(D, None, e2, px)
            pe.append(eff(D, fb, K.layer(fb, g))["eff"])
        out.append(dict(base=nm, ctrl="perm19", eff=float(np.mean(pe)), rows=-1, thr=np.nan, lo=min(pe), hi=max(pe), p=(1 + sum(v >= e0 for v in pe)) / 20))
        for k in (5, 10, 22):
            e2 = ev.copy()
            ann = shift_sessions(ev["announce_pit"], cal, k)
            g, _ = K.g2_rows(D, None, ev, px, ann=ann)
            out.append(dict(base=nm, ctrl=f"ann+{k}", eff=eff(D, fb, K.layer(fb, g))["eff"], rows=int((g > 0).sum()), thr=np.nan))
    Ct = pd.DataFrame(out)
    print(Ct.to_string())
    Ct.to_csv(OUT + "repro_kontroli.csv", index=False)
    R.drop(columns=["yg"]).to_csv(OUT + "repro_stupeni.csv", index=False)
    pickle.dump(dict(ev=ev, g2=g2, nev=nev), open(K.SCR + "ev2.pkl", "wb"))


if __name__ == "__main__":
    main()
