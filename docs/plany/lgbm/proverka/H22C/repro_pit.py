"""G3: PIT. Режим trunc — обрезка панели, рядов и календаря на d (календарь года d виден целиком, будущие годы — нет);
режим corrupt — порча после d: панель RV после d, цели (rv) строк с t⁺ > d, прогнозы строк с датой > d, календарь будущих лет.
Сравнение побитно (ln F) по всем строкам с датой ≤ d для S3→CAP→CAL (S4) и MON.ALL. Только dev."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C")
import h22c_own as C  # noqa: E402

O = C.O


def pipeline(P, F3, days, tf=None):
    w = C.W(P, F3)
    w.days = days
    w.M, w.tcat = C.calendar_coef(w.X, w.du, w.days)
    w.coef = C.coef_rows(w.D, w.du, w.M, w.tcat)
    w.coef_p = C.coef_rows(w.D, w.du, w.M, w.tcat, w.perm)
    D = w.D
    Mo = C.seed_series(D, "T3c11.M22.h22.s{}.parquet", tf)
    mon = np.exp(np.mean([np.log(Mo[s]) for s in C.SEEDS], axis=0))
    s3 = w.s3(D["f"].to_numpy())
    pre = C.gmix(D["f"].to_numpy(), mon, 0.5)
    return D, dict(S4=w.cal(w.cap(s3)), MON=w.s4(w.s3(pre)))


def pick_dates(du):
    du = pd.DatetimeIndex(du)
    ch = [d for d in du if pd.Timestamp("2020-02-03") <= d <= pd.Timestamp("2020-04-30")]
    ch = ch[::5][:12]
    last = []
    for y in range(2017, 2022):
        yd = du[du.year == y]
        last += [yd[-1], yd[-11], yd[-22]]
    rnd = list(du[np.random.default_rng(1).choice(len(du), 20, replace=False)])
    dates = sorted(set(ch + last + rnd))
    return dates


def main(mode):
    if len(sys.argv) > 2 and sys.argv[2] == "sens":  # чувствительность стенда: мутант «пары закрыты по d ≤ D» в своём коде (и в базе, и в прогонах) — стенд обязан падать
        orig = O.pit_pick
        O.pit_pick = lambda D, f, g, nmin=60: orig(D.assign(tp=D["date"]), f, g, nmin)
    P0 = O.read_panel()
    F0 = O.read_f("T3c3.F3.h22.s0.parquet")
    days0 = C.read_days()
    D0, R0 = pipeline(P0, F0, days0)
    A0 = O.anchors(P0)[["date", "ticker", "tp"]]
    tpmap = D0[["date", "ticker", "tp"]]
    dates = pick_dates(D0["date"].unique())
    if len(sys.argv) > 2 and sys.argv[2] == "sens":
        dates = dates[::6]
    rng = np.random.default_rng(7)
    bad, n = 0, 0
    for d in dates:
        d = pd.Timestamp(d)
        dd = days0[days0.dt.year <= d.year].reset_index(drop=True)
        if mode == "trunc":
            P = P0[P0["date"] <= d]
            F = F0[F0["date"] <= d]
            tf = lambda x: x[x["date"] <= d]  # noqa: E731
            D, R = pipeline(P, F, dd, tf)
        else:
            P = P0.copy()
            m = P["date"] > d
            P.loc[m, "rv"] = P.loc[m, "rv"] * rng.uniform(0.2, 5, m.sum())
            tpm = pd.concat([A0]).set_index(["date", "ticker"])["tp"]

            def tf(x, d=d, tpm=tpm):
                x = x.copy()
                t = tpm.reindex(pd.MultiIndex.from_frame(x[["date", "ticker"]])).to_numpy()
                mt = (pd.isna(t)) | (t > np.datetime64(d))
                x.loc[mt, "rv"] = x.loc[mt, "rv"] * rng.uniform(0.2, 5, mt.sum())
                mf = x["date"] > d
                x.loc[mf, "f"] = x.loc[mf, "f"] * rng.uniform(0.2, 5, mf.sum())
                return x
            D, R = pipeline(P, tf(F0), days0[days0.dt.year <= d.year].reset_index(drop=True), tf)
        key = D[["date", "ticker"]]
        sel0 = (D0["date"] <= d).to_numpy()
        selk = (D["date"] <= d).to_numpy()
        a = D0[sel0][["date", "ticker"]].reset_index(drop=True)
        b = D[selk][["date", "ticker"]].reset_index(drop=True)
        assert len(a) == len(b) and (a.to_numpy() == b.to_numpy()).all(), (d, len(a), len(b))
        for nm in ("S4", "MON"):
            x0, x1 = R0[nm][sel0], R[nm][selk]
            same = np.array_equal(x0.view("int64"), x1.view("int64"))
            n += 1
            if not same:
                bad += 1
                print("РАСХОЖДЕНИЕ", mode, d.date(), nm, np.abs(np.log(x0) - np.log(x1)).max())
        print(mode, d.date(), "ok", flush=True)
    print(f"ИТОГО {mode}: дат {len(dates)}, сверок {n}, расхождений {bad}")


if __name__ == "__main__":
    main(sys.argv[1])
