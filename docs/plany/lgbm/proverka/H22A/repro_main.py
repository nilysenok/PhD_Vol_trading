"""G1, G2, G8, G9: независимое воспроизведение S1, S2, S3 на dev, метрики своим кодом, сверка с рядами автора."""
import sys, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22A")
import h22a_own as O

SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22a/"
AUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/h22a/"
OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22A/"
YEARS = range(2017, 2022)


def own_lrv(x, lag):
    """Бартлетт, как в docstring stats._lrv: gamma0=var ddof1, gamma_k=cov(x[k:],x[:-k]) с раздельным центрированием, ddof 1."""
    v = np.var(x, ddof=1)
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1)
    return v


def own_dm_p1(D, fb, fc, lag=21):
    from scipy.stats import norm
    d = pd.Series(O.ql(D["rv"].to_numpy(), fb) - O.ql(D["rv"].to_numpy(), fc)).groupby(D["date"].to_numpy()).mean().sort_index().to_numpy()
    t = d.mean() / np.sqrt(own_lrv(d, lag) / len(d))
    return float(norm.sf(t))


def metrics(D, fb, fc):
    y = D["rv"].to_numpy()
    lb, lc = O.ql(y, fb), O.ql(y, fc)
    X = pd.DataFrame({"t": D["ticker"], "yr": D["date"].dt.year, "b": lb, "c": lc})
    X = X[X["yr"].between(2017, 2021)]
    tb = X.groupby("t")["b"].mean(); tc = X.groupby("t")["c"].mean()
    mb, mc = tb.mean(), tc.mean()
    yb = X.groupby("yr")["b"].mean(); yc = X.groupby("yr")["c"].mean()
    yg = (1 - yc / yb) * 100
    return dict(m17_base=mb, m17_cand=mc, gain=(1 - mc / mb) * 100, years=int((yg > 0).sum()), worst=float(yg.min()),
                yg=[float(v) for v in yg], tick=int((tc < tb).sum()), p=own_dm_p1(D, fb, fc))


def main():
    P = O.read_panel()
    F3 = O.read_f("T3c3.F3.h22.s0.parquet")
    A = O.anchors(P)
    D = O.prep(O.frame(P, F3, A))
    print("rows", len(D), "maxdate", D["date"].max(), "max tp", D["tp"].max(), "tickers", D["ticker"].nunique())
    f = D["f3"].to_numpy() if "f3" in D else D["f"].to_numpy()
    res = {}
    s1, k1 = O.S1(D, f); s2, w2 = O.S2(D, f); s3, w3, k3 = O.S3(D, f)
    res.update(S1=s1, S2=s2, S3=s3)
    rows = []
    for name, s in (("S1", s1), ("S2", s2), ("S3", s3)):
        a = pd.read_parquet(AUT + f"F3_{name}.h22.dev.parquet"); a["date"] = pd.to_datetime(a["date"])
        a = a.sort_values(["date", "ticker"]).reset_index(drop=True)
        assert (a["date"].to_numpy() == D["date"].to_numpy()).all() and (a["ticker"].to_numpy() == D["ticker"].to_numpy()).all()
        dl = np.abs(np.log(s) - np.log(a["f"].to_numpy()))
        m = metrics(D, f, s)
        rows.append(dict(id=name, maxabs_dlnF=dl.max(), n_gt_1e9=int((dl > 1e-9).sum()), n_gt_1e12=int((dl > 1e-12).sum()), **{k: v for k, v in m.items() if k != "yg"},
                         **{f"y{2017 + i}": v for i, v in enumerate(m["yg"])}))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(R.T)
    R.to_csv(OUT + "repro_S123.csv", index=False)
    pickle.dump(dict(D=D, f=f, s1=s1, s2=s2, s3=s3, k1=k1, w2=w2, w3=w3, k3=k3), open(SCR + "own.pkl", "wb"))
    # параметры PIT по годам (среднее по датам года), как в H22A_PARAMS
    yrs = D["date"].dt.year.to_numpy()
    for nm, v in (("k1", k1), ("w2", w2), ("k3", k3)):
        print(nm, {y: round(float(v[yrs == y].mean()), 6) for y in YEARS})


if __name__ == "__main__":
    main()
