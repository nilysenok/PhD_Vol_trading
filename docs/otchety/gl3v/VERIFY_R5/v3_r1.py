"""G3: решения R1 — T1c8.A1 (HAR-J h22, +4,97 %, 2 года, p 0,30) и T3c8.L1 (LightGBM h22, +3,18 %, p 0,354). Свой код. Один процесс."""
import sys
from math import erf, sqrt

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5")
import vr5  # noqa: E402

R = vr5.ROOT
G = R + "data/regen/gl3v/"
H = 22


def dev_panel_tp():
    P = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"], filters=[("date", "<=", vr5.DEVEND)])
    P["date"] = pd.to_datetime(P["date"])
    P = P[P["ticker"].isin(vr5.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    P["tp"] = P.groupby("ticker", sort=False)["date"].shift(-H)
    return P[["date", "ticker", "tp"]]


def load_dev(path, fcol="f"):
    d = pd.read_parquet(path, columns=["date", "ticker", "rv", fcol]).rename(columns={fcol: "f"})
    d["date"] = pd.to_datetime(d["date"])
    return d


def attach_tp(d):
    d = d.merge(dev_panel_tp(), on=["date", "ticker"], how="left")
    assert d["tp"].notna().all() and (d["tp"] <= vr5.DEVEND).all()
    return d.sort_values(["date", "ticker"]).reset_index(drop=True)


def mult(d, win=None, strict=True, shift=0, min_n=60):
    """KL1-множитель: exp(s²/2), s² (ddof=1) e=ln(rv/f) по парам tp <= date (+shift дней); win — только tp в последних `win` сессиях; < min_n пар -> 1."""
    e = np.log(d["rv"].to_numpy(float) / d["f"].to_numpy(float))
    o = np.argsort(d["tp"].to_numpy())
    tps = d["tp"].to_numpy()[o]
    c1, c2 = np.concatenate([[0], np.cumsum(e[o])]), np.concatenate([[0], np.cumsum(e[o] ** 2)])
    dates = d["date"].to_numpy()
    hi = np.searchsorted(tps, dates + np.timedelta64(shift, "D"), side="right")
    if win is None:
        lo = np.zeros(len(d), int)
    else:
        sess = np.sort(d["date"].to_numpy().astype("datetime64[ns]"))
        sess = np.unique(sess)
        k = np.searchsorted(sess, dates)
        edge = np.where(k >= win, sess[np.maximum(k - win, 0)], np.datetime64("1900-01-01"))
        lo = np.searchsorted(tps, edge, side="right" if strict else "left")
    n = (hi - lo).astype(float)
    ok = n >= min_n
    c = np.ones(len(d))
    s1, s2 = (c1[hi] - c1[lo])[ok], (c2[hi] - c2[lo])[ok]
    c[ok] = np.exp(((s2 - s1 ** 2 / n[ok]) / (n[ok] - 1)) / 2)
    return c


def qlike(rv, f):
    x = np.log(rv) - np.log(f)
    return np.exp(x) - x - 1


def nw_p(z, lag):
    z = np.asarray(z, float)
    T = len(z)
    m = z.mean()
    u = z - m
    lrv = u @ u / T
    for j in range(1, lag + 1):
        lrv += 2 * (1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / T
    t = m / sqrt(lrv / T)
    return t, 0.5 * (1 - erf(t / sqrt(2)))


def m17_by_year(d, L):
    out = {}
    x = pd.DataFrame({"y": d["date"].dt.year.to_numpy(), "t": d["ticker"].to_numpy(), "L": L})
    for y, g in x.groupby("y"):
        out[int(y)] = float(g.groupby("t")["L"].mean().mean())
    return out


def d1_by_year(d, L):
    x = pd.DataFrame({"y": d["date"].dt.year.to_numpy(), "L": L})
    return x.groupby("y")["L"].mean().to_dict()


def dm_m17(d, L0, L1):
    """z_t = Σ_i (L0 − L1)/(17 n_i), n_i — число строк бумаги i в окне; NW лаг max(h−1,1); односторонний p (кандидат лучше при t > 0)."""
    tk = d["ticker"].to_numpy()
    w = vr5.row_w(tk)
    z = pd.Series(w * (L0 - L1)).groupby(d["date"].to_numpy()).sum().sort_index().to_numpy()
    return nw_p(z, max(H - 1, 1))


def check_a1():
    print("=== T1c8.A1 ===")
    fin = vr5.rd("data/regen/gl3v/T1/T1-FULL-FINAL_h22.parquet", ["date", "ticker", "y", "f"]).rename(columns={"y": "rv"})
    fin = fin[fin["rv"] > 0]
    b0a = load_dev(G + "T1/T1c8.B0.dev.h22.parquet")
    d = attach_tp(fin.merge(b0a[["date", "ticker"]], on=["date", "ticker"], how="inner"))
    print("строк dev (мои ключи из FINAL, пересечение с B0 автора):", len(d), "ключи автора:", len(b0a))
    a1a = pd.read_parquet(G + "T1/T1c8.A1.dev.h22.parquet")
    a1a["date"] = pd.to_datetime(a1a["date"])
    mine_keys = set(map(tuple, vr5.dev_keys(H).to_list()))
    print("dev_keys (мои) == ключи B0 автора:", mine_keys == set(zip(b0a["date"], b0a["ticker"])))
    L0 = qlike(d["rv"].to_numpy(float), d["f"].to_numpy(float))
    M0 = float(np.mean(list(m17_by_year(d, L0).values()))) if False else float(vr5.m17_of(np.log(d["rv"].to_numpy(float)), np.log(d["f"].to_numpy(float)), d["ticker"].to_numpy()))
    print("M17 dev B0 (FINAL):", M0)
    res = {}
    for strict in (True, False):
        c = mult(d, win=252, strict=strict)
        f1 = d["f"].to_numpy(float) * c
        L1 = qlike(d["rv"].to_numpy(float), f1)
        M1 = float(vr5.m17_of(np.log(d["rv"].to_numpy(float)), np.log(f1), d["ticker"].to_numpy()))
        y0, y1 = m17_by_year(d, L0), m17_by_year(d, L1)
        better = sum(y1[y] < y0[y] for y in y0)
        t, p = dm_m17(d, L0, L1)
        m = d[["date", "ticker"]].merge(a1a[["date", "ticker", "c", "f"]], on=["date", "ticker"], how="left")
        dc = float(np.nanmax(np.abs(c - m["c"].to_numpy())))
        df = float(np.nanmax(np.abs(f1 / m["f"].to_numpy() - 1)))
        print(f"окно {'> k-252' if strict else '>= k-252'}: M17 A1 {M1:.4f}  снижение {100 * (1 - M1 / M0):.2f} %  лет лучше {better}  DM t {t:.3f} p1 {p:.4f}  "
              f"max|c - c_автора| {dc:.2e}  max|f/f_автора-1| {df:.2e}")
        print("   по годам B0:", {y: round(v, 4) for y, v in y0.items()}, " A1:", {y: round(v, 4) for y, v in y1.items()})
        res[strict] = (M1, better, p)
    # мутант: пул +1 день (закрыто + 1)
    c = mult(d, win=252, shift=1)
    f1 = d["f"].to_numpy(float) * c
    print("мутант «закрыто + 1 день»: M17", float(vr5.m17_of(np.log(d["rv"].to_numpy(float)), np.log(f1), d["ticker"].to_numpy())))
    return res


def geo(frames):
    return np.mean([np.log(f) for f in frames], axis=0)


def check_l1():
    print("=== T3c8.L1 ===")
    base = [attach_tp(load_dev(G + f"T3/T3c3.NOES.h22.s{s}.parquet")) for s in (42, 43, 44)]
    auth = [load_dev(G + f"T3/T3c8.L1.h22.s{s}.parquet") for s in (42, 43, 44)]
    d0 = base[0]
    rv = d0["rv"].to_numpy(float)
    tk = d0["ticker"].to_numpy()
    cands, mdiff = [], []
    for b, a in zip(base, auth):
        assert (b["date"].values == d0["date"].values).all() and (b["ticker"].values == d0["ticker"].values).all()
        c = mult(b)
        cands.append(b["f"].to_numpy(float) * c)
        m = b[["date", "ticker"]].merge(a, on=["date", "ticker"], how="left")
        mdiff.append(float(np.nanmax(np.abs(cands[-1] / m["f"].to_numpy() - 1))))
    print("max|f_мой/f_автора - 1| по зёрнам:", mdiff, " c: min %.3f max %.3f mean %.3f" % (mult(base[0]).min(), mult(base[0]).max(), mult(base[0]).mean()))
    Lb = np.mean([qlike(rv, b["f"].to_numpy(float)) for b in base], axis=0)
    Lc = np.mean([qlike(rv, f) for f in cands], axis=0)
    yb, yc = d1_by_year(d0, Lb), d1_by_year(d0, Lc)
    D1b, D1c = np.mean(list(yb.values())), np.mean(list(yc.values()))
    eff = 100 * (1 - D1c / D1b)
    ye = {y: 100 * (1 - yc[y] / yb[y]) for y in yb}
    print(f"D1 база {D1b:.4f} кандидат {D1c:.4f} эффект {eff:.2f} %  лет лучше {sum(v > 0 for v in ye.values())}  худший год {min(ye.values()):.2f} %  по годам: "
          f"{ {y: round(v, 2) for y, v in ye.items()} }")
    # бумаги: по среднему потерь зёрен и по геом. среднему зёрен
    for nm, A, B in (("среднее потерь зёрен", Lb, Lc), ("геом. среднее зёрен", qlike(rv, np.exp(geo([b['f'].to_numpy(float) for b in base]))),
                                                           qlike(rv, np.exp(geo(cands))))):
        tb = pd.Series(A).groupby(tk).mean()
        tc = pd.Series(B).groupby(tk).mean()
        print(f"бумаг лучше ({nm}):", int((tc < tb).sum()), "хуже", int((tc > tb).sum()), " М17 base %.4f cand %.4f" % (tb.mean(), tc.mean()))
        t, p = dm_m17(d0, A, B)
        print(f"   DM (z = M17-разность) NW лаг 21: t {t:.3f} p1 {p:.4f}")
        z = pd.Series(A - B).groupby(d0["date"].to_numpy()).mean().sort_index().to_numpy()
        t, p = nw_p(z, 21)
        print(f"   DM (z = простое среднее по бумагам дня) NW лаг 21: t {t:.3f} p1 {p:.4f}")
    # кросс-основа таблицы автора: кандидат (среднее потерь зёрен) против базы Fb (геом. среднее зёрен)
    Lgb = qlike(rv, np.exp(geo([b['f'].to_numpy(float) for b in base])))
    tb = pd.Series(Lgb).groupby(tk).mean()
    for nm, B in (("основа, среднее потерь", Lb), ("кандидат, среднее потерь", Lc)):
        tc = pd.Series(B).groupby(tk).mean()
        print(f"против Fb (геом. основа): {nm}: лучше {int((tc < tb).sum())} / хуже {int((tc > tb).sum())} / равно {int((tc == tb).sum())}")
    # зёрна
    per =[100 * (1 - np.mean(list(d1_by_year(d0, qlike(rv, f)).values())) / np.mean(list(d1_by_year(d0, qlike(rv, b["f"].to_numpy(float))).values())))
           for b, f in zip(base, cands)]
    print("эффект по зёрнам, %:", [round(x, 2) for x in per], " все лучше:", all(x > 0 for x in per))
    # мутант «закрыто + 1»
    cm = [b["f"].to_numpy(float) * mult(b, shift=1) for b in base]
    Lm = np.mean([qlike(rv, f) for f in cm], axis=0)
    print("мутант пул +1 день: D1 кандидат", float(np.mean(list(d1_by_year(d0, Lm).values()))))


if __name__ == "__main__":
    check_a1()
    check_l1()
