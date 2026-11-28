"""Р4-V п.2: пересчёт решений R1 цикла 3 (h5, h22) по рядам dev (unit pkl) своим кодом; сверка с C3_R1.csv."""
import pickle, sys
import numpy as np, pandas as pd
from math import sqrt, lgamma, pi, ceil
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
ref = pd.read_csv(R + "docs/otchety/gl3v/T4/C3/C3_R1.csv")


def tcdf(t, df):
    xs = np.linspace(-80, t, 200001)
    pdf = np.exp(-(df + 1) / 2 * np.log1p(xs ** 2 / df)) * np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    return float(np.trapezoid(pdf, xs))


def ncdf(t):
    from math import erf
    return 0.5 * (1 + erf(t / sqrt(2)))


for h, fn in ((5, "T4C3H5.unit_h5_O.pkl"), (22, "T4C3H22.unit_h22_O.pkl")):
    u = pickle.load(open(R + "data/regen/gl3v/T4/" + fn, "rb"))
    k = u["key"].reset_index(drop=True)
    y = k["y"].to_numpy(float)
    print("\n=== h", h, "строк", len(k), "dates≤", k.date.max(), "tp≤", k.tp.max(), "b0", u["b0"], "chain", u["chain"])
    s = {n: np.asarray(v, float) for n, v in u["series"].items()}
    # определить шкалу: ln F или F
    a = s["B0"]
    isln = np.nanmedian(a) < 0
    F = {n: (np.exp(v) if isln else v) for n, v in s.items()}
    k["year"] = pd.to_datetime(k.date).dt.year
    q = {n: y / f - np.log(y / f) - 1 for n, f in F.items()}
    Q = pd.DataFrame(q); Q["ticker"] = k.ticker.values; Q["year"] = k.year.values; Q["date"] = k.date.values
    m17 = Q.groupby("ticker")[list(F)].mean().mean()
    my = Q.groupby(["year", "ticker"])[list(F)].mean().groupby("year").mean()
    mt = Q.groupby("ticker")[list(F)].mean()
    g = Q.groupby("ticker")["date"].transform("size")
    # B0 из ряда: проверить, что B0 == min m17 среди H,X,L
    print("M17 dev H,X,L:", m17[["H", "X", "L"]].round(5).to_dict(), "→ argmin", m17[["H", "X", "L"]].idxmin(), "; B0 в unit:", u["b0"])
    print("B0 равен каналу:", [c for c in "HXL" if np.array_equal(s[c], s["B0"])])
    rows = []
    for _, r in ref[ref.h == h].iterrows():
        n = r["name"]
        adv = 1 - m17[n] / m17["B0"]
        yd = my[n] / my["B0"] - 1
        better = int((my[n] < my["B0"]).sum()); worst = float(yd.max())
        tb = int((mt[n] < mt["B0"]).sum())
        res = {}
        D = (((Q["B0"] - Q[n]) / (17 * g)).groupby(Q["date"]).sum()).sort_index().to_numpy()
        T = len(D); x = D - D.mean()
        for L in (max(h - 1, 1), h - 1 + ceil(4 * (T / 100) ** (2 / 9))):
            v = x @ x / T + 2 * sum((1 - l / (L + 1)) * (x[l:] @ x[:-l]) / T for l in range(1, L + 1))
            t = D.mean() / sqrt(v / T)
            res[L] = 1 - ncdf(t)
        rows.append((n, adv, r.adv, better, int(r.years_better), worst, r.year_worst, tb, int(r.tickers_better), res, r.p_dm))
    print("name  adv(мой) adv(их) | лет(мой/их) | worst(мой/их) | бумаг(мой/их) | p(лаги: норм.) их p")
    for n, adv, adv0, b, b0, w, w0, tb, tb0, res, p0 in rows:
        print(f"{n:5s} {adv:+.6f} {adv0:+.6f} | {b}/{b0} | {w:+.5f}/{w0:+.5f} | {tb}/{tb0} | " + " ".join(f"L{L}:{p:.4f}" for L, p in res.items()) + f" | {p0:.4f}")
    # R1 решение: (а)(б)(в)(г), контроль не проверяется здесь, (д) недоступно
    print("--- решение по (а)(б)(в)(г) моё vs их флаги a,b,c,d")
    for (n, adv, adv0, b, b0, w, w0, tb, tb0, res, p0), (_, r) in zip(rows, ref[ref.h == h].iterrows()):
        mine = (adv >= 0.005, (b >= 3 and w <= 0.05), tb >= 10, list(res.values())[0] < 0.10)
        theirs = (bool(r.a), bool(r.b), bool(r.c), bool(r.d))
        print(n, "мои abcd", mine, "их", theirs, "СОВПАЛО" if mine == theirs else "РАЗНИЦА")
