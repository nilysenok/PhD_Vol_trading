"""Р4-V2 п.5: таблица 2.7 (описательная статистика RV 2017–2025) — AFLT, SBER, VTBR (+ ИТОГО) своим пересчётом из features_all.rv."""
import numpy as np, pandas as pd
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
raw = pd.read_parquet(R + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
raw["date"] = pd.to_datetime(raw["date"])
t = pd.read_csv(R + "docs/otchety/gl3v/TAB/CH2/2_7_rv_stat.csv").set_index("ticker")


def stats(x, variant):
    n = len(x); m = x.mean(); d = x - m
    s1 = np.sqrt((d ** 2).sum() / (n - 1)); s0 = np.sqrt((d ** 2).mean())
    m2, m3, m4 = (d ** 2).mean(), (d ** 3).mean(), (d ** 4).mean()
    g1 = m3 / m2 ** 1.5; g2 = m4 / m2 ** 2 - 3
    G1 = g1 * np.sqrt(n * (n - 1)) / (n - 2); G2 = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6)
    lx = np.log(x[x > 0])
    return dict(n=n, mean=m, std=s1, std0=s0, min=x.min(), p25=np.quantile(x, .25), median=np.median(x), p75=np.quantile(x, .75), max=x.max(),
                skew=g1, skew_adj=G1, kurt=g2, kurt_adj=G2, ln_mean=lx.mean(), ln_std=lx.std(ddof=1), ln_std0=lx.std(ddof=0), n_pos=len(lx))


w = raw[(raw.date >= "2017-01-01") & (raw.date <= "2025-12-31")]
for tk in ("AFLT", "SBER", "VTBR", "ИТОГО"):
    x = (w if tk == "ИТОГО" else w[w.ticker == tk]).sort_values("date")
    s = stats(x.rv.to_numpy(float), None); r = t.loc[tk]
    print(f"== {tk}: первая {x.date.min().date()} последняя {x.date.max().date()}  (табл.: {r['first']} / {r['last']}), rv==0: {(x.rv == 0).sum()}")
    for k_my, k_t in [("n", "n"), ("mean", "mean"), ("std", "std"), ("std0", "std"), ("min", "min"), ("p25", "p25"), ("median", "median"), ("p75", "p75"), ("max", "max"),
                      ("skew", "skew"), ("skew_adj", "skew"), ("kurt", "kurt_excess"), ("kurt_adj", "kurt_excess"), ("ln_mean", "ln_mean"), ("ln_std", "ln_std"), ("ln_std0", "ln_std")]:
        a, b = s[k_my], float(r[k_t]); rel = abs(a / b - 1) if b else abs(a - b)
        print(f"   {k_my:9s} мой {a:.10g}  табл. {b:.10g}  отн.разн {rel:.2e} {'OK' if rel < 1e-9 else ''}")
