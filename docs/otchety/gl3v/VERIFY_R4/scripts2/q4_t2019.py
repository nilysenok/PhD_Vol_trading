"""Р4-V2 п.4: 6 ячеек теста 2019 (TAB_ITOG_3.5 / T2019.csv) своим пересчётом: срез 2019 (даты 2019, rv > 0) рядов; пул строк и М17."""
import warnings, hashlib
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q1_s1 import forecast, kl1 as kl1_s1
import q2c_m17 as Q
from q2d_exact import kl4  # мой КЛ4 (по бумагам)

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
G = R + "data/regen/gl3v/"
T = R + "docs/otchety/gl3v/TAB/"
t2019 = pd.read_csv(T + "T2019/T2019.csv"); t35 = pd.read_csv(T + "TAB_ITOG_3.5.csv")
print("sha T2019.csv", hashlib.sha256(open(T + "T2019/T2019.csv", "rb").read()).hexdigest()[:16], " sha TAB_ITOG_3.5.csv", hashlib.sha256(open(T + "TAB_ITOG_3.5.csv", "rb").read()).hexdigest()[:16])
print("T2019.csv ряды:", t2019[["model", "version", "h", "id", "kl", "series_id", "qlike_pool", "qlike_m17"]].to_string())


def pool_m17(date, tk, rv, f):
    m = (date >= "2019-01-01") & (date <= "2019-12-31") & (rv > 0)
    q = pd.Series(rv[m] / f[m] - np.log(rv[m] / f[m]) - 1)
    t = pd.Series(tk[m].to_numpy()).reset_index(drop=True)
    return float(q.mean()), float(q.groupby(t).mean().mean()), int(m.sum()), t.nunique()


out = []
# 1) HAR-J h1 рекомендованная T1S.S1 KL1: мой собственный пересчёт из сырых RV
s1 = kl1_s1(forecast(pd.Timestamp("2026-02-27"), range(2017, 2027), 1))
out.append(("HAR-J h1 rec T1S.S1 KL1 (мой пересчёт с нуля)", pool_m17(s1.date, s1.ticker, s1.rv, s1.fc), 0.2899))
# 2) LightGBM h5 рекомендованная US.L4 KL1 (мой КЛ1 на сырых зёрнах, потери по зёрнам)
fr = []
for s in (42, 43, 44):
    d = Q.load(s); d["fc"] = d.f * Q.kl1(d); fr.append(d)
q = np.mean([f.rv / f.fc - np.log(f.rv / f.fc) - 1 for f in fr], axis=0)
d0 = fr[0]; m = ((d0.date >= "2019-01-01") & (d0.date <= "2019-12-31") & (d0.rv > 0)).to_numpy()
qs = pd.Series(q[m]); out.append(("LightGBM h5 rec US.L4 KL1 (мой КЛ1)", (float(qs.mean()), float(qs.groupby(d0.ticker[m].to_numpy()).mean().mean()), int(m.sum()), 17), 0.3961))
# 3) LightGBM h5 точная T3-FULL KL4 (мой КЛ4 на сырых зёрнах)
fr = []
for s in (42, 43, 44):
    d = Q.load(s, "T3/T3-FULL.h5.s%d.parquet"); d["fc"] = d.f * kl4(d); fr.append(d)
q = np.mean([f.rv / f.fc - np.log(f.rv / f.fc) - 1 for f in fr], axis=0)
d0 = fr[0]; m = ((d0.date >= "2019-01-01") & (d0.date <= "2019-12-31") & (d0.rv > 0)).to_numpy()
qs = pd.Series(q[m]); out.append(("LightGBM h5 exact T3-FULL KL4 (мой КЛ4)", (float(qs.mean()), float(qs.groupby(d0.ticker[m].to_numpy()).mean().mean()), int(m.sum()), 17), 0.3685))
# 4–6) срезы M7 и HAR-J h22 FINAL
for name, p, col, pub in [("LSTM h5 M7", "M7/M7-LSTM-full_h5.parquet", "f", 0.3721), ("GJR-GARCH h5 M7", "M7/M7-GJRZ-full_h5.parquet", "f", 0.7697),
                          ("HAR-J h22 FINAL KL0", "T1/T1-FULL-FINAL_h22.parquet", "f", 0.4225)]:
    d = pd.read_parquet(G + p); d["date"] = pd.to_datetime(d["date"]); d = d.rename(columns={"y": "rv"})
    out.append((name, pool_m17(d.date, d.ticker, d.rv.to_numpy(), d[col].to_numpy()), pub))
for name, (pl, mm, n, nt), pub in out:
    print(f"{name:48s} пул {pl:.4f}  М17 {mm:.4f}  n={n} бумаг={nt}  опубл. {pub:.4f}  разн(пул) {pl - pub:+.5f}")
