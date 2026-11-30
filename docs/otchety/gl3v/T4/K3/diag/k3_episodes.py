"""K3 п. 2 — эпизоды повышенной σ рынка по правилу без цели y (PIT), прогрев 2014-06…2016 и dev 2017–2021.

Рыночный уровень дня d: m_d = среднее по 17 бумагам ln RV_d (только RV до d включительно); w_d — среднее m за 5 сессий.
Порог дня d: расширяющийся квантиль 0,95 значений w за прошлые даты (< d), не меньше 120 дат истории (иначе порога нет).
Эпизод — серия дат с w_d > порога; серии с разрывом ≤ 22 сессий сливаются. Печатаются даты ≤ 2021-12-31: даты ≥ 2022
этим скриптом не читаются (фильтр до расчёта). Это определение эпизодов для отчёта, а не вход прогноза.
Плюс опора деревьев: превышает ли ln RV^m бумаги дня d максимум своего прошлого (обучение шага года Y — даты < 1.1.Y − 22 сессии).
Выход: stdout и `diag/out/k3_episodes.txt`.
"""
import numpy as np
import pandas as pd

import k3_common as K

p = pd.read_parquet(K.ROOT / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"])
p["date"] = pd.to_datetime(p["date"])
p = p[p["date"] <= K.DEV_END].sort_values(["ticker", "date"]).reset_index(drop=True)
lines = []


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


p = p[p["rv"] > 0].copy()
p["l"] = np.log(p["rv"])
p["lm"] = np.log(p.groupby("ticker")["rv"].transform(lambda s: s.rolling(22).mean()))
m = p.groupby("date")["l"].mean().sort_index()
w = m.rolling(5).mean()
thr = pd.Series(np.nan, index=w.index)
vals = w.to_numpy()
for i in range(len(w)):
    past = vals[:i][~np.isnan(vals[:i])]
    if len(past) >= 120:
        thr.iloc[i] = np.quantile(past, 0.95)
flag = (w > thr).fillna(False)
out("даты панели:", m.index.min().date(), "…", m.index.max().date(), "; дат:", len(m), "; первый порог:", thr.first_valid_index().date())
idx = np.flatnonzero(flag.to_numpy())
eps = []
if len(idx):
    s0 = prev = idx[0]
    for i in idx[1:]:
        if i - prev > 22:
            eps.append((s0, prev))
            s0 = i
        prev = i
    eps.append((s0, prev))
out("эпизоды (w_d > PIT-q0,95, слияние при разрыве ≤ 22 сессий):")
for a, b in eps:
    seg = w.iloc[a:b + 1]
    out(f"  {w.index[a].date()} … {w.index[b].date()}: дат {int(flag.iloc[a:b + 1].sum())}, пик w {seg.max():.3f} ({seg.idxmax().date()}),"
        f" порог в начале {thr.iloc[a]:.3f}, превышение пика над порогом {seg.max() - thr.iloc[a]:+.3f}")
yrs = flag.index.year
out("доля дат-флагов по годам:", {int(y): round(float(flag[yrs == y].mean()), 3) for y in sorted(set(yrs))})

# опора деревьев: ln RV^m бумаги против максимума прошлого (пул шага года Y: даты ≤ 31.12.(Y−1) минус 22 сессии)
out("")
out("опора: доля строк (бумага, d) с ln RV^m_d выше максимума своей истории до границы пула шага; по годам и весной 2020")
rows = []
for tk, g in p.groupby("ticker"):
    g = g.dropna(subset=["lm"]).reset_index(drop=True)
    for Y in range(2017, 2022):
        pool = g[g["date"] < pd.Timestamp(f"{Y}-01-01")]
        if len(pool) <= 22:
            continue
        mx = pool["lm"].iloc[:-22].max()
        cur = g[g["date"].dt.year == Y]
        rows.append(pd.DataFrame({"ticker": tk, "date": cur["date"], "over": cur["lm"] - mx}))
o = pd.concat(rows)
o["y"] = o["date"].dt.year
for Y, g in o.groupby("y"):
    out(f"  {Y}: строк {len(g)}, выше максимума {float((g['over'] > 0).mean()):.3f}, среднее превышение при > 0 "
        f"{float(g.loc[g['over'] > 0, 'over'].mean()) if (g['over'] > 0).any() else 0:.3f}")
sp = o[(o["date"] >= "2020-02-01") & (o["date"] <= "2020-04-30")]
out(f"  весна 2020 (d 02…04): строк {len(sp)}, выше максимума {float((sp['over'] > 0).mean()):.3f}; бумаг с хоть одним превышением "
    f"{sp.loc[sp['over'] > 0, 'ticker'].nunique()}")
mx14 = p[(p["date"] >= "2014-12-01") & (p["date"] <= "2015-02-28")].groupby("ticker")["lm"].max()
mx20 = p[(p["date"] >= "2020-02-01") & (p["date"] <= "2020-05-31")].groupby("ticker")["lm"].max()
out("  пик ln RV^m весна 2020 минус пик зимы 2014–2015, по бумагам:", (mx20 - mx14).round(2).to_dict())
K.write_out("k3_episodes", lines)
