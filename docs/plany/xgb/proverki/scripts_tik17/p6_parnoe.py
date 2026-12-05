"""Пункт 6 (описательно, ничего не подбирается): парная разность потерь T12_17o·T2p против T12_16s·T2p (h1; для справки h5, h22) на dev, 2019, full:
среднее разности по дням (среднее по бумагам за день), t по дням с HAC (Newey–West, лаг 5, ядро Бартлетта), разность M17, доля бумаг, где T17o лучше;
мера B версии без каждой из 17 бумаг (минимум–максимум) и «без LSRG». Общая модель I120: ряд прогнозов по дням в csv/parquet листа spec не воспроизводится (см. отчёт).
Запуск: python3 -W ignore p6_parnoe.py -> V17_PARNOE.csv, V17_B_BEZ.csv"""
import numpy as np, pandas as pd
from lib17 import *
from loss17 import *

A, Bs = "T12_17o", "T12_16s"


def nw_t(x, lag=5):
    """t-статистика среднего ряда x с оценкой дисперсии Newey–West (ядро Бартлетта, лаг lag)."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)), float(np.sqrt(s / n))


rows = []
LS = {}
for h in (1, 5, 22):
    la, lb = losses(load(A, h)), losses(load(Bs, h))
    m = la[["ticker", "date", "tdate", "year", "L"]].merge(lb[["ticker", "date", "L"]], on=["ticker", "date"], suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(la) == len(lb)
    m["dL"] = m["L_a"] - m["L_b"]
    for w, S in (("full", m), ("2019", m[m["year"] == 2019]), ("dev", m[(m["year"] <= 2021) & (m["tdate"] <= pd.Timestamp("2021-12-31"))])):
        day = S.groupby("date")["dL"].mean().sort_index()
        t, se = nw_t(day.to_numpy())
        tk_ = S.groupby("ticker")[["L_a", "L_b"]].mean()
        diff = tk_["L_a"] - tk_["L_b"]
        rows.append(dict(h=h, window=w, n_days=len(day), n_rows=len(S), M17_17o=tk_["L_a"].mean(), M17_16s=tk_["L_b"].mean(), dM17=diff.mean(), mean_daily_diff=float(day.mean()),
                         se_hac5=se, t_hac5=t, n_better_17o=int((diff < 0).sum()), n_worse_17o=int((diff > 0).sum()),
                         LSRG_diff=float(diff["LSRG"]), dM17_without_LSRG=float(diff.drop("LSRG").mean())))
    for nm, L in ((A, la), (Bs, lb)):
        LS[(nm, h)] = L
P = pd.DataFrame(rows)
P.to_csv("V17_PARNOE.csv", index=False)
pd.set_option("display.width", 250)
print(P.round(5).to_string())

# мера B без каждой бумаги
out = []
for nm in (A, Bs):
    T = {}
    for h in (1, 5, 22):
        for w, S in wins(LS[(nm, h)]).items():
            if w != "dev":
                T[(h, w)] = S.groupby("ticker")["L"].mean()

    def Bmeasure(drop):
        v = []
        for (h, w), s in T.items():
            m17 = s.drop(drop).mean() if drop else s.mean()
            tg = (TGT_FULL if w == "full" else TGT_2019)[h]
            v.append((max(0.0, (m17 / tg - 1) * 100), h, w))
        return max(v)

    b0 = Bmeasure(None)
    for t in TK:
        b, h, w = Bmeasure(t)
        out.append(dict(stage=nm, drop=t, B_pct=b, binding=f"h{h} {w}", B_all17=b0[0]))
O = pd.DataFrame(out)
O.to_csv("V17_B_BEZ.csv", index=False)
for nm in (A, Bs):
    s = O[O["stage"] == nm]
    print(nm, "B всех 17 =", round(s["B_all17"].iloc[0], 3), "; без каждой по очереди: min", round(s["B_pct"].min(), 3), "(без", s.loc[s["B_pct"].idxmin(), "drop"] + ")", "; max", round(s["B_pct"].max(), 3),
          "(без", s.loc[s["B_pct"].idxmax(), "drop"] + "); без LSRG", round(float(s[s["drop"] == "LSRG"]["B_pct"].iloc[0]), 3), s[s["drop"] == "LSRG"]["binding"].iloc[0])
print(O[O["stage"] == A][["drop", "B_pct", "binding"]].round(3).T.to_string())
