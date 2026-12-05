"""Пункт 6 (описательно, ничего не подбирается): (а) парная разность потерь T12_18gp12·T2c30 (и ·T2p) против T12_17o·T2p на h1 и h5 (справка h22): dev, 2019, full — разность M17, среднее по дням разности
(среднее по бумагам за день), t по дням (Newey–West, ядро Бартлетта, лаг 5), число бумаг, где новая лучше; (б) мера B версии без каждой из 17 бумаг по очереди (T12_18gp12·T2c30 и ·T2p; для сравнения
T12_17o·T2p): минимум–максимум, сколько раз B > 0, и запас — наибольшее подписанное отклонение от цели (минус — внутри цели).
Запуск: python3 -W ignore p6_parnoe.py -> V18_PARNOE.csv, V18_B_BEZ.csv"""
import numpy as np, pandas as pd
from lib18 import *

NEW, OLD = "T12_18gp12", "T12_17o"
VERS = [("new_c30", NEW, 0.30), ("new_p", NEW, 0.25), ("old_p", OLD, 0.25)]


def nw_t(x, lag=5):
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)), float(np.sqrt(s / n))


LS = {}
for nm, st, c in VERS:
    for h in (1, 5, 22):
        LS[(nm, h)] = losses(load(st, h), c)
rows = []
for nm in ("new_c30", "new_p"):
    for h in (1, 5, 22):
        la, lb = LS[(nm, h)], LS[("old_p", h)]
        m = la[["ticker", "date", "tdate", "year", "L"]].merge(lb[["ticker", "date", "L"]], on=["ticker", "date"], suffixes=("_a", "_b"), validate="one_to_one")
        assert len(m) == len(la) == len(lb)
        m["dL"] = m["L_a"] - m["L_b"]
        for w, S in (("full", m), ("2019", m[m["year"] == 2019]), ("dev", m[(m["year"] <= 2021) & (m["tdate"] <= pd.Timestamp("2021-12-31"))])):
            day = S.groupby("date")["dL"].mean().sort_index()
            t, se = nw_t(day.to_numpy())
            tk_ = S.groupby("ticker")[["L_a", "L_b"]].mean()
            diff = tk_["L_a"] - tk_["L_b"]
            rows.append(dict(version=nm, h=h, window=w, n_days=len(day), n_rows=len(S), M17_new=tk_["L_a"].mean(), M17_old=tk_["L_b"].mean(), dM17=diff.mean(), mean_daily_diff=float(day.mean()),
                             se_hac5=se, t_hac5=t, n_better_new=int((diff < 0).sum()), n_worse_new=int((diff > 0).sum()), LSRG_diff=float(diff["LSRG"]), dM17_without_LSRG=float(diff.drop("LSRG").mean())))
P = pd.DataFrame(rows)
P.to_csv("V18_PARNOE.csv", index=False)
pd.set_option("display.width", 250)
print(P[P["version"] == "new_c30"].round(5).to_string())
print(P[P["version"] == "new_p"].round(5).to_string())

out = []
for nm in ("new_c30", "new_p", "old_p"):
    T = {}
    for h in (1, 5, 22):
        for w, S in wins(LS[(nm, h)]).items():
            if w != "dev":
                T[(h, w)] = S.groupby("ticker")["L"].mean()

    def meas(drop):
        v = []
        for (h, w), s in T.items():
            m17 = s.drop(drop).mean() if drop else s.mean()
            tg = (TGT_FULL if w == "full" else TGT_2019)[h]
            v.append(((m17 / tg - 1) * 100, h, w))
        sg = max(v)
        return max(0.0, sg[0]), sg[0], f"h{sg[1]} {sg[2]}"

    b0 = meas(None)
    for t in TK:
        b, sg, bind = meas(t)
        out.append(dict(version=nm, drop=t, B_pct=b, max_signed_dev_pct=sg, binding=bind, B_all17=b0[0], signed_all17=b0[1], binding_all17=b0[2]))
O = pd.DataFrame(out)
O.to_csv("V18_B_BEZ.csv", index=False)
for nm in ("new_c30", "new_p", "old_p"):
    s = O[O["version"] == nm]
    print(nm, "с 17: B =", round(s["B_all17"].iloc[0], 4), ", наибольшее подписанное откл.", round(s["signed_all17"].iloc[0], 4), s["binding_all17"].iloc[0], "; без одной из 17: B min", round(s["B_pct"].min(), 3),
          "max", round(s["B_pct"].max(), 3), "(без", s.loc[s["B_pct"].idxmax(), "drop"] + ", " + s.loc[s["B_pct"].idxmax(), "binding"] + "); B > 0 в", int((s["B_pct"] > 1e-12).sum()), "из 17;",
          "без LSRG:", round(float(s[s["drop"] == "LSRG"]["B_pct"].iloc[0]), 3))
    print("   ", dict(zip(s["drop"], s["B_pct"].round(3))))
    print("    подписанное откл. (мин–макс):", round(s["max_signed_dev_pct"].min(), 3), round(s["max_signed_dev_pct"].max(), 3))
