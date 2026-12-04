"""Дополнения: (а) отрицательный контроль PIT-теста (мутант «параметры по всей выборке» усечением обнаруживается); (б) вклад календарного слоя на 396 строках (потолок влияния ex-post календаря 2022 / VTBR 2024);
(в) 2025: доля строк и вклад слоёв."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402
import kf_mutants as MU  # noqa: E402
from kf_stability import year_contrib  # noqa: E402

O = Q.O


def run_leaky(P, F3, days, exp, mon_s):
    ctx = Q.Ctx(P, F3, days, exp)
    mon_t = mon_s.reindex(pd.MultiIndex.from_frame(ctx.D[["date", "ticker"]])).to_numpy()
    O.pit_pick = MU.leaky_pick
    try:
        st = ctx.stages(ctx.D["f"].to_numpy(), mon_t)
    finally:
        O.pit_pick = MU._orig_pick
    return ctx.D, st


def main():
    S = pickle.load(open(Q.SCR + "own_full.pkl", "rb"))
    D, st = S["D"], S["S"]["main"]
    P, F3, days, exp = Q.read_panel(), Q.read_f(Q.F3_FULL), Q.read_days(), Q.read_exp()
    mon_s = pd.Series(S["mon"]["mean"], index=pd.MultiIndex.from_frame(D[["date", "ticker"]]))
    # (а) отрицательный контроль
    Df, stf = run_leaky(P, F3, days, exp, mon_s)
    for d in (pd.Timestamp("2022-03-24"), pd.Timestamp("2023-06-01"), pd.Timestamp("2024-09-02")):
        Dt, stt = run_leaky(P[P["date"] <= d], F3[F3["date"] <= d], days[days.dt.year <= d.year].reset_index(drop=True), exp[exp["known_from"] <= d], mon_s)
        a = np.log(stf["CAL"][(Df["date"] == d).to_numpy()])
        b = np.log(stt["CAL"][(Dt["date"] == d).to_numpy()])
        print("отрицательный контроль (мутант M3 «параметры по всей выборке»):", d.date(), "max |Δ ln F| усечённый против полного =", float(np.abs(a - b).max()))
    # (б) 396 строк
    df396 = pickle.load(open(Q.SCR + "strange.pkl", "rb"))["df396"]
    m = np.zeros(len(D), bool)
    m[df396.index.to_numpy()] = True
    qb, qc = O.ql(D["rv"].to_numpy(), st["CAP"]), O.ql(D["rv"].to_numpy(), st["CAL"])
    n = pd.Series(1, index=D.index).groupby(D["ticker"]).transform("size").to_numpy()
    contrib = (((qb - qc) / n)[m]).sum() / 17
    print("вклад календарного слоя на 396 строках (CAP − CAL по QLIKE) в M17:", float(contrib), "| в % от запаса до цели 0,002544:", float(contrib / (0.850 - 0.847455691) * 100))
    for nm, mm in (("2022 (374 строки)", m & (D["date"].dt.year == 2022).to_numpy()), ("VTBR 2024 (22 строки)", m & (D["date"].dt.year == 2024).to_numpy())):
        print("  ", nm, float((((qb - qc) / n)[mm]).sum() / 17))
    # (в) 2025
    y25 = (D["date"].dt.year == 2025).to_numpy()
    print("2025: строк", int(y25.sum()), "доля", round(y25.mean() * 100, 1), "%; календарь и K1 на 2025 не действуют (t⁺ не видна) — вклад слоёв CAL/K1 в 2025:",
          float(year_contrib(D, st["CAP"], st["K1"]).get(2025, 0.0)))
    yc = year_contrib(D, st["FLOOR"], st["K1"])
    print("вклад лет (ΔM17 FLOOR → K1, потолок+календарь+K1):", {int(k): round(float(v), 5) for k, v in yc.items()})
    # rows 2022 stoppage: сколько строк 2022 с датой d в окне остановки, бумаги
    print("строк с d 2022-02-28…2022-03-23 в кадре:", int(((D["date"] >= "2022-02-28") & (D["date"] <= "2022-03-23")).sum()))


if __name__ == "__main__":
    main()
