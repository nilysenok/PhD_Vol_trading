"""G2: PIT на 2022–2025. Для каждой даты d: все входы усечены на d (панель, ряды F3/MON, события с announce ≤ d, бары ≤ d, календарь — годы ≤ год d),
rv строк с ещё не закрытой целью (t⁺ > d) заменён случайным мусором; прогноз дня d обязан совпасть с прогнозом полного прогона (по каждой ступени)."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402
from kf_main import mon_aligned  # noqa: E402

O, K = Q.O, Q.K
OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF/"


def pick_dates(D, g2):
    du = pd.DatetimeIndex(np.sort(D["date"].unique()))
    d22 = du[du >= "2022-01-01"]
    pick = set()
    stop_before = du[du < "2022-02-26"][-1]
    for d in du[(du >= "2022-02-10") & (du <= "2022-04-05")]:
        if d in (stop_before, ) or d >= pd.Timestamp("2022-03-23"):
            pick.add(d)
    pick |= set(du[(du >= "2022-02-14") & (du <= "2022-02-16")])
    for y in (2022, 2023, 2024, 2025):
        yy = d22[d22.year == y]
        pick |= set(yy[:2]) | set(yy[-2:])
    gd = pd.DatetimeIndex(np.sort(D["date"].to_numpy()[g2 > 0]))
    gd = gd[gd >= "2022-01-01"]
    pick |= set(gd.unique()[:: max(1, len(gd.unique()) // 14)])
    sat = d22[d22.dayofweek == 5]
    pick |= set(sat[:: max(1, len(sat) // 8)])
    rng = np.random.default_rng(7)
    pick |= set(d22[rng.choice(len(d22), 8, replace=False)])
    return sorted(pick)


def main():
    S = pickle.load(open(Q.SCR + "own_full.pkl", "rb"))
    D, evg, g2f = S["D"], S["evg"], S["g2"]
    fin = S["S"]["main"]
    P, F3, days, exp, px = Q.read_panel(), Q.read_f(Q.F3_FULL), Q.read_days(), Q.read_exp(), Q.bars_full()
    mon_all = S["mon"]["mean"]
    F3 = F3.sort_values(["date", "ticker"]).reset_index(drop=True)
    key_full = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    mon_s = pd.Series(mon_all, index=key_full)
    rng = np.random.default_rng(11)
    rows = []
    dates = pick_dates(D, g2f)
    print("дат:", len(dates), flush=True)
    for d in dates:
        Pt = P[P["date"] <= d]
        Ft = F3[F3["date"] <= d].copy()
        tpf = D.set_index(["date", "ticker"])["tp"].reindex(pd.MultiIndex.from_frame(Ft[["date", "ticker"]])).to_numpy()
        fut = tpf > np.datetime64(d)
        Ft.loc[fut, "rv"] = np.exp(rng.normal(-5, 1, int(fut.sum())))
        days_t = days[days.dt.year <= d.year]
        exp_t = exp[exp["known_from"] <= d]
        ctx = Q.Ctx(Pt, Ft, days_t.reset_index(drop=True), exp_t)
        Dt = ctx.D
        mon_t = mon_s.reindex(pd.MultiIndex.from_frame(Dt[["date", "ticker"]])).to_numpy()
        st = ctx.stages(Dt["f"].to_numpy(), mon_t)
        ev = evg[evg["announce_pit"] <= d].reset_index(drop=True)
        g2, _ = K.g2_rows(Dt.assign(tp_cal=pd.to_datetime(ctx.tp_cal)), None, ev, px[px["date"] <= d])
        st["K1"] = K.layer(st["CAL"], g2)
        m_t = (Dt["date"] == d).to_numpy()
        m_f = (D["date"] == d).to_numpy()
        assert (Dt.loc[m_t, "ticker"].to_numpy() == D.loc[m_f, "ticker"].to_numpy()).all()
        r = dict(date=d.date(), n_tick=int(m_t.sum()), g2_rows=int((g2[m_t] > 0).sum()), g2_rows_full=int((g2f[m_f] > 0).sum()))
        for k in ("ENS", "SLICE", "FLOOR", "CAP", "CAL", "K1"):
            ref = fin[k][m_f]
            r["d_" + k] = float(np.max(np.abs(np.log(st[k][m_t]) - np.log(ref))))
        rows.append(r)
        print(r, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT + "kf_pit.csv", index=False)
    cols = [c for c in R.columns if c.startswith("d_")]
    print("ДАТ", len(R), "max по ступеням:", R[cols].max().to_dict(), "расхождений > 1e-12:", int((R[cols].max(axis=1) > 1e-12).sum()),
          "| g2 строк совпали:", bool((R["g2_rows"] == R["g2_rows_full"]).all()), "| строк гэпа на этих датах:", int(R["g2_rows"].sum()))


if __name__ == "__main__":
    main()
