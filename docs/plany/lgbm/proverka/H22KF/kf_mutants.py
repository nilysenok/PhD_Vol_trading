"""G5: мутанты-утечки на full (scratch): как меняется М17 full. Честный ряд версии — для сравнения; других вариантов не считается."""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402

O, C, K = Q.O, Q.C, Q.K
_orig_pick = O.pit_pick


def leaky_pick(D, cand_fn, grid, nmin=60):
    """Мутант: параметр слоя выбран по ВСЕМ парам выборки (включая будущие для d), одно значение на все даты."""
    ok = D["tp"].notna().to_numpy()
    y = D["rv"].to_numpy(float)
    losses = np.array([O.ql(y, cand_fn(v))[ok].sum() for v in grid])
    return np.full(len(D), grid[int(np.argmin(losses))], dtype=float)


def main():
    S = pickle.load(open(Q.SCR + "own_full.pkl", "rb"))
    D, evg, g2h = S["D"], S["evg"], S["g2"]
    st = S["S"]["main"]
    P, F3, days, exp = Q.read_panel(), Q.read_f(Q.F3_FULL), Q.read_days(), Q.read_exp()
    ctx = Q.Ctx(P, F3, days, exp)
    px = Q.bars_full()
    f3, mon = st["F3"], S["mon"]["mean"]
    Dk = D.assign(tp_cal=pd.to_datetime(S["tp_cal"]))
    res = [("честная версия", int((g2h > 0).sum()), Q.m17(D, st["K1"]))]
    # M1: без условия объявления
    e1 = evg.assign(announce_pit=pd.Timestamp("1900-01-01"))
    g, _ = K.g2_rows(Dk, None, e1, px)
    res.append(("M1 событие без условия объявления", int((g > 0).sum()), Q.m17(D, K.layer(st["CAL"], g))))
    # M2: гэп +1 сессия панели
    cal = np.unique(P["date"].to_numpy("datetime64[ns]"))
    for k in (1, -1):
        e2 = evg.copy()
        i = np.searchsorted(cal, e2["gap"].to_numpy("datetime64[ns]")) + k
        e2["gap"] = pd.DatetimeIndex(cal[np.clip(i, 0, len(cal) - 1)])
        g, _ = K.g2_rows(Dk, None, e2, px)
        res.append((f"M2 гэп {k:+d} день", int((g > 0).sum()), Q.m17(D, K.layer(st["CAL"], g))))
    # M3: параметры слоёв по всей выборке
    O.pit_pick = leaky_pick
    try:
        s3 = ctx.stages(f3, mon)
    finally:
        O.pit_pick = _orig_pick
    res.append(("M3a параметры слоёв (w, κ, β, γ) по всей выборке, без K1", 0, Q.m17(D, s3["CAL"])))
    res.append(("M3a + K1", int((g2h > 0).sum()), Q.m17(D, K.layer(s3["CAL"], g2h))))
    # M3b: плюс коэффициенты календаря по всей выборке (последняя строка M)
    Mfull = np.repeat(ctx.M[-1:], len(ctx.M), axis=0)
    ctx.coef = C.coef_rows(ctx.D, ctx.du, Mfull, ctx.tcat)
    O.pit_pick = leaky_pick
    try:
        s3b = ctx.stages(f3, mon)
    finally:
        O.pit_pick = _orig_pick
    res.append(("M3b + коэффициенты календаря c по всей выборке, без K1", 0, Q.m17(D, s3b["CAL"])))
    res.append(("M3b + K1", int((g2h > 0).sum()), Q.m17(D, K.layer(s3b["CAL"], g2h))))
    # M4: тип даты (и цель K1) из панели вместо календаря, видимого на d
    gp, _ = K.g2_rows(D.assign(tp_cal=D["tp"]), None, evg, px)
    res.append(("M4a K1 по tp панели (цель в 2025 известна), календарь прежний", int((gp > 0).sum()), Q.m17(D, K.layer(st["CAL"], gp))))
    ctx2 = Q.Ctx(P, F3, days, exp)
    coef = np.zeros(len(ctx2.D))
    cache = {}
    for i, (d, tp) in enumerate(zip(ctx2.D["date"], ctx2.D["tp"])):
        ev = Q.exp_visible(exp, d)  # экспирации; категории прошлых дат (M) — как у версии
        r = int(np.searchsorted(ctx2.du, d.to_datetime64()))
        coef[i] = ctx2.M[r, int(Q.cat2([tp], ev)[0])]
    ctx2.coef = coef
    s4 = ctx2.stages(f3, mon)
    res.append(("M4b тип даты t⁺ (календарь) из tp панели, без K1", 0, Q.m17(D, s4["CAL"])))
    res.append(("M4b + K1 прежний", int((g2h > 0).sum()), Q.m17(D, K.layer(s4["CAL"], g2h))))
    res.append(("M4a+M4b (тип даты и K1 из панели)", int((gp > 0).sum()), Q.m17(D, K.layer(s4["CAL"], gp))))
    base = res[0][2]
    R = pd.DataFrame(res, columns=["variant", "gap_rows", "m17_full"])
    R["d_vs_honest"] = R["m17_full"] - base
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(R.to_string())
    R.to_csv(Q.PDIR + "H22KF/kf_mutants.csv", index=False)


if __name__ == "__main__":
    main()
