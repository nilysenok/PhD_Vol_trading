"""G5: мутанты-утечки (scratch) — как меняют М17 full обеих версий. Честный ряд для сравнения. Других календарей не считается.
A: календарь знает остановку 2022 заранее (версии «остановка» известны с публикации года 2022); B: выходные сессии 2025 известны с 1 января 2025;
C: дата цели из фактической панели бумаги (и категория, и ключ K1); D: умолчание ❓ «как в панели» известно заранее (с 2025-03-02, сразу после плана выходных сессий)."""
import copy
import pickle
import sys

import numpy as np
import pandas as pd

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
import km_own as Q  # noqa: E402

O, C, K, KC = Q.O, Q.C, Q.K, Q.KC


def facts_mut(facts, kind):
    f = copy.deepcopy(facts)
    if kind == "A":
        stop_days = {x["date"] for x in f if x["typ"] == "остановка"}
        f = [x for x in f if x["date"] not in stop_days or x["typ"] == "остановка"]
        for x in f:
            if x["typ"] == "остановка":
                x["kf"] = KC.pub(2022, facts)
    if kind == "B":
        for x in f:
            if x["typ"] == "выходная_сессия" and x["date"].year == 2025:
                x["kf"] = pd.Timestamp("2025-01-01")
    return f


def run(P_, F3, cal, exp, D, f3, mon, px, evg, mode="cal"):
    ctx = Q.Ctx(P_, F3, cal, exp)
    tpc = pd.to_datetime(ctx.tp_cal)
    if mode == "panel":
        e = exp
        r = np.searchsorted(ctx.du, ctx.D["date"].to_numpy("datetime64[ns]"))
        coef = np.zeros(len(ctx.D))
        for i, (d, tp) in enumerate(zip(ctx.D["date"], ctx.D["tp"])):
            coef[i] = ctx.M[r[i], int(Q.cat2([tp], Q.exp_visible(e, d))[0])]
        ctx.coef = coef
        tpc = pd.to_datetime(ctx.D["tp"])
    st = ctx.stages(f3, mon)
    g2, _ = K.g2_rows(ctx.D.assign(tp_cal=tpc), None, evg, px)
    k1 = K.layer(st["CAL"], g2)
    return dict(ens=Q.m17(ctx.D, st["CAL"]), k1=Q.m17(ctx.D, k1), nat=int(pd.isna(tpc).sum()), gap=int((g2 > 0).sum()), tcal=tpc.to_numpy(), D=ctx.D, st=st, g2=g2)


def main():
    S = pickle.load(open(Q.SCR + "own_full_k.pkl", "rb"))
    D, st0, evg, mon = S["D"], S["S"]["main"], S["evg"], S["mon"]["mean"]
    f3 = st0["F3"]
    P_, F3, exp = Q.read_panel(), Q.read_f(Q.F3_FULL), Q.read_exp()
    px = Q.bars_full()
    cal, facts, proj, pdts = Q.KC.default_cal(True)
    only = KC_stop(facts)
    res = [("честная версия", dict(ens=Q.m17(D, st0["CAL"]), k1=Q.m17(D, st0["K1"]), nat=int(pd.isna(S["tp_cal"]).sum()), gap=int((S["g2"] > 0).sum())))]
    for nm, kind in (("A календарь знает остановку 2022 заранее", "A"), ("B выходные сессии 2025 известны с 1 января 2025", "B")):
        c = Q.KC.Cal(Q.KC.build_events(facts_mut(facts, kind), proj, pdts, only_stop=only))
        res.append((nm, run(P_, F3, c, exp, D, f3, mon, px, evg)))
    # D: умолчание «как в панели» известно заранее
    ev = [(pd.Timestamp("2025-03-02") if e[1] == 2 else e[0], e[1], e[2], e[3], e[4]) for e in cal.ev]
    ev = sorted(ev, key=lambda e: e[:3])
    res.append(("D умолчание ❓ «как в панели» известно с 2025-03-02", run(P_, F3, Q.KC.Cal(ev), exp, D, f3, mon, px, evg)))
    res.append(("C дата цели (категория и K1) из фактической панели бумаги", run(P_, F3, cal, exp, D, f3, mon, px, evg, mode="panel")))
    base = res[0][1]
    out = []
    for nm, r in res:
        out.append(dict(variant=nm, tcal_nat=r["nat"], gap_rows=r["gap"], m17_ens=r["ens"], d_ens=r["ens"] - base["ens"], m17_k1=r["k1"], d_k1=r["k1"] - base["k1"]))
    T = pd.DataFrame(out)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(T.to_string())
    T.to_csv(P + "/km_mutants.csv", index=False)
    # по годам для C (где выигрыш)
    rC = res[-1][1]
    yr = D["date"].dt.year.to_numpy()
    qh, qm = O.ql(D["rv"].to_numpy(), st0["K1"]), O.ql(D["rv"].to_numpy(), K.layer(rC["st"]["CAL"], rC["g2"]))
    t = D["ticker"].to_numpy()
    n = pd.Series(t).map(pd.Series(t).value_counts()).to_numpy()
    w = (qh - qm) / n / 17
    print("вклад лет в (честная − мутант C), ENSK1:", {int(y): round(float(w[yr == y].sum()), 6) for y in range(2017, 2026)})


def KC_stop(facts):
    return Q.KC.stop_only_days(facts)


if __name__ == "__main__":
    main()
