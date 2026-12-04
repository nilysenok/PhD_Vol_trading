"""G3: воспроизведение рядов H22-11.ENS.K и H22-18.ENSK1.K на full своим кодом и своим календарём; сверка с рядами автора; М17 full и dev."""
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M")
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import km_own as Q  # noqa: E402
import kf_main as KM  # noqa: E402  (mon_aligned — мой прежний код)

O, C, K = Q.O, Q.C, Q.K


def author(name):
    a = pd.read_parquet(Q.AUT + f"h22m/{name}.parquet")
    a["date"] = pd.to_datetime(a["date"])
    return a.sort_values(["date", "ticker"]).reset_index(drop=True)


def main():
    import os
    os.makedirs(Q.SCR, exist_ok=True)
    t0 = time.time()
    P = Q.read_panel()
    F3 = Q.read_f(Q.F3_FULL)
    cal, facts, proj, pdts = Q.KC.default_cal(True)
    exp = Q.read_exp()
    ctx = Q.Ctx(P, F3, cal, exp)
    D = ctx.D
    print("кадр", D.shape, D["date"].min().date(), D["date"].max().date(), "tp NaT:", int(D["tp"].isna().sum()), "tcal NaT:", int(pd.isna(ctx.tp_cal).sum()), round(time.time() - t0), "c", flush=True)
    f3 = D["f"].to_numpy()
    print("база F3 М17 full:", Q.m17(D, f3), flush=True)
    mon = KM.mon_aligned(D)
    S = {"main": ctx.stages(f3, mon["mean"])}
    print("ступени", round(time.time() - t0), "c", flush=True)
    e = Q.classify_svod(True)
    ok = e[e["why"] == "ok"].reset_index(drop=True)
    evg = Q.with_gap(ok, np.unique(P["date"].to_numpy("datetime64[ns]")))
    px = Q.bars_full()
    Dk = D.assign(tp_cal=pd.to_datetime(ctx.tp_cal))
    g2, nev = K.g2_rows(Dk, None, evg, px)
    S["main"]["K1"] = K.layer(S["main"]["CAL"], g2)
    print("K1: строк гэпа", int((g2 > 0).sum()), "по годам d:", {int(y): int(((g2 > 0) & (D['date'].dt.year.to_numpy() == y)).sum()) for y in range(2017, 2026)}, round(time.time() - t0), "c", flush=True)
    for s in (42, 43, 44):
        S[s] = ctx.stages(f3, mon[s])
        S[s]["K1"] = K.layer(S[s]["CAL"], g2)
        print("зерно", s, "ENS.K", round(Q.m17(D, S[s]["CAL"]), 6), "ENSK1.K", round(Q.m17(D, S[s]["K1"]), 6), round(time.time() - t0), "c", flush=True)
    pickle.dump(dict(D=D, S=S, g2=g2, nev=nev, evg=evg, e=e, tp_cal=ctx.tp_cal, mon=mon, X=ctx.X, M=ctx.M, tcat=ctx.tcat, du=ctx.du, coef=ctx.coef), open(Q.SCR + "own_full_k.pkl", "wb"))
    # сверка с рядами автора
    for nm, mine in (("H22-11.ENS.K", S["main"]["CAL"]), ("H22-18.ENSK1.K", S["main"]["K1"])):
        a, ad = author(nm + ".full.h22"), author(nm + ".h22.dev")
        same_keys = bool((a["date"].to_numpy() == D["date"].to_numpy()).all() and (a["ticker"].to_numpy() == D["ticker"].to_numpy()).all())
        d = np.abs(np.log(mine) - np.log(a["f"].to_numpy()))
        line = f"{nm}: ключи совпали {same_keys} ({len(a)}/{len(D)}); max |Δ ln F| {d.max():.3g}, строк > 1e-9: {int((d > 1e-9).sum())}"
        if "g2" in a:
            dg = np.abs(g2 - a["g2"].to_numpy())
            line += f"; max |Δ g2| {dg.max():.3g}; шаблон g2>0 расходится на {int(((g2 > 0) != (a['g2'].to_numpy() > 0)).sum())}"
        print(line)
        mf_m, mf_a = Q.m17(D, mine), Q.m17(D, a["f"].to_numpy())
        print(f"  М17 full: мой {mf_m:.12f} | автор (его ряд моей свёрткой) {mf_a:.12f} | Δ {mf_m - mf_a:.2e}")
        key = pd.MultiIndex.from_frame(ad[["date", "ticker"]])
        mk = pd.MultiIndex.from_frame(D[["date", "ticker"]]).isin(key)
        Dd = D[mk]
        md = Q.m17(Dd, mine[mk])
        ma = Q.m17(ad.assign(), ad["f"].to_numpy()) if False else None
        # М17 dev автора его рядом dev моей свёрткой (rv — из его же ряда)
        qa = pd.DataFrame({"t": ad["ticker"].to_numpy(), "q": O.ql(ad["rv"].to_numpy(), ad["f"].to_numpy())}).groupby("t")["q"].mean().mean()
        print(f"  строк dev {int(mk.sum())} (в ряде dev автора {len(ad)}); М17 dev: мой {md:.12f} | автор (dev-ряд) {qa:.12f} | Δ {md - qa:.2e}")
    # ключевые М17 для таблицы
    print("всего", round(time.time() - t0), "c")


if __name__ == "__main__":
    main()
