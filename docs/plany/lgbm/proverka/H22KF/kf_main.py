"""G1: воспроизведение ряда H22-18.ENSK1 на full своим кодом; ступени (основной MON = среднее трёх зёрен и по зёрнам); K1; сверка с рядом автора."""
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22KF")
import kf_own as Q  # noqa: E402

O, C, K = Q.O, Q.C, Q.K


def mon_aligned(D, seeds=(42, 43, 44)):
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    out = {}
    for s in seeds:
        m = Q._read(Q.MON_FULL.format(s), ["date", "ticker", "f"]).set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()
        assert np.isfinite(m).all()
        out[s] = m
    out["mean"] = np.exp(np.mean([np.log(out[s]) for s in seeds], axis=0))
    return out


def k1_inputs(ctx, strict=True):
    e = Q.classify_svod(strict)
    ok = e[e["why"] == "ok"].reset_index(drop=True)
    cal = np.unique(ctx.P["date"].to_numpy("datetime64[ns]"))
    evg = Q.with_gap(ok, cal)
    px = Q.bars_full()
    return e, evg, px


def main():
    t0 = time.time()
    P = Q.read_panel()
    F3 = Q.read_f(Q.F3_FULL)
    days, exp = Q.read_days(), Q.read_exp()
    ctx = Q.Ctx(P, F3, days, exp)
    D = ctx.D
    print("кадр", D.shape, D["date"].min(), D["date"].max(), "tp NaT:", int(D["tp"].isna().sum()), round(time.time() - t0), "c", flush=True)
    f3 = D["f"].to_numpy()
    # факт ряда = RV панели в t⁺
    pv = P.set_index(["ticker", "date"])["rv"]
    ck = pv.reindex(pd.MultiIndex.from_arrays([D["ticker"], D["tp"]])).to_numpy()
    print("rv файла == rv панели в t⁺ (rtol 1e-12):", bool(np.allclose(D["rv"].to_numpy(), ck, rtol=1e-12)), flush=True)
    mon = mon_aligned(D)
    print("база F3 М17 full:", Q.m17(D, f3), flush=True)
    S = {}
    S["main"] = ctx.stages(f3, mon["mean"])
    print("ступени main", round(time.time() - t0), "c", flush=True)
    e, evg, px = k1_inputs(ctx)
    g2, nev = K.g2_rows(D.assign(tp_cal=pd.to_datetime(ctx.tp_cal)), None, evg, px)
    S["main"]["K1"] = K.layer(S["main"]["CAL"], g2)
    print("K1: строк гэпа", int((g2 > 0).sum()), "М17 версии", Q.m17(D, S["main"]["K1"]), round(time.time() - t0), "c", flush=True)
    for s in (42, 43, 44):
        S[s] = ctx.stages(f3, mon[s])
        S[s]["K1"] = K.layer(S[s]["CAL"], g2)
        print("зерно", s, Q.m17(D, S[s]["K1"]), round(time.time() - t0), "c", flush=True)
    pickle.dump(dict(D=D, S=S, g2=g2, nev=nev, evg=evg, e=e, tp_cal=ctx.tp_cal, mon=mon, X=ctx.X, M=ctx.M, tcat=ctx.tcat, du=ctx.du), open(Q.SCR + "own_full.pkl", "wb"))
    # сверка с автором
    a = pd.read_parquet(Q.AUT + "h22k/H22-18.ENSK1.full.h22.parquet")
    a["date"] = pd.to_datetime(a["date"])
    a = a.sort_values(["date", "ticker"]).reset_index(drop=True)
    same_keys = (a["date"].to_numpy() == D["date"].to_numpy()).all() and (a["ticker"].to_numpy() == D["ticker"].to_numpy()).all()
    print("ключи совпали:", same_keys, len(a), len(D))
    d = np.abs(np.log(S["main"]["K1"]) - np.log(a["f"].to_numpy()))
    dg = np.abs(g2 - a["g2"].to_numpy())
    print("max |Δ ln F| K1:", d.max(), "n>1e-9:", int((d > 1e-9).sum()), "| max |Δ g2|:", dg.max(), "| шаблон g2>0 расходится:", int(((g2 > 0) != (a["g2"].to_numpy() > 0)).sum()))
    b = pd.read_parquet(Q.AUT + "h22g/H22-11.ENS.full.h22.parquet")
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values(["date", "ticker"]).reset_index(drop=True)
    d0 = np.abs(np.log(S["main"]["CAL"]) - np.log(b["f"].to_numpy()))
    print("ансамбль до K1 против H22G full: max |Δ ln F|:", d0.max(), "n>1e-9:", int((d0 > 1e-9).sum()))
    print("М17 мой / автор(csv 0.847455691393912):", Q.m17(D, S["main"]["K1"]), Q.m17(D, S["main"]["K1"]) - 0.847455691393912)
    print("М17 автор из его ряда моей свёрткой:", Q.m17(D, a["f"].to_numpy()), "| ENS до K1 (H22G full):", Q.m17(D, b["f"].to_numpy()), "мой:", Q.m17(D, S["main"]["CAL"]))
    print("всего", round(time.time() - t0), "c")


if __name__ == "__main__":
    main()
