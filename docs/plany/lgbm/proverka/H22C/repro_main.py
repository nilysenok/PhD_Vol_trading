"""G1+G2: независимое воспроизведение S3 → потолок, календарь, S4 (+зёрна, контроли, варианты) и ансамблей F3×MON / F3×EQ22 под слоями. Только dev."""
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C")
import h22c_own as C  # noqa: E402

O = C.O
SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22c/"
AUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/"


def main():
    t0 = time.time()
    w = C.W()
    D = w.D
    S = {}
    S["F3"] = D["f"].to_numpy()
    N = C.seed_series(D, "T3c3.NOES.h22.s{}.parquet")
    Mo = C.seed_series(D, "T3c11.M22.h22.s{}.parquet")
    Eq = C.seed_series(D, "T3c11.EQ22.h22.s{}.parquet")
    S["MON"] = np.exp(np.mean([np.log(Mo[s]) for s in C.SEEDS], axis=0))
    S["EQ"] = np.exp(np.mean([np.log(Eq[s]) for s in C.SEEDS], axis=0))
    S["S3"] = w.s3(S["F3"])
    for s in C.SEEDS:
        S[f"S3.{s}"] = w.s3(N[s])
    # --- ступени H22-8/9/10 ---
    S["CAP"] = w.cap(S["S3"])
    S["CAP.c252"] = w.cap(S["S3"], shift=252)
    S["CAP.call"] = w.cap(S["S3"], always=True)
    for k in (1.5, 2.0):
        for m in (66, 126):
            for lv in ("L504", "s22"):
                if (k, m, lv) != (2.0, 66, "L504"):
                    S[f"CAP.v.{k}.{m}.{lv}"] = w.cap(S["S3"], k=k, mem=m, lev=lv)
    S["CAL"] = w.cal(S["S3"], 0.5)
    S["CAL.perm"] = w.cal(S["S3"], 0.5, perm=True)
    S["CAL.pit"] = w.cal(S["S3"])
    S["S4"] = w.cal(S["CAP"])
    S["S4g5"] = w.cal(S["CAP"], 0.5)
    S["S4.c252"] = w.s4(S["S3"], shift=252)
    S["S4.call"] = w.s4(S["S3"], always=True)
    S["S4.perm"] = w.cal(S["CAP"], perm=True)
    S["S4.rev"] = w.cap(w.cal(S["S3"]))
    for s in C.SEEDS:
        S[f"CAP.{s}"] = w.cap(S[f"S3.{s}"])
        S[f"CAL.{s}"] = w.cal(S[f"S3.{s}"], 0.5)
        S[f"S4.{s}"] = w.s4(S[f"S3.{s}"])
    print("ступени", round(time.time() - t0), "c", flush=True)
    # --- ансамбли ---
    for name, (b, bs, wt) in {"MON": (S["MON"], Mo, 0.5), "MON25": (S["MON"], Mo, 0.25), "EQ": (S["EQ"], Eq, 0.5)}.items():
        pre = C.gmix(S["F3"], b, wt)
        S[f"{name}.S3"] = w.s3(pre)
        S[f"{name}.ALL"] = w.s4(S[f"{name}.S3"])
        for s in C.SEEDS:
            S[f"{name}.S3.{s}"] = w.s3(C.gmix(N[s], bs[s], wt))
            S[f"{name}.ALL.{s}"] = w.s4(S[f"{name}.S3.{s}"])
        c = w.level_ctrl(pre)
        S[f"{name}.c.S3"] = w.s3(c)
        S[f"{name}.c.ALL"] = w.s4(S[f"{name}.c.S3"])
        print(name, round(time.time() - t0), "c", flush=True)
    pickle.dump(dict(D=D, S=S, N=N, Mo=Mo, Eq=Eq, tcat=w.tcat, M=w.M, du=w.du, X=w.X), open(SCR + "own.pkl", "wb"))
    # --- сверка рядов с автором ---
    rows = []
    for nm, file in (("CAP", "h22c/CAP.h22.dev.parquet"), ("CAL", "h22c/CAL.h22.dev.parquet"), ("S4", "h22c/S4.h22.dev.parquet"),
                     ("MON.ALL", "h22c/MON_ALL.h22.dev.parquet"), ("EQ.ALL", "h22c/EQ_ALL.h22.dev.parquet"), ("S3", "h22a/F3_S3.h22.dev.parquet")):
        a = pd.read_parquet(AUT + file)
        a["date"] = pd.to_datetime(a["date"])
        a = a.sort_values(["date", "ticker"]).reset_index(drop=True)
        assert (a["date"].to_numpy() == D["date"].to_numpy()).all() and (a["ticker"].to_numpy() == D["ticker"].to_numpy()).all()
        dl = np.abs(np.log(S[nm]) - np.log(a["f"].to_numpy()))
        rows.append(dict(id=nm, max_dlnF=dl.max(), n_gt_1e9=int((dl > 1e-9).sum()), n_gt_1e12=int((dl > 1e-12).sum())))
    R = pd.DataFrame(rows)
    print(R.to_string())
    R.to_csv("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C/repro_series_diff.csv", index=False)


if __name__ == "__main__":
    main()
