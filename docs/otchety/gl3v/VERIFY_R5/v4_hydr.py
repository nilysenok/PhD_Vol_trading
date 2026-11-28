"""G4: вклад HYDR в XGBoost h22 (М17 full 1,0750 -> без HYDR 1,1028) и LOTO (1,0455 MTLR ... 1,1028 HYDR; выше цели 1,100 — 1 из 17). Свой код."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5")
import vr5  # noqa: E402


def per_ticker(files, h):
    c = vr5.component(files)
    c["year"] = c["date"].dt.year
    return c


def m17_sub(c, drop=(), drop_years=()):
    x = c[~c["ticker"].isin(drop) & ~c["year"].isin(drop_years)]
    q = x.groupby("ticker")["Lmean"].mean()
    return float(q.mean()), len(q), q


def main():
    ex = vr5.fix_exact(22)
    out = []
    for name in ("XGBoost", "HAR-J", "LightGBM"):
        c = per_ticker(ex[name][2], 22)
        full, n, q = m17_sub(c)
        nh, n16, _ = m17_sub(c, ("HYDR",))
        nh22, n16b, _ = m17_sub(c, ("HYDR",), (2022,))
        rank = int((q > q["HYDR"]).sum()) + 1  # 17 = самая малая потеря (лучшая)
        rank_loss_desc = int((q < q["HYDR"]).sum()) + 1  # 1 = самая большая потеря
        med_others = float(q.drop("HYDR").median())
        print(f"{name} h22: М17 full {full:.4f} (n бумаг {n})  без HYDR {nh:.4f} (n {n16})  изменение {100 * (1 - full / nh):.2f} %  без HYDR и 2022 {nh22:.4f}  "
              f"q_HYDR {q['HYDR']:.4f} медиана остальных {med_others:.4f}  ранг (17 = лучшая) {17 - (rank - 1) if False else 17 - int((q < q['HYDR']).sum())}")
        out.append({"model": name, "m17_full": full, "m17_wo_hydr": nh, "m17_wo_hydr_2022": nh22, "q_hydr": float(q["HYDR"]), "q_med_others": med_others})
        if name == "XGBoost":
            loto = {t: m17_sub(c, (t,))[0] for t in q.index}
            lo = min(loto, key=loto.get)
            hi = max(loto, key=loto.get)
            print("  LOTO:", {t: round(v, 4) for t, v in sorted(loto.items(), key=lambda kv: kv[1])})
            print(f"  LOTO min {loto[lo]:.4f} ({lo})  max {loto[hi]:.4f} ({hi})  выше цели 1,100 при исключении: {sum(v > 1.1 for v in loto.values())} из 17")
            # зёрна (среднее потерь каждого зерна)
            seeds = np.vstack(c["Lseeds"].to_numpy())
            sd = [float(pd.Series(seeds[:, s]).groupby(c["ticker"].to_numpy()).mean().mean()) for s in range(seeds.shape[1])]
            print("  М17 full по зёрнам:", [round(v, 4) for v in sd])
            # что если М17 'без HYDR' пересчитать на ряду-ансамбле (геом. среднее зёрен): другая основа
            lnrv = np.log(c["rv"].to_numpy(float))
            Lg = vr5.qlike(lnrv, c["lnF"].to_numpy(float))
            qg = pd.Series(Lg).groupby(c["ticker"].to_numpy()).mean()
            print(f"  (справочно) ансамбль зёрен: М17 {qg.mean():.4f}  без HYDR {qg.drop('HYDR').mean():.4f}")
    pd.DataFrame(out).to_csv(vr5.OUT + "v4_result.csv", index=False)


if __name__ == "__main__":
    main()
