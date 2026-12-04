"""(а) Пересчёт М17 / D1 по окнам, по годам, по бумагам из сохранённых рядов своим кодом + (д) DM против I5·К1 и D1·К1 + сверка своей КЛ1 с проектной `kal.pit.factor`.
Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore a_recompute.py (из любой папки). Пишет VH5_A_*.csv, VH5_E_DM.csv рядом с VERIFY_H5.md."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import vh5lib as V  # noqa: E402

V_AUTH = V.ROOT / "docs/plany/xgb/h5"
WIN = {"dev": "dev", "full": "full", "full_strict": "strict", "y2019": "y2019", "y2022_2025": "y22_25"}


def build(P):
    fr = {"XL6K1": V.version(V.xl6_paths(), P), "XL6K0": V.version(V.xl6_paths(), P, cal=False), "I5K1": V.version(V.i5_paths(), P),
          "D1K1": V.version(V.d1_paths(), P), "K2K1": V.version(V.k2_paths(), P)}
    return fr, {k: V.loss_table(v) for k, v in fr.items()}


def own_vs_project_kl1(fr):
    """Сверка своей КЛ1 с `kal.pit.factor` проекта (чистая функция numpy/pandas) на кадрах XL6 всех зёрен."""
    from models_v2.gl3v.kal import pit  # noqa: PLC0415
    worst = 0.0
    for f in fr["XL6K0"]:
        d = f.rename(columns={"y": "rv"})[["date", "ticker", "rv", "f", "tp"]]
        worst = max(worst, float(np.abs(V.kl1_factor(f) - pit.factor(d, "KL1")).max()))
    return worst


def main():
    sys.path.insert(0, str(V.ROOT))
    P = V.panel()
    fr, L = build(P)
    rows = []
    aw = pd.read_csv(V_AUTH / "h5_windows.csv").set_index(["series", "window"])
    for s, T in L.items():
        for w, key in WIN.items():
            W = V.WINDOWS[key](T)
            m, d = V.m17(W), V.d1(W)
            a = aw.loc[(s, w)]
            rows.append({"series": s, "window": w, "n_rows": len(W), "n_author": int(a["n_rows"]), "m17_mine": m, "m17_author": a["m17"], "d_m17": m - a["m17"],
                         "d1_mine": d, "d1_author": a["d1"], "d_d1": d - a["d1"]})
    A = pd.DataFrame(rows)
    V.save_csv(A, "VH5_A_WINDOWS.csv")
    print(A.to_string())
    # по годам
    ay = pd.read_csv(V_AUTH / "h5_years.csv")
    yr = []
    for s in ("XL6K1", "I5K1", "D1K1", "K2K1", "XL6K0"):
        for w, key in (("full", "full"), ("full_strict", "strict")):
            W = V.WINDOWS[key](L[s])
            for y, g in W.groupby("year"):
                m17y = float(g.groupby("ticker")["loss"].mean().mean()) if g["ticker"].nunique() == 17 else float("nan")
                r = ay[(ay.series == s) & (ay.window == w) & (ay.year == y)]
                yr.append({"series": s, "window": w, "year": y, "pooled_mine": float(g["loss"].mean()), "m17y_mine": m17y,
                           "pooled_author": float(r["loss_pooled"].iloc[0]) if len(r) else np.nan, "m17y_author": float(r["m17_year"].iloc[0]) if len(r) else np.nan})
    Y = pd.DataFrame(yr)
    Y["d_pooled"], Y["d_m17y"] = Y["pooled_mine"] - Y["pooled_author"], Y["m17y_mine"] - Y["m17y_author"]
    V.save_csv(Y, "VH5_A_YEARS.csv")
    print(Y.assign(a1=Y.d_pooled.abs(), a2=Y.d_m17y.abs()).groupby(["series", "window"])[["a1", "a2"]].max().to_string())
    # по бумагам
    at = pd.read_csv(V_AUTH / "h5_tickers.csv")
    tk = []
    for w, key in (("dev", "dev"), ("full", "full"), ("full_strict", "strict")):
        t = {s: V.WINDOWS[key](L[s]).groupby("ticker")["loss"].mean() for s in ("XL6K1", "I5K1", "D1K1")}
        sub = at[at.window == w].set_index("ticker")
        for tic in t["XL6K1"].index:
            tk.append({"window": w, "ticker": tic, "XL6K1": t["XL6K1"][tic], "XL6K1_author": sub.loc[tic, "XL6K1"], "I5K1": t["I5K1"][tic], "I5K1_author": sub.loc[tic, "I5K1"],
                       "D1K1": t["D1K1"][tic], "D1K1_author": sub.loc[tic, "D1K1"], "vs_i5_pct": 100 * (t["XL6K1"][tic] / t["I5K1"][tic] - 1), "vs_i5_author": sub.loc[tic, "vs_i5_pct"],
                       "vs_d1_pct": 100 * (t["XL6K1"][tic] / t["D1K1"][tic] - 1), "vs_d1_author": sub.loc[tic, "vs_d1_pct"]})
    TK = pd.DataFrame(tk)
    TK["maxabs_diff"] = (TK[["XL6K1", "I5K1", "D1K1"]].to_numpy() - TK[["XL6K1_author", "I5K1_author", "D1K1_author"]].to_numpy()).__abs__().max(axis=1)
    V.save_csv(TK, "VH5_A_TICKERS.csv")
    print("по бумагам: max|Δ| =", TK["maxabs_diff"].max(), " max|Δ против, %| =", float(np.abs(TK[["vs_i5_pct", "vs_d1_pct"]].to_numpy() - TK[["vs_i5_author", "vs_d1_author"]].to_numpy()).max()))
    # DM
    adm = pd.read_csv(V_AUTH / "h5_dm.csv")
    dm = []
    for ref, name in (("I5K1", "I5K1"), ("D1K1", "D1K1")):
        for w, key in WIN.items():
            a, b = V.common_rows(V.WINDOWS[key](L["XL6K1"]), V.WINDOWS[key](L[ref]))
            D = V.d_series(a, b)
            r = V.dm_one_sided(D.to_numpy())
            ma, mb = V.m17(a), V.m17(b)
            au = adm[(adm.ref == name) & (adm.window == w)].iloc[0]
            dm.append({"ref": ref, "window": w, "n_rows": len(a), "n_author": int(au["n_rows"]), "m17_a": ma, "m17_b": mb, "rel_pct": 100 * (ma / mb - 1), "rel_author": au["rel_pct"],
                       "T": r["T"], "lag": r["lag"], "dm_hln": r["dm_hln"], "dm_author": au["dm_hln"], "p1": r["p1"], "p1_author": au["p1"], "p_rev": r["p_rev"], "p_two": r["p_two"],
                       "p_two_author": au["p_two"], "sum_D_check": float(D.sum() - (mb - ma))})
    DMt = pd.DataFrame(dm)
    V.save_csv(DMt, "VH5_E_DM.csv")
    print(DMt[["ref", "window", "n_rows", "rel_pct", "rel_author", "dm_hln", "dm_author", "p1", "p1_author", "sum_D_check"]].to_string())
    # сверка с проектной dm_from_d (чистая функция) на основной строке
    from models_v2.gl3v.stat import core  # noqa: PLC0415
    a, b = V.common_rows(V.WINDOWS["full"](L["XL6K1"]), V.WINDOWS["full"](L["D1K1"]))
    pc = core.dm_from_d(V.d_series(a, b).to_numpy(), V.H)
    print("проектная dm_from_d (full, D1):", pc["dm_hln"], pc["p1"])
    print("КЛ1: max|c_моя − c_проекта| =", own_vs_project_kl1(fr))


if __name__ == "__main__":
    main()
