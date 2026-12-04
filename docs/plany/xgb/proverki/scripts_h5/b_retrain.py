"""(б) Независимое переобучение ступени XL6 по карточке: свой код вызова xgboost; панель — своя (features_all, дата ≤ 31.12.2025), порядок строк — ключи `x0_order.parquet`
(порядок оригинала; от него зависит subsample XGBoost). Якорь A = год теста Y (2017…2025), зёрна 42–44; обучение: пары с t⁺ ≤ 31.12.(A−2), блок ES: дата в A−1 и t⁺ ≤ 31.12.(A−1);
4 входа rv_d0, rv_w0, rv_m0, jump (float32, ±inf → NaN), пни, HP: шаг 0,04, subsample 0,7, colsample_bytree 0,6, min_child_weight 20, alpha 0,1, lambda 1, gamma 0; потолок 200, patience 50 (rmse на ln(y+1e-10)).
Ряды переобучения пишутся ТОЛЬКО в scratch. Затем КЛ1 (своя), М17 / D1 по окнам, сравнение построчно и по метрикам. Пишет VH5_B_*.csv."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parent))
import vh5lib as V  # noqa: E402

COLS = ["rv_d0", "rv_w0", "rv_m0", "jump"]
HP = dict(tree_method="hist", max_bin=256, n_jobs=2, verbosity=0, max_depth=1, learning_rate=0.04, subsample=0.7, colsample_bytree=0.6,
          min_child_weight=20, reg_alpha=0.1, reg_lambda=1.0, gamma=0.0)
CAP, PATIENCE = 200, 50
END = lambda y: np.datetime64(f"{int(y)}-12-31")  # noqa: E731


def ordered_panel() -> pd.DataFrame:
    P = V.panel()
    rk = pd.read_parquet(V.R / "T2/x0_order.parquet")
    rk["date"] = pd.to_datetime(rk["date"])
    P = P.merge(rk, on=["date", "ticker"], how="left", validate="one_to_one")
    assert P.loc[P["rank"].isna(), "date"].min() > pd.Timestamp("2021-12-31"), "строки ≤ 2021 без ранга"
    return P.sort_values(["rank", "date", "ticker"], kind="stable").reset_index(drop=True)


def fit_anchor(X, t, valid, tp, year, A, seed):
    tr = np.flatnonzero((tp <= END(A - 2)) & valid)
    va = np.flatnonzero((year == A - 1) & (tp <= END(A - 1)) & valid)
    assert len(tr) and len(va) and tp[tr].max() <= END(A - 2) and tp[va].max() <= END(A - 1) and not np.intersect1d(tr, va).size
    m = xgb.XGBRegressor(**HP, random_state=int(seed), n_estimators=CAP, early_stopping_rounds=PATIENCE)
    m.fit(X[tr], t[tr], eval_set=[(X[va], t[va])], verbose=False)
    return m, int(m.best_iteration) + 1, len(tr), len(va)


def retrain(O: pd.DataFrame, seed: int, years=range(2017, 2026)):
    X = O[COLS].to_numpy(float).astype(np.float32)
    X[np.isinf(X)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.log(O["y5"].to_numpy(float) + 1e-10)
    valid = np.isfinite(t)
    tp = O["tp"].to_numpy("datetime64[ns]")
    year = O["date"].dt.year.to_numpy()
    out, info = [], []
    for Y in years:
        m, n, ntr, nva = fit_anchor(X, t, valid, tp, year, Y, seed)
        te = np.flatnonzero(year == Y)
        f = np.clip(np.exp(m.predict(X[te], iteration_range=(0, n))), 1e-10, None)
        out.append(pd.DataFrame({"date": O["date"].to_numpy()[te], "ticker": O["ticker"].to_numpy()[te], "step": Y, "F": f, "trees": n, "seed": seed}))
        info.append({"seed": seed, "anchor": Y, "trees": n, "n_train": ntr, "n_es": nva})
    return pd.concat(out, ignore_index=True), info


def main():
    V.SCRATCH.mkdir(parents=True, exist_ok=True)
    O = ordered_panel()
    print("панель:", len(O), "строк; дата max", O["date"].max().date(), "; строк 2025 без цели:", int((O["y5"].isna() & (O["date"].dt.year == 2025)).sum()))
    t0 = time.time()
    infos, cmp_rows, per_seed = [], [], {}
    for s in V.SEEDS:
        new, info = retrain(O, s)
        new.to_parquet(V.SCRATCH / f"XL6_retrain_s{s}.parquet")
        infos += info
        old = pd.concat([pd.read_parquet(p, filters=[("date", "<=", V.LAST)]) for p in V.xl6_paths()[V.SEEDS.index(s)]], ignore_index=True)
        old["date"] = pd.to_datetime(old["date"])
        m = old[["date", "ticker", "step", "F", "trees"]].merge(new, on=["date", "ticker"], how="outer", suffixes=("_old", "_new"), indicator=True, validate="one_to_one")
        both = m[m["_merge"] == "both"]
        d = (both["F_new"].astype(float) - both["F_old"].astype(float)).abs()
        rel = d / both["F_old"].astype(float)
        cmp_rows.append({"seed": s, "n_old": len(old), "n_new": len(new), "n_both": len(both), "only_old": int((m["_merge"] == "left_only").sum()), "only_new": int((m["_merge"] == "right_only").sum()),
                         "max_abs_dF": float(d.max()), "max_rel_dF": float(rel.max()), "share_abs_gt_1e-6": float((d > 1e-6).mean()), "share_rel_gt_1e-6": float((rel > 1e-6).mean()),
                         "share_exact_equal": float((d == 0).mean()), "trees_equal_share": float((both["trees_old"] == both["trees_new"]).mean())})
        per_seed[s] = (m, both)
    print(f"обучение+сравнение {time.time() - t0:.1f} с")
    I = pd.DataFrame(infos)
    old_meta = []
    import json  # noqa: PLC0415
    for s in V.SEEDS:
        for st in ("dev", "add"):
            j = json.load(open(V.R / f"LEST/XG5/LEST.XG5.XL6_{st}_s{s}.json"))
            old_meta += [{"seed": s, "anchor": mm["anchor"], "trees_meta": mm["trees"], "leaves_meta": mm["leaves"]} for mm in j["models"]]
    OM = pd.DataFrame(old_meta).drop_duplicates(["seed", "anchor"])
    I = I.merge(OM, on=["seed", "anchor"], how="left")
    I["trees_diff"] = I["trees"] - I["trees_meta"]
    V.save_csv(I, "VH5_B_TREES.csv")
    C = pd.DataFrame(cmp_rows)
    V.save_csv(C, "VH5_B_ROWS.csv")
    pd.set_option("display.width", 250)
    print(C.to_string())
    print("деревья: расхождений числа деревьев по якорям:", int((I["trees_diff"] != 0).sum()), "из", len(I))
    # метрики переобученного ряда: КЛ1 своя, окна
    P = V.panel()
    Pk = P[["date", "ticker", "tp", "y5"]]
    res = []
    for cal in (True, False):
        frames = []
        for s in V.SEEDS:
            m, both = per_seed[s]
            old = V.read_series(V.xl6_paths()[V.SEEDS.index(s)])  # y берётся из сохранённого ряда (RV цели; для 85 пар с целью в 2026 — только оттуда)
            new = pd.read_parquet(V.SCRATCH / f"XL6_retrain_s{s}.parquet")[["date", "ticker", "F"]].rename(columns={"F": "f"})
            fr = old[["date", "ticker", "y"]].merge(new, on=["date", "ticker"], how="inner", validate="one_to_one")
            fr["f"] = fr["f"].astype(float)
            fr = fr.merge(Pk[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")
            frames.append(V.calibrated(fr) if cal else fr)
        L = V.loss_table(frames)
        for w, key in (("dev", "dev"), ("full", "full"), ("full_strict", "strict"), ("y2019", "y2019"), ("y2022_2025", "y22_25")):
            W = V.WINDOWS[key](L)
            res.append({"series": "XL6K1" if cal else "XL6K0", "window": w, "n_rows": len(W), "m17_retrain": V.m17(W), "d1_retrain": V.d1(W)})
    Rr = pd.DataFrame(res)
    A = pd.read_csv(V.OUTDIR / "VH5_A_WINDOWS.csv")[["series", "window", "m17_mine", "d1_mine", "m17_author", "d1_author"]]
    Rr = Rr.merge(A, on=["series", "window"], how="left")
    Rr["d_m17_vs_saved"] = Rr["m17_retrain"] - Rr["m17_mine"]
    Rr["d_d1_vs_saved"] = Rr["d1_retrain"] - Rr["d1_mine"]
    Rr["within_0.0005"] = Rr["d_m17_vs_saved"].abs() <= 0.0005
    V.save_csv(Rr, "VH5_B_M17.csv")
    print(Rr.to_string())


if __name__ == "__main__":
    main()
