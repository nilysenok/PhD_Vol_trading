"""Чувствительность сверки (б): побитное совпадение не должно быть «слепым». Те же данные и обучение, но с одним подложенным отличием (зерно 42; сравнение с сохранённым рядом):
порядок строк (date,ticker) вместо порядка оригинала; n_jobs 1; блок ES входит в обучение; блок ES = год теста A; X в float64; ES-год A−2; зерно 43 вместо 42; patience 20.
Печатает max |ΔF| и разницу М17 dev / full (без КЛ). Пишет VH5_B_SENS.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parent))
import b_retrain as B  # noqa: E402
import vh5lib as V  # noqa: E402

END = B.END


def run(O, seed=42, order=None, n_jobs=2, tr_cut=lambda A: A - 2, va_year=lambda A: A - 1, f64=False, patience=50):
    O = O if order is None else order(O)
    X = O[B.COLS].to_numpy(float)
    X = X if f64 else X.astype(np.float32)
    X[np.isinf(X)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.log(O["y5"].to_numpy(float) + 1e-10)
    valid = np.isfinite(t)
    tp = O["tp"].to_numpy("datetime64[ns]")
    yr = O["date"].dt.year.to_numpy()
    out = []
    for Y in range(2017, 2026):
        tr = np.flatnonzero((tp <= END(tr_cut(Y))) & valid)
        v = va_year(Y)
        va = np.flatnonzero((yr == v) & (tp <= END(v)) & valid)
        hp = {**B.HP, "n_jobs": n_jobs}
        m = xgb.XGBRegressor(**hp, random_state=seed, n_estimators=B.CAP, early_stopping_rounds=patience)
        m.fit(X[tr], t[tr], eval_set=[(X[va], t[va])], verbose=False)
        n = int(m.best_iteration) + 1
        te = np.flatnonzero(yr == Y)
        out.append(pd.DataFrame({"date": O["date"].to_numpy()[te], "ticker": O["ticker"].to_numpy()[te], "F": np.clip(np.exp(m.predict(X[te], iteration_range=(0, n))), 1e-10, None)}))
    return pd.concat(out, ignore_index=True)


def main():
    O = B.ordered_panel()
    P = V.panel()
    old = V.with_tp(V.read_series(V.xl6_paths()[0]), P)
    base = V.loss_table([old])
    mb = {w: V.m17(V.WINDOWS[k](base)) for w, k in (("dev", "dev"), ("full", "full"))}
    variants = {
        "honest": {},
        "order_date_ticker": {"order": lambda D: D.sort_values(["date", "ticker"]).reset_index(drop=True)},
        "n_jobs_1": {"n_jobs": 1},
        "es_block_in_train(tp<=A-1)": {"tr_cut": lambda A: A - 1},
        "es_block_is_test_year": {"va_year": lambda A: A},
        "es_block_A-2": {"va_year": lambda A: A - 2, "tr_cut": lambda A: A - 3},
        "X_float64": {"f64": True},
        "seed_43": {"seed": 43},
        "patience_20": {"patience": 20},
    }
    rows = []
    for name, kw in variants.items():
        new = run(O, **kw)
        fr = old.drop(columns="f").merge(new.rename(columns={"F": "f"}), on=["date", "ticker"], how="inner")
        fr["f"] = fr["f"].astype(float)
        m = old[["date", "ticker", "f"]].merge(fr[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("_o", "_n"))
        L = V.loss_table([fr])
        rows.append({"variant": name, "max_abs_dF": float((m["f_o"] - m["f_n"]).abs().max()), "share_changed": float((m["f_o"] != m["f_n"]).mean()),
                     "d_m17_dev": V.m17(V.WINDOWS["dev"](L)) - mb["dev"], "d_m17_full": V.m17(V.WINDOWS["full"](L)) - mb["full"]})
        print(rows[-1])
    V.save_csv(pd.DataFrame(rows), "VH5_B_SENS.csv")


if __name__ == "__main__":
    main()
