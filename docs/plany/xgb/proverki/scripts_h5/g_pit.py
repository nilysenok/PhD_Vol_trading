"""(г) PIT. (1) признаки дня d: 20 случайных строк рядов — пересчёт rv_d0 / rv_w0 / rv_m0 из истории ≤ d; сравнение с панелью, с сохранённым rv_m0 ряда; jump = max(rv − bv, 0) на всех строках;
отравление RV после D (×1000) не меняет признаки строк ≤ D. (2) КЛ1: отравление целей пар с t⁺ > D (y ×7) не меняет калиброванные прогнозы строк ≤ D (своя КЛ1 и проектная `kal.pit.factor`);
мутанты «закрыто + 1 день» и «по дате прогноза вместо t⁺» обязаны быть пойманы. (3) обучение якоря A: отравление ln-целей пар с t⁺ > 31.12.(A−1) не меняет прогнозы года A; мутанты «обучение включает t⁺ ≤ 31.12.A» и «блок ES до t⁺ ≤ 31.12.A» ловятся.
Пишет VH5_G_*.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")))
import b_retrain as B  # noqa: E402
import vh5lib as V  # noqa: E402

RNG = np.random.default_rng(20261204)


def feats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("ticker", sort=False)["rv"]
    return pd.DataFrame({"rv_d0": df["rv"].to_numpy(), "rv_w0": g.transform(lambda s: s.rolling(5).mean()).to_numpy(), "rv_m0": g.transform(lambda s: s.rolling(22).mean()).to_numpy()})


def part1():
    P = V.panel(extra=("bv",))
    st = V.read_series(V.xl6_paths()[0])
    smp = st.sample(20, random_state=1).sort_values(["date", "ticker"]).reset_index(drop=True)
    old_m0 = pd.concat([pd.read_parquet(p, columns=["date", "ticker", "rv_m0"], filters=[("date", "<=", V.LAST)]) for p in V.xl6_paths()[0]])
    old_m0["date"] = pd.to_datetime(old_m0["date"])
    rows, full = [], feats(P)
    for _, r in smp.iterrows():
        h = P[(P["ticker"] == r["ticker"]) & (P["date"] <= r["date"])].reset_index(drop=True)  # история только ≤ d
        fh = feats(h).iloc[-1]
        i = P.index[(P["ticker"] == r["ticker"]) & (P["date"] == r["date"])][0]
        om = old_m0[(old_m0["ticker"] == r["ticker"]) & (old_m0["date"] == r["date"])]["rv_m0"].iloc[0]
        # отравление RV после d (все бумаги): признаки строки d не меняются
        Q = P.copy()
        Q.loc[Q["date"] > r["date"], "rv"] *= 1000.0
        fq = feats(Q).iloc[i]
        jr = float(P.loc[i, "jump"])
        rows.append({"ticker": r["ticker"], "date": r["date"].date(), "d_hist_vs_panel": float(np.nanmax(np.abs(fh.to_numpy() - full.iloc[i].to_numpy()))),
                     "d_poison": float(np.nanmax(np.abs(fq.to_numpy() - full.iloc[i].to_numpy()))), "d_rv_m0_vs_saved_series": abs(float(full.iloc[i]["rv_m0"]) - float(om)),
                     "jump_minus_max(rv-bv,0)": jr - max(float(P.loc[i, "rv"] - P.loc[i, "bv"]), 0.0)})
    R = pd.DataFrame(rows)
    allj = float(np.abs(P["jump"] - (P["rv"] - P["bv"]).clip(lower=0)).max())
    alld = pd.concat([P[["date", "ticker"]].reset_index(drop=True), full], axis=1).merge(old_m0, on=["date", "ticker"], how="inner", suffixes=("", "_s"))
    R.attrs.update(all_jump=allj, rv_m0_all=float(np.abs(alld["rv_m0"] - alld["rv_m0_s"]).max()), n_m0=len(alld))
    V.save_csv(R, "VH5_G_FEATURES.csv")
    print(R.to_string())
    print("jump = max(rv−bv,0): max|Δ| по всем", len(P), "строкам =", allj, "; rv_m0 против сохранённого ряда: max|Δ| =", R.attrs["rv_m0_all"], "по", R.attrs["n_m0"], "строкам")
    return R


def part2():
    from models_v2.gl3v.kal import pit  # noqa: PLC0415
    P = V.panel()
    out = []
    for s_i, seed in enumerate(V.SEEDS):
        fr = V.with_tp(V.read_series(V.xl6_paths()[s_i]), P)
        for D in ("2018-06-28", "2020-03-16", "2021-12-29", "2024-05-30"):
            D = pd.Timestamp(D)
            poi = fr.copy()
            poi.loc[poi["tp"] > D, "y"] *= 7.0
            tgt = fr["date"] <= D
            res = {"seed": seed, "D": D.date(), "n_poisoned_pairs": int((fr["tp"] > D).sum()), "n_rows_le_D": int(tgt.sum())}
            for name, kw in (("honest", {}), ("mut_closed_plus_1day", {"lag_days": 1}), ("mut_by_date_not_tp", {"use_date_not_tp": True})):
                a, b = V.kl1_factor(fr, **kw), V.kl1_factor(poi, **kw)
                res[name + "_max_dc"] = float(np.abs(a[tgt] - b[tgt]).max())
            d0, d1 = (x.rename(columns={"y": "rv"})[["date", "ticker", "rv", "f", "tp"]] for x in (fr, poi))
            res["project_pit_factor_max_dc"] = float(np.abs(pit.factor(d0, "KL1")[tgt] - pit.factor(d1, "KL1")[tgt]).max())
            res["rows_after_D_changed"] = bool(np.abs(V.kl1_factor(fr)[~tgt] - V.kl1_factor(poi)[~tgt]).max() > 0)
            out.append(res)
    R = pd.DataFrame(out)
    V.save_csv(R, "VH5_G_KL1_POISON.csv")
    print(R.to_string())
    return R


def anchor_pred(O, A, seed, poison=False, tr_end_year=None, va_end_year=None):
    X = O[B.COLS].to_numpy(float).astype(np.float32)
    X[np.isinf(X)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.log(O["y5"].to_numpy(float) + 1e-10)
    tp = O["tp"].to_numpy("datetime64[ns]")
    if poison:
        t = t.copy()
        t[tp > B.END(A - 1)] += 7.0  # цели пар, закрывающихся после 31.12.(A−1)
    valid = np.isfinite(t)
    yr = O["date"].dt.year.to_numpy()
    tr = np.flatnonzero((tp <= B.END(tr_end_year or A - 2)) & valid)
    va = np.flatnonzero((yr == A - 1) & (tp <= B.END(va_end_year or A - 1)) & valid)
    m = xgb.XGBRegressor(**B.HP, random_state=seed, n_estimators=B.CAP, early_stopping_rounds=B.PATIENCE)
    m.fit(X[tr], t[tr], eval_set=[(X[va], t[va])], verbose=False)
    n = int(m.best_iteration) + 1
    te = np.flatnonzero(yr == A)
    return m.predict(X[te], iteration_range=(0, n)), n


def part3():
    O = B.ordered_panel()
    out = []
    for A in range(2017, 2026):
        base, n0 = anchor_pred(O, A, 42)
        res = {"anchor": A}
        for name, kw in (("honest", {}), ("mut_train_includes_tplus_in_A", {"tr_end_year": A}), ("mut_es_block_closed_plus_year", {"va_end_year": A})):
            p, n = anchor_pred(O, A, 42, poison=True, **kw)
            q, _ = anchor_pred(O, A, 42, poison=False, **kw)
            res[name + "_max_dpred"] = float(np.abs(p - q).max())
            res[name + "_trees_changed"] = n != anchor_pred(O, A, 42, poison=False, **kw)[1]
        out.append(res)
    R = pd.DataFrame(out)
    V.save_csv(R, "VH5_G_ANCHOR_POISON.csv")
    print(R.to_string())
    return R


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    part1()
    part2()
    part3()
