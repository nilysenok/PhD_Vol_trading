"""VERIFY_S7B (G6, G7): LightGBM h5 — мои переобучения по карточке `S4_CARD.md` (свой выбор окон, ES, групп входов; модули t3s3/t3s4 не импортируются).
Матрица пар — `t3.eng.matrix` прежних циклов (вход), параметры — литерал, снятый с `eng._params` (проверен на равенство json диссертации в `probe3.py`).
Запуск: python3 -W ignore vl1.py <случай> <зерно> [n_jobs] [мутант]
Случаи: R2 (база решений: 23 входа, ES patience 50, потолок 634), F15 (15 входов, ES), ABL (23 входа, 250 деревьев без ES, обучение без бывшего блока ES), S1 (15 входов, 250 деревьев без ES).
Мутанты: year_of_date, es_in_train (для 250 деревьев — обучение на всех закрытых парах, G250), es_block_wrong (ES-блок = только Y−1)."""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RG = ROOT / "data/regen/gl3v"
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.t3 import eng  # noqa: E402  (матрица пар h5, feat pit_med, scope full — вход)

BASE = {"max_depth": 8, "learning_rate": 0.02769771973560242, "num_leaves": 8, "min_child_samples": 43, "subsample": 0.7582121057297435, "colsample_bytree": 0.5278157918256439,
        "reg_alpha": 0.09362030568149007, "reg_lambda": 0.0037493167768524703, "min_split_gain": 0.039341459075108734, "boosting_type": "gbdt", "verbosity": -1, "subsample_freq": 1,
        "deterministic": True, "force_row_wise": True}
CAP_ES = 634
OWN = ["rv_pit", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv", "jump", "rskew", "rkurt", "rv_annualized", "bv_annualized", "jump_annualized",
       "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22"]
DROP_F15 = {"rv_annualized", "bv_annualized", "jump_annualized", "bv", "volume", "close", "rskew", "rkurt"}
EPS = 1e-10
T = lambda y: pd.Timestamp(int(y), 12, 31)  # noqa: E731
D20 = {"rv_annualized", "bv_annualized", "jump_annualized"}
D19 = D20 | {"bv"}
D17 = D19 | {"volume", "close"}
CASES = {"R2": (OWN, None), "F20": ([c for c in OWN if c not in D20], None), "F19": ([c for c in OWN if c not in D19], None), "F17": ([c for c in OWN if c not in D17], None),
         "F15": ([c for c in OWN if c not in DROP_F15], None), "ABL": (OWN, 250), "S1": ([c for c in OWN if c not in DROP_F15], 250)}
SIZES = {"R2": 23, "F20": 20, "F19": 19, "F17": 17, "F15": 15, "ABL": 23, "S1": 15}


def clf(seed, n, nj):
    return lgb.LGBMRegressor(**BASE, n_estimators=int(n), random_state=int(seed), n_jobs=nj)


def run(case, seed, nj=2, mut=None, years=range(2017, 2026)):
    cols_sel, ntrees = CASES[case]
    pr, X, y, cols = eng.matrix(5, "pit_med", "full")
    assert len(cols_sel) == SIZES[case]
    ix = [cols.index(c) for c in cols_sel]
    Xs = X[:, ix]
    yr, tp, dt = pr["date"].dt.year.to_numpy(), pr["tp"].to_numpy(), pr["date"].to_numpy()
    fin = np.isfinite(y)
    models, parts, log = {}, [], []
    for Y in years:
        A = 2017 + 2 * ((Y - 2017) // 2)
        if A not in models:
            t0 = time.perf_counter()
            k = 2
            if mut == "year_of_date":
                fit = np.flatnonzero((yr <= A - 1 - k) & fin)
            else:
                fit = np.flatnonzero((tp <= np.datetime64(T(A - 1 - k))) & fin)
            if pd.Series(dt[fit]).nunique() < 378:  # короткое обучение: блок Y−1, обучение t⁺ ≤ 31.12.(A−2)
                k = 1
                fit = np.flatnonzero((tp <= np.datetime64(T(A - 1 - k))) & fin)
            es = np.flatnonzero((yr >= (A - 1 if mut == "es_block_wrong" else A - k)) & (yr <= A - 1) & (tp <= np.datetime64(T(A - 1))) & fin)
            if ntrees is None:
                if mut == "es_in_train":
                    fit = np.union1d(fit, es)
                else:
                    assert not np.intersect1d(fit, es).size and tp[fit].max() < dt[es].min(), "блок ES в обучении или обучение закрыто после начала блока (№ 99)"
                m = clf(seed, CAP_ES, nj).fit(Xs[fit], y[fit], eval_set=[(Xs[es], y[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
            else:
                if mut == "es_in_train":
                    fit = np.flatnonzero((tp <= np.datetime64(T(A - 1))) & fin)  # все закрытые пары, как G250
                else:
                    assert not np.intersect1d(fit, es).size
                if mut is None:
                    assert tp[fit].max() <= np.datetime64(T(A - 1 - k))
                m = clf(seed, ntrees, nj).fit(Xs[fit], y[fit])
            nt = int(m.booster_.num_trees())
            lv = int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))
            log.append({"anchor": A, "seed": seed, "k": k, "n_fit": len(fit), "n_es": len(es), "max_tp_fit": str(tp[fit].max())[:10], "trees": nt, "leaves": lv, "fit_sec": round(time.perf_counter() - t0, 3)})
            models[A] = m
        te = np.flatnonzero(yr == Y)
        f = np.clip(np.exp(models[A].predict(Xs[te])), EPS, None)
        parts.append(pd.DataFrame({"date": dt[te], "ticker": pr["ticker"].to_numpy()[te], "rv": pr["y"].to_numpy()[te], "f": f}))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log), [cols[i] for i in ix]


if __name__ == "__main__":
    case, seed = sys.argv[1], int(sys.argv[2])
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    mut = sys.argv[4] if len(sys.argv) > 4 else None
    t0 = time.time()
    df, log, feats = run(case, seed, nj, mut)
    tag = f"mine_l1_{case}_s{seed}" + (f"_{mut}" if mut else "") + (f"_nj{nj}" if nj != 2 else "")
    df.to_parquet(HERE / f"{tag}.parquet")
    log.to_json(HERE / f"{tag}.json", orient="records")
    json.dump(feats, open(HERE / f"{tag}_features.json", "w"))
    print(log.to_string())
    print(case, "seed", seed, "n_jobs", nj, "мутант", mut, "строк", len(df), f"{time.time() - t0:.0f} с; lightgbm {lgb.__version__}")
