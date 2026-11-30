"""VERIFY_B6: независимое переобучение LightGBM h5 `T3S3.h5.S1` (= состояние R2 `T3S2`, ES patience 50, одно зерно 42).

Движки: `t3.eng.matrix` (матрица пар, порядок строк), `t3.eng._params`/`_pred` (параметры и обратное преобразование); спецификация состояния — `t3s2.spec`.
Модули t3s3/t2s3/t2s4 не импортируются. Разбиение на fit / блок ES, якоря и PIT-утверждения — свои; индексы сверяются с `eng.make_split`.

Запуск: PYTHONPATH=<корень> python3 b6_lgb.py <n_jobs> <выход.parquet> [seed]
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.t3 import eng  # noqa: E402
from models_v2.gl3v.t3s2 import spec as S2  # noqa: E402

E = lambda y: pd.Timestamp(int(y), 12, 31)  # noqa: E731
H, EPS = 5, 1e-10


def run(nj: int, seed: int = 42, compare_engine: bool = True):
    spec, names, R = S2.spec_of(S2.state_dict({"hp": "common", "retr": 2}))
    assert names is None and R == 2 and spec["split"] == "P" and spec["esy"] == 2 and spec["metric"] == "l2" and not spec["refit"] and not spec["ntrees"]
    feats = json.loads((ROOT / "data/regen/gl3v/T3/T3S3.h5.S1.dev.s42.json").read_text())["features"]  # 23 имени из меты ряда автора
    pr, X, y, cols = eng.matrix(H, spec["feat"], "full")
    idx = [cols.index(c) for c in feats]
    Xs = X[:, idx]
    tp, date, yr = pr["tp"], pr["date"], pr["date"].dt.year
    parts, log, models = [], [], {}
    for Y in range(2017, 2026):
        A = 2017 + 2 * ((Y - 2017) // 2)
        if A not in models:
            k = 2
            fit = np.flatnonzero((tp <= E(A - 1 - k)).to_numpy())
            if date.iloc[fit].nunique() < 378:  # короткий fit — блок ES один год (как в движке)
                k = 1
                fit = np.flatnonzero((tp <= E(A - 1 - k)).to_numpy())
            es = np.flatnonzero(((yr >= A - k) & (yr <= A - 1) & (tp <= E(A - 1))).to_numpy())
            assert not np.intersect1d(fit, es).size, "блок ES входит в обучение (№ 99)"
            assert tp.iloc[fit].max() <= E(A - 1 - k) and date.iloc[es].min() >= pd.Timestamp(A - k, 1, 1) and tp.iloc[es].max() <= E(A - 1)
            assert tp.iloc[fit].max() < date.iloc[es].min(), "fit закрыт позже начала блока ES"
            if compare_engine:
                f2, e2, _, _ = eng.make_split(pr, A, spec)
                assert np.array_equal(np.sort(f2), fit) and np.array_equal(np.sort(e2), es), f"разбиение якоря {A} расходится с движком"
            p = eng._params(spec, H, seed, A, None)
            p["n_jobs"] = nj
            m = lgb.LGBMRegressor(**p).fit(Xs[fit], y[fit], eval_set=[(Xs[es], y[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
            models[A] = m
            log.append({"anchor": A, "k_es_years": k, "n_fit": len(fit), "n_es": len(es), "max_tp_fit": str(tp.iloc[fit].max())[:10], "min_date_es": str(date.iloc[es].min())[:10], "max_tp_es": str(tp.iloc[es].max())[:10], "trees": int(m.booster_.num_trees()), "leaves": int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"])), "es_in_train": 0})
        te = np.flatnonzero((yr == Y).to_numpy())
        f = np.clip(np.exp(models[A].predict(Xs[te])), EPS, None)
        parts.append(pd.DataFrame({"date": date.iloc[te].to_numpy(), "ticker": pr["ticker"].iloc[te].to_numpy(), "rv": pr["y"].iloc[te].to_numpy(), "f": f}))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log)


if __name__ == "__main__":
    nj, out = int(sys.argv[1]), sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    df, log = run(nj, seed)
    df.to_parquet(out)
    print(log.to_string())
    print("n_jobs", nj, "seed", seed, "строк", len(df))
