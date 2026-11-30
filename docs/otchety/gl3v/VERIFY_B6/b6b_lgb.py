"""VERIFY_B6 (Р7-VB6b): независимое переобучение LightGBM h5 для трёх ступеней T3S3 — S1 (состояние R2 с ES, зерно 42), G250 (250 деревьев, ES нет, обучение t⁺ ≤ 31.12.(A−1)),
ABL (250 деревьев, ES нет, обучение как у R2). Новая версия `b6_lgb.py` под актуальные имена файлов; ряд — в память, на диск не пишется.

Движки: `t3.eng.matrix` (матрица пар и порядок строк), `t3.eng._params`/`_pred` (параметры, обратное преобразование); `t3s2.spec` (состояние R2). Модули `t3s3/*` не импортируются.
Разбиение на fit / блок ES / полное обучение, якоря, PIT-утверждения — свои; индексы сверяются с `eng.make_split`. Имена 23 признаков — из меты ряда автора (`T3S3.h5.S1.h5.s42.json`, побайтно = версии `HEAD`).

Запуск как модуль: PYTHONPATH=<корень> python3 b6b_lgb.py <режим S1|G250|ABL> <n_jobs> [зерно]  (печатает журнал моделей и контрольную сумму ряда)
"""
import hashlib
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
H, EPS, MIN_DAYS = 5, 1e-10, 378
FEATS_JSON = ROOT / "data/regen/gl3v/T3/T3S3.h5.S1.h5.s42.json"
MODES = {"S1": ("es", None), "G250": ("all", 250), "ABL": ("fit", 250)}


def load(mat=None):
    spec, names, R = S2.spec_of(S2.state_dict({"hp": "common", "retr": 2}))
    assert names is None and R == 2 and spec["split"] == "P" and spec["esy"] == 2 and spec["metric"] == "l2" and not spec["refit"] and not spec["ntrees"]
    assert eng.PATIENCE == 50
    feats = json.loads(FEATS_JSON.read_text())["features"]
    assert len(feats) == 23
    pr, X, y, cols = mat or eng.matrix(H, spec["feat"], "full")
    assert set(feats) <= set(cols)
    Xs = X[:, [cols.index(c) for c in feats]]
    return spec, pr, Xs, y, feats


def run(mode: str, seed: int, nj: int, years=range(2017, 2026), ctx=None, compare_engine: bool = True):
    """Ряд (date, ticker, rv, f) за `years` и журнал моделей; ES — только режим S1; №99 проверяется утверждениями."""
    train, ntrees = MODES[mode]
    spec, pr, Xs, y, feats = ctx or load()
    tp, date, yr = pr["tp"], pr["date"], pr["date"].dt.year
    parts, log, models = [], [], {}
    for Y in years:
        A = 2017 + 2 * ((Y - 2017) // 2)
        if A not in models:
            k = 2
            fit = np.flatnonzero((tp <= E(A - 1 - k)).to_numpy())
            if date.iloc[fit].nunique() < MIN_DAYS:  # короткий fit — блок ES один год (как в движке)
                k = 1
                fit = np.flatnonzero((tp <= E(A - 1 - k)).to_numpy())
            es = np.flatnonzero(((yr >= A - k) & (yr <= A - 1) & (tp <= E(A - 1))).to_numpy())
            allp = np.flatnonzero((tp <= E(A - 1)).to_numpy())
            assert not np.intersect1d(fit, es).size and set(es) <= set(allp)
            assert tp.iloc[fit].max() <= E(A - 1 - k) and date.iloc[es].min() >= pd.Timestamp(A - k, 1, 1) and tp.iloc[es].max() <= E(A - 1)
            assert tp.iloc[fit].max() < date.iloc[es].min(), "fit закрыт позже начала блока ES"
            if compare_engine:
                f2, e2, _, r2 = eng.make_split(pr, A, spec)
                assert np.array_equal(np.sort(f2), fit) and np.array_equal(np.sort(e2), es) and np.array_equal(np.sort(r2), allp), f"разбиение якоря {A} расходится с движком"
            p = eng._params(spec, H, seed, A, ntrees)
            p["n_jobs"] = nj
            if train == "es":  # S1: R2 — обучение на fit, ES по блоку; блок в обучение не входит (№ 99)
                tr = fit
                m = lgb.LGBMRegressor(**p).fit(Xs[tr], y[tr], eval_set=[(Xs[es], y[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
            else:  # G250 / ABL: без eval_set и ES, ровно 250 деревьев
                tr = allp if train == "all" else fit
                assert tp.iloc[tr].max() <= E(A - 1)
                if train == "fit":
                    assert not np.intersect1d(tr, es).size
                m = lgb.LGBMRegressor(**p).fit(Xs[tr], y[tr])
                assert m.booster_.num_trees() == 250
            models[A] = m
            log.append({"mode": mode, "anchor": A, "k_es_years": k, "n_train": len(tr), "n_es_block": len(es), "es_rows_in_train": int(np.intersect1d(tr, es).size), "max_tp_train": str(tp.iloc[tr].max())[:10],
                        "trees": int(m.booster_.num_trees()), "leaves": int(sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]))})
        te = np.flatnonzero((yr == Y).to_numpy())
        f = np.clip(np.exp(models[A].predict(Xs[te])), EPS, None)
        parts.append(pd.DataFrame({"date": date.iloc[te].to_numpy(), "ticker": pr["ticker"].iloc[te].to_numpy(), "rv": pr["y"].iloc[te].to_numpy(), "f": f}))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(log)


def digest(df: pd.DataFrame) -> str:
    return hashlib.sha256(df[["rv", "f"]].to_numpy().astype("float64").tobytes()).hexdigest()[:16]


if __name__ == "__main__":
    mode, nj = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    df, log = run(mode, seed, nj, years=range(2017, 2026) if mode == "S1" else range(2017, 2022))
    print(log.to_string())
    print("mode", mode, "seed", seed, "n_jobs", nj, "строк", len(df), "sha(rv,f)", digest(df))
