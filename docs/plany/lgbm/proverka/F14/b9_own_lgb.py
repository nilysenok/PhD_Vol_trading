"""G9 (добавка): свой прямой вызов lightgbm для шагов 2017 и 2018 зерна 42 (цепочка): индексы fit / ES / test — `eng.make_split`, параметры — `eng._params`, остальное — мой код
(выбор строк, early stopping по QLIKE ES-блока, прогноз exp(predict)). Сравнение с прогнозами драйвера (`c2core.fit_one`) в pickle шагов: побитно. Проверяет, что обёртка ничего не добавляет."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

import pc14 as pc
from models_v2.gl3v.t3 import eng

inp, _ = pc.inputs()
pr, X, y, off, valid, cols = inp
F = pd.read_parquet(pc.SCR / "mine_oba_full.parquet")
X2 = np.hstack([X, pc.attach(pr, F, ("vol20", "vol60", "lx", "lx5"))])
sp = {**pc.spec_full(), "hp": {"n_jobs": int(os.environ.get("THREADS", 2))}}
EPS = 1e-10  # как t3.core.EPS (клип прогноза)
ok = True
for Y in (2017, 2018):
    fit, es, test, _ = eng.make_split(pr, Y, sp)
    fit = fit[valid[fit]]
    p = eng._params(sp, 1, 42, Y)
    print(f"шаг {Y}: fit {len(fit)} es {len(es)} test {len(test)}; max t⁺ fit {pr.loc[fit, 'tp'].max().date()}; параметры {{k: p[k] for k in sorted(p)}}".replace("{k: p[k] for k in sorted(p)}", str({k: p[k] for k in sorted(p) if k in ('learning_rate', 'num_leaves', 'n_estimators', 'min_child_samples', 'reg_lambda', 'colsample_bytree', 'subsample', 'random_state', 'objective', 'boosting_type')})))
    qlike = lambda yt, yp: ("qlike", float(np.mean(np.exp(np.clip(yt - yp, -50, 50)) - np.clip(yt - yp, -50, 50) - 1.0)), False)
    m = lgb.LGBMRegressor(**p).fit(X2[fit], y[fit], eval_set=[(X2[es], y[es])], eval_metric=qlike, callbacks=[lgb.early_stopping(50, verbose=False)])
    f = np.clip(np.exp(m.predict(X2[test]) + off[test]), EPS, None)
    d = pickle.load(open(pc.step_paths("oba", 42, Y), "rb"))["chain"]
    te = d["test"].sort_values(["date", "ticker"]).reset_index(drop=True)
    mine = pr.loc[test, ["date", "ticker"]].assign(f=f).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (te["date"].to_numpy() == mine["date"].to_numpy()).all() and (te["ticker"].to_numpy() == mine["ticker"].to_numpy()).all()
    dln = float(np.abs(np.log(te["f"].to_numpy()) - np.log(mine["f"].to_numpy())).max())
    print(f"  свой вызов: деревьев {m.booster_.num_trees()} (драйвер {d['meta']['n_trees']}); max|Δ ln f| прогноза теста = {dln:.3e}")
    ok &= dln <= 1e-9 and m.booster_.num_trees() == d["meta"]["n_trees"]
print("G9-доп", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
