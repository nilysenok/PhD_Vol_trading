"""Члены прогона h5 (N, P, O, PO): обучение на парах с целью ≤ 31.12.2017, прогноз 2018 года (и, в тесте, 2019 года), слои КЛ1 и срез — `lgbm_nht.chain`.

Валидационная часть — тот же код, что `lgbm_nhv.h5v.run_view` (GF175 действующих параметров, `lgbm_nh5.fit.fit_on`, `chain.val_frame`); тест считается только при `test=True`.
W — кортеж `(sp, пары pr, F15, ln y, опора m, якоря)` (`lgbm_nhv.h5v.load` или `t19.load_env`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import fit, spec as S5
from models_v2.gl3v.lgbm_nht import chain
from models_v2.gl3v.lgbm_nhv import guard, h5v, spec as Sv
from models_v2.gl3v.lgbm_nht5 import spec


def predict_year(pr: pd.DataFrame, D: fit.Design, mod, year: int) -> pd.DataFrame:
    """(date, ticker, tp, rv, f) строк года `year`."""
    idx = pr.index[(pd.to_datetime(pr["date"]).dt.year == year).to_numpy()].to_numpy()
    return pr.loc[idx, ["date", "ticker", "tp"]].assign(rv=pr.loc[idx, "y"].to_numpy(), f=fit.predict(mod, D, idx)).reset_index(drop=True)


def member(W: tuple, view: str, test: bool = False, seeds=spec.SEEDS) -> dict:
    """{'val': кадры зёрен 2018 года после слоёв (date, ticker, rv, tp, G, …), 'test': кадры зёрен 2019 года (при test=True), 'n_train': по зёрнам}."""
    sp, pr, Xs, y, m, A = W
    D = fit.Design(Xs, y, m, view)
    train = h5v.train_idx(pr)
    guard.check_train(pr, train[D.ok[train]] if S5.uses_O(view) else train)
    out = {"val": [], "test": [], "n_train": {}}
    for s in seeds:
        mod, n = fit.fit_on(pr, D, train, 2018, sp, s)
        pool = chain.pool_of(predict_year(pr, D, mod, 2018))
        guard.check_val(pool, "пул валидации h5")
        out["val"].append(chain.val_frame(pool, A))
        out["n_train"][int(s)] = int(n)
        if test:
            te = predict_year(pr, D, mod, 2019)
            chain.check_no_future(pool, te)
            out["test"].append(chain.test_frame(pool, te, A))
    return out


def known_answer(per_member: dict, dirpath: Path = Sv.OUT) -> dict:
    """Члены этого кода против рядов `lgbm_nhv` (`VAL18_h5_<вид>.json`): max |Δ| М17 и по зёрнам, число строк."""
    res = {}
    for v, d in per_member.items():
        ref = json.loads((dirpath / f"VAL18_h5_{v}.json").read_text())
        by = {int(s): chain.m17([f], "G") for s, f in zip(spec.SEEDS, d["val"])}
        diffs = [abs(chain.m17(d["val"], "G") - ref["m17"])] + [abs(by[s] - ref["by_seed"][str(s)]) for s in spec.SEEDS]
        res[v] = {"max_abs_diff": float(max(diffs)), "rows": int(len(d["val"][0])), "rows_ref": int(ref["rows"])}
    return res


def known_ok(res: dict) -> bool:
    return bool(res) and all(r["max_abs_diff"] <= spec.KNOWN_TOL and r["rows"] == r["rows_ref"] == spec.KNOWN_ROWS for r in res.values())
