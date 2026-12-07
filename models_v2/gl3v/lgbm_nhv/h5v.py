"""h5: валидация 2018 вида (N | P | O | PO). Модель — GF175 действующих параметров (`lgbm_nh5.fit.fit_on`), обучение — пары с целью ≤ 31.12.2017; прогноз — строки 2018 года;
слои — `lgbm_nht.chain.val_frame` (КЛ1 PIT → срез PIT внутри 2018 года по прогнозам этой же модели). Входы читаются с предикатом даты < 2019-01-01, цели 2019 года не читаются.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1f import access
from models_v2.gl3v.lgbm_nh5 import fit, opora, spec as S5
from models_v2.gl3v.lgbm_nht import chain
from models_v2.gl3v.lgbm_nhv import guard, spec
from models_v2.gl3v.lgbm_t19 import h5 as t19h5
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s4 import fit as lf


def load(ext: Path, log: list) -> tuple:
    """(sp, пары pr, матрица F15, ln y, опора на строках пар, якоря m252): все строки — дата и цель ≤ 2018-12-31."""
    sp = t19h5.spec_of(ext)
    with access.source(Path(ext), spec.UNTIL) as sh:
        pr, X, y, cols = eng.matrix(5, sp["feat"], "dev")
        panel = data.load("dev", "diss")
    log.extend(sh.calls)
    guard.check_loaded(pr, "пары h5")
    guard.check_loaded(panel, "панель h5")
    op = guard.read_opora(spec.opora_general(5), spec.opora_run(5), opora.COLS, log)
    m = opora.attach(pr, op)
    return sp, pr, X[:, lf.sel_idx(cols, S5.GROUP)], y, m, chain.anchors_of(panel[["date", "ticker", "rv"]])


def train_idx(pr: pd.DataFrame) -> np.ndarray:
    """Обучающие пары прогона: цель не позже 31.12.2017."""
    return pr.index[pd.to_datetime(pr["tp"]) <= spec.TRAIN_END].to_numpy()


def predict_2018(pr: pd.DataFrame, D: fit.Design, mod) -> pd.DataFrame:
    idx = pr.index[(pd.to_datetime(pr["date"]).dt.year == 2018).to_numpy()].to_numpy()
    return pr.loc[idx, ["date", "ticker", "tp"]].assign(rv=pr.loc[idx, "y"].to_numpy(), f=fit.predict(mod, D, idx)).reset_index(drop=True)


def run_view(W: tuple, view: str, seeds=spec.SEEDS) -> dict:
    """{'frames': кадры зёрен после слоёв (date, ticker, rv, f, F, G, …), 'n_train': по зёрнам}. Строка вне валидации 2018 — отказ."""
    sp, pr, Xs, y, m, A = W
    D = fit.Design(Xs, y, m, view)
    train = train_idx(pr)
    guard.check_train(pr, train[D.ok[train]] if S5.uses_O(view) else train)
    frames, n_fit = [], {}
    for s in seeds:
        mod, n = fit.fit_on(pr, D, train, 2018, sp, s)
        pool = chain.pool_of(predict_2018(pr, D, mod))
        guard.check_val(pool, "пул валидации h5")
        frames.append(chain.val_frame(pool, A))
        n_fit[s] = int(n)
    return {"frames": frames, "n_train": n_fit}


def summarize(res: dict, seeds=spec.SEEDS) -> dict:
    """М17 валидации 2018 после слоёв (G), по зёрнам (среднее по бумагам от QLIKE бумаги по строкам зерна), число строк; F — после КЛ1, f — сырой."""
    fr = res["frames"]
    return {"m17": chain.m17(fr, "G"), "m17_F": chain.m17(fr, "F"), "m17_raw": chain.m17(fr, "f"), "rows": int(len(fr[0])),
            "by_seed": {int(s): chain.m17([f], "G") for s, f in zip(seeds, fr)}, "n_train": res["n_train"]}
