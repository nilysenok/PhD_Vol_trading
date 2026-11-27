"""T1, цикл 4: общий скользящий контроль (шаги 2016 прогрев и STEPS[scope], правило diss, het = fe, МНК, расширяющееся окно, К3 нет).
Цикл — как t1c3b.cb_engine.base_forecast; отличия: матрица X и ok задаются снаружи, цель обучения — ln y (target 'O') или ln среднего RV [t+1, t+h] ('C').
t1/*, t1c2/*, t1c3b/* не правятся."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c2 import c2_engine

EPS = 1e-10


def _cfg(cfg: dict) -> dict:
    c = c2_engine.cfg_full(cfg)
    assert c["rule"] == "diss" and c["freq"] == "Y" and c["het"] == "fe" and c["est"] == "ols"
    assert c["window"] is None and not c["hl"] and not c["stale"] and c["k3"] is None
    return c


def steps(p: pd.DataFrame, h: int, scope: str, cfg: dict):
    """(pairs, [(год, шаг wf, обучающие индексы без учёта ok)]) — общий разбор шагов для walk и kappa_steps."""
    c = _cfg(cfg)
    pr = data.pairs(p, h)
    out = []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, c["rule"], c["freq"], None, 0)
        if len(st.test):
            out.append((y, st, engine._train_idx(c, st, pr, None, y)[0]))
    return pr, out


def walk(X: np.ndarray, ok: np.ndarray, p: pd.DataFrame, h: int, scope: str, cfg: dict, target: str = "O") -> pd.DataFrame:
    """ln ŷ всех шагов. Столбцы: date, ticker, step, tp, y, lnf, n_train."""
    assert scope in ("dev", "full") and target in ("O", "C")
    pr, sts = steps(p, h, scope, cfg)
    tk, rows = p["ticker"].to_numpy(), []
    for y, st, tr in sts:
        tr = tr[ok[tr]]
        ycol = pr.loc[tr, "y" if target == "O" else f"yc{h}"].to_numpy()
        assert np.isfinite(ycol).all() and (ycol >= 0).all(), "цель обучения не конечна"
        mod = fit.fit(X[tr], np.log(ycol + EPS), tk[tr], "fe", None)
        te = st.test
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, X[te], tk[te]), "n_train": len(tr)}))
    return pd.concat(rows, ignore_index=True)


def kappa_steps(p: pd.DataFrame, h: int, scope: str, cfg: dict, ok: np.ndarray) -> dict:
    """{шаг: κ} — среднее ln(yc + ε) − ln(y + ε) по обучающим парам шага (ok): сдвиг уровня, который вносит цель H2 (контроль C2)."""
    pr, sts = steps(p, h, scope, cfg)
    out = {}
    for y, _, tr in sts:
        tr = tr[ok[tr]]
        out[y] = float(np.mean(np.log(pr.loc[tr, f"yc{h}"].to_numpy() + EPS) - np.log(pr.loc[tr, "y"].to_numpy() + EPS)))
    return out
