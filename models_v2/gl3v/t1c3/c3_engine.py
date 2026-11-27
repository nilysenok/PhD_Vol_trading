"""T1 цикл 3: скользящий контроль HAR-C (dev; full — только для принятых h). Цикл расчёта — как c2_engine.base_forecast
для het = 'fe', МНК, без окна и весов; регрессоры — c3_feat. t1/*, t1c2/* не правятся; хэш кода включает замыкание c2_engine."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c2 import c2_engine
from models_v2.gl3v.t1c3 import c3_feat

OWN = ("c3_spec", "c3_feat", "c3_engine")  # расчётные модули цикла 3 (отчёт, проверки, запуск, runner — не расчёт)


def code_sha() -> str:
    """Хэш расчётного кода: замыкание c2_engine (t1, t1c2) + модули цикла 3 (имя + байты)."""
    h = hashlib.sha256(c2_engine.code_sha().encode())
    for m in OWN:
        h.update(m.encode() + (Path(__file__).parent / f"{m}.py").read_bytes())
    return h.hexdigest()


def params_sha(cfg: dict) -> str:
    return c2_engine.params_sha(cfg)


def data_sha() -> str:
    return c2_engine.data_sha()


def base_forecast(cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов, включая прогрев 2016. Столбцы: date, ticker, step, tp, y, lnf, n_train."""
    cfg = c2_engine.cfg_full(cfg)
    assert scope in ("dev", "full") and cfg["rule"] == "diss" and cfg["freq"] == "Y"
    assert cfg["het"] == "fe" and cfg["est"] == "ols" and cfg["window"] is None and not cfg["hl"] and not cfg["stale"] and cfg["k3"] is None
    p = engine.panel(scope)
    X, ok = c3_feat.build(p, cfg)
    pr = data.pairs(p, h)
    tk = p["ticker"].to_numpy()
    rows = []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], None, 0)
        if not len(st.test):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
        mod = fit.fit(X[tr], yt, tk[tr], cfg["het"], None)
        te = st.test
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y,
                                  "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": fit.predict(mod, X[te], tk[te]), "n_train": len(tr)}))
    return pd.concat(rows, ignore_index=True)


def forecast(cfg: dict, h: int, scope: str = "dev") -> pd.DataFrame:
    """Ряд прогнозов (date, ticker, step, t_plus, y, lnf, F, f, s2, n_pool); поправки К3 нет (F = 1)."""
    return c2_engine.apply_k3(base_forecast(cfg, h, scope), None).rename(columns={"tp": "t_plus"})
