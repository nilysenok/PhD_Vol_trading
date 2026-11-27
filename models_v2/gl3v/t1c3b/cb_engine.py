"""T1 цикл 3B: скользящий контроль HAR-C и 20 реализаций контроля «сдвиг блока C». Цикл расчёта — как t1c3.c3_engine.base_forecast
(het = fe, МНК, окно расширяющееся, правило diss, К3 нет); отличие — матрица X (cb_feat). t1/*, t1c2/*, t1c3/* не правятся."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c2 import c2_engine
from models_v2.gl3v.t1c3 import c3_engine
from models_v2.gl3v.t1c3b import cb_feat, cb_spec

OWN = ("cb_spec", "cb_feat", "cb_engine")  # расчётные модули цикла 3B (отчёт, запуск, runner, таблицы — не расчёт)


def code_sha() -> str:
    """Хэш расчётного кода: замыкание цикла 3 (t1, t1c2, t1c3) + модули цикла 3B (имя + байты)."""
    h = hashlib.sha256(c3_engine.code_sha().encode())
    for m in OWN:
        h.update(m.encode() + (Path(__file__).parent / f"{m}.py").read_bytes())
    return h.hexdigest()


def params_sha(cfg: dict, role: str) -> str:
    """Параметры: cfg; у контроля — ещё seed, число лагов и поле лагов (всё объявлено в карточке)."""
    extra = {"seed": cb_spec.SEED, "k": cb_spec.K_DRAWS, "margin": cb_spec.MARGIN} if role == "control" else {}
    return hashlib.sha256(json.dumps({"cfg": c2_engine.cfg_full(cfg), "role": role, **extra}, sort_keys=True, default=str).encode()).hexdigest()


def data_sha() -> str:
    return c2_engine.data_sha()


def lags_of(scope: str) -> dict:
    """Лаги всех бумаг и реализаций: {бумага: массив K}; зависят только от seed и числа пригодных строк."""
    p = engine.panel(scope)
    _, ok = cb_feat.build(p)
    return cb_spec.draw_lags(cb_feat.valid_counts(p, ok))


def base_forecast(h: int, scope: str = "dev", draw: int | None = None) -> pd.DataFrame:
    """ln ŷ всех шагов, включая прогрев 2016: HAR-C (draw None) или контроль, реализация draw. Столбцы: date, ticker, step, tp, y, lnf, n_train."""
    cfg = c2_engine.cfg_full(cb_spec.HARC)
    assert scope in ("dev", "full") and cfg["rule"] == "diss" and cfg["freq"] == "Y"
    assert cfg["het"] == "fe" and cfg["est"] == "ols" and cfg["window"] is None and not cfg["hl"] and not cfg["stale"] and cfg["k3"] is None
    p = engine.panel(scope)
    X, ok = cb_feat.build(p, draw, lags_of(scope) if draw is not None else None)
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


def forecast(h: int, scope: str = "dev", draw: int | None = None) -> pd.DataFrame:
    """Ряд прогнозов (date, ticker, step, t_plus, y, lnf, F, f, s2, n_pool); поправки К3 нет (F = 1)."""
    return c2_engine.apply_k3(base_forecast(h, scope, draw), None).rename(columns={"tp": "t_plus"})
