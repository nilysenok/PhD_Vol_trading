"""T1S3: расчёт рядов абляции HAR-J h = 1 (карточка `T1/S3/S3_CARD.md`). Цикл шагов — как `t1s2.s2_calc.base_forecast` (`diss`, МНК sklearn / lstsq, ln(y + 1e-10));
регрессоры — любое подмножество d, w, m, J0…J4. Выборка обучения общая для всех кандидатов: маска пригодных строк берётся по полному набору окон d, w, m (как у FINAL).
При полном наборе и fe прогноз совпадает с FINAL побитно (тест вложения)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s2 import s2_calc as C2

from . import s3_spec as S

panel, frame, calibrate, select = C2.panel, C2.frame, C2.calibrate, C2.select
_ORDER = ("d", "w", "m", "J0", "J1", "J2", "J3", "J4")


def x_of(p: pd.DataFrame, regs: tuple) -> tuple:
    """Регрессоры в порядке regs (ln окон RV, кончающихся днём t; ln столбцов скачков) и маска пригодных строк (полные окна d, w, m у всех кандидатов)."""
    d, w, m = feat.rv_block(p, "d0")
    raw = np.column_stack([d, w, m])
    full = np.hstack([feat.lg(raw), feat.lg(p[feat.JB].to_numpy())])
    unknown = [r for r in regs if r not in _ORDER]
    if unknown:
        raise ValueError(f"регрессоры {unknown}")
    return full[:, [_ORDER.index(r) for r in regs]], np.isfinite(raw).all(axis=1)


def base_forecast(p: pd.DataFrame, sp: S.Spec, h: int, scope: str) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов. Год теста y прогнозируется моделью шага anchor(y, k), обученной по парам года < anchor − 1. Столбцы как у t1s."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": sp.het})
    X, ok = x_of(p, sp.regs)
    pr, tk, cache, rows = data.pairs(p, h), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C2.anchor(y, sp.k)
        if a not in cache:
            cache[a] = C2._model(pr, X, ok, tk, cfg, a)
        mod, n_tr = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, X[te], tk[te]), "n_train": n_tr}))
    return pd.concat(rows, ignore_index=True)


def series_of(sp: S.Spec, h: int, scope: str) -> pd.DataFrame:
    return frame(base_forecast(panel(scope), sp, h, scope))
