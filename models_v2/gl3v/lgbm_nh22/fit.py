"""Шаг обучения члена (F3 | MON) вида base | P | O | PO. Схема — `lgbm_irao.probe` / `lgbm_h22bag.train` (P-деление, n = n_json, gbdt, без остановки, один поток, параметры из json), меняется только то,
что названо видом: добавочные входы (P), цель-остаток `y − ln f` и исключение строк без опоры (O). Остаток — вычитанием (карточка): `boost_from_average` движка сохраняется;
при base вызов обучения тот же, что у действующей версии (`y − 0`).
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as D
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_nh22 import spec as S
from models_v2.gl3v.lgbm_nh22.sup import Support


class GuardError(RuntimeError):
    """Нарушено правило вида: строка без опоры в обучении O, тест без опоры, PIT шага."""


def select_rows(vid: str, use: np.ndarray, sup: Support | None) -> np.ndarray:
    """Строки обучения: у видов O и PO — только с опорой."""
    return use[sup.has[use]] if S.uses_O(vid) else use


def inputs(vid: str, X: np.ndarray, cols, sup: Support | None) -> tuple:
    """(матрица входов, имена, сдвиг цели): P — добавочные столбцы (NaN где опоры нет); O — сдвиг ln f; base — без изменений."""
    if vid == S.BASE:
        return X, list(cols), np.zeros(len(X))
    X2, c2 = (np.hstack([X, sup.Pm]), [*cols, *S.P_COLS]) if S.uses_P(vid) else (X, list(cols))
    return X2, c2, (sup.lnf if S.uses_O(vid) else np.zeros(len(X)))


def fit_step(member: str, vid: str, pr: pd.DataFrame, X, y, cols, Y: int, seed: int, sup: Support | None = None, b: int = 0, cut=S.CUT_DEV) -> dict:
    """{raw: ln-прогноз теста шага (с опорой у O), meta}. b = 0 — весь набор строк; b ≥ 1 — без 2 % дат (схема lgbm_h22bag)."""
    if member not in S.MEMBERS or vid not in (S.BASE, *S.VIDS) or (vid != S.BASE and sup is None) or not 0 <= b <= D.B:
        raise ValueError(f"член {member!r}, вид {vid!r}, b {b}")
    fit, _, test = P.split(pr, Y)
    drop = D.drop_rows(pr["date"].to_numpy("datetime64[ns]"), fit, b, seed) if b > 0 else None
    use0 = fit if drop is None else fit[~np.isin(fit, drop)]
    D.check_use(pr, use0, test, Y, cut)
    use = select_rows(vid, use0, sup)
    X2, c2, off = inputs(vid, X, cols, sup)
    if S.uses_O(vid) and (not sup.has[use].all() or not sup.has[test].all()):
        raise GuardError("строка без опоры в обучении или в тесте вида O")
    if len(use) == 0:
        raise GuardError(f"шаг {Y}: пустое обучение")
    t0 = time.time()
    m = lgb.LGBMRegressor(**P.params(c2, seed, Y, mono=member == "MON")).fit(X2[use], (y - off)[use])
    raw = m.predict(X2[test]) + off[test]
    return {"raw": raw, "meta": {"member": member, "vid": vid, "year": Y, "seed": seed, "b": b, "n_use0": int(len(use0)), "n_use": int(len(use)), "n_no_sup_dropped": int(len(use0) - len(use)),
                                 "n_trees": int(m.booster_.num_trees()), "n_inputs": len(c2), "wall_s": round(time.time() - t0, 1), "max_tp_fit": str(pr["tp"].iloc[use].max().date()),
                                 "max_date_test": str(pr["date"].iloc[test].max().date()), "n_test": int(len(test))}}
