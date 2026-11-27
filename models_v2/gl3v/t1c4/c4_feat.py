"""T1, цикл 4: регрессоры гипотез H1 (рыночный фактор), H3 (квартальное окно) и контролей со сдвигом только добавленного блока.
Все признаки кончаются днём t (d0, как К1): рыночный ряд — среднее rv_pos по бумагам, присутствующим в дате t; окна — по датам рыночного ряда."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c2 import c2_engine, c2_feat
from models_v2.gl3v.t1c3b import cb_feat, cb_spec
from models_v2.gl3v.t1c4 import c4_spec as S


def market_block(p: pd.DataFrame) -> tuple:
    """(ln MRV_d, ln MRV_w, ln MRV_m; ok): MRV_t — среднее rv_pos по бумагам даты t; w, m — средние 5 и 22 последних дат (≤ t)."""
    rv = feat.rv_pos(p)[0]
    mk = rv.groupby(p["date"]).mean().sort_index()
    blk = pd.DataFrame({"d": mk, "w": mk.rolling(5).mean(), "m": mk.rolling(22).mean()})
    raw = blk.reindex(p["date"]).to_numpy()
    return feat.lg(raw), np.isfinite(raw).all(axis=1)


def quarter_block(p: pd.DataFrame) -> tuple:
    """(ln RV_q (n × 1); ok): среднее rv_pos последних 66 строк бумаги (≤ t)."""
    rv = feat.rv_pos(p)[0]
    q = rv.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(S.WIN_Q).mean()).to_numpy()
    return feat.lg(q)[:, None], np.isfinite(q)


def base(p: pd.DataFrame) -> tuple:
    """X8 и ok FINAL (B0): те же регрессоры, что у ряда T1-C2-B0."""
    return c2_feat.build(p, c2_engine.cfg_full(S.B0))


def added(p: pd.DataFrame, variant: str) -> tuple:
    """Добавленный блок и его ok: H1/C1 — рыночный, H3/C3 — квартальный."""
    return market_block(p) if variant in ("H1", "C1") else quarter_block(p)


def lags_of(p: pd.DataFrame, variant: str) -> dict:
    """Лаги реализаций {бумага: массив K}: зависят от seed и числа пригодных строк бумаги (ok базы и блока)."""
    X8, ok8 = base(p)
    _, okb = added(p, variant)
    ok = ok8 & okb
    return cb_spec.draw_lags(cb_feat.valid_counts(p, ok), S.SEED, S.K_DRAWS, S.MARGIN)


def build(p: pd.DataFrame, variant: str, draw: int | None = None, lags: dict | None = None) -> tuple:
    """(X, ok). H2 — X8 без добавок (меняется цель); H1/H3 — X8 + блок; C1/C3 — X8 + блок, сдвинутый циклически на лаги реализации draw."""
    X8, ok8 = base(p)
    if variant == "H2":
        return X8, ok8
    B, okb = added(p, variant)
    ok = ok8 & okb
    if variant in S.SHIFTED:
        lags = lags if lags is not None else lags_of(p, variant)
        B = cb_feat.shift_block(B, ok, p["ticker"].to_numpy(), {t: int(v[draw]) for t, v in lags.items()})
    return np.hstack([X8, B]), ok
