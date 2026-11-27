"""T1 цикл 2: регрессоры. Надстройка над t1.feat: правило min_periods (K1m), блоки скачков K6e и K6c (карточка C2_CARD 3.2),
контроль «сдвиг блока скачков на 22 строки» для любого блока. Цикл 1 (t1.feat) не правится."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c2 import c2_bns, c2_spec

SHIFT = 22


def _lags(p: pd.DataFrame, s: pd.Series) -> np.ndarray:
    """Значения s на t, t−1, t−5, t−22 (строки бумаги); NaN в начале ряда бумаги → 0 (нет скачка, до 22 строк = 2014)."""
    g = s.groupby(p["ticker"], sort=False)
    return np.nan_to_num(np.column_stack([s, g.shift(1), g.shift(5), g.shift(22)]))


def block_k6e(p: pd.DataFrame) -> np.ndarray:
    """ln(J + ε) для J_t, J_{t−1}, J_{t−5}, J_{t−22} (панельные столбцы jump*); jump_annualized не входит."""
    J = p[["jump", "jump_lag1", "jump_lag5", "jump_lag22"]].to_numpy(dtype=float)
    return np.log(np.nan_to_num(J) + c2_spec.EPS_J)


def block_k6c(p: pd.DataFrame, s: np.ndarray | None = None) -> np.ndarray:
    """Значимые скачки: J_sig = RV_панель·s (s — доля BNS из M10); пары (I[J>0], ln J·I) для t, t−1, t−5, t−22."""
    s = c2_bns.share_for_panel(p) if s is None else s
    js = pd.Series(p["rv"].to_numpy() * s, index=p.index)
    J = _lags(p, js)
    return np.hstack([(J > 0).astype(float), np.where(J > 0, np.log(np.where(J > 0, J, 1.0)), 0.0)])


def rv_block_minp(p: pd.DataFrame) -> tuple:
    """d0-окна с min_periods=1 (K1m): rv_w, rv_m — по доступным строкам; все строки пригодны."""
    s = feat.rv_pos(p)[0]
    g = s.groupby(p["ticker"], sort=False)
    w = g.transform(lambda x: x.rolling(5, min_periods=1).mean())
    m = g.transform(lambda x: x.rolling(22, min_periods=1).mean())
    return s, w, m


def shift_cols(X: np.ndarray, p: pd.DataFrame, cols) -> np.ndarray:
    """Контроль: столбцы cols циклически сдвинуты на 22 строки внутри бумаги (как C-К6b цикла 1)."""
    out = X.copy()
    src = X[:, cols].copy()
    for ix in p.groupby("ticker", sort=False).indices.values():
        out[np.ix_(ix, cols)] = src[ix][(np.arange(len(ix)) - SHIFT) % len(ix)]
    return out


def build(p: pd.DataFrame, cfg: dict, share: np.ndarray | None = None) -> tuple:
    """(X без константы, ok): регрессоры RV по cfg['timing'] (+ minp) и блок скачков cfg['jump']; shift_blk сдвигает блок."""
    kind = cfg.get("jump", "k0")
    if kind in ("k0", "k6a", "k6b", "k6d", "none") and not cfg.get("minp") and not cfg.get("shift_blk"):
        return feat.build(p, {"timing": cfg.get("timing", "dm1"), "jump": kind})
    if kind == "k6d":
        X, ok, _ = feat.k6d_block(p, cfg.get("timing", "dm1"))
        return (shift_cols(X, p, [3, 4, 5]) if cfg.get("shift_blk") else X), ok
    if cfg.get("minp"):
        d, w, m = rv_block_minp(p)
        ok = np.ones(len(p), bool)
    else:
        d, w, m = feat.rv_block(p, cfg.get("timing", "dm1"))
        ok = np.ones(len(p), bool) if cfg.get("timing", "dm1") == "dm1" else np.isfinite(np.column_stack([d, w, m])).all(axis=1)
    R = feat.lg(np.column_stack([d, w, m]))
    B = block_k6e(p) if kind == "k6e" else block_k6c(p, share) if kind == "k6c" else feat.jump_cols(p, kind)
    if cfg.get("shift_blk"):
        B = shift_cols(B, p, list(range(B.shape[1])))
    return np.hstack([R, B]), ok
