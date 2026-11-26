"""T1: регрессоры HAR-J и вариантов К1/К6 (карточка C1_CARD, разд. 3.2). Все признаки — по строкам бумаги, без будущего,
кроме контроля C-К1a (lead, положительный контроль утечки) и контрольных сдвигов."""
from __future__ import annotations

import numpy as np
import pandas as pd

JB = ["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]
EPS = 1e-10
SHIFT = {"d0": 0, "lead": -1, "lag2": 2}


def lg(a) -> np.ndarray:
    """ln(clip(x, 1e-10)) затем nan_to_num — как clean(np.log(X.clip(1e-10))) в walk_forward_full.py."""
    return np.nan_to_num(np.log(np.clip(np.asarray(a, dtype=float), EPS, None)), nan=0, posinf=0, neginf=0)


def _win(p: pd.DataFrame, s: pd.Series, shift: int) -> tuple:
    """Значение, среднее 5 и 22 строк, оканчивающиеся на t−shift (shift<0 — «вперёд», только для контроля)."""
    g = s.groupby(p["ticker"], sort=False)
    w = g.transform(lambda x: x.rolling(5).mean())
    m = g.transform(lambda x: x.rolling(22).mean())
    sh = lambda x: x.groupby(p["ticker"], sort=False).shift(shift)
    return sh(s), sh(w), sh(m)


def rv_pos(p: pd.DataFrame) -> tuple:
    """RV с подстановкой последнего положительного значения бумаги (Д4, карточка 3.1); число подстановок."""
    bad = p["rv"] <= 0
    s = p["rv"].where(~bad).groupby(p["ticker"], sort=False).ffill()
    return s, int(bad.sum())


def rv_block(p: pd.DataFrame, timing: str) -> tuple:
    """(rv_d, rv_w, rv_m) в уровнях. dm1 — столбцы диссертации (RV_{t−1}, окна t−5..t−1, t−22..t−1);
    d0 — окна, кончающиеся днём t (К1); lead — кончаются t+1 (C-К1a, утечка); lag2 — кончаются t−2 (C-К1b)."""
    if timing == "dm1":
        return p["rv_d"], p["rv_w"], p["rv_m"]
    return _win(p, rv_pos(p)[0], SHIFT[timing])


def jump_cols(p: pd.DataFrame, kind: str) -> np.ndarray:
    """Блок скачков. k0 — 5 столбцов ln(clip); k6a — без jump_annualized; k6b — пары (I[J>0], ln J·I) для 4 скачков;
    none — пусто; shift22 — блок К0, циклически сдвинутый на 22 строки внутри бумаги (C-К6b)."""
    if kind == "none":
        return np.zeros((len(p), 0))
    if kind in ("k0", "shift22"):
        out = lg(p[JB].to_numpy())
        if kind == "shift22":
            src = out.copy()
            for ix in p.groupby("ticker", sort=False).indices.values():
                out[ix] = src[ix][(np.arange(len(ix)) - 22) % len(ix)]
        return out
    if kind == "k6a":
        return lg(p[[c for c in JB if c != "jump_annualized"]].to_numpy())
    if kind == "k6b":
        J = np.nan_to_num(p[["jump", "jump_lag1", "jump_lag5", "jump_lag22"]].to_numpy(dtype=float))
        return np.hstack([(J > 0).astype(float), np.where(J > 0, np.log(np.where(J > 0, J, 1.0)), 0.0)])
    raise ValueError(f"jump {kind!r}")


def k6d_block(p: pd.DataFrame, timing: str) -> tuple:
    """HAR-CJ в долях: ln C_d, ln C_w, ln C_m (C = RV − J) и доли S = J/RV по тем же окнам; ok; число C <= 0."""
    sh = 1 if timing == "dm1" else 0
    rv = rv_pos(p)[0]
    J = p["jump"].fillna(0.0)
    cd, cw, cm = _win(p, rv - J, sh)
    rd, rw, rm = _win(p, rv, sh)
    jd, jw, jm = _win(p, J, sh)
    S = np.nan_to_num(np.column_stack([jd / rd, jw / rw, jm / rm]), nan=0, posinf=0, neginf=0)
    raw = np.column_stack([cd, cw, cm])
    return np.column_stack([lg(raw), S]), np.isfinite(raw).all(axis=1), int((raw <= 0).sum())


def build(p: pd.DataFrame, cfg: dict) -> tuple:
    """Матрица регрессоров X (без константы) и маска пригодных строк `ok` (окна полностью известны)."""
    timing, kind = cfg.get("timing", "dm1"), cfg.get("jump", "k0")
    if kind == "k6d":
        X, ok, _ = k6d_block(p, timing)
        return X, ok
    d, w, m = rv_block(p, timing)
    raw = np.column_stack([d, w, m])
    ok = np.ones(len(p), bool) if timing == "dm1" else np.isfinite(raw).all(axis=1)
    return np.hstack([lg(raw), jump_cols(p, kind)]), ok
