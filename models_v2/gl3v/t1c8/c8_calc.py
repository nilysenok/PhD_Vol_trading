"""T1 цикл 8 (h = 22): HAR-J с добавленными регрессорами долгой памяти и режима (карточка `T1/C8/C8_CARD.md`, ступени (б), (в), (г)).

Основа — B0 = FINAL (`{timing d0, het fe, jump k0}`, режим `diss`, расширяющееся окно, МНК sklearn/lstsq, цель ln(y + 1e-10)); к регрессорам B0 (ln RV_d, ln RV_w,
ln RV_m, 5 скачков) добавляются столбцы `EXTRA`: q66 = ln RV за 66 строк бумаги, s126 = ln RV за 126 строк (окна кончаются днём d), rmax126 = ln(RV_m / max RV_m за
126 строк, кончающихся днём d) ≤ 0 — расстояние до недавнего пика. Функции принимают панель (тесты — на синтетике). Шаг 2016 (прогрев) не считается."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s import s_calc

from . import c8_spec as S

NAMES = ("q66", "s126", "rmax126")
B0_COLS = 8  # ln RV_d, ln RV_w, ln RV_m, 5 скачков


def _roll(p: pd.DataFrame, s: pd.Series, k: int, fn: str) -> pd.Series:
    return s.groupby(p["ticker"], sort=False).transform(lambda x: getattr(x.rolling(k), fn)())


def extra_block(p: pd.DataFrame, names: tuple) -> tuple:
    """(столбцы ln по именам `names`, маска строк с полными окнами). Окна — строки бумаги, кончаются днём d (RV с подстановкой Д4, как в `feat.rv_pos`)."""
    rv = feat.rv_pos(p)[0]
    raw = {"q66": lambda: _roll(p, rv, 66, "mean"), "s126": lambda: _roll(p, rv, 126, "mean")}
    if "rmax126" in names:
        m = _roll(p, rv, 22, "mean")
        raw["rmax126"] = lambda: m / _roll(p, m, 126, "max")
    cols = np.column_stack([raw[n]().to_numpy(float) for n in names]) if names else np.zeros((len(p), 0))
    return feat.lg(cols), np.isfinite(cols).all(axis=1)


def design(p: pd.DataFrame, names: tuple = ()) -> tuple:
    """Регрессоры B0 и добавленные столбцы; маска строк, пригодных для обучения и теста."""
    X, ok = feat.build(p, engine.cfg_full({"timing": "d0", "het": "fe"}))
    E, oke = extra_block(p, names)
    return np.hstack([X, E]), ok & oke


def shift_cols(X: np.ndarray, tk: np.ndarray, ok: np.ndarray, lag: int, first: int = B0_COLS) -> np.ndarray:
    """Контроль CU: добавленные столбцы (с номера `first`) циклически сдвинуты внутри бумаги на `lag` пригодных строк; B0-столбцы не тронуты."""
    out = X.copy()
    for t in np.unique(tk):
        ix = np.where((tk == t) & ok)[0]
        if len(ix):
            out[np.ix_(ix, np.arange(first, X.shape[1]))] = X[np.ix_(ix, np.arange(first, X.shape[1]))][(np.arange(len(ix)) - int(lag)) % len(ix)]
    return out


def base_forecast(p: pd.DataFrame, scope: str, names: tuple = (), lag: int | None = None, window: int | None = None) -> pd.DataFrame:
    """Прогнозы ln ŷ шагов 2017…LAST_YEAR. Столбцы: date, ticker, step, tp, y, lnf, n_train; `attrs['coef']` — наклоны первой бумаги по шагам."""
    assert lag is None or names, "сдвиг определён только для добавленных столбцов"
    cfg = engine.cfg_full({"timing": "d0", "het": "fe"})
    X, ok = design(p, names)
    pr, tk = data.pairs(p, S.H), p["ticker"].to_numpy()
    if lag is not None:
        X = shift_cols(X, tk, ok, lag)
    rows, coefs = [], []
    for y in [y for y in wf.STEPS[scope] if y <= S.LAST_YEAR]:
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], window, 0)
        if not len(st.test):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        mod = fit.fit(X[tr], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], cfg["het"], None)
        te = st.test
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        c = next(iter(mod["t"].values()))[0]
        coefs.append({"step": y} | {f"b{i}": float(v) for i, v in enumerate(c[:3])} | {f"b_{n}": float(c[B0_COLS + j]) for j, n in enumerate(names)})
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, X[te], tk[te]), "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["coef"] = coefs
    return out


def series(p: pd.DataFrame, scope: str, names: tuple = (), lag: int | None = None, window: int | None = None) -> pd.DataFrame:
    return s_calc.frame(base_forecast(p, scope, names, lag, window))


def lags(n_dates: int, k: int = S.N_DRAWS, seed: int = S.SEED) -> np.ndarray:
    """k различных лагов из [LAG_MARGIN; n − LAG_MARGIN] (seed объявлен в карточке)."""
    return np.random.default_rng(seed).choice(np.arange(S.LAG_MARGIN, n_dates - S.LAG_MARGIN + 1), size=k, replace=False)
