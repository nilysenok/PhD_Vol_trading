"""T1 цикл 7 (h = 22): ограниченный МНК — сумма наклонов ln RV (d + w + m) = s (карточка `T1/C7/C7_CARD.md`).

Подстановка β_m = s − β_d − β_w: ln y − s·ln RV_m = a_i + β_d(ln RV_d − ln RV_m) + β_w(ln RV_w − ln RV_m) + γ·J — обычный МНК на преобразованных
признаках; прогноз ln ŷ = s·ln RV_m + … . s = None — без ограничения (B0 = FINAL: свободные члены бумаг, блок скачков, все наклоны свободны).
Цикл шагов — как `t1s.s_calc.base_forecast` (`diss`, расширяющееся окно, МНК sklearn/lstsq). Функции принимают панель (тесты — на синтетике)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s import s_calc
from models_v2.gl3v.t1c6 import c6_calc

from . import c7_spec as S


def design(p: pd.DataFrame) -> tuple:
    """Регрессоры B0 (ln RV_d, ln RV_w, ln RV_m, 5 скачков) и маска пригодных строк."""
    return feat.build(p, engine.cfg_full({"timing": "d0", "het": "fe"}))


def transform(X: np.ndarray) -> np.ndarray:
    """Столбцы ограниченной оценки: отклонения (d − m), (w − m) в ln и блок скачков без изменений."""
    return np.column_stack([X[:, 0] - X[:, 2], X[:, 1] - X[:, 2], X[:, 3:]])


def shift_offsets(Z: np.ndarray, tk: np.ndarray, ok: np.ndarray, lag: int) -> np.ndarray:
    """Контроль CU: оба столбца отклонений циклически сдвинуты внутри бумаги на `lag` пригодных строк; якорь, скачки и свободные члены не тронуты."""
    out = Z.copy()
    for t in np.unique(tk):
        ix = np.where((tk == t) & ok)[0]
        if len(ix):
            out[ix, :2] = Z[ix, :2][(np.arange(len(ix)) - int(lag)) % len(ix)]
    return out


def base_forecast(p: pd.DataFrame, scope: str, s: float | None = None, lag: int | None = None) -> pd.DataFrame:
    """Прогнозы ln ŷ шагов (прогрев 2016, шаги до LAST_YEAR). Столбцы: date, ticker, step, tp, y, lnf, n_train; `attrs['coef']` — β_d, β_w, β_m по шагам."""
    cfg = engine.cfg_full({"timing": "d0", "het": "fe"})
    X, ok = design(p)
    pr, tk = data.pairs(p, S.H), p["ticker"].to_numpy()
    A, anchor = (X, np.zeros(len(p))) if s is None else (transform(X), s * X[:, 2])
    if lag is not None:
        assert s is not None, "сдвиг отклонений определён только для ограниченной оценки"
        A = shift_offsets(A, tk, ok, lag)
    rows, coefs = [], []
    for y in [2016] + [y for y in wf.STEPS[scope] if y <= S.LAST_YEAR]:
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
        if not len(st.test):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10) - anchor[tr]
        mod = fit.fit(A[tr], yt, tk[tr], cfg["het"], None)
        te = st.test
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        c = next(iter(mod["t"].values()))[0]
        coefs.append({"step": y, "beta_d": float(c[0]), "beta_w": float(c[1]), "beta_m": float(c[2] if s is None else s - c[0] - c[1])})
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, A[te], tk[te]) + anchor[te], "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["coef"] = coefs
    return out


def series(p: pd.DataFrame, scope: str, s: float | None = None, lag: int | None = None) -> pd.DataFrame:
    return s_calc.frame(base_forecast(p, scope, s, lag))


def level_control(base: pd.DataFrame) -> pd.DataFrame:
    """CL: ряд B0 × одна общая c по закрытым парам (КЛ3, `t1c6.c6_calc.common_c`)."""
    c = c6_calc.common_c(base)
    return base.assign(f=base["f"].to_numpy(float) * c, c=c)


def lags(n_dates: int, k: int = S.N_DRAWS, seed: int = S.SEED) -> np.ndarray:
    """k различных лагов из [LAG_MARGIN; n − LAG_MARGIN] (seed объявлен в карточке)."""
    return np.random.default_rng(seed).choice(np.arange(S.LAG_MARGIN, n_dates - S.LAG_MARGIN + 1), size=k, replace=False)
