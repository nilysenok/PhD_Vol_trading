"""T1 цикл 9 (h = 22): итерированный прогноз I1 — модель h1 спецификации FINAL, 22 рекурсивных шага по сессиям (карточка `T1/C9/C9_CARD.md`, правило I1).

Модель h1 шага Y — та же процедура, что у FINAL h1 (`t1.engine`: К1 + К5a, jump k0, режим diss, расширяющееся окно, МНК, цель ln(y + 1e-10)): пары h1 с годом даты < Y − 1.
С дня d: шаг 1 — регрессоры дня d (факт); шаг k ≥ 2 — ln RV_{d+k−1}, окна 5 и 22 из смеси наблюдённых RV (дни ≤ d) и R̂ = exp(ln ŷ) (без поправки Йенсена);
блок скачков дней > d — PIT-среднее своей бумаги по JUMP_W строкам, кончающимся днём d. Прогноз h22 — ln ŷ_{d+22}. Функции принимают панель (тесты — на синтетике).
`level` — точка подмены для тестов-мутантов (в бою всегда exp)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit

from . import c9_spec as S

CFG = engine.cfg_full(S.FINAL_CFG)
W_LAST = 22  # длина буфера наблюдённых уровней (окно месяца)


def level(lnf: np.ndarray, k: int) -> np.ndarray:
    """Уровень шага k, подставляемый в рекурсию: R̂ = exp(ln ŷ)."""
    return np.exp(lnf)


def jump_mean(p: pd.DataFrame, w: int = S.JUMP_W) -> np.ndarray:
    """PIT-среднее столбцов блока скачков (в ln, как в регрессорах) по w строкам бумаги, кончающимся днём d; NaN, если строк меньше w."""
    J = pd.DataFrame(feat.lg(p[feat.JB].to_numpy()))
    return J.groupby(p["ticker"].to_numpy(), sort=False).transform(lambda x: x.rolling(w).mean()).to_numpy(float)


def sessions_between(p: pd.DataFrame, idx: np.ndarray, tp) -> np.ndarray:
    """Число сессий своей бумаги от строки idx до даты цели tp (NaN — даты цели нет среди сессий бумаги)."""
    tk = p["ticker"].to_numpy()
    pos = pd.Series(np.arange(len(p)), index=pd.MultiIndex.from_arrays([tk, p["date"].to_numpy()]))
    q = pos.reindex(pd.MultiIndex.from_arrays([tk[idx], pd.to_datetime(np.asarray(tp)).to_numpy()])).to_numpy(float)
    return q - idx


def check_sessions(p: pd.DataFrame, idx: np.ndarray, tp, steps: int = S.STEPS) -> None:
    """Шаг рекурсии — сессия бумаги: цель каждой строки лежит ровно на `steps` сессий позже (не на календарных днях)."""
    n = sessions_between(p, idx, tp)
    if np.isnan(n).any() or (n != steps).any():
        raise ValueError(f"цель не на {steps} сессий позже: {sorted(set(n[n != steps].tolist()))[:5]}")


def recurse(mod: dict, tk: np.ndarray, X1: np.ndarray, buf: np.ndarray, jm: np.ndarray, steps: int = S.STEPS, lev=level) -> np.ndarray:
    """ln ŷ_{d+steps} для строк: X1 — регрессоры дня d (шаг 1), buf (n × 22) — наблюдённые RV дней d−21…d, jm — блок скачков дней > d."""
    lnf = fit.predict(mod, X1, tk)
    B = np.empty((len(tk), W_LAST + steps))
    B[:, :W_LAST] = buf
    for k in range(1, steps + 1):
        if k > 1:
            j = W_LAST - 2 + k  # последний известный уровень: наблюдённый d (k = 2) или R̂_{d+k−1}
            raw = np.column_stack([B[:, j], B[:, j - 4:j + 1].mean(axis=1), B[:, j - W_LAST + 1:j + 1].mean(axis=1)])
            lnf = fit.predict(mod, np.hstack([feat.lg(raw), jm]), tk)
        B[:, W_LAST - 1 + k] = lev(lnf, k)
    return lnf


def fit_h1(X: np.ndarray, ok: np.ndarray, pr1: pd.DataFrame, tk: np.ndarray, year: int) -> tuple:
    """Модель h1 шага `year`: пары h1 с годом даты < year − 1 (режим diss), строки с полными окнами."""
    st = wf.split(pr1, year, 0, CFG["rule"], CFG["freq"], None, 0)
    tr, _ = engine._train_idx(CFG, st, pr1, None, year)
    tr = tr[ok[tr]]
    return fit.fit(X[tr], np.log(pr1.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], CFG["het"], None), tr


def base_forecast(p: pd.DataFrame, scope: str, steps: int = S.STEPS, lev=level) -> pd.DataFrame:
    """Прогнозы ln ŷ_{d+steps} шагов 2017…LAST_YEAR (в бою steps = 22 = горизонт цели; steps = 1 — сверка шага 1 с FINAL h1). Столбцы: date, ticker, step, tp, y,
    lnf, n_train; `attrs['coef']` — наклоны h1 первой бумаги по шагам."""
    X, ok = feat.build(p, CFG)
    pr1, pr = data.pairs(p, 1), data.pairs(p, S.H)
    tk, jm, rv = p["ticker"].to_numpy(), jump_mean(p), feat.rv_pos(p)[0].to_numpy(float)
    rows, coefs = [], []
    for y in [y for y in wf.STEPS[scope] if y <= S.LAST_YEAR]:
        te = wf.split(pr, y, 0, CFG["rule"], CFG["freq"], None, 0).test
        if not len(te):
            continue
        mod, tr = fit_h1(X, ok, pr1, tk, y)
        buf = rv[te[:, None] + np.arange(1 - W_LAST, 1)]
        assert ok[te].all() and np.isfinite(jm[te]).all() and np.isfinite(buf).all(), "в тесте есть строки с неполными окнами"
        check_sessions(p, te, pr.loc[te, "tp"].to_numpy(), S.H)
        c = next(iter(mod["t"].values()))[0]
        coefs.append({"step": y, "n_train": len(tr)} | {f"b{i}": float(v) for i, v in enumerate(c)} | {"sum_dwm": float(c[:3].sum())})
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": recurse(mod, tk[te], X[te], buf, jm[te], steps, lev), "n_train": len(tr)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["coef"] = coefs
    return out
