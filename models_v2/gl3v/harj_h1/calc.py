"""HARJ-H1: расчёт рядов ступеней лестницы h = 1 (карточка, разд. 1–2). Цикл шагов — как `t1s5.calc` (`diss`, МНК sklearn / lstsq, якоря 2017, 2017 + k, …); существующие модули — только импорт.

Формы: lvl — RV, d, w, m, J в уровнях, F = ŷ; sqrt — корни тех же величин, F = ŷ²; ln — ln RV, ln окон, ln J (как у ряда проекта), F = exp(ŷ [+ σ̂²/2]).
Фильтр 1а/1б (карточка 1.2, объявлен до счёта): прогноз вне [min, max] цели обучающей выборки своего якоря в шкале формы заменяется средним этой цели; число замен — в выход.
Обучение якоря a — пары с датой ≤ 31.12.(a − 2) (`diss`); защита — цель обучающей пары (t⁺) строго раньше 1 января года a. σ̂² — по остаткам той же обучающей выборки (ddof = n − p).
Прогрев 2016 в ряд не входит (кадр проекта отбрасывает его же). Окно full — по дате прогноза 2017…2025; цель пар конца декабря 2025 лежит в январе 2026 (определение проекта, Ж-348 п. 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5

from . import spec as S

LN_EPS = 1e-10


class PitError(Exception):
    """Цель обучающей пары не закрыта к началу года якоря."""


class WindowError(Exception):
    """Данные вне окна: дата или цель позже границы."""


def x_form(p: pd.DataFrame, form: str) -> tuple:
    """(X, ok): регрессоры d, w, m, J в шкале формы и маска пригодных строк (полные окна d, w, m — как у всех рядов проекта)."""
    if form == "ln":
        return C3.x_of(p, ("d", "w", "m", "J0"))
    d, w, m = feat.rv_block(p, "d0")
    raw = np.column_stack([d, w, m])
    J = p["jump"].to_numpy(dtype=float)
    X = np.column_stack([raw, J])
    if form == "sqrt":
        X = np.sqrt(np.clip(X, 0.0, None))
    elif form != "lvl":
        raise ValueError(f"форма {form!r}")
    return X, np.isfinite(raw).all(axis=1)


def y_form(y: np.ndarray, form: str) -> np.ndarray:
    """Цель обучения в шкале формы."""
    y = np.asarray(y, dtype=float)
    return {"lvl": y, "sqrt": np.sqrt(y), "ln": np.log(y + LN_EPS)}[form]


def train_rows(pr: pd.DataFrame, cfg: dict, a: int) -> np.ndarray:
    """Строки обучения якоря a: пары с датой ≤ 31.12.(a − 2) (`diss`); окно — расширяющееся."""
    st = wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    return engine._train_idx(cfg, st, pr, None, a)[0]


def s2_rows(pr: pd.DataFrame, tr: np.ndarray, a: int) -> np.ndarray:
    """Строки, по остаткам которых считается σ̂² якоря: ровно обучающая выборка."""
    return tr


def fit_anchor(pr, X, ok, tk, cfg, a: int, form: str, svob: str) -> dict:
    """Модель якоря a: модель, число пар, σ̂² (ddof = n − p), границы и среднее цели обучения (для фильтра), коэффициенты пула."""
    tr = train_rows(pr, cfg, a)
    tr = tr[ok[tr]]
    if len(tr) and pd.to_datetime(pr.loc[tr, "tp"]).max() >= pd.Timestamp(a, 1, 1):
        raise PitError(f"якорь {a}: в обучении цель (t⁺) не раньше 1 января {a}")
    yt = y_form(pr.loc[tr, "y"].to_numpy(), form)
    mod = fit.fit(X[tr], yt, tk[tr], svob, None)
    sr = s2_rows(pr, tr, a)
    sr = sr[ok[sr]]
    ys = y_form(pr.loc[sr, "y"].to_numpy(), form)
    n_par = X.shape[1] + (len(np.unique(tk[sr])) if svob == "fe" else 1)
    s2 = C5.resid_var(ys - fit.predict(mod, X[sr], tk[sr]), n_par)
    return {"mod": mod, "n_train": len(tr), "s2": s2, "lo": float(yt.min()), "hi": float(yt.max()), "mean": float(yt.mean()),
            "coef": np.append(mod["pool"][0], mod["pool"][1]), "tr": tr}


def filter_levels(yhat: np.ndarray, lo: float, hi: float, mean: float) -> tuple:
    """Фильтр невменяемости 1а/1б: прогноз вне [lo, hi] (или не конечный) заменяется средним цели обучения якоря. Возвращает (прогноз, флаг замены)."""
    yhat = np.asarray(yhat, dtype=float)
    bad = ~np.isfinite(yhat) | (yhat < lo) | (yhat > hi)
    return np.where(bad, mean, yhat), bad


def to_f(yhat: np.ndarray, form: str, s2: float = 0.0, kal: str = "none") -> np.ndarray:
    """Прогноз RV из прогноза в шкале формы: lvl — ŷ; sqrt — ŷ²; ln — exp(ŷ [+ σ̂²/2 у kal = sig]) с полом 1e-10 (как кадр проекта)."""
    if form == "lvl":
        return yhat
    if form == "sqrt":
        return yhat ** 2
    return np.clip(np.exp(yhat + (s2 / 2 if kal == "sig" else 0.0)), LN_EPS, None)


def years_of(scope: str) -> list:
    return [y for y in wf.STEPS[scope] if y <= S.LAST_YEAR]


def forecast(p: pd.DataFrame, step: S.Step, scope: str) -> tuple:
    """Ряд ступени до калибровки КЛ1 (кадр date, ticker, rv, f, tp, repl, step) и сведения якорей {a: …}."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": step.svob})
    X, ok = x_form(p, step.form)
    pr, tk, cache, rows = data.pairs(p, S.H), p["ticker"].to_numpy(), {}, []
    for y in years_of(scope):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C5.anchor(y, step.k)
        if a not in cache:
            cache[a] = fit_anchor(pr, X, ok, tk, cfg, a, step.form, step.svob)
        m = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        yhat = fit.predict(m["mod"], X[te], tk[te])
        repl = np.zeros(len(te), bool)
        if step.form != "ln":
            yhat, repl = filter_levels(yhat, m["lo"], m["hi"], m["mean"])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "rv": pr.loc[te, "y"].to_numpy(),
                                  "f": to_f(yhat, step.form, m["s2"], step.kal), "tp": pr.loc[te, "tp"].to_numpy(), "repl": repl, "step": y}))
    out = pd.concat(rows, ignore_index=True)
    return out, {a: {k: v for k, v in m.items() if k not in ("mod", "tr")} for a, m in cache.items()}


def check_window(df: pd.DataFrame, scope: str) -> None:
    """Отказ, если дата прогноза позже границы окна (dev — 2021-12-31, full — 2025-12-31) или у dev цель позже 2021."""
    last = pd.Timestamp(f"{S.DEV_YEARS[-1] if scope == 'dev' else S.LAST_YEAR}-12-31")
    if len(df) and pd.to_datetime(df["date"]).max() > last:
        raise WindowError(f"{scope}: дата {pd.to_datetime(df['date']).max().date()} > {last.date()}")
    if scope == "dev" and len(df) and pd.to_datetime(df["tp"]).max() > last:
        raise WindowError(f"dev: цель {pd.to_datetime(df['tp']).max().date()} > {last.date()}")


def apply_kl1(df: pd.DataFrame) -> pd.DataFrame:
    """Слой КЛ1 (`kal.pit`, путь проекта `t1s3.calibrate`): F · c_d, c_d — по парам с t⁺ ≤ d; меньше 60 закрытых пар — c = 1."""
    return C3.calibrate(df[["date", "ticker", "rv", "f", "tp"]], S.H, "KL1")


def series_of(p: pd.DataFrame, step: S.Step, scope: str) -> tuple:
    """Итоговый кадр ступени (с КЛ1, если kal = KL1) и сведения. Только ступени, считаемые этим кодом (mine)."""
    if not step.mine and step.n not in ("1v", "2"):
        raise ValueError(f"{step.n}: готовый ряд не пересчитывается")
    fr, info = forecast(p, step, scope)
    if step.kal == "KL1":
        flag = fr[["repl", "step"]].reset_index(drop=True)
        fr = apply_kl1(fr).reset_index(drop=True).join(flag)
    check_window(fr, scope)
    return fr, info
