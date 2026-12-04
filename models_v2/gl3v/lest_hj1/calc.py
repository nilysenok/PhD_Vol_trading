"""LEST HJ1: расчёт рядов ступеней HAR-J h = 1. Цикл шагов — как `upr11.harj` / `t1s7.calc` (`diss`, расширяющееся окно, МНК, ln(y + 1e-10), якоря раз в 2 года, K1 = σ̂²/2 внутри модели, общий свободный член,
маска полных окон d, w, m — как у базы); меняется только блок RV. Существующие модули — только импорт. Обучение шага a — пары с датой ≤ 31.12.(a − 2); защита: цель обучающей пары (t⁺) строго раньше 1 января года a.

Окно full кончается 31.12.2025: панель читается с фильтром по дате (строки ≥ 2026 не материализуются), цель после отсечки отброшена; дата или цель позже 2025 — отказ (`WindowError`).
"""
from __future__ import annotations

import functools
import operator
from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s3 import s3_calc as C3
from models_v2.gl3v.t1s5 import calc as C5
from models_v2.gl3v.t1s7 import calc as C7
from models_v2.gl3v.upr11 import harj as H11

from . import spec as S

K = 2  # шаг переобучения, лет (как у базы K1E1)
_PANELS: dict = {}


class WindowError(Exception):
    """Данные или цель вне окна расчёта (full — до 31.12.2025, dev — до 31.12.2021)."""


class PitError(Exception):
    """Цель обучающей пары не закрыта к началу года якоря."""


def cut_of(scope: str) -> pd.Timestamp:
    return pd.Timestamp(S.DEV_END) if scope == "dev" else pd.Timestamp(f"{S.LAST_YEAR}-12-31")


def check_window(df: pd.DataFrame, scope: str, cols: tuple = ("date", "tp")) -> None:
    """Отказ, если дата (или цель t⁺) позже границы окна."""
    cut = cut_of(scope)
    for c in cols:
        if c in df.columns and len(df) and pd.to_datetime(df[c]).max() > cut:
            raise WindowError(f"{scope}: {c} {pd.to_datetime(df[c]).max().date()} > {cut.date()}")


def load_panel(scope: str) -> pd.DataFrame:
    """Панель шкалы О (`data.load`, режим `diss`, медианы по ≤ 2017) с отсечкой по `cut_of`; фильтр по дате — на чтении файла."""
    if scope not in ("dev", "full"):
        raise ValueError(f"scope {scope!r}")
    if scope not in _PANELS:
        cut, orig = cut_of(scope), pd.read_parquet

        def rp(path, *a, **kw):
            if str(path) == str(data.FEATURES_DISS):
                kw["filters"] = [("date", "<=", cut)]
            return orig(path, *a, **kw)
        with mock.patch.dict(data.CUT, {scope: cut}), mock.patch.object(pd, "read_parquet", rp):
            p = data.load(scope, "diss", fill="median")
        check_window(p, scope, ("date", "tp1", "tp5", "tp22"))
        _PANELS[scope] = p
    return _PANELS[scope]


def x_of(p: pd.DataFrame, st: S.Step) -> tuple:
    """(X, ok): блоки наклонов ступени (сумма ln окон группы или ln EWMA) + ln J_t последним; ok — полные окна d, w, m."""
    X, ok = C3.x_of(p, ("d", "w", "m", "J0"))
    comp = {"d": X[:, 0], "w": X[:, 1], "m": X[:, 2]}
    if any("e" in g for g in st.groups):
        e = C7.ewma_rv(p, st.lam)
        assert np.isfinite(e[ok]).all(), "EWMA не определён на строке обучения/теста"
        comp["e"] = feat.lg(e)
    cols = [functools.reduce(operator.add, [comp[c] for c in g]) for g in st.groups]
    return np.column_stack(cols + [X[:, 3]]), ok


def train_rows(pr: pd.DataFrame, cfg: dict, a: int) -> tuple:
    """Обучающие строки якоря a — пары с датой ≤ 31.12.(a − 2) (`diss`)."""
    return H11.train_rows(pr, cfg, a)


def _model(pr, X, ok, tk, cfg, a: int):
    tr, _ = train_rows(pr, cfg, a)
    tr = tr[ok[tr]]
    if len(tr) and pd.to_datetime(pr.loc[tr, "tp"]).max() >= pd.Timestamp(a, 1, 1):
        raise PitError(f"якорь {a}: в обучении цель (t⁺) не раньше 1 января {a}")
    yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    mod = fit.fit(X[tr], yt, tk[tr], "pool", None)
    s2 = C5.resid_var(yt - fit.predict(mod, X[tr], tk[tr]), X.shape[1] + 1)
    return mod, tk, len(tr), s2


def forecast(p: pd.DataFrame, st: S.Step, scope: str) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов (с прогревом 2016). Столбцы: date, ticker, step, tp, y, lnf, n_train, s2."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"})
    X, ok = x_of(p, st)
    pr, tk, cache, rows = data.pairs(p, S.H), p["ticker"].to_numpy(), {}, []
    for y in [2016] + list(wf.STEPS[scope]):
        te = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test
        if not len(te):
            continue
        a = C5.anchor(y, K)
        if a not in cache:
            cache[a] = _model(pr, X, ok, tk, cfg, a)
        mod, lab, n_tr, s2 = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        lnf = fit.predict(mod, X[te], lab[te])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "lnf": lnf + s2 / 2, "n_train": n_tr, "s2": s2}))
    return pd.concat(rows, ignore_index=True)


def series_of(st: S.Step, scope: str, p: pd.DataFrame | None = None) -> pd.DataFrame:
    """Кадр (date, ticker, rv, f, tp) за 2017…2025 (full) или 2017…2021 (dev); прогрев 2016 отброшен."""
    fr = forecast(load_panel(scope) if p is None else p, st, scope)
    out = C3.frame(fr[fr["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True))
    check_window(out, scope)
    return out
