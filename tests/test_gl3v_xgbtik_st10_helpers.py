"""Общие средства тестов st10 (круг 3, Т15): синтетика с известным ответом и независимый пересчёт (циклы numpy + МНК + xgboost напрямую, без кода пакета).

Цель ln RV_{t+h} = a + b_y·ln d0 + c·ln w0 + d·ln m0 + e·j0 (+ шум), где d0 = rv_t, w0 / m0 — средние rv за 5 / 22 дня (по имеющимся при короткой истории), j0 = jump_t / rv_t
(считаются явными циклами по ряду своей бумаги); a и b_y меняются по году дня t: окно опоры, валидационный / прогнозный год и набор входов видны в прогнозе.
Панель — в порядке «по дате, затем по бумаге» (бумаги вперемешку): компоненты, посчитанные по смеси строк, расходятся с независимым пересчётом.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import xgboost as xgb
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
OWN7 = ["rv_d", "rv_w", "rv_m", "jump", "rv", "volume", "rv_2w"]  # собственные имена панели; деревья видят их + w0, m0
MKT = ["rv_IMOEX", "close_RGBI"]
COLS = OWN7 + MKT
TREE = OWN7 + ["w0", "m0"]
COEF = {"AAA": (0.5, 0.6, 0.2, 0.1, 3.0), "BBB": (-0.3, 0.2, 0.5, 0.3, 2.0)}
TICKERS = tuple(COEF)


@pytest.fixture
def registered(eight):
    """Ступени круга 3 зарегистрированы на время теста; словари ступеней, число входов и формы (фикстура `eight`) возвращаются как были — прочие тесты их не видят."""
    from models_v2.gl3v.xgbtik import otchet_vybor, st2_stages, st10_stages
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)  # register вносит имена и в ST2 (st5_stages.inject)
    snaps = [dict(d) for d in dicts]
    st10_stages.register()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def jan(y: int) -> pd.Timestamp:
    return pd.Timestamp(y, 1, 1)


def comps_ref(rv, jump) -> tuple:
    """Компоненты дня t явными циклами по ряду ОДНОЙ бумаги в порядке дат: (d0, w0, m0, j0)."""
    rv, jump, n = np.asarray(rv, float), np.asarray(jump, float), len(rv)
    w0 = np.array([np.nanmean(rv[max(0, i - 4):i + 1]) for i in range(n)])
    m0 = np.array([np.nanmean(rv[max(0, i - 21):i + 1]) for i in range(n)])
    j0 = np.array([jump[i] / rv[i] if np.isfinite(rv[i]) and rv[i] > 0 and np.isfinite(jump[i]) else 0.0 for i in range(n)])
    return rv.copy(), w0, m0, j0


def spanel(tickers=TICKERS, start="2014-06-09", end="2020-12-31", seed=5, noise=0.05, drift=1.0, post=None) -> pd.DataFrame:
    """date, ticker, rv (RV дня t), признаки COLS, y{h} = RV дня t+h (exp цели), tp{h}. Порядок строк — по дате, затем по бумаге. post — правка рядов ПОСЛЕ цели (грязные строки)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    parts = []
    for t in tickers:
        n = len(dates)
        z = np.zeros(n)
        for i in range(1, n):
            z[i] = 0.7 * z[i - 1] + rng.normal(0, 0.5)
        rv = np.exp(z)
        s = pd.Series(rv)
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "rv_d": s.shift(1), "rv_w": s.shift(1).rolling(5, min_periods=1).mean(),
                                   "rv_m": s.shift(1).rolling(22, min_periods=1).mean(), "jump": rv * rng.uniform(0.02, 0.6, n),
                                   "volume": np.exp(rng.normal(size=n)), "rv_2w": np.exp(rng.normal(size=n)), "rv_IMOEX": rng.normal(size=n),
                                   "close_RGBI": rng.normal(size=n)}))
    df = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    tgt = np.zeros(len(df))
    for t in tickers:
        ix = df.index[df["ticker"] == t]
        d0, w0, m0, j0 = comps_ref(df.loc[ix, "rv"], df.loc[ix, "jump"])
        k = drift * (df.loc[ix, "date"].dt.year.to_numpy() - 2014)
        a, b, c, d, e = COEF[t]
        with np.errstate(all="ignore"):
            tgt[ix] = (a + 0.3 * k) + (b + 0.1 * k) * np.log(d0) + c * np.log(w0) + d * np.log(m0) + e * j0
    tgt = tgt + (rng.normal(0, noise, len(df)) if noise else 0.0)
    by = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        tp = by["date"].shift(-h)
        df[f"tp{h}"], df[f"y{h}"] = tp, pd.Series(np.exp(tgt), index=df.index).where(tp.notna())
    if post is not None:
        df = post(df)
    return df.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def dirty(d: pd.DataFrame) -> pd.DataFrame:
    """Грязные строки (`post` для spanel): rv = 0, пропуск и отрицательный rv, пропуск jump."""
    d.loc[d.index[::7], "rv"] = 0.0
    d.loc[d.index[3::11], "rv"] = np.nan
    d.loc[d.index[2::17], "rv"] = -1.0
    d.loc[d.index[1::9], "jump"] = np.nan
    return d


def oracle(df, ticker, h, gran, cols, p, n, *, jump=False) -> tuple:
    """Независимый расчёт модели с годом-границей `gran` (итог: Y; настройка: Y−1): (прогноз строк, строки, коэффициенты, fb).

    Компоненты — по ВСЕМУ ряду бумаги до отбора строк; обучение деревьев и МНК опоры — строки с t⁺ < 1.01.gran; МНК — по строкам с d0, w0, m0 > 0.
    """
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    full["d0"], full["w0"], full["m0"], full["j0"] = comps_ref(full["rv"], full["jump"])
    d = full[full[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    tr = (d[f"tp{h}"] < jan(gran)).to_numpy()
    with np.errstate(all="ignore"):
        X = np.column_stack([np.ones(len(d)), np.log(d["d0"]), np.log(d["w0"]), np.log(d["m0"])] + ([d["j0"].to_numpy()] if jump else []))
    ok = np.isfinite(X).all(axis=1) & (d[["d0", "w0", "m0"]].to_numpy() > 0).all(axis=1)
    coef = np.linalg.lstsq(X[tr & ok], y[tr & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    base = np.where(ok, np.nan_to_num(X) @ coef, fb)
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))
    return pd.Series(pred, index=d["date"]), d, coef, fb, base


def pick(series: pd.Series, dates) -> np.ndarray:
    return series.loc[pd.DatetimeIndex(dates)].to_numpy()


def final(cm, stage, df, ticker="BBB", h=5, year=2018, cols=COLS, pt=0, n=4):
    return cm.final_cell(df, stage, ticker, h, year, cols, H.GRID, pt, n, 1, True)


def tune(cm, stage, df, ticker="BBB", h=5, year=2018, cols=COLS):
    return cm.tune_cell(df, stage, ticker, h, year, cols, H.GRID, 1, H.TEST_NS)
