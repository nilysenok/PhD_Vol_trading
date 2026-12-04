"""Общие средства тестов st11 (круг 4, Т16): синтетика с известным ответом и независимый пересчёт (циклы numpy + МНК + xgboost напрямую, без кода пакета).

Цель ln RV_{t+h} = a + b_y·ln d0 + c·ln w0 + d·ln m0 + e·x, где d0 = rv_t, w0 / m0 / q0 — средние rv за 5 / 22 / 66 дней (по имеющимся при короткой истории),
x — регрессор варианта: q — ln q0, s — sn0 = rsv_neg_t / rv_t, r — ln RV индекса дня t (явные циклы по ряду своей бумаги). a и b_y меняются по году дня t, ln RV индекса
сдвигается по годам: среднее по обучающим строкам и по всем строкам различаются. Панель — «по дате, затем по бумаге» (бумаги вперемешку).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
OWN7 = ["rv_d", "rv_w", "rv_m", "jump", "rv", "volume", "rv_2w"]  # собственные имена панели; деревья видят их + добавку варианта
MKT = ["rv_IMOEX", "close_RGBI"]
COLS = OWN7 + MKT
TREE = {"q": OWN7 + ["w0", "m0", "q0"], "s": OWN7 + ["w0", "m0"], "r": OWN7 + ["w0", "m0"]}
COEF = {"AAA": (0.5, 0.6, 0.2, 0.1), "BBB": (-0.3, 0.2, 0.5, 0.3)}
E = {"q": 0.4, "s": 1.5, "r": 0.5}  # коэффициент регрессора варианта в цели
TICKERS = tuple(COEF)
STAGE = {"q": ("T16q_0", "T16q_5", "T12_16q"), "s": ("T16s_0", "T16s_5", "T12_16s"), "r": ("T16r_0", "T16r_5", "T12_16r")}


@pytest.fixture
def registered(eight):
    """Ступени круга 4 зарегистрированы на время теста; словари ступеней, число входов и формы (фикстура `eight`) возвращаются как были."""
    from models_v2.gl3v.xgbtik import otchet_vybor, st2_stages, st11_stages
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    st11_stages.register()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def jan(y: int) -> pd.Timestamp:
    return pd.Timestamp(y, 1, 1)


def _win(a, k):
    """Среднее по окну из k дней t−k+1…t (конечные значения; при короткой истории — по имеющимся), явным циклом."""
    out = []
    for i in range(len(a)):
        w = a[max(0, i - k + 1):i + 1]
        w = w[np.isfinite(w)]
        out.append(w.mean() if len(w) else np.nan)
    return np.array(out)


def comps11(rv, rsvn, mk) -> dict:
    """Компоненты дня t явными циклами по ряду ОДНОЙ бумаги в порядке дат."""
    rv, rsvn, mk = (np.asarray(x, float) for x in (rv, rsvn, mk))
    sn = np.array([rsvn[i] / rv[i] if np.isfinite(rv[i]) and rv[i] > 0 and np.isfinite(rsvn[i]) else 0.5 for i in range(len(rv))])
    return {"d0": rv.copy(), "w0": _win(rv, 5), "m0": _win(rv, 22), "q0": _win(rv, 66), "sn0": sn, "mk0": mk.copy()}


def spanel(var="q", tickers=TICKERS, start="2014-06-09", end="2020-12-31", seed=5, noise=0.05, drift=1.0, post=None, mk_nan=0.0) -> pd.DataFrame:
    """date, ticker, rv (RV дня t), rsv_neg, rv_IMOEX (>0, общий для бумаг, уровень растёт по годам), COLS, y{h}, tp{h}. mk_nan — доля пропусков rv_IMOEX (после цели)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n, z = len(dates), np.zeros(len(dates))
    mk = np.zeros(n)
    for i in range(1, n):
        mk[i] = 0.8 * mk[i - 1] + rng.normal(0, 0.3)
    mk = np.exp(mk + 0.4 * (dates.year.to_numpy() - 2014))
    parts = []
    for t in tickers:
        z = np.zeros(n)
        for i in range(1, n):
            z[i] = 0.7 * z[i - 1] + rng.normal(0, 0.5)
        rv = np.exp(z)
        s = pd.Series(rv)
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "rsv_neg": rv * rng.uniform(0.1, 0.9, n), "rv_d": s.shift(1),
                                   "rv_w": s.shift(1).rolling(5, min_periods=1).mean(), "rv_m": s.shift(1).rolling(22, min_periods=1).mean(),
                                   "jump": rv * rng.uniform(0.02, 0.6, n), "volume": np.exp(rng.normal(size=n)), "rv_2w": np.exp(rng.normal(size=n)),
                                   "rv_IMOEX": mk, "close_RGBI": rng.normal(size=n)}))
    df = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    tgt = np.zeros(len(df))
    for t in tickers:
        ix = df.index[df["ticker"] == t]
        c = comps11(df.loc[ix, "rv"], df.loc[ix, "rsv_neg"], df.loc[ix, "rv_IMOEX"])
        k = drift * (df.loc[ix, "date"].dt.year.to_numpy() - 2014)
        a, b, cc, d = COEF[t]
        with np.errstate(all="ignore"):
            x = {"q": np.log(c["q0"]), "s": c["sn0"], "r": np.log(c["mk0"])}[var]
            tgt[ix] = (a + 0.3 * k) + (b + 0.1 * k) * np.log(c["d0"]) + cc * np.log(c["w0"]) + d * np.log(c["m0"]) + E[var] * x
    tgt = tgt + (rng.normal(0, noise, len(df)) if noise else 0.0)
    by = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        tp = by["date"].shift(-h)
        df[f"tp{h}"], df[f"y{h}"] = tp, pd.Series(np.exp(tgt), index=df.index).where(tp.notna())
    if mk_nan:
        df.loc[rng.random(len(df)) < mk_nan, "rv_IMOEX"] = np.nan
    if post is not None:
        df = post(df)
    return df.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def dirty(d: pd.DataFrame) -> pd.DataFrame:
    """Грязные строки (`post` для spanel): rv = 0, пропуск и отрицательный rv, пропуск rsv_neg, нулевой и отрицательный rv_IMOEX."""
    d.loc[d.index[::7], "rv"] = 0.0
    d.loc[d.index[3::11], "rv"] = np.nan
    d.loc[d.index[2::17], "rv"] = -1.0
    d.loc[d.index[1::9], "rsv_neg"] = np.nan
    d.loc[d.index[4::13], "rv_IMOEX"] = 0.0
    d.loc[d.index[5::19], "rv_IMOEX"] = -2.0
    return d


def oracle(df, ticker, h, gran, cols, p, n, var) -> tuple:
    """Независимый расчёт модели с годом-границей `gran` (итог: Y; настройка: Y−1): (прогноз строк, строки, коэффициенты, mu, fb, опора строк).

    Компоненты — по ВСЕМУ ряду бумаги до отбора строк; обучение деревьев и МНК опоры — строки с t⁺ < 1.01.gran; МНК — по строкам с d0, w0, m0 > 0 (у q — и q0 > 0);
    у r пропуск ln mk0 заменён средним ln mk0 по обучающим строкам (mu).
    """
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for k, v in comps11(full["rv"], full["rsv_neg"], full["rv_IMOEX"]).items():
        full[k] = v
    d = full[full[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    tr = (d[f"tp{h}"] < jan(gran)).to_numpy()
    with np.errstate(all="ignore"):
        lmk = np.where(d["mk0"].to_numpy() > 0, np.log(d["mk0"].to_numpy()), np.nan)
        mu = float(np.nanmean(lmk[tr])) if var == "r" and np.isfinite(lmk[tr]).any() else 0.0  # mu — только у r
        ext = {"q": np.log(d["q0"]), "s": d["sn0"].to_numpy(), "r": np.where(np.isfinite(lmk), lmk, mu)}[var]
        X = np.column_stack([np.ones(len(d)), np.log(d["d0"]), np.log(d["w0"]), np.log(d["m0"]), ext])
    need = ["d0", "w0", "m0"] + (["q0"] if var == "q" else [])
    ok = np.isfinite(X).all(axis=1) & (d[need].to_numpy() > 0).all(axis=1)
    coef = np.linalg.lstsq(X[tr & ok], y[tr & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    base = np.where(ok, np.nan_to_num(X) @ coef, fb)
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))
    return pd.Series(pred, index=d["date"]), d, coef, mu, fb, base


def pick(series: pd.Series, dates) -> np.ndarray:
    return series.loc[pd.DatetimeIndex(dates)].to_numpy()
