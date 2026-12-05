"""Общие средства тестов st14 (круг 6, Т18): панель с известными выбросами объёма и независимый пересчёт (циклы numpy + МНК + xgboost напрямую, без кода пакета).

Опора g: МНК ln RV_{t+h} на 1, ln d0, ln w0, ln m0, sn0, v0 (по обучающим строкам модели); gp — то же, но d0, w0, m0 и цель оценки ограничены полом (1-й процентиль d0 обучающих
строк). Деревья — на исходной ln(RV + EPS) с base_margin = опора. Границы v0 — [min, max] v0 обучающих строк; v0 строк валидации и прогноза ограничен ими (`clip=True`).
Панель `spike_panel`: объём BBB — exp(0,3·N(0,1)) со спайками в валидационном (2017) и прогнозном (2018) годах якоря 2018: числа вне границ известны.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_st12_helpers as T12
import xgboost as xgb
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts

EPS, TICKERS, COLS, TREE = consts.EPS, T12.TICKERS, T12.COLS, T12.TREE
STAGE = {"g": ("T18g_0", "T18g_5", "T12_18g"), "gp": ("T18gp_0", "T18gp_5", "T12_18gp"), "g12": (None, "T18g12_5", "T12_18g12"), "gp12": (None, "T18gp12_5", "T12_18gp12")}
SPIKES = {"2017-03-15": 40.0, "2017-06-14": 0.001, "2018-03-14": 30.0, "2018-06-13": 1000.0, "2018-09-12": 1e-6}  # BBB: дата -> объём (v0 вне / внутри границ — см. test_spike_panel)
GAIN = {"rv_d": 1.0, "rv_w": 5.0, "rv_m": 0.5, "jump": 9.0, "rv": 7.0, "volume": 3.0, "rv_2w": 0.1}  # total_gain якоря Y−1 (у всех бумаг одинаков): лучшие три — jump, rv, rv_w


@pytest.fixture
def registered(eight):
    """Ступени круга 6 зарегистрированы на время теста; словари ступеней, число входов и формы (фикстура `eight`) возвращаются как были; K_SEL = 3 (в миниатюре 7 собственных)."""
    from models_v2.gl3v.xgbtik import otchet_vybor, st2_stages, st14_stages
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    k = st14_stages.K_SEL
    st14_stages.register()
    st14_stages.K_SEL = 3
    yield
    st14_stages.K_SEL = k
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def spike_panel(var="o", noise=0.05, spikes=SPIKES, post=None):
    """Панель st12-типа: объём всех строк — exp(0,3·N(0,1)); у BBB в датах `spikes` объём задан. Цель считается по ИСХОДНОМУ объёму (не важно: сверка — с пересчётом по тем же данным)."""
    def p(d):
        d["volume"] = np.exp(0.3 * np.random.default_rng(11).normal(size=len(d)))
        for day, v in spikes.items():
            d.loc[(d["ticker"] == "BBB") & (d["date"] == pd.Timestamp(day)), "volume"] = v
        return d if post is None else post(d)
    return T12.spanel(var, noise=noise, post=p)


def v0_of(df, ticker="BBB"):
    """(d: ряд бумаги по датам с компонентами) — независимый расчёт компонент явными циклами."""
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for k, v in T12.comps12(full["rv"], full["rsv_neg"], full["volume"]).items():
        full[k] = v
    return full


def oracle14(df, ticker, h, gran, cols, p, n, var, clip=True, bounds_rows="train"):
    """Независимый расчёт модели с годом-границей `gran` (итог: Y; настройка: Y−1): (прогноз строк, строки, коэффициенты, пол, fb, опора строк, (lo, hi)).

    МНК опоры и деревья — строки с t⁺ < 1.01.gran; границы v0 — min / max v0 ЭТИХ строк (`bounds_rows="all"` — по всем строкам бумаги: заведомо неверно); v0 всех строк
    ограничен границами при clip=True (на обучающих строках — тождественно). Пол у gp — 1-й процентиль d0 обучающих строк, цель оценки ограничена ln(пол + EPS) снизу.
    """
    d = v0_of(df, ticker)
    d = d[d[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    tr = (d[f"tp{h}"] < T12.jan(gran)).to_numpy()
    src = d["v0"].to_numpy() if bounds_rows == "all" else d["v0"].to_numpy()[tr]
    lo, hi = float(src.min()), float(src.max())
    v0 = np.clip(d["v0"].to_numpy(), lo, hi) if clip else d["v0"].to_numpy()
    x = d[["d0", "w0", "m0"]].to_numpy(float)
    floor = T12.floor_rule(d["d0"].to_numpy()[tr]) if var == "gp" else None
    if floor is not None:
        x = np.where(np.isfinite(x), np.maximum(x, floor), x)
    with np.errstate(all="ignore"):
        lx = np.log(np.where(x > 0, x, np.nan))
    sn = d["sn0"].to_numpy()
    X = np.column_stack([np.ones(len(d)), lx[:, 0], lx[:, 1], lx[:, 2], sn, v0])
    X_fit = np.column_stack([np.ones(len(d)), lx[:, 0], lx[:, 1], lx[:, 2], sn, d["v0"].to_numpy()])  # обучение — исходный v0
    ok = np.isfinite(X).all(axis=1)
    yt = y.copy()
    if floor is not None:
        yt = np.maximum(y, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)
    coef = np.linalg.lstsq(X_fit[tr & ok], yt[tr & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    base = np.where(ok, np.nan_to_num(X) @ coef, fb)
    base_tr = np.where(ok, np.nan_to_num(X_fit) @ coef, fb)
    base = np.where(tr, base_tr, base)  # обучающие строки — без границ (тождественно)
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))
    return pd.Series(pred, index=d["date"]), d, coef, floor, fb, base, (lo, hi)


def write_gains(cells, h, years, gain=None, tickers=None):
    """total_gain моделей T6_5a якорей `years` у всех бумаг `data.TICKERS` (файлы `gains/` рядом с `cells`)."""
    d = cells.parent / "gains"
    d.mkdir(parents=True, exist_ok=True)
    for y in years:
        for t in tickers or data.TICKERS:
            (d / f"{t}_h{h}_{y}.json").write_text(json.dumps({"ticker": t, "h": h, "year": y, "source": "T6_5a", "key": f"k{t}{h}{y}", "gain": gain or GAIN}))
