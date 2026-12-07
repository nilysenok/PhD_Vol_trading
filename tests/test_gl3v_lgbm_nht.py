"""В25-T19: границы обучения / валидации / калибровки теста 2019 (синтетика с известным ответом, подложенные ошибки). Сеть и реальные данные не читаются."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_nht import chain, fit, guard, h5run, spec

SP = {"boost": "gbdt", "hp": {}, "hp_by_year": {}, "metric": "l2", "ntrees": None}
PT = spec.Point("T", 4, 0.1, 5)


def world(seed: int = 0, rv19_scale: float = 1.0):
    """Панель 17 бумаг 2017-01-02…2019-12-30 (h = 5): (пары pr, матрица X, ln y, панель rv, якоря m252). Строки без цели отброшены, как в `eng.matrix`."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", "2020-01-31")
    parts = []
    for t in TICKERS:
        lv = np.zeros(len(days))
        for i in range(1, len(days)):
            lv[i] = 0.9 * lv[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(lv - 8.0)
        d = pd.DataFrame({"date": days, "ticker": t, "rv": rv})
        d.loc[d["date"] >= "2019-01-01", "rv"] *= rv19_scale
        d["tp"], d["y"] = d["date"].shift(-5), d["rv"].shift(-5)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True)
    P = P[P["date"] <= "2019-12-30"].reset_index(drop=True)
    pr = P.dropna(subset=["tp"]).reset_index(drop=True)
    X = np.column_stack([np.log(pr["rv"]), rng.standard_normal(len(pr))])
    return pr, X, np.log(pr["y"].to_numpy() + 1e-12), P[["date", "ticker", "rv"]], chain.anchors_of(P[["date", "ticker", "rv"]])


@pytest.fixture(scope="module")
def W():
    return world()


# ---- обучение: ни одна пара с t⁺ позже 31.12.2017 -------------------------------------------------------------------------------------------------------------
def test_train_pairs_end_2017(W):
    pr, X, y, _, _ = W
    idx = fit.train_idx(pr, spec.TRAIN_END)
    assert pr.loc[idx, "tp"].max() <= pd.Timestamp("2017-12-31") and len(idx) > 1000
    assert (pr.loc[pr["tp"] > "2017-12-31"].index.isin(idx)).sum() == 0
    fit.fit_point(pr, X, y, SP, PT, 42)  # граница 2017 проходит


def test_mutant_train_end_2018_is_caught(W, monkeypatch):
    pr, X, y, _, _ = W
    monkeypatch.setattr(spec, "TRAIN_END", pd.Timestamp("2018-12-31"))
    with pytest.raises(guard.GuardError):
        fit.fit_point(pr, X, y, SP, PT, 42)


def test_train_guard_refuses_empty_and_late_pair(W):
    pr = W[0]
    with pytest.raises(guard.GuardError):
        guard.check_train(pr, np.array([], dtype=int))
    late = pr.index[pr["tp"] > "2017-12-31"][:5]
    with pytest.raises(guard.GuardError):
        guard.check_train(pr, late)


# ---- пул калибровки и валидация видят только 2018 год ---------------------------------------------------------------------------------------------------------
def pred_of(W, p=PT, years=(2018,)):
    pr, X, y, _, _ = W
    m = fit.fit_point(pr, X, y, SP, p, 42)
    return fit.predict(m, X, pr, pd.to_datetime(pr["date"]).dt.year.isin(years).to_numpy())


def test_pool_is_2018_only_and_closed(W):
    allp = pred_of(W, years=(2017, 2018, 2019))
    pool = chain.pool_of(allp)
    d, tp = pd.to_datetime(pool["date"]), pd.to_datetime(pool["tp"])
    assert d.min() >= pd.Timestamp("2018-01-01") and d.max() <= pd.Timestamp("2018-12-31") and tp.max() <= pd.Timestamp("2018-12-31")
    assert len(pool) < (pd.to_datetime(allp["date"]).dt.year == 2018).sum()  # строки конца 2018 года с t⁺ в 2019 отброшены


def test_mutant_pool_with_2017_or_2019_is_caught(W):
    allp = pred_of(W, years=(2017, 2018, 2019))
    for bad in (allp[pd.to_datetime(allp["date"]).dt.year != 2019], allp[pd.to_datetime(allp["date"]).dt.year != 2017]):
        with pytest.raises(guard.GuardError):
            guard.check_val(bad.reset_index(drop=True), "пул")


def test_calib_factor_known_answer():
    """e = ln(y/f) = ±a поровну → дисперсия n·a²/(n−1), множитель КЛ1 = exp(var/2) (замороженный на 31.12.2018)."""
    n, a = 400, 0.3
    d = pd.bdate_range("2018-01-01", periods=n // 2)
    pool = pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(s * a), "f": 1.0, "tp": d}) for t, s in (("A", 1), ("B", -1))], ignore_index=True)
    c = chain.calib.frozen_factor(pool)
    assert abs(c - np.exp(n * a * a / (n - 1) / 2)) < 1e-12


def test_calib_and_weight_do_not_see_test_rows(W):
    """Множитель КЛ1 и вес среза на строках 2019 не зависят от RV теста 2019 (даже если его утроить)."""
    pr, X, y, panel, A = W
    pool, test = chain.pool_of(pred_of(W)), pred_of(W, years=(2019,))
    a = chain.test_frame(pool, test, A)
    b = chain.test_frame(pool, test.assign(rv=test["rv"] * 3.0), A)
    assert a["c"].nunique() == 1 and (a["c"].to_numpy() == b["c"].to_numpy()).all() and (a["w"].to_numpy() == b["w"].to_numpy()).all()
    assert len(a) == len(test)


def test_mutant_calibration_on_test_rows_is_visible(W):
    """Подложенная ошибка: пул, в который попали строки теста, ломает охрану (даты позже 2018)."""
    pool, test = chain.pool_of(pred_of(W)), pred_of(W, years=(2019,))
    with pytest.raises(guard.GuardError):
        chain.test_frame(pd.concat([pool, test], ignore_index=True)[chain.COLS], test, W[4])


# ---- выбор точки только по валидации; открытия теста ----------------------------------------------------------------------------------------------------------
def scores(best: str) -> dict:
    return {p.name: (0.30 if p.name == best else 0.40 + 0.001 * i) for i, p in enumerate(spec.grid())}


def test_select_uses_only_validation_scores():
    assert len(spec.grid()) == 27 and spec.base_point().key == spec.BASE_KEY
    val, test = scores("P05"), scores("P20")
    assert spec.select(val).name == "P05"
    assert spec.select(test).name != spec.select(val).name  # выбор по тесту дал бы другую точку: мутант «выбор по тесту» отличим
    with pytest.raises(ValueError):
        spec.select({"P01": 0.3})


def test_select_tie_prefers_simpler():
    s = {p.name: 0.4 for p in spec.grid()}
    assert spec.select(s).key == (4, spec.LR[0], 100)
    s2 = dict(s, P27=0.4 - 1e-3, P01=0.4 - 1e-3 + 2e-7)
    assert spec.select(s2).name == "P01"


def test_val_stage_does_not_depend_on_2019_rows():
    """Оценки валидации не меняются, если RV 2019 года утроить (строки 2019 года в выборе не участвуют)."""
    a, b = world(rv19_scale=1.0), world(rv19_scale=3.0)
    pa, pb = h5run.val_stage((SP, *a[:3], a[4]), [PT]), h5run.val_stage((SP, *b[:3], b[4]), [PT])
    assert pa.equals(pb) and np.isfinite(pa["val_G"]).all()


def test_val_forecasts_have_only_2018_rows(W):
    pr, X, y, _, A = W
    v = h5run.val_forecasts(pr, X, y, SP, PT, 42)
    assert pd.to_datetime(v["date"]).dt.year.unique().tolist() == [2018]


def test_opening_is_logged_once_per_call(W, monkeypatch, tmp_path):
    monkeypatch.setattr(h5run, "DATA", tmp_path)
    monkeypatch.setattr(h5run, "SEEDS", (42,))
    pr, X, y, _, A = W
    (g, f1, f0), frames, cs = h5run.open_test((SP, pr, X, y, A), PT, "тест", tmp_path / "OPENINGS.jsonl")
    lines = (tmp_path / "OPENINGS.jsonl").read_text().splitlines()
    assert len(lines) == 1 and abs(json.loads(lines[0])["m17_test"] - g) < 1e-9 and np.isfinite([g, f1, f0]).all()
    assert pd.to_datetime(frames[0]["date"]).dt.year.unique().tolist() == [2019] and len(frames[0]) == (pd.to_datetime(pr["date"]).dt.year == 2019).sum()


def test_known_answer_m17_of_perfect_forecast(W):
    """F = RV → QLIKE шкалы О равен нулю у всех бумаг, М17 = 0."""
    pr = W[0]
    t = pr[pd.to_datetime(pr["date"]).dt.year == 2019]
    f = t[["date", "ticker", "tp"]].assign(rv=t["y"].to_numpy(), f=t["y"].to_numpy(), F=t["y"].to_numpy(), G=t["y"].to_numpy())
    assert abs(chain.m17([f], "G")) < 1e-12
