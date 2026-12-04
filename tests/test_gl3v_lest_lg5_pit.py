"""Лестница LG5: PIT обучения (только пары с закрытой целью t⁺ ≤ 31.12.(A−1)) на синтетике; мутант «закрыто + 1» ловится; отказ при дате после 2025; регистрация до счёта."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_lg5 import regis, series, spec as LS
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3

A = 2019
ST = LS.Struct("T0", "G5", 20, 2, "LG5L.T0.K")


def _battle_count() -> int:
    return sum(r["id"].startswith("LG5L.") for r in reestr.read())


@pytest.fixture(autouse=True)
def _no_battle_registry_writes():
    n = _battle_count()
    yield
    assert _battle_count() == n, "тест записал в боевой реестр (№ 226 а)"


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    d = pd.bdate_range("2012-01-02", "2020-12-31")
    pr = pd.DataFrame({"date": np.tile(d, 2), "ticker": np.repeat(["A", "B"], len(d))})
    pr["tp"] = pr.groupby("ticker")["date"].shift(-5)
    pr = pr.dropna().reset_index(drop=True)
    X = rng.normal(size=(len(pr), 3))
    y = np.exp(0.5 * X[:, 0] + 0.1 * rng.normal(size=len(pr)))
    pr["y"] = y
    return pr, X, np.log(y)


def _spec():
    return S2.spec_of(f3.STATE)[0]


def _test_rows(pr):
    return pr.index[pr["date"].dt.year == A].to_numpy()


def test_train_rows_are_closed_and_poisoned_future_labels_change_nothing(panel):
    pr, X, y = panel
    m1, n1 = series.fit_model(pr, X, y, A, _spec(), 42, ST)
    fit, _, _, _ = eng.make_split(pr, A, _spec())
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(A - 1, 12, 31) and n1 == len(fit)
    yp = y.copy()
    yp[(pr["tp"] > pd.Timestamp(A - 1, 12, 31)).to_numpy()] = 50.0  # цели, не закрытые к якорю, — яд
    m2, _ = series.fit_model(pr, X, yp, A, _spec(), 42, ST)
    t = _test_rows(pr)
    assert np.array_equal(eng._pred(m1, X, t), eng._pred(m2, X, t))


def _leaky_split(pr):
    real = eng.make_split

    def split(p, Y, spec):
        fit, es, test, ref = real(p, Y, spec)
        leak = p.index[(p["tp"] >= pd.Timestamp(Y, 1, 1)) & (p["tp"] <= pd.Timestamp(Y, 1, 20))].to_numpy()
        return np.concatenate([fit, leak]), es, test, ref
    return split


def test_pair_closed_after_anchor_is_refused(panel, monkeypatch):
    pr, X, y = panel
    monkeypatch.setattr(eng, "make_split", _leaky_split(pr))
    with pytest.raises(AssertionError, match="после"):
        series.fit_model(pr, X, y, A, _spec(), 42, ST)


def test_mutant_closed_plus_one_lets_leak_through_and_changes_forecast(panel, monkeypatch):
    """Мутант «закрыто + 1» (граница на 40 дней дальше): предыдущий тест на нём падает, прогноз меняется от яда в «почти закрытых» целях."""
    pr, X, y = panel
    honest, n0 = series.fit_model(pr, X, y, A, _spec(), 42, ST)
    monkeypatch.setattr(eng, "make_split", _leaky_split(pr))
    monkeypatch.setattr(series, "CLOSE_SHIFT_DAYS", 40)
    yp = y.copy()
    yp[((pr["tp"] >= pd.Timestamp(A, 1, 1)) & (pr["tp"] <= pd.Timestamp(A, 1, 20))).to_numpy()] = 50.0
    leaked, n = series.fit_model(pr, X, yp, A, _spec(), 42, ST)  # не падает: мутация проглочена
    t = _test_rows(pr)
    assert n > n0
    assert not np.array_equal(eng._pred(honest, X, t), eng._pred(leaked, X, t))


def test_forecast_refuses_dates_after_2025(panel):
    pr, X, y = panel
    pr26 = pd.concat([pr, pr.iloc[[0]].assign(date=pd.Timestamp("2026-01-12"))], ignore_index=True)
    with pytest.raises(SystemExit):
        series.forecast(ST, 42, (2019,), (pr26, np.vstack([X, X[:1]]), np.append(y, 0.0), ["a", "b", "c"]))


def test_group_columns_nested_and_sizes_on_real_names():
    cols = list(S2.groups_from_card()["G12"]) + ["rv_morning", "rv_midday", "rv_evening"] + [f"ext{i}" for i in range(5)]
    cols = sorted(cols)
    g = {k: set(cols[i] for i in series.s2fit.columns(cols, S2.groups_from_card()[k])) for k in ("G5", "G8", "G12")}
    assert g["G5"] < g["G8"] < g["G12"] and [len(g[k]) for k in ("G5", "G8", "G12")] == [5, 8, 12] and "jump" in g["G5"]


def test_registration_before_series_known_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(LS, "inputs_sha", lambda: "0" * 64)
    p = tmp_path / "REESTR.csv"
    with pytest.raises(SystemExit):
        regis.require_registered(p)
    ids = regis.register_all(p)
    assert ids == list(LS.NEW_IDS) and len(ids) == 15
    with pytest.raises(reestr.RegistryError):
        regis.register_all(p)  # дубль пары (id, h)
    rows = reestr.read(p)
    assert len(rows) == 15 and {r["h"] for r in rows} == {"5"} and {r["scope"] for r in rows} == {"dev"}
    assert all(f"карточка {LS.card_sha()[:16]}" in r["note"] and r["code_sha"] == LS.code_sha() for r in rows)
    regis.record_results({i: 0.37 for i in ids}, p)
    assert sum(r["kind"] == "res" for r in reestr.read(p)) == 15


def test_compute_refuses_before_registration_and_before_any_training(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("обучение до регистрации")
    monkeypatch.setattr(series.eng, "matrix", boom)
    monkeypatch.setattr(series, "forecast", boom)
    with pytest.raises(SystemExit, match="не зарегистрировано"):
        series.compute_all(tmp_path / "empty.csv")


def test_existing_series_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(LS, "OUT", tmp_path)
    df = pd.DataFrame({"date": [pd.Timestamp("2019-01-03")], "ticker": ["A"], "rv": [1.0], "f": [1.0]})
    series.write_series(LS.BY_SID["A1"], 42, df, [], {})
    with pytest.raises(SystemExit):
        series.write_series(LS.BY_SID["A1"], 42, df, [], {})
