"""T3S3: состав обучения G250 (все закрытые пары, включая бывший блок ES, без пар после якоря), блок ES вне обучения у `es` и `fit` (№ 99), ES не остаётся включённой, PIT якоря, расписание R2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit

OWN = sorted((set(data.OWN_FEATURES) - {"rv"}) | {"rv_pit"})


def synth(seed: int = 0):
    """Синтетическая панель 2013–2025: 3 бумаги, 100 строк в год на бумагу, t⁺ = дата + 5 суток; 23 собственных признака. Возвращает (pr, X, y, cols)."""
    rng = np.random.default_rng(seed)
    dates = np.concatenate([pd.date_range(f"{y}-01-02", f"{y}-12-20", periods=100).values for y in range(2013, 2026)])
    n = len(dates) * 3
    pr = pd.DataFrame({"date": np.tile(dates, 3).astype("datetime64[ns]"), "ticker": np.repeat(["A", "B", "C"], len(dates))})
    pr["tp"] = pr["date"] + pd.Timedelta(days=5)
    X = np.exp(rng.normal(-1, 0.5, size=(n, len(OWN))))
    y = 0.7 * np.log(X[:, 0]) + 0.3 * rng.normal(size=n)
    pr["y"] = np.exp(y)
    return pr, X, y, OWN


SPEC = S2.spec_of(fit.STATE)[0]


def cfg(**kw) -> fit.Cfg:
    return fit.Cfg(**{**dict(n=250, train="all", refit=2, seeds=(42,)), **kw})


def _mat_with_y(mat, y):
    pr, X, _, cols = mat
    return pr.assign(y=np.exp(y)), X, y, cols


def _corrupt(mat, after: str):
    pr, X, y, cols = mat
    return _mat_with_y(mat, np.where(pr["tp"].to_numpy() > np.datetime64(after), y + 3.0, y))


def test_g250_has_exactly_250_trees_and_all_closed_pairs_including_former_es_block():
    pr, X, y, _ = synth()
    A = 2021
    m, n_fit, n = fit.fit_model(pr, X, y, A, SPEC, 42, cfg())
    fit_idx, es_idx, _, ref = eng.make_split(pr, A, SPEC)
    assert n == 250 == m.booster_.num_trees() and n_fit == int((pr["tp"] <= pd.Timestamp(A - 1, 12, 31)).sum()) == len(ref)
    assert set(es_idx) <= set(ref) and n_fit > len(fit_idx)  # бывший блок ES в обучении G250 (мутант 2 карточки: не вошёл — число строк было бы len(fit))
    assert pr.loc[ref, "tp"].max() <= pd.Timestamp(A - 1, 12, 31)  # пар с t⁺ позже якоря нет


def test_mutant_es_left_on_gives_other_tree_count_and_other_training_size():
    """Мутант 1 карточки «ES остаётся включённой»: число деревьев ≠ 250 (останов по patience), обучение без бывшего блока."""
    pr, X, y, _ = synth()
    m_es, n_fit_es, n_es = fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg(n=None, train="es"))
    m_all, n_fit_all, n_all = fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg())
    assert n_es != 250 and n_all == 250 and n_fit_es < n_fit_all


def test_abl_trains_without_former_es_block_with_250_trees():
    pr, X, y, _ = synth()
    m, n_fit, n = fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg(train="fit"))
    fit_idx, es_idx, _, _ = eng.make_split(pr, 2021, SPEC)
    assert n == 250 and n_fit == len(fit_idx) and not set(fit_idx) & set(es_idx)


@pytest.mark.parametrize("train", ["es", "fit"])
def test_es_block_inside_training_is_refused_mutation_99(monkeypatch, train):
    """Мутация (№ 99): бывший блок ES вошёл в обучение (`fit = union(fit, es)`)."""
    pr, X, y, _ = synth()
    orig = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda *a, **k: (np.union1d(orig(*a, **k)[0], orig(*a, **k)[1]),) + orig(*a, **k)[1:])
    with pytest.raises(AssertionError):
        fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg(n=None if train == "es" else 250, train=train))


def test_g250_without_former_es_block_or_with_future_pairs_is_refused(monkeypatch):
    """Мутанты 2 карточки: бывший блок ES не вошёл в обучение G250; в обучение попали пары с t⁺ > 31.12.(A−1)."""
    pr, X, y, _ = synth()
    orig = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda *a, **k: orig(*a, **k)[:3] + (orig(*a, **k)[0],))
    with pytest.raises(AssertionError):
        fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg())
    monkeypatch.setattr(eng, "make_split", lambda *a, **k: orig(*a, **k)[:3] + (np.arange(len(pr)),))
    with pytest.raises(AssertionError):
        fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg())


@pytest.mark.parametrize("kw", [{"n": None, "train": "es"}, {}, {"train": "fit"}])
def test_forecasts_of_anchor_window_ignore_targets_after_anchor(kw):
    """Порча целей пар с t⁺ после 31.12.(A−1) не меняет прогнозы лет якорного окна (A = 2021; годы 2021, 2022)."""
    mat = synth()
    a = fit.forecast(cfg(**kw), 42, (2021, 2022), mat)[0].sort_values(["date", "ticker"], ignore_index=True)
    b = fit.forecast(cfg(**kw), 42, (2021, 2022), _corrupt(mat, "2020-12-31"))[0].sort_values(["date", "ticker"], ignore_index=True)
    assert np.array_equal(a["f"].to_numpy(), b["f"].to_numpy())


def test_power_corrupting_closed_pairs_changes_forecast():
    mat = synth()
    a = fit.forecast(cfg(), 42, (2021,), mat)[0]
    assert not np.array_equal(a["f"].to_numpy(), fit.forecast(cfg(), 42, (2021,), _corrupt(mat, "2018-12-31"))[0]["f"].to_numpy())


def test_anchor_schedule_and_second_year_uses_old_model():
    assert [fit.model_year(y, 2) for y in range(2017, 2026)] == [2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025]
    mat = synth()
    fc, meta, _ = fit.forecast(cfg(), 42, (2021, 2022), mat)
    assert [m["model_year"] for m in meta] == [2021, 2021] and meta[0]["n_trees"] == meta[1]["n_trees"] == 250 and meta[0]["leaves"] == meta[1]["leaves"]
