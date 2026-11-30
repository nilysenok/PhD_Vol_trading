"""T3S4: состав обучения GF (n деревьев без ES, без бывшего блока ES, пары t⁺ ≤ 31.12.(A−1)), блок ES вне обучения (№ 99), PIT якоря (№ 228), группа признаков доходит до модели, расписание R2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s4 import fit

OWN = sorted((set(data.OWN_FEATURES) - {"rv"}) | {"rv_pit"})
SPEC = S2.spec_of(fit.STATE)[0]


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


def cfg(**kw) -> fit.Cfg:
    return fit.Cfg(**{**dict(n=60, train="fit", refit=2, cols="ALL", seeds=(42,)), **kw})


def corrupt(mat, after: str):
    pr, X, y, cols = mat
    y2 = np.where(pr["tp"].to_numpy() > np.datetime64(after), y + 3.0, y)
    return pr.assign(y=np.exp(y2)), X, y2, cols


def fcst(c, mat, years=(2021, 2022)):
    return fit.forecast(c, 42, years, mat)[0].sort_values(["date", "ticker"], ignore_index=True)["f"].to_numpy()


def test_groups_have_declared_sizes_nested_and_always_keep_rv():
    cols = OWN
    sizes = {g: len(fit.sel_idx(cols, g)) for g in fit.SIZE}
    assert sizes == {"ALL": 23, "F20": 20, "F19": 19, "F17": 17, "F15": 15, "F12": 12}
    chain = [set(fit.sel_idx(cols, g)) for g in ("ALL", "F20", "F19", "F17", "F15", "F12")]
    assert all(b < a for a, b in zip(chain, chain[1:])) and "rv_pit" in {cols[i] for i in chain[-1]}
    assert {cols[i] for i in chain[0] - chain[-1]} == {"rv_annualized", "bv_annualized", "jump_annualized", "bv", "volume", "close", "rskew", "rkurt", "rv_morning", "rv_midday", "rv_evening"}
    assert "rv_morning" not in {cols[i] for i in fit.sel_idx(cols, "F12")} and "rv_morning" in {cols[i] for i in fit.sel_idx(cols, "F15")}


def test_group_columns_reach_model_and_dropped_columns_do_not_matter():
    """Мутант «группа признаков не передана»: порча столбца вне группы не меняет прогноз, порча столбца группы — меняет."""
    mat = synth()
    c = cfg(cols="F12")
    base = fcst(c, mat, (2021,))
    for name, same in (("volume", True), ("rv_evening", True), ("rv_w", False)):
        pr, X, y, cols = synth()
        X = X.copy()
        j = cols.index(name)
        X[:, j] = np.roll(X[:, j], 1000)
        assert np.array_equal(base, fcst(c, (pr, X, y, cols), (2021,))) == same, name


def test_fixed_n_trees_exact_no_es_and_training_without_former_es_block():
    pr, X, y, _ = synth()
    m, n_fit, n = fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg())
    fit_idx, es_idx, _, _ = eng.make_split(pr, 2021, SPEC)
    assert n == 60 == m.booster_.num_trees() and n_fit == len(fit_idx) and not set(fit_idx) & set(es_idx)
    m_es, _, n_es = fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg(n=None, train="es"))
    assert n_es != 60  # у ES число деревьев — по блоку, не задано


@pytest.mark.parametrize("train", ["es", "fit"])
def test_es_block_inside_training_is_refused_mutation_99(monkeypatch, train):
    pr, X, y, _ = synth()
    orig = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda *a, **k: (np.union1d(orig(*a, **k)[0], orig(*a, **k)[1]),) + orig(*a, **k)[1:])
    with pytest.raises(AssertionError):
        fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg(n=None if train == "es" else 60, train=train))


def test_training_with_pairs_after_anchor_is_refused_mutation_228(monkeypatch):
    """Мутант «эмбарго по году даты, а не по t⁺»: в обучение вошли пары с t⁺ после 31.12.(A−1)."""
    pr, X, y, _ = synth()
    orig = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda *a, **k: (np.arange(len(pr)),) + orig(*a, **k)[1:])
    with pytest.raises(AssertionError):
        fit.fit_model(pr, X, y, 2021, SPEC, 42, cfg())


@pytest.mark.parametrize("kw", [{}, {"n": None, "train": "es"}, {"cols": "F12"}, {"n": 30}])
def test_forecasts_of_anchor_window_ignore_targets_after_anchor(kw):
    mat = synth()
    assert np.array_equal(fcst(cfg(**kw), mat), fcst(cfg(**kw), corrupt(mat, "2020-12-31")))


def test_power_corrupting_closed_pairs_changes_forecast():
    mat = synth()
    assert not np.array_equal(fcst(cfg(), mat, (2021,)), fcst(cfg(), corrupt(mat, "2017-12-31"), (2021,)))  # обучение A = 2021 — пары до 2018 включительно


def test_anchor_schedule_and_second_year_uses_old_model():
    from models_v2.gl3v.t3s3 import fit as f3
    assert [f3.model_year(y, 2) for y in range(2017, 2026)] == [2017, 2017, 2019, 2019, 2021, 2021, 2023, 2023, 2025]
    _, meta, _ = fit.forecast(cfg(), 42, (2021, 2022), synth())
    assert [m["model_year"] for m in meta] == [2021, 2021] and meta[0]["n_trees"] == meta[1]["n_trees"] == 60 and meta[0]["leaves"] == meta[1]["leaves"]


def test_n_jobs_is_two_and_overwrite_refused(tmp_path):
    assert fit.params(SPEC, 42, 2021, 60)["n_jobs"] == 2
    f = tmp_path / "a.parquet"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit):
        fit.compute(cfg(), [f], (2021,), {})


def test_real_series_dates_within_cut():
    """Реальные ряды листа: ни одной даты ≥ 2026-03-02; ряды dev (без `.full.`) — только 2017–2021."""
    import glob
    from models_v2.gl3v.common import data
    fs = sorted(glob.glob(str(data.ROOT / "data/regen/gl3v/T3/T3S4.*.parquet")))
    assert fs, "рядов листа нет"
    for p in fs:
        d = pd.read_parquet(p, columns=["date"])["date"]
        assert d.max() < pd.Timestamp("2026-03-02"), p
        if ".full." not in p:
            assert d.min() >= pd.Timestamp("2017-01-01") and d.max() <= pd.Timestamp("2021-12-31"), p
