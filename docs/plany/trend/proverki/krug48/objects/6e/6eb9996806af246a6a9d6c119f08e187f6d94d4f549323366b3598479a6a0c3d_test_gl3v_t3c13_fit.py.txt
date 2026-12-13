"""T3C13: признак h5 в движке h22 — соединение без сдвига (известный ответ), PIT ряда h5, шаг против независимого эталона, будущее не видно, контроль к2, эмбарго (№ 228), вложение. Синтетика; реальные ряды не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c12 import spec as S12
from models_v2.gl3v.t3c13 import fit as F, spec as S
from tests.gl3v_t3c12_helpers import COLS, caught, oracle, patch_params, spec22
from tests.gl3v_t3c13_helpers import mutant, world13

Y, SEED = 2019, 3


@pytest.fixture()
def w(monkeypatch):
    patch_params(monkeypatch)
    return world13()


def _expected_extra(pr, g5, extra):
    """Независимое соединение по словарю (date, ticker) → g5; gap5 = g5 − ln(RV^m + ε)."""
    d = {(a, b): v for a, b, v in zip(g5["date"], g5["ticker"], g5["g5"])}
    g = np.array([d.get((a, b), np.nan) for a, b in zip(pr["date"], pr["ticker"])])
    out = {"g5": g, "gap5": g - np.log(pr["rvm_raw"].to_numpy() + F.EPS)}
    return np.column_stack([out[c] for c in extra])


@pytest.mark.parametrize("extra", [("g5",), ("g5", "gap5")])
def test_attach_known_answer_no_shift_and_nan_before_series(w, extra):
    (pr, X, y, *_), g5 = w
    pr2, X2, cols2 = F.attach(pr, X, COLS, extra, g5)
    E = _expected_extra(pr, g5, extra)
    assert cols2 == COLS + list(extra) and X2.shape == (len(pr), len(COLS) + len(extra)) and np.array_equal(X2[:, :len(COLS)], X)
    assert np.array_equal(X2[:, len(COLS):], E, equal_nan=True) and np.isnan(X2[pr["date"] < "2016-01-01", len(COLS)]).all()
    assert (pr2.index == pr.index).all() and np.array_equal(pr2["date"].to_numpy(), pr["date"].to_numpy())


def test_mutation_h5_of_next_day_is_caught_by_known_answer(w):
    (pr, X, y, *_), g5 = w
    m = mutant("fit", ('m = pr[["date", "ticker"]].merge(g5, on=["date", "ticker"], how="left")',
                       'm = pr[["date", "ticker"]].merge(g5.assign(date=g5["date"] - pd.Timedelta(days=1)), on=["date", "ticker"], how="left")'), tag="d_plus_1")

    def chk(mod):
        assert np.array_equal(mod.attach(pr, X, COLS, ("g5",), g5)[1][:, -1], _expected_extra(pr, g5, ("g5",))[:, 0], equal_nan=True)

    assert not caught(chk, F) and caught(chk, m)


def test_attach_refuses_duplicate_keys_in_g5(w):
    (pr, X, y, *_), g5 = w
    dup = pd.concat([g5, g5.iloc[:1]], ignore_index=True)
    with pytest.raises(AssertionError):
        F.attach(pr, X, COLS, ("g5",), dup)


def _steps(model_year, year, n_fit):
    return [{"model_year": model_year, "year": year, "n_fit": n_fit}]


def test_h5_pit_function_known_answers_and_mutants():
    tp5 = pd.Series(pd.to_datetime(["2015-12-30", "2016-12-30", "2017-12-29", "2018-12-28"]))
    assert F.h5_pit(_steps(2019, 2019, 3), tp5) == []  # закрыто к 31.12.2017: 3 пары
    assert len(F.h5_pit(_steps(2019, 2019, 4), tp5)) == 1  # n_fit = 4 — пара, закрытая лишь к 2018 («закрыто + 1»)
    assert len(F.h5_pit(_steps(2020, 2019, 1), tp5)) == 1  # модель года 2020 применена в 2019

    def chk(mod):
        assert mod.h5_pit(_steps(2019, 2019, 4), tp5) and mod.h5_pit(_steps(2020, 2019, 1), tp5)

    m1 = mutant("fit", ("pd.Timestamp(m - 2, 12, 31)", "pd.Timestamp(m - 1, 12, 31)"), tag="closed_plus_1")
    m2 = mutant("fit", ("        if m > y:\n", "        if False:\n"), tag="model_after")
    assert not caught(chk, F) and caught(chk, m1) and caught(chk, m2)


def test_step_equals_independent_oracle_on_extended_matrix(w):
    mat, g5 = w
    cfg = S.Cfg(("g5", "gap5"), S.SEEDS)
    fc, meta, cols2 = F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g5=g5)
    pr, X, y = mat[0], mat[1], mat[2]
    X2 = np.column_stack([X, _expected_extra(pr, g5, cfg.extra)])
    o = oracle(pr, X2, y, Y, spec22(), SEED, 22, range(X2.shape[1]))
    assert np.array_equal(fc["f"].to_numpy(), o["f"]) and meta[0]["n_features"] == len(COLS) + 2 and cols2[-2:] == ["g5", "gap5"]


def test_nest_without_extra_equals_base_step_bitwise_and_extra_changes_forecast(w):
    mat, g5 = w
    base = F.f12.fit_step(mat[0], mat[1], mat[2], Y, spec22(), SEED, S12.Cfg(22, "all", S.SEEDS), COLS)["test"]["f"].to_numpy()
    nest = F.forecast(S.Cfg((), S.SEEDS), SEED, "dev", years=(Y,), mat=mat, g5=g5)[0]["f"].to_numpy()
    with_g5 = F.forecast(S.Cfg(("g5",), S.SEEDS), SEED, "dev", years=(Y,), mat=mat, g5=g5)[0]["f"].to_numpy()
    assert np.array_equal(base, nest) and not np.array_equal(base, with_g5)


def test_forecast_of_year_does_not_see_g5_after_year_and_is_sensitive_inside(w):
    mat, g5 = w
    cfg = S.Cfg(("g5",), S.SEEDS)
    f0 = F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g5=g5)[0]["f"].to_numpy()
    late = g5.assign(g5=np.where(g5["date"] >= f"{Y + 1}-01-01", g5["g5"] + 5.0, g5["g5"]))
    inside = g5.assign(g5=np.where(g5["date"].dt.year == Y, g5["g5"] + 5.0, g5["g5"]))
    gap_years = g5.assign(g5=np.where(g5["date"].dt.year == Y - 1, g5["g5"] + 5.0, g5["g5"]))  # год Y−1: ни в обучении (t⁺ ≤ 31.12.(Y−2)), ни в тесте
    assert np.array_equal(f0, F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g5=late)[0]["f"].to_numpy())
    assert np.array_equal(f0, F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g5=gap_years)[0]["f"].to_numpy())
    assert not np.array_equal(f0, F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g5=inside)[0]["f"].to_numpy())


def test_control_k2_permutes_only_extra_columns_within_ticker(w):
    (pr, X, y, *_), g5 = w
    pr2, X2, _ = F.attach(pr, X, COLS, ("g5",), g5, perm=SEED)
    _, X1, _ = F.attach(pr, X, COLS, ("g5",), g5)
    assert np.array_equal(X2[:, :len(COLS)], X) and not np.array_equal(X2[:, -1], X1[:, -1], equal_nan=True)
    for t in pr["ticker"].unique():
        ix = (pr["ticker"] == t).to_numpy()
        assert np.array_equal(np.sort(X2[ix, -1]), np.sort(X1[ix, -1]), equal_nan=True)  # значения те же внутри бумаги, привязка ко времени разрушена
    assert np.array_equal(pr2["g5"].to_numpy(), X2[:, -1], equal_nan=True)


def test_embargo_one_instead_of_h_is_refused(w, monkeypatch):
    """№ 228: обучение с t⁺ позже 31.12.(Y−2) (эмбарго 1 вместо h) — утверждение шага падает."""
    mat, g5 = w
    real = eng.make_split

    def wide(pr, y, spec):
        fit, es, test, ref = real(pr, y, spec)
        return pr.index[(pr["date"].dt.year <= y - 1)].to_numpy(), es, test, ref

    monkeypatch.setattr(eng, "make_split", wide)
    with pytest.raises(AssertionError):
        F.forecast(S.Cfg(("g5",), S.SEEDS), SEED, "dev", years=(Y,), mat=mat, g5=g5)


def test_es_block_in_training_is_refused(w, monkeypatch):
    """№ 99: блок остановки в обучении — утверждение шага падает (у h22 блок не используется, но пересечение запрещено)."""
    mat, g5 = w
    real = eng.make_split

    def leak(pr, y, spec):
        fit, es, test, ref = real(pr, y, spec)
        return fit, fit[:5], test, ref

    monkeypatch.setattr(eng, "make_split", leak)
    with pytest.raises(AssertionError):
        F.forecast(S.Cfg(("g5",), S.SEEDS), SEED, "dev", years=(Y,), mat=mat, g5=g5)
