"""В3-H1B: границы шага TR (№ 99, 100, 142, 228). Синтетика, без реальных данных; мутанты «год Y в обучении» и «пары по d ≤ D» обязаны ловиться."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1a import walk as w1a
from models_v2.gl3v.lgbm_h1b import tr
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c10 import fit as t3fit


def _pairs():
    d = pd.bdate_range("2014-01-01", "2021-12-30")
    return pd.DataFrame({"date": d[:-1], "tp": d[1:], "ticker": "A"}).reset_index(drop=True)


@pytest.mark.parametrize("Y", guard.YEARS)
def test_real_split_is_honest(Y):
    pr = _pairs()
    fit, es, test, ref = eng.make_split(pr, Y, w1a.spec())
    assert tr.split_problems(pr, fit, es, ref, test, Y) == []
    cut = pd.Timestamp(Y - 1, 12, 31)
    assert pr.loc[ref, "tp"].max() <= cut and len(ref) == int((pr["tp"] <= cut).sum())  # все закрытые пары, ни одной пары года Y
    assert pr.loc[es, "date"].dt.year.eq(Y - 1).all() and set(es) <= set(ref)


def test_mutant_year_y_in_final_training_caught():
    pr, Y = _pairs(), 2019
    fit, es, test, ref = eng.make_split(pr, Y, w1a.spec())
    bad = tr.split_problems(pr, fit, es, np.union1d(ref, test[:30]), test, Y)
    assert any("пара года Y" in b for b in bad) and any("тест в обучении" in b for b in bad)


def test_mutant_pairs_by_date_instead_of_t_plus_caught():
    pr, Y = _pairs(), 2019
    fit, es, test, ref = eng.make_split(pr, Y, w1a.spec())
    by_d = pr.index[pr["date"] <= pd.Timestamp(Y - 1, 12, 31)].to_numpy()  # последняя пара года Y−1 имеет t⁺ в году Y
    assert len(by_d) == len(ref) + 1
    assert any("t⁺ > 31.12" in b for b in tr.split_problems(pr, fit, es, by_d, test, Y))
    by_d_fit = pr.index[pr["date"] <= pd.Timestamp(Y - 2, 12, 31)].to_numpy()
    assert any("№ 142" in b for b in tr.split_problems(pr, by_d_fit, es, ref, test, Y))


def test_mutant_es_block_in_first_model_and_final_without_last_pairs_caught():
    pr, Y = _pairs(), 2019
    fit, es, test, ref = eng.make_split(pr, Y, w1a.spec())
    assert any("№ 99" in b for b in tr.split_problems(pr, np.union1d(fit, es), es, ref, test, Y))
    assert any("№ 100" in b for b in tr.split_problems(pr, fit, es, ref[:-252], test, Y))


def _inp(pr):
    return (pr, np.zeros((len(pr), 2)), np.zeros(len(pr)), np.zeros(len(pr)), np.ones(len(pr), bool), [])


def test_fit_steps_refuses_late_years_and_dishonest_split(monkeypatch):
    pr = _pairs()
    inp = _inp(pr)
    for bad in ((2022,), (2017, 2022), ()):
        with pytest.raises(guard.DevError):
            tr.fit_steps(inp, inp[1], 42, 1, years=bad)
    real = eng.make_split
    monkeypatch.setattr(eng, "make_split", lambda p, Y, s: (lambda f, e, t, r: (f, e, t, np.union1d(r, t)))(*real(p, Y, s)))
    with pytest.raises(guard.DevError):
        tr.fit_steps(inp, inp[1], 42, 1, years=(2019,))


def test_fit_steps_passes_matrix_and_refit_true_to_t3c10(monkeypatch):
    pr = _pairs().assign(y=0.01)
    inp = _inp(pr)
    calls = []

    def fake(p, X, y, Y, spec, seed, refit, h=1):
        calls.append((Y, X.shape, refit, spec["hp"]["n_jobs"], seed))
        te = p[p["date"].dt.year == Y][["date", "ticker"]].assign(rv=0.01, f=0.01)
        return {"test": te, "es": te.assign(f_es=0.01, step=Y), "meta": {"year": Y, "max_tp_ref": "2020-12-30"}}

    monkeypatch.setattr(tr.t3fit, "fit_step", fake)
    fc, es, meta = tr.fit_steps(inp, np.zeros((len(pr), 7)), 43, 2)
    assert [c[0] for c in calls] == list(guard.YEARS) and all(c[1][1] == 7 and c[2] is True and c[3] == 2 and c[4] == 43 for c in calls)
    assert "tp" in fc and fc["tp"].max() <= pd.Timestamp("2021-12-30") and len(meta) == 5


def _real_step(y_test_shift: float, mutant: bool, monkeypatch):
    """Настоящий `fit_step` на синтетике; цели года Y сдвинуты на y_test_shift. Мутант — финальная модель обучается и на паре года Y."""
    rg = np.random.default_rng(1)
    pr = _pairs().assign(y=1.0)
    X = rg.normal(size=(len(pr), 3))
    y = X[:, 0] * 0.5 + np.sin(X[:, 1]) * 0.3 + rg.normal(size=len(pr)) * 1.0
    Y = 2019
    y = y + np.where(pr["date"].dt.year == Y, y_test_shift, 0.0)
    sp = {**w1a.spec(), "hp": {"n_jobs": 1}}
    if mutant:
        real = eng.make_split
        monkeypatch.setattr(eng, "make_split", lambda p, YY, s: (lambda f, e, t, r: (f, e, t, np.union1d(r, t)))(*real(p, YY, s)))
    return t3fit.fit_step(pr, X, y, Y, sp, 42, True)


def test_real_fit_step_forecast_does_not_see_targets_of_year_y_and_mutant_does(monkeypatch):
    a, b = _real_step(0.0, False, monkeypatch)["test"]["f"], _real_step(3.0, False, monkeypatch)["test"]["f"]
    assert np.array_equal(a.to_numpy(), b.to_numpy())  # цели года Y не влияют на прогноз года Y
    with monkeypatch.context() as m, pytest.raises(AssertionError, match="год Y"):
        _real_step(0.0, True, m)  # мутант «год Y в обучении финальной модели» — отказ внутри шага
