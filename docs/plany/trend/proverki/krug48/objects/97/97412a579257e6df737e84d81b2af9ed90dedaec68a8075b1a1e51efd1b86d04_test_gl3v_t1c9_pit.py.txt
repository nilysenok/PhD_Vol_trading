"""T1 цикл 9: PIT — модель h1 шага Y по парам года < Y − 1; PIT-среднее скачков по 252 строкам, кончающимся днём d; будущее не входит в рекурсию. Мутанты ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1c9 import c9_iter as I, c9_spec as S
from tests.gl3v_t1c9_helpers import equal_until, perturbed, synth


def test_forecasts_do_not_see_data_from_next_years_and_control_is_sensitive():
    p = synth()
    a, b = (I.base_forecast(x, "dev") for x in (p, perturbed(p, 2019)))
    assert equal_until(a, b, 2018)  # шаги до 2018 включительно (рекурсия до января 2019) не видят данных с 2019 года
    assert not equal_until(a, b, 2020)  # положительный контроль: возмущение действует на более поздние шаги


def test_mutant_training_with_test_year_is_caught(monkeypatch):
    real = wf.split

    def bad(pr, year, skip, mode, freq, window, sub):
        st = real(pr, year, skip, mode, freq, window, sub)
        return st._replace(train=pr.index[pr["date"].dt.year <= year].to_numpy())

    monkeypatch.setattr(wf, "split", bad)
    p = synth()
    a, b = (I.base_forecast(x, "dev") for x in (p, perturbed(p, 2019)))
    assert not equal_until(a, b, 2018)


def test_training_pairs_are_exactly_years_before_y_minus_1_and_mutant_with_y_minus_1_is_caught(monkeypatch):
    p = synth()
    X, ok = feat.build(p, I.CFG)
    pr1 = data.pairs(p, 1)
    n = lambda y: int(((pr1["date"].dt.year < y - 1).to_numpy() & ok[pr1.index.to_numpy()]).sum())  # noqa: E731
    got = {c["step"]: c["n_train"] for c in I.base_forecast(p, "dev").attrs["coef"]}
    assert got == {y: n(y) for y in wf.STEPS["dev"]}
    real = wf.split

    def bad(pr, year, skip, mode, freq, window, sub):  # мутант: в обучение попал год Y − 1
        return real(pr, year, skip, mode, freq, window, sub)._replace(train=pr.index[pr["date"].dt.year < year].to_numpy())

    monkeypatch.setattr(wf, "split", bad)
    assert {c["step"]: c["n_train"] for c in I.base_forecast(p, "dev").attrs["coef"]} != got


def test_jump_mean_is_mean_of_252_rows_ending_at_d_known_answer():
    p = synth(600)
    jm = I.jump_mean(p)
    A = p[p["ticker"] == "B"].reset_index(drop=True)
    ix = np.where(p["ticker"].to_numpy() == "B")[0]
    L = feat.lg(A[feat.JB].to_numpy())
    for i in (251, 300, 599):
        np.testing.assert_allclose(jm[ix[i]], L[i - 251:i + 1].mean(axis=0), rtol=1e-12)
    assert np.isnan(jm[ix[250]]).all() and np.isfinite(jm[ix[251]]).all()  # меньше 252 строк — NaN, строка не пригодна


def _pit_jump_ok(fn) -> bool:
    """Критерий PIT: изменение строки d + 1 не меняет блок на строке d."""
    p = synth(600)
    q = p.copy()
    row = np.where(p["ticker"].to_numpy() == "A")[0][400]
    q.loc[row + 1, list(feat.JB)] *= 50.0
    return bool(np.array_equal(fn(p)[row], fn(q)[row]))


def test_jump_mean_does_not_see_next_row_and_window_ending_d_plus_1_mutant_is_caught():
    assert _pit_jump_ok(I.jump_mean)

    def mutant(p, w=S.JUMP_W):  # окно кончается днём d + 1
        J = pd.DataFrame(feat.lg(p[feat.JB].to_numpy()))
        return J.groupby(p["ticker"].to_numpy(), sort=False).transform(lambda x: x.rolling(w).mean().shift(-1)).to_numpy(float)

    assert not _pit_jump_ok(mutant)


def test_mutant_jump_window_d_plus_1_changes_forecasts_under_future_perturbation(monkeypatch):
    p = synth()
    a, b = (I.base_forecast(x, "dev") for x in (p, perturbed(p, 2019)))
    assert equal_until(a, b, 2018)
    real = I.jump_mean
    monkeypatch.setattr(I, "jump_mean", lambda q, w=S.JUMP_W: pd.DataFrame(real(q, w)).groupby(q["ticker"].to_numpy(), sort=False).shift(-1).to_numpy(float))
    a2, b2 = (I.base_forecast(x, "dev") for x in (p, perturbed(p, 2019)))
    assert not equal_until(a2, b2, 2018)  # последняя строка 2018 года увидела 2019


def test_in_sample_check_trained_model_never_uses_future_rv_in_recursion():
    """Рекурсия опирается на буфер наблюдённых RV дней ≤ d: замена RV строк d+1…d+22 не меняет прогноз строки d."""
    p = synth()
    base = I.base_forecast(p, "dev").set_index(["date", "ticker"])["lnf"]
    cut = pd.Timestamp("2019-06-03")
    q = p.copy()
    q.loc[q["date"] > cut, "rv"] *= 7.0
    q = data._add_targets(q[["date", "ticker", "rv", *feat.JB]])
    alt = I.base_forecast(q, "dev").set_index(["date", "ticker"])["lnf"]
    # модели 2019 обучены на парах года < 2018: возмущение с июня 2019 их не меняет; прогнозы строк до cut включительно совпадают
    keys = [k for k in base.index if k[0] <= cut and k[0].year == 2019]
    assert len(keys) > 100 and np.array_equal(base.loc[keys].to_numpy(), alt.loc[keys].to_numpy())
    later = [k for k in base.index if k[0] > cut + pd.Timedelta(days=60) and k[0].year == 2019]
    assert not np.array_equal(base.loc[later].to_numpy(), alt.loc[later].to_numpy())
