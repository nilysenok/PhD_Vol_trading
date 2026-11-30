"""T1 цикл 11: PIT — возмущение данных после года Y не меняет прогнозы до Y (все ряды цикла); мутанты (год Y в обучении, окно с днём d+1, квантиль из будущего, панель full при scope dev) ловятся. Синтетика."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import wf
from models_v2.gl3v.t1c11 import c11_est as E, c11_level as LV, c11_spec as S
from tests.gl3v_t1c11_helpers import equal_until, mutant, panel, perturbed, ratio_frame

NAMES = ("D0", "D1", "JL", "J1b", "P3", "Q1", "G3")


@pytest.mark.parametrize("name", NAMES)
def test_forecasts_do_not_see_future_and_control_is_sensitive(name):
    p = panel()
    a, b = E.series(p, name, "dev"), E.series(perturbed(p, 2019), name, "dev")
    assert equal_until(a, b, 2018) and not equal_until(a, b, 2020)


@pytest.mark.parametrize("name", ("D1", "P3", "G3"))
def test_mutant_training_with_test_year_is_caught(name, monkeypatch):
    real = wf.split
    monkeypatch.setattr(wf, "split", lambda pr, y, *a: real(pr, y, *a)._replace(train=pr.index[pr["date"].dt.year <= y].to_numpy()))
    p = panel()
    a, b = E.series(p, name, "dev"), E.series(perturbed(p, 2019), name, "dev")
    assert not equal_until(a, b, 2018)


def test_closed_rule_uses_pairs_closed_before_january_and_diss_uses_years_before_y_minus_1():
    from models_v2.gl3v.common import data
    pr = data.pairs(panel(), S.H)
    for y in (2018, 2019):
        c, d = wf.split(pr, y, 0, E.RULE["closed"], "Y", None, 0), wf.split(pr, y, 0, E.RULE["diss"], "Y", None, 0)
        assert pr.loc[c.train, "tp"].max() <= pd.Timestamp(y - 1, 12, 31) and pr.loc[c.train, "tp"].max() > pd.Timestamp(y - 1, 12, 1)  # включает год Y−1, но только закрытые
        assert pr.loc[d.train, "date"].dt.year.max() == y - 2


def _perturb_future(df: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    return df.assign(rv=np.where(df["tp"] > t0, df["rv"] * 5.0, df["rv"]))  # пары, закрытые после t0, изменены


def test_l1_multiplier_up_to_t0_does_not_see_pairs_closed_after_t0():
    rng = np.random.default_rng(3)
    df = ratio_frame(ratio=1.0).assign(rv=lambda d: np.exp(0.3 * rng.standard_normal(len(d))))
    t0 = df["date"].sort_values().unique()[250]
    a, b = LV.rqc(df), LV.rqc(_perturb_future(df, t0))
    m = (df["date"] <= t0).to_numpy()
    assert m.sum() > 0 and np.array_equal(a[m], b[m]) and not np.array_equal(a, b)


def test_l1_mutants_next_day_and_future_quantile_are_caught():
    rng = np.random.default_rng(3)
    df = ratio_frame(ratio=1.0).assign(rv=lambda d: np.exp(0.3 * rng.standard_normal(len(d))))
    t0 = df["date"].sort_values().unique()[250]
    m = (df["date"] <= t0).to_numpy()
    nxt = mutant(LV.rqc, "path[np.searchsorted(grid, d)]", "path[np.minimum(np.searchsorted(grid, d) + 1, len(grid) - 1)]")  # окно с днём d + 1
    fq = mutant(LV.rqc, "np.quantile(arrived(r, edge[k + 1]), q)", "np.quantile(r, q)")  # квантиль по всем парам, включая будущие
    for mut in (nxt, fq):
        assert not np.array_equal(mut(df)[m], mut(_perturb_future(df, t0))[m])
    assert not np.array_equal(LV.rqc(df)[m], nxt(df)[m])


def test_dev_scope_refuses_panel_with_dates_after_2021_and_mutant_without_guard_does_not():
    p = panel()
    late = pd.concat([p, p.assign(date=p["date"] + pd.Timedelta(days=1200))])
    with pytest.raises(ValueError):
        E.guard(late, "dev")
    E.guard(late, "full")
    free = mutant(E.guard, 'p["date"].max() > S.DEV_END', "False")
    free(late, "dev")  # мутант не отказывает — тест выше его бы поймал
    with pytest.raises(ValueError):
        E.series(late, "D0", "dev")


def test_group_terciles_use_training_pairs_only():
    p = panel()
    a, b = E.series(p, "G3", "dev"), E.series(perturbed(p, 2020), "G3", "dev")
    assert equal_until(a, b, 2019)  # группы шага 2019 не видят 2020
