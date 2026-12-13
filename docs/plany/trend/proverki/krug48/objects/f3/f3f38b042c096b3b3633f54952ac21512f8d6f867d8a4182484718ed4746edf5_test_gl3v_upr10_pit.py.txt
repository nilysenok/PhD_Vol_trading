"""UPR10: PIT-границы обучения и отбора входов; мутации № 99 (блок ES в обучении), № 228 (эмбарго по дате вместо t⁺, «эмбарго 1» при h22), отбор по ошибке на dev, отбор по всей выборке,
№ 221 а (одно зерно вместо среднего потерь). Мутант — подмена на уровне функции модуля; честный путь проходит, мутант обязан упасть на утверждении или на сверке."""
from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import core, series as sser
from models_v2.gl3v.t3 import c2core
from models_v2.gl3v.upr10 import evalr as E, gbm, spec as S

END = lambda y: pd.Timestamp(f"{y}-12-31")


@pytest.fixture(scope="module")
def m22():
    spec = gbm.spec_of(22, "dev")
    return (spec,) + c2core.matrix2(22, spec["feat"], "ln", "dev")[:3]


@pytest.fixture(scope="module")
def m1():
    spec = gbm.spec_of(1, "dev")
    return (spec,) + c2core.matrix2(1, spec["feat"], "ln", "dev")[:3]


@pytest.mark.parametrize("Y", [2018, 2019, 2021])
@pytest.mark.parametrize("which", ["m1", "m22"])
def test_rows_es_block_disjoint_and_closed_by_t_plus(which, Y, request):
    spec, pr, X, y = request.getfixturevalue(which)
    fit, es, test = gbm.split_rows(pr, Y, spec)
    gbm.check_rows(pr, fit, es, Y)
    assert not np.intersect1d(fit, es).size and pr.loc[fit, "tp"].max() <= END(Y - 2) and pr.loc[es, "tp"].max() <= END(Y - 1) and pr.loc[test, "date"].dt.year.eq(Y).all()


def test_mutation_99_es_block_in_training_is_caught(m22, monkeypatch):
    spec, pr, X, y = m22
    orig = gbm.split_rows

    def bad(pr_, Y, sp):
        fit, es, test = orig(pr_, Y, sp)
        return np.union1d(fit, es), es, test  # блок ES входит в обучение

    monkeypatch.setattr(gbm, "split_rows", bad)
    with pytest.raises(AssertionError, match="блок ES"):
        gbm.fit_year(pr, X, y, 2019, spec, replace(S.BASE["LG22"], trees=5), 42)


def test_mutation_228_embargo_one_at_h22_is_caught(m22, monkeypatch):
    """Эмбарго 1 при h22: обучение — пары с датой до 31.12.(Y−2), хотя t⁺ уже после. Мутация действует (у h22 есть такие пары) и ловится утверждением."""
    spec, pr, X, y = m22
    Y = 2019
    orig = gbm.split_rows

    def bad(pr_, Yy, sp):
        fit, es, test = orig(pr_, Yy, sp)
        return pr_.index[pr_["date"].dt.year <= Yy - 2].to_numpy(), es, test

    f_bad = bad(pr, Y, spec)[0]
    assert pr.loc[f_bad, "tp"].max() > END(Y - 2), "мутация не действует: у h = 22 есть пары через границу года"
    monkeypatch.setattr(gbm, "split_rows", bad)
    with pytest.raises(AssertionError, match="№ 228"):
        gbm.fit_year(pr, X, y, Y, spec, replace(S.BASE["LG22"], trees=5), 42)


def test_mutation_228_es_block_closed_after_anchor_is_caught(m1, monkeypatch):
    spec, pr, X, y = m1
    orig = gbm.split_rows
    monkeypatch.setattr(gbm, "split_rows", lambda pr_, Y, sp: (lambda f, e, t: (f, np.union1d(e, t[:50]), t))(*orig(pr_, Y, sp)))
    with pytest.raises(AssertionError, match="№ 228"):
        gbm.fit_year(pr, X, y, 2019, spec, replace(S.BASE["LG1"], trees=5), 42)


# ---- отбор входов по важности ------------------------------------------------------------------------------------------------------------------------------------
def test_top_k_known_answer_and_tie_by_column_order():
    g = np.array([0.0, 5.0, 5.0, 1.0, 9.0])
    assert gbm.top_k(g, 3).tolist() == [1, 2, 4] and gbm.top_k(g, 1).tolist() == [4] and gbm.top_k(np.zeros(4), 2).tolist() == [0, 1]


def _fit(fx, c, Y, y_new=None):
    spec, pr, X, y = fx
    return gbm.fit_year(pr, X, y if y_new is None else y_new, Y, spec, c, 42)


@pytest.mark.parametrize("which, h, lim", [("m22", 22, 2), ("m1", 1, 1)])
def test_selection_ignores_targets_of_pairs_after_anchor(which, h, lim, request):
    """Цели пар, закрытых позже границы обучающих/ES строк, не влияют на выбор входов и прогноз (у h1 блок ES — Y−1 — часть процедуры, граница Y−1)."""
    fx = request.getfixturevalue(which)
    spec, pr, X, y = fx
    c, Y = replace(S.BASE[f"LG{h}"], topk=10, trees=20), 2019
    y2 = y.copy()
    y2[(pr["tp"] > END(Y - lim)).to_numpy()] += 7.0
    a, b = _fit(fx, c, Y), _fit(fx, c, Y, y2)
    assert a["meta"]["cols"] == b["meta"]["cols"] and len(a["meta"]["cols"]) == 10 and X.shape[1] == 234
    assert np.array_equal(a["test"]["f"].to_numpy(), b["test"]["f"].to_numpy())


def test_mutation_selection_on_whole_sample_is_caught(m22, monkeypatch):
    spec, pr, X, y = m22
    monkeypatch.setattr(gbm, "sel_rows", lambda pr_, fit, es, Y: pr_.index.to_numpy())  # важность по всей выборке, с будущим
    with pytest.raises(AssertionError, match="утечка"):
        _fit(m22, replace(S.BASE["LG22"], topk=10, trees=5), 2019)


def test_mutation_selection_by_dev_error_is_caught(m22, monkeypatch):
    """Отбор по ошибке на dev (годе теста): честный выбор не зависит от целей года теста, мутант — зависит; тест различает их."""
    spec, pr, X, y = m22
    c, Y = replace(S.BASE["LG22"], topk=10, trees=20), 2019
    test = pr.index[pr["date"].dt.year == Y].to_numpy()
    assert list(inspect.signature(gbm.importance).parameters) == ["m"]  # честная важность видит только модель якоря
    y2 = y.copy()
    y2[test] += 3.0 * (X[test, 0] > np.median(X[test, 0]))
    honest = (_fit(m22, c, Y)["meta"]["cols"], _fit(m22, c, Y, y2)["meta"]["cols"])
    assert honest[0] == honest[1]

    def by_dev_error(m):  # |корреляция входа с целью на годе теста| — выбор по ошибке на dev
        yy = y_cur[0]
        return np.array([abs(np.corrcoef(X[test, j], yy[test])[0, 1]) if X[test, j].std() > 0 else 0.0 for j in range(X.shape[1])])

    y_cur = [y]
    monkeypatch.setattr(gbm, "importance", by_dev_error)
    a = _fit(m22, c, Y)["meta"]["cols"]
    y_cur[0] = y2
    b = _fit(m22, c, Y, y2)["meta"]["cols"]
    assert a != b  # мутант зависит от целей года теста — различим


def test_selection_changes_inputs_and_records_columns(m22):
    r = _fit(m22, replace(S.BASE["LG22"], topk=10, trees=10), 2019)
    assert r["meta"]["n_inputs"] == 10 and r["meta"]["cols"] == sorted(r["meta"]["cols"]) and r["meta"]["trees"] <= 10


def test_axes_reduce_realised_measures_on_real_year(m1):
    base = _fit(m1, S.BASE["LG1"], 2020)["meta"]
    cap = _fit(m1, replace(S.BASE["LG1"], trees=100, leaves=8), 2020)["meta"]
    assert cap["trees"] <= 100 < base["trees"] and cap["num_leaves"] == 8 and cap["leaves"] < base["leaves"]


# ---- № 221 а: потери зёрен усредняются, а не берётся одно зерно ----------------------------------------------------------------------------------------------------
def test_pair_losses_average_seed_losses_and_one_seed_mutant_is_caught():
    h = 22
    frames = E.ref_frames("LG22", "base")
    base = E.ref_frames("LG22", "rec")
    L3 = core.pair_losses(frames, base, h, "dev")
    per = [core.pair_losses([f], base, h, "dev")["a"].to_numpy() for f in frames]
    assert np.allclose(L3["a"].to_numpy(), np.mean(per, axis=0), rtol=1e-12, atol=0)
    assert not np.allclose(L3["a"].to_numpy(), per[0], rtol=1e-9) and not np.allclose(per[0], per[1], rtol=1e-9)


def test_mutation_one_seed_is_caught_by_compare_and_compute(tmp_path):
    fr = E.ref_frames("LG22", "base")
    with pytest.raises(AssertionError, match="три зерна"):
        E.compare(fr[:1], fr, 22)  # одно зерно вместо трёх
    with pytest.raises(AssertionError, match="три зерна"):
        gbm.compute(replace(S.BASE["LG22"], seeds=(42,)), [tmp_path / "a.parquet"], "dev", {})
    assert not list(tmp_path.iterdir())
