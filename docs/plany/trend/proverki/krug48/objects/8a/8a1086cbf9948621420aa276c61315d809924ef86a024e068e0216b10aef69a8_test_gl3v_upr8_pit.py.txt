"""UPR8: PIT-границы обучения и отбора входов; мутации № 99 (блок ES в обучении), № 228 (обучение по году даты вместо t⁺), отбор по важности на всей выборке (утечка), № 221 а (одно зерно вместо среднего потерь).
Каждый мутант — подмена на уровне функции/ctx в тесте; честный путь проходит, мутант обязан упасть на утверждении или на сверке."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import core, series as sser
from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.upr8 import evalr as E, gbm, spec as S

END = lambda y: np.datetime64(f"{y}-12-31")


@pytest.fixture(scope="module")
def ctx22():
    return xc.make_ctx(22)


@pytest.fixture(scope="module")
def ctx5():
    return xc.make_ctx(5)


class Proxy:
    """Тонкая подмена ctx: только то, что читает `gbm.stage_rows`."""

    def __init__(self, ctx, block=None, full=None):
        self.tp, self._c, self._b, self._f = ctx.tp, ctx, block, full

    def block(self, b, valid):
        return (self._b or self._c.block)(b, valid)

    def full(self, Y, valid):
        return (self._f or self._c.full)(Y, valid)


@pytest.mark.parametrize("A", [2018, 2019, 2021])
def test_stage_rows_es_block_disjoint_and_closed(ctx22, A):
    t, valid = ctx22.target("abs")
    tr, va = gbm.stage_rows(ctx22, valid, A, None)
    assert not np.intersect1d(tr, va).size and ctx22.tp[tr].max() <= END(A - 2) and ctx22.tp[va].max() <= END(A - 1)


def test_mutation_99_es_block_in_training_is_caught(ctx22):
    t, valid = ctx22.target("abs")

    def bad_block(b, v):
        tr, va = ctx22.block(b, v)
        return np.union1d(tr, va), va  # блок ES входит в обучение

    with pytest.raises(AssertionError, match="блок ES"):
        gbm.stage_rows(Proxy(ctx22, block=bad_block), valid, 2019, None)


@pytest.mark.parametrize("A", [2018, 2020])
def test_stage_rows_fixed_uses_pairs_closed_by_t_plus(ctx22, A):
    t, valid = ctx22.target("abs")
    tr, va = gbm.stage_rows(ctx22, valid, A, 51)
    assert va is None and ctx22.tp[tr].max() <= END(A - 1)


def test_mutation_228_training_by_date_year_instead_of_t_plus_is_caught(ctx22):
    t, valid = ctx22.target("abs")
    A = 2019
    date = pd.to_datetime(pd.Series(np.asarray(ctx22.date)))
    by_year = np.flatnonzero((date.dt.year.to_numpy() < A) & valid)  # пары с датой до A, но t⁺ уже в A
    assert ctx22.tp[by_year].max() > END(A - 1), "мутация не действует: у h = 22 есть пары через границу года"
    with pytest.raises(AssertionError, match="№ 228"):
        gbm.stage_rows(Proxy(ctx22, full=lambda Y, v: by_year), valid, A, 51)


# ---- отбор входов по важности ------------------------------------------------------------------------------------------------------------------------------------
def test_top_k_known_answer_and_tie_by_column_order():
    g = np.array([0.0, 5.0, 5.0, 1.0, 9.0])
    assert gbm.top_k(g, 3).tolist() == [1, 2, 4]
    assert gbm.top_k(g, 1).tolist() == [4]
    assert gbm.top_k(np.zeros(4), 2).tolist() == [0, 1]


def _xcfg():
    return replace(S.BASE["XG5"], topk=4)


def test_selection_ignores_targets_of_pairs_after_anchor(ctx5):
    c = _xcfg()
    t, valid = ctx5.target("abs")
    Xg = ctx5.X[:, xc.input_idx(ctx5, gbm.t2cfg(c))]
    A = 2019
    t2 = t.copy()
    t2[ctx5.tp > END(A - 1)] += 7.0  # цели пар с t⁺ после якоря изменены
    m1, n1, cols1, _ = gbm.fit_anchor(ctx5, Xg, t, valid, c, A, 42)
    m2, n2, cols2, _ = gbm.fit_anchor(ctx5, Xg, t2, valid, c, A, 42)
    assert cols1.tolist() == cols2.tolist() and len(cols1) == 4
    assert np.array_equal(m1.predict(Xg[:200][:, cols1]), m2.predict(Xg[:200][:, cols2]))


def test_mutation_selection_on_whole_sample_is_caught(ctx5, monkeypatch):
    c = _xcfg()
    t, valid = ctx5.target("abs")
    Xg = ctx5.X[:, xc.input_idx(ctx5, gbm.t2cfg(c))]
    monkeypatch.setattr(gbm, "sel_rows", lambda ctx, v, A, fixed: (np.flatnonzero(v), np.flatnonzero(v)[-500:]))  # важность по всей выборке, с будущим
    with pytest.raises(AssertionError, match="утечка"):
        gbm.fit_anchor(ctx5, Xg, t, valid, c, 2019, 42)


def test_selection_changes_model_inputs_and_records_columns(ctx5):
    c = _xcfg()
    t, valid = ctx5.target("abs")
    Xg = ctx5.X[:, xc.input_idx(ctx5, gbm.t2cfg(c))]
    m, n, cols, info = gbm.fit_anchor(ctx5, Xg, t, valid, c, 2019, 42)
    assert info["n_inputs"] == 4 and info["cols"] == cols.tolist() and Xg.shape[1] == 7


def test_lightgbm_selection_ignores_future_and_mutation_is_caught(monkeypatch):
    from models_v2.gl3v.t3 import eng
    from models_v2.gl3v.t3s2 import spec as S2
    from models_v2.gl3v.t3s3 import fit as f3
    from models_v2.gl3v.t3s4 import fit as lf

    c = replace(S.BASE["LG5"], topk=10)
    spec, names, R = S2.spec_of(f3.STATE)
    pr, X, y, cols = eng.matrix(lf.H, spec["feat"], "full")
    Xs = X[:, lf.sel_idx(cols, c.cols)]
    A = f3.model_year(2019, R)
    m, sc, n_fit = gbm.lgb_fit_model(pr, Xs, y, A, spec, 42, c)
    y2 = y.copy()
    y2[(pr["tp"] > pd.Timestamp(A - 1, 12, 31)).to_numpy()] += 5.0
    m2, sc2, _ = gbm.lgb_fit_model(pr, Xs, y2, A, spec, 42, c)
    assert sc.tolist() == sc2.tolist() and len(sc) == 10
    monkeypatch.setattr(gbm, "lgb_sel_rows", lambda pr_, fit, es, A_: np.arange(len(pr_)))  # вся выборка
    with pytest.raises(AssertionError, match="утечка"):
        gbm.lgb_fit_model(pr, Xs, y, A, spec, 42, c)


# ---- № 221 а: потери зёрен усредняются, а не берётся одно зерно ----------------------------------------------------------------------------------------------------
def test_pair_losses_average_seed_losses_and_one_seed_mutant_is_caught():
    h = 22
    files = E.REFS["XG22"]["base"][0]
    frames = [sser.read_frame(f[0]) for f in files]
    base = E.ref_frames("XG22", "base")
    L3 = core.pair_losses(frames, base, h, "dev")
    per = [core.pair_losses([f], base, h, "dev")["a"].to_numpy() for f in frames]
    assert np.allclose(L3["a"].to_numpy(), np.mean(per, axis=0), rtol=1e-12, atol=0)  # честное усреднение потерь
    assert not np.allclose(L3["a"].to_numpy(), per[0], rtol=1e-9)  # мутант «одно зерно» отличим
    assert not np.allclose(per[0], per[1], rtol=1e-9)  # зёрна действительно различаются


def test_base_of_boosters_uses_three_seeds():
    for cell in ("XG1", "XG5", "XG22", "LG5"):
        assert S.BASE[cell].seeds == (42, 43, 44) and len(E.REFS[cell]["base"][0]) == 3
