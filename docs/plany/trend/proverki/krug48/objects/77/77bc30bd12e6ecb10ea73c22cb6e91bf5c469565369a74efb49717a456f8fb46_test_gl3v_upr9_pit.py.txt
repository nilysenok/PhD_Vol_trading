"""UPR9: PIT-границы обучения и отбора входов на пути XGBoost h1 с глубиной 3 (ступень D3); мутации № 99 (блок ES в обучении), № 228 (обучение по году даты вместо t⁺),
отбор по важности на всей выборке (утечка), № 221 а (одно зерно вместо среднего потерь). Каждый мутант — подмена на уровне функции/ctx; честный путь проходит, мутант обязан упасть."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import core, series as sser
from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.upr8 import gbm
from models_v2.gl3v.upr9 import evalr as E, spec as S

END = lambda y: np.datetime64(f"{y}-12-31")


@pytest.fixture(scope="module")
def ctx1():
    return xc.make_ctx(1)


class Proxy:
    """Тонкая подмена ctx: только то, что читает `gbm.stage_rows`."""

    def __init__(self, ctx, block=None, full=None):
        self.tp, self._c, self._b, self._f = ctx.tp, ctx, block, full

    def block(self, b, valid):
        return (self._b or self._c.block)(b, valid)

    def full(self, Y, valid):
        return (self._f or self._c.full)(Y, valid)


@pytest.mark.parametrize("A", [2018, 2019, 2021])
def test_es_block_disjoint_and_closed(ctx1, A):
    t, valid = ctx1.target("abs")
    tr, va = gbm.stage_rows(ctx1, valid, A, None)
    assert not np.intersect1d(tr, va).size and ctx1.tp[tr].max() <= END(A - 2) and ctx1.tp[va].max() <= END(A - 1)


def test_mutation_99_es_block_in_training_is_caught(ctx1):
    t, valid = ctx1.target("abs")

    def bad_block(b, v):
        tr, va = ctx1.block(b, v)
        return np.union1d(tr, va), va  # блок ES входит в обучение

    with pytest.raises(AssertionError, match="блок ES"):
        gbm.stage_rows(Proxy(ctx1, block=bad_block), valid, 2019, None)


@pytest.mark.parametrize("A", [2018, 2020])
def test_candidate_training_uses_pairs_closed_by_t_plus(ctx1, A):
    c = S.cfg_of("XG1", "D3")
    t, valid = ctx1.target("abs")
    tr, va = gbm.stage_rows(ctx1, valid, A, c.fixed)
    assert va is None and ctx1.tp[tr].max() <= END(A - 1)


def test_mutation_228_training_by_date_year_instead_of_t_plus_is_caught(ctx1):
    c = S.cfg_of("XG1", "D3")
    t, valid = ctx1.target("abs")
    A = 2019
    date = pd.to_datetime(pd.Series(np.asarray(ctx1.date)))
    by_year = np.flatnonzero((date.dt.year.to_numpy() < A) & valid)
    assert ctx1.tp[by_year].max() > END(A - 1), "мутация не действует: у h = 1 есть пара через границу года"
    with pytest.raises(AssertionError, match="№ 228"):
        gbm.stage_rows(Proxy(ctx1, full=lambda Y, v: by_year), valid, A, c.fixed)


def _inputs(ctx1, c):
    t, valid = ctx1.target("abs")
    return t, valid, ctx1.X[:, xc.input_idx(ctx1, gbm.t2cfg(c))]


def test_depth3_selection_ignores_targets_of_pairs_after_anchor(ctx1):
    c = S.cfg_of("XG1", "D3")
    assert c.depth == 3 and c.topk == 120
    t, valid, Xg = _inputs(ctx1, c)
    A = 2019
    t2 = t.copy()
    t2[ctx1.tp > END(A - 1)] += 7.0  # цели пар с t⁺ после якоря изменены
    m1, n1, cols1, i1 = gbm.fit_anchor(ctx1, Xg, t, valid, c, A, 42)
    m2, n2, cols2, _ = gbm.fit_anchor(ctx1, Xg, t2, valid, c, A, 42)
    assert cols1.tolist() == cols2.tolist() and len(cols1) == 120
    assert np.array_equal(m1.predict(Xg[:300][:, cols1]), m2.predict(Xg[:300][:, cols2]))
    assert i1["leaves"] <= 8 * n1  # глубина 3: не более 8 листьев в дереве


def test_mutation_selection_on_whole_sample_is_caught(ctx1, monkeypatch):
    c = S.cfg_of("XG1", "D3")
    t, valid, Xg = _inputs(ctx1, c)
    monkeypatch.setattr(gbm, "sel_rows", lambda ctx, v, A, fixed: (np.flatnonzero(v), np.flatnonzero(v)[-500:]))  # важность по всей выборке, с будущим
    with pytest.raises(AssertionError, match="утечка"):
        gbm.fit_anchor(ctx1, Xg, t, valid, c, 2019, 42)


def test_selection_by_whole_sample_would_change_selected_inputs(ctx1):
    """Мутация действует: важность по строкам с t⁺ после якоря даёт другой набор из 120 входов (без утверждения о t⁺ утечка прошла бы молча)."""
    c = S.cfg_of("XG1", "D3")
    t, valid, Xg = _inputs(ctx1, c)
    A = 2019
    honest = gbm.fit_anchor(ctx1, Xg, t, valid, c, A, 42)[2]
    rows = np.flatnonzero(valid & (ctx1.tp <= END(A + 1)))  # с будущим: пары до конца A + 1
    m0 = gbm.steps.fit_n(Xg, t, rows, gbm.hp_of(c), 42, c.fixed)
    leaked = gbm.top_k(gbm.xgb_gain(m0, c.fixed, Xg.shape[1]), c.topk)
    assert leaked.tolist() != honest.tolist()


# ---- № 221 а: потери зёрен усредняются ---------------------------------------------------------------------------------------------------------------------------
def test_pair_losses_average_seed_losses_and_one_seed_mutant_is_caught():
    h = 1
    frames = [sser.read_frame(S.base_series_paths("XG1", "dev")[i]) for i in range(3)]
    ex = E.ref_frames("XG1", "exact")
    L3 = core.pair_losses(frames, ex, h, "dev")
    per = [core.pair_losses([f], ex, h, "dev")["a"].to_numpy() for f in frames]
    assert np.allclose(L3["a"].to_numpy(), np.mean(per, axis=0), rtol=1e-12, atol=0)
    assert not np.allclose(L3["a"].to_numpy(), per[0], rtol=1e-9)  # мутант «одно зерно» отличим
    assert not np.allclose(per[0], per[1], rtol=1e-9)


def test_base_and_candidates_use_three_seeds():
    assert S.BASE["XG1"].seeds == (42, 43, 44) and len(E.refs("XG1")["base"][0]) == 3
    assert all(S.cfg_of("XG1", k).seeds == (42, 43, 44) for k in S.CAND["XG1"])
