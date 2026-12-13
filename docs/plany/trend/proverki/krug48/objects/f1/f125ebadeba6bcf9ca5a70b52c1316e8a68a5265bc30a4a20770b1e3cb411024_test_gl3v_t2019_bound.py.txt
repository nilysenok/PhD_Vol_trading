"""Р4-T2019: граница шага 2019 на реальных парах и мутанты листа (пара с t⁺ в 2019 в обучении; ранняя остановка по 2019; оценка не на 2019)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import wf
from models_v2.gl3v.t2019 import bound, spec

_CACHE: dict = {}


def pr_of(h):
    if h not in _CACHE:
        _CACHE[h] = bound.pairs_h(h)
    return _CACHE[h]


@pytest.mark.parametrize("h", spec.HS)
@pytest.mark.parametrize("mode", wf.MODES)
def test_real_step_2019_honest(h, mode):
    pr = pr_of(h)
    r = bound.check_step(pr, wf.split(pr, 2019, 0, mode))
    assert r["n_train"] > 1000 and 4000 < r["n_test"] <= 17 * 252
    assert pd.Timestamp(r["train_tp_max"]) <= spec.TRAIN_END


def test_diss_val_has_known_tail_in_2019_fact_not_error():
    """Историческая процедура: блок ранней остановки — год 2018 без очистки по t⁺; его хвост (h последних дат) целится в 2019 — факт, не ошибка."""
    pr = pr_of(22)
    r = bound.check_step(pr, wf.split(pr, 2019, 0, "diss"))
    assert r["val_tp_in_2019"] == 22 * 17
    assert bound.check_step(pr, wf.split(pr, 2019, 0, "purged"))["val_tp_in_2019"] == 0


def test_mutation_pair_with_tplus_in_2019_in_training_is_caught():
    pr = pr_of(5)
    st = wf.split(pr, 2019, 0, "purged")
    leak = pr.index[(pr["tp"] >= pd.Timestamp(2019, 1, 1)) & (pr["date"] < pd.Timestamp(2019, 1, 1))].to_numpy()
    assert len(leak) > 0
    bad = st._replace(train=np.concatenate([st.train, leak[:1]]))
    with pytest.raises(bound.BoundaryError, match="t⁺"):
        bound.check_step(pr, bad)


def test_mutation_early_stopping_block_from_2019_is_caught():
    pr = pr_of(1)
    st = wf.split(pr, 2019, 0, "diss")
    in19 = pr.index[pr["date"].dt.year == 2019].to_numpy()
    with pytest.raises(bound.BoundaryError, match="ранней остановки"):
        bound.check_step(pr, st._replace(val=in19[:50]))


def test_mutation_estimation_not_on_2019_is_caught():
    pr = pr_of(1)
    with pytest.raises(bound.BoundaryError):
        bound.check_step(pr, wf.split(pr, 2020, 0, "purged"))  # шаг 2020: обучение с t⁺ в 2019 и тест 2020
    st = wf.split(pr, 2019, 0, "purged")
    only18 = pr.index[pr["date"].dt.year == 2018].to_numpy()
    with pytest.raises(bound.BoundaryError, match="оценка не на 2019"):
        bound.check_step(pr, st._replace(test=only18))  # весь тест — 2018
    in18 = pr.index[pr["date"].dt.year == 2018].to_numpy()
    with pytest.raises(bound.BoundaryError, match="оценка не на 2019"):
        bound.check_step(pr, st._replace(test=np.concatenate([st.test, in18[:5]])))


def test_empty_train_or_test_is_refused():
    pr = pr_of(1)
    st = wf.split(pr, 2019, 0, "purged")
    for bad in (st._replace(train=st.train[:0]), st._replace(test=st.test[:0])):
        with pytest.raises(bound.BoundaryError):
            bound.check_step(pr, bad)


def test_rerun_detects_changed_forecast(monkeypatch):
    """Повтор HAR-J сверяется побитно: сдвиг ln ŷ на 1e-9 даёт bitwise = False, число строк шага 2019 = 4 284."""
    from models_v2.gl3v.t1 import engine

    real = engine.base_forecast
    ok = bound.rerun_harj(1)
    assert ok["bitwise"] and ok["n"] == 4284 and ok["max_abs_diff"] == 0.0

    def shifted(cfg, h, scope="dev"):
        d = real(cfg, h, scope).copy()
        d["lnf"] = d["lnf"] + 1e-9
        return d
    monkeypatch.setattr(engine, "base_forecast", shifted)
    bad = bound.rerun_harj(1)
    assert not bad["bitwise"] and bad["max_abs_diff"] > 0
