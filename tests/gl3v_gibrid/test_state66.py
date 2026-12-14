"""Проверки границ данных и оптимизации К69–74."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import select66 as s, select69 as robust, state66 as state


def synthetic():
    d = pd.date_range('2014-12-01',periods=90)
    p = pd.MultiIndex.from_product([range(17),d],names=state.KEY).to_frame(index=False)
    for k in state.NUM:
        p[k] = np.arange(len(p))%90+1.
    return p


def test_strictly_previous_trading_day():
    p = synthetic()
    queries = p[p.date.eq('2015-02-01')][state.KEY]
    p = p[~(p.ticker.eq(0)&p.date.eq('2015-01-31'))]
    x = state.design(p,queries)
    assert x.observed.iloc[0] == pd.Timestamp('2015-01-30')
    p.loc[p.date.ge('2015-02-01'),state.NUM] = 1000000.
    pd.testing.assert_frame_equal(x,state.design(p,queries))
    assert x.observed.lt(x.date).all()


def test_full_lookback_and_minimum_median():
    p = synthetic()
    x = state.design(p,p[state.KEY])
    assert np.isnan(x.B.iloc[31])
    assert x.B.iloc[32] == 16.5
    assert x.B.iloc[89] == 58.
    assert x.d5.iloc[89] == pytest.approx(np.log(87./58.))


def test_train_split_only_with_mature_targets():
    for h in (1,5,22):
        for year in (2016,2018):
            p = state.training(f'{year}-12-31',h)
            a,b = robust.validation_split(p,year)
            assert a.tp.max() < b.date.min()
            assert b.date.dt.year.eq(year).all()
            assert b.tp.dt.year.eq(year).all()
            assert (b.observed < b.date).all()


@pytest.mark.parametrize('n',[69,70,71])
def test_adjustment_only_changes_train_response(n):
    p = state.training('2015-12-31',22)
    saved = p.copy()
    train,info = robust.adjust(p,n)
    pd.testing.assert_frame_equal(p,saved)
    pd.testing.assert_frame_equal(train.drop(columns='y'),p.loc[train.index].drop(columns='y'))
    if n==69:
        assert info['removed'] == 1
        assert p.index.difference(train.index).size == 1
    else:
        assert info['changed'] > 0
        assert len(train) == len(p)
        assert train.y.le(p.y).all()


def test_closed_form_constant_response():
    p = state.training('2015-12-31',1)
    p['y'] = 1.8*p.B
    model = s.fit(p,[])
    assert model['beta'][0] == pytest.approx(np.log(1.8),abs=1e-9)
    np.testing.assert_allclose(s.signal(p,model),p.y,atol=1e-12)
