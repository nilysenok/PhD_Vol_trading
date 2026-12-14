import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug408_410 import endpoints,moves,daily,panels
from unittest.mock import patch


def data():
    days = pd.to_datetime(['2015-01-19','2015-01-20','2015-01-21','2015-01-30'])
    index = [t+pd.Timedelta(minutes=600+i*10) for t in days for i in range(51)]
    return pd.DataFrame(dict(timestamp=index,open=1.,close=1.,high=2.,low=.5))


def test_calendar():
    v = data()
    a = endpoints(v)
    assert len(moves(a,'T'))==2
    assert moves(endpoints(v.drop(60)),'T').empty
    a.iloc[1:] *= 100
    with pytest.raises(ValueError):
        moves(a,'T')
    assert len(moves(a,'IRAO'))==1
    s = moves(a,'IRAO')
    a.iloc[-1] *= 3
    pd.testing.assert_frame_equal(s,moves(a,'IRAO'))


def test_three():
    p = pd.DataFrame(dict(g=[-1.,1.,0.],a=[1.,1.,0.],b=[1.,1.,0.],m=[1.,1.,1.]))
    np.testing.assert_allclose(daily(p,408).iloc[0],[1/3,1/3,-2/3])
    np.testing.assert_allclose(daily(p,409).iloc[1],[0.,2/3,2/3])
    np.testing.assert_allclose(daily(p,410).iloc[0],[1/7,4/7,-8/7])
    assert daily(p,410).iloc[2].eq(0.).all()


def test_exclude():
    name = 'models_v2.gl3v.gibrid.krug408_410.'
    for k in (12,13):
        v = data()
        v.loc[51,'open'] = 2.
        with patch(name+'universe',return_value=pd.DataFrame(dict(ticker=list('ABCDEFGHIJKLM')[:k]))), \
             patch(name+'pd.read_parquet',side_effect=[v]+[data()]*(k-1)):
            a = panels.__wrapped__('2016-12-31')['A']
            assert len(a)==(2 if k==13 else 0)
            assert a.m.eq(0.).all()
