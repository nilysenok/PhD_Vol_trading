import pandas as pd
import numpy as np
import pytest

from models_v2.gl3v.gibrid.calendar72 import load_facts, schedule
from models_v2.gl3v.gibrid.krug72_74 import multiplier


@pytest.mark.parametrize('mode',['ALL','PUBLIC','KNOWN'])
def test_publications_and_trades_strictly_in_the_past(mode):
    rules,excepts,owners,trades = load_facts()
    keys = pd.MultiIndex.from_product([owners.ticker, pd.date_range('2025-02-24','2025-05-01')],
                                      names=['ticker','date']).to_frame(index=False)
    cutoff = pd.Timestamp('2025-04-09')
    early = keys[keys.date.le(cutoff)]
    closed = (rules[rules.pub<cutoff],excepts[excepts.pub<cutoff],
              owners[owners.pub<cutoff],trades[trades.date<cutoff])
    a = schedule(early,5,mode,closed)
    b = schedule(keys,5,mode,load_facts())
    pd.testing.assert_frame_equal(a,b[keys.date.le(cutoff)].reset_index(drop=True))
    assert not b[keys.date.eq(pd.Timestamp('2025-02-25'))].special.any()


def test_version_and_eligibility():
    keys = pd.DataFrame(dict(ticker='LSRG',date=pd.to_datetime(
        ['2025-04-04','2025-04-11','2025-04-18','2025-11-21'])))
    r = schedule(keys,1,'PUBLIC',load_facts())
    assert r.special.tolist()==[False,True,False,False]
    assert r.Q.iloc[1] == pd.Timestamp('2025-04-12')


@pytest.mark.parametrize('rule',['ALL','KNOWN','PUBLIC','JOINT','SAT','FIRST','LOG','STOCK','RECENT'])
def test_no_current_or_future_outcome(rule):
    dates = pd.date_range('2025-01-01',periods=35)
    p = pd.DataFrame(dict(ticker='X',date=dates,tp=dates+pd.Timedelta(days=5),
                          rv=np.arange(35)+2.,baseline=1.))
    cal = pd.DataFrame(dict(Q=p.tp, special=True, first=True))
    altered = p.copy()
    altered.loc[p.tp.ge(dates[20]),'rv'] *= 17.
    a,c = multiplier(p,cal,rule)
    b,_ = multiplier(altered,cal,rule)
    np.testing.assert_array_equal(a[:21],b[:21])
    assert c[5] == 0
    if rule=='SAT':
        assert c[6] == 0 and c[7] == 2  # Понедельник и вторник относятся к общей группе будней.
    else:
        assert c[6] == 1
    assert a[5] == 1.
    if rule=='RECENT':
        assert max(c)==8
