import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/analysis'))
from gl3_r4_features import build, assert_asof
from gl3_r4_dev import objective, optimal_weight


def synthetic():
    days=pd.bdate_range('2018-01-01',periods=320)
    out=[]
    for k,tk in enumerate(['SBER','LKOH','AFLT']):
        z=np.arange(len(days))
        out.append(pd.DataFrame(dict(date=days,ticker=tk,rv=.01+.001*np.sin(z/17+k),
            close=100*np.exp(.001*z+.01*np.sin(z/9+k)),close_RVI=20+np.sin(z/25),
            gap_on=.01*np.sin(z/13),evening_actual=.001+z*.000001,value=1000+z*2+k,
            amihud=.0001+z*1e-9,external_BR=.01+z*.00001,external_USD=.02+z*.00001,
            jump=np.where(z%7==0,.001,0),key_rate_cbr_diff1=np.where(z%30==0,.5,0),rsv_neg=.004,rv_MOEXFN=.01,rv_MOEXOG=.02)))
    return pd.concat(out,ignore_index=True)


def test_new_features_causal_and_contract_rejects_advance():
    a=synthetic();ev=pd.DataFrame(dict(date=pd.to_datetime(['2018-09-21']),known_from=pd.to_datetime(['2018-09-07'])))
    x,blocks=build(a,ev,5);cut=pd.Timestamp('2018-08-01')
    changed=a.copy();m=changed.date>cut
    numeric=[c for c in changed if c not in ['date','ticker']]
    changed.loc[m,numeric]*=7
    y,_=build(changed,ev,5)
    columns=sum(blocks.values(),[])+['window_RVI_mean','window_HAR_q66','rvi_high','stress_RVI','stress_RV','rvi_level']
    pd.testing.assert_frame_equal(x.loc[x.date<=cut,columns],y.loc[y.date<=cut,columns])
    assert_asof(x.date,x.date)
    with pytest.raises(AssertionError):assert_asof(x.date+pd.offsets.BDay(1),x.date)


def test_calendar_uses_previous_publication_only_not_future_outcome():
    a=synthetic();ev=pd.DataFrame(dict(date=pd.to_datetime(['2018-09-21']),known_from=pd.to_datetime(['2018-09-07'])))
    x,_=build(a,ev,22)
    assert x.loc[x.date.eq('2018-09-07'),'b6_index_rebalance_count'].eq(0).all()
    assert x.loc[x.date.eq('2018-09-10'),'b6_index_rebalance_count'].eq(1).all()


def test_evening_uses_previous_day_and_sector_has_no_proxy():
    a=synthetic();x,_=build(a,pd.DataFrame({'date':pd.to_datetime([]),'known_from':pd.to_datetime([])}),1)
    for tk in a.ticker.unique():
        np.testing.assert_allclose(x.loc[x.ticker==tk,'b1_evening_previous'].values[1:],a.loc[a.ticker==tk,'evening_actual'].values[:-1])
    assert x.loc[x.ticker=='AFLT','b2_sector_rv'].isna().all()


def test_qlike_objective_actually_applies_stress_weights():
    class Data:
        def get_label(self):return np.array([.5,2.])
        def get_weight(self):return np.array([1.,2.])
    z=np.array([.1,-.1]);g,h=objective(z,Data());eps=1e-5
    f=lambda q:Data().get_weight()*(Data().get_label()*np.exp(-q)+q)
    np.testing.assert_allclose(g,(f(z+eps)-f(z-eps))/(2*eps),rtol=1e-8)
    np.testing.assert_allclose(h,Data().get_weight()*Data().get_label()*np.exp(-z))


def test_regime_empty_history_and_exact_endpoint():
    assert optimal_weight(np.array([]),np.array([]),np.array([]))==.5
    assert optimal_weight(np.ones(20),np.ones(20),np.full(20,2.))==1.
    assert optimal_weight(np.ones(20),np.full(20,2.),np.ones(20))==0.
