import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit96',Path('docs/plany/gibrid/proverka/krugi96_98.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_intercept_is_penalized_and_empty_start_is_neutral():
    dates=pd.DatetimeIndex(['2019-01-01','2019-01-02','2019-01-10']);x=np.zeros((3,3))
    pairs=pd.DataFrame({'date':dates[:2],'tp':pd.to_datetime(['2019-01-03','2019-01-04']),'y':np.exp(1.)})
    mult,count=a.fit(dates,x,pairs,96)
    np.testing.assert_array_equal(mult[:2],1.);np.testing.assert_allclose(mult[-1],np.exp(2/24));assert count[-1]==2


def test_linear_response_and_clamp():
    dates=pd.DatetimeIndex(['2019-01-01','2019-01-02','2019-01-10']);x=np.zeros((3,3))
    pairs=pd.DataFrame({'date':dates[:2],'tp':pd.to_datetime(['2019-01-03','2019-01-04']),'y':[10.,10.]})
    mult,count=a.fit(dates,x,pairs,97)
    np.testing.assert_allclose(mult[-1],1+6/24)


def test_window63_is_target_dates_not_pair_count():
    origins=pd.date_range('2019-01-01',periods=128);dates=origins.append(pd.DatetimeIndex(['2021-01-01']))
    pairs=pd.DataFrame({'date':origins,'tp':pd.to_datetime('2020-01-01')+pd.to_timedelta(np.arange(128)//2,unit='D'),'y':2.})
    multiplier,count=a.fit(dates,np.zeros((129,3)),pairs,98)
    assert count[-1]==126
    np.testing.assert_allclose(multiplier[-1],np.exp(126*np.log(2)/(126+22)))


def test_features_are_strictly_past_with_partial_windows_zero():
    history={j:pd.Series(np.arange(1,7)*j/100,index=pd.date_range('2019-01-01',periods=6)) for j in (1,5,22)}
    dates=pd.DatetimeIndex(['2019-01-01','2019-01-02','2019-01-06'])
    bank=a.features(dates,history,5)
    np.testing.assert_array_equal(bank['OWN'][0],0.)
    np.testing.assert_allclose(bank['OWN'][1],[.05,0,0])
    np.testing.assert_allclose(bank['OWN'][2],[.25,.15,0])
    assert np.all(bank['DIF'][:,-3:]>=0)


def test_future_responses_and_signals_do_not_change_past():
    dates=pd.date_range('2019-01-01',periods=8);cut=pd.Timestamp('2019-01-06')
    history={j:pd.Series(np.arange(8)/10,index=dates) for j in (1,5,22)}
    other={j:x.where(x.index<cut,1.3) for j,x in history.items()}
    X=a.features(dates,history,1)['ALL'];X2=a.features(dates,other,1)['ALL']
    pairs=pd.DataFrame({'date':dates[:6],'tp':dates[2:],'y':np.exp(.5)})
    changed=pairs.copy();changed.loc[changed.tp.ge(cut),'y']=4.
    for n in (96,97,98):
        first,_=a.fit(dates,X,pairs,n);second,_=a.fit(dates,X2,changed,n)
        np.testing.assert_array_equal(first[dates<=cut],second[dates<=cut])
