"""Independent known-answer C101 tests; no market reads."""
import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c101_independent as own


def author():return importlib.import_module('c101_signals')


def fixture(name):
    rows=[]
    for day in pd.bdate_range('2020-01-02',periods=24):
        for j in range(12):rows.append((day+pd.Timedelta(hours=10,minutes=10*j),10.,11.,9.,10.,10.))
    b=pd.DataFrame(rows,columns=['vremya','open','high','low','close','volume']);idx=b.index[-12:]
    if name=='S5-1':
        b.loc[idx[:6],'close']=9
        b.loc[idx[6],['close','volume']]=[11.,100.]
    if name=='S5-2':
        b.loc[b.index[:-12],'close']=10.6
        b.loc[idx[:6],'close']=10.2
        b.loc[idx[6],'close']=11.
    if name=='S5-3':b.loc[b.index[-24:-12],['high','low','close']]=[13.,11.,12.]
    if name.startswith('S6'):
        b.loc[idx,['high','low','close']]=10.
        b.loc[idx[6],['high','low','close']]=12. if name=='S6-3' else 11.
        if name!='S6-3':b.loc[idx[6],'volume']=100.
    return b,idx


NAMES=['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3']


@pytest.mark.parametrize('name',NAMES)
def test_six_known_central_events(name):
    b,idx=fixture(name);expected=own.signals(b,name)
    np.testing.assert_array_equal(np.flatnonzero(expected[idx]),[6])
    np.testing.assert_array_equal(author().signals(b,name),expected)


@pytest.mark.parametrize('name',NAMES)
def test_future_corruption(name):
    b,idx=fixture(name);raw=author().signals(b,name)
    broken=b.copy();broken.loc[idx[8]:,['open','high','low','close']]*=19
    broken.loc[idx[8]:,'volume']*=23
    np.testing.assert_array_equal(raw[:idx[8]],author().signals(broken,name)[:idx[8]])


@pytest.mark.parametrize('name',NAMES)
def test_current_zero_volume_never_creates_event(name):
    b,idx=fixture(name);b.loc[idx[6],'volume']=0
    assert not author().signals(b,name)[idx[6]]


def test_zero_volume_lower_close_does_not_cancel_cpr():
    b,idx=fixture('S5-2');b.loc[idx[3],['close','volume']]=[9.,0.]
    assert author().signals(b,'S5-2')[idx[6]]


def test_first_potential_event_before_window_is_consumed():
    b,idx=fixture('S5-1');b.loc[idx[0],'close']=10.
    b.loc[idx[1],['close','volume']]=[11.,100.]
    raw=author().signals(b,'S5-1')
    np.testing.assert_array_equal(np.flatnonzero(raw[idx]),[1])
    assert not author().execute(b,raw,'S5')[idx].any()


def test_q0_retains_zero_daily_sums():
    b,idx=fixture('S5-1')
    b.loc[b.index[-252:-132],'volume']=0 #10ofpreceding20days have zero volume
    b.loc[idx,'close']=10.
    b.loc[idx[6],['close','volume']]=[11.,13.]
    assert author().signals(b,'S5-1')[idx[6]]


@pytest.mark.parametrize('name',['S6-1','S6-2','S6-3'])
def test_readiness_waits_for_seventh_positive_bar(name):
    b,idx=fixture(name)
    b.loc[idx[5],['high','low','close']]=b.loc[idx[6],['high','low','close']].to_numpy()
    b.loc[idx[5],'volume']=100
    assert not author().signals(b,name)[idx[5]]


def test_clipped_skew_rejects_unbounded_outlier():
    b,idx=fixture('S6-3');b.loc[idx[6],['high','low','close']]=20.
    assert not author().signals(b,'S6-3')[idx[6]]


@pytest.mark.parametrize('name',NAMES)
def test_oracle_catches_injected_earlier_signal(monkeypatch,name):
    actual=author().signals
    monkeypatch.setattr(author(),'signals',lambda b,n:np.roll(actual(b,n),-1))
    with pytest.raises(AssertionError):test_six_known_central_events(name)


def test_historical_migration_keeps_its_own_atr():
    d=pd.DataFrame({'high':[11.,13.,15.,17.],'low':[9.,11.,13.,15.],
                    'close':[10.,12.,14.,16.],'atr20':[1.,2.,4.,8.]})
    z=author().corridor(d)
    assert z.migration.iloc[2]==.5
    assert z.previous_migration.iloc[3]==.5 #not2/8=.25 using today's ATR


def test_prefix_halves_split_weight_and_repartition():
    p=np.array([10.,12.,30.]);v=np.array([3.,1.,8.])
    np.testing.assert_allclose(author().prefix_halves(p,v),[0.,1.,13.])
    np.testing.assert_allclose(author().prefix_halves(p[:2],v[:2]),[0.,1.])


def test_area_uses_historical_vwap_not_current_final_vwap():
    b=pd.DataFrame({'high':[10.,12.],'low':[10.,12.],'close':[10.,12.],'volume':[1.,1.]})
    np.testing.assert_allclose(author().vwap_features(b,2.,2.,'S6-1'),[0.,.25])


def test_clipped_moment_known_answer_and_symmetry():
    def frame(prices):return pd.DataFrame({'high':prices,'low':prices,'close':prices,'volume':np.ones(len(prices))})
    assert author().vwap_features(frame([10.,10.,12.]),2.,2.,'S6-3')[-1]==pytest.approx(2/27)
    assert author().vwap_features(frame([9.,10.,11.]),2.,2.,'S6-3')[-1]==pytest.approx(0.)
    assert author().vwap_features(frame([10.,10.,20.]),2.,2.,'S6-3')[-1]==pytest.approx(-1/3)


def test_exact_balance_threshold_does_not_cross():
    b,idx=fixture('S5-1');b.loc[idx,'close']=10.
    b.loc[idx[6],['close','volume']]=[11.,18.]
    assert not author().signals(b,'S5-1')[idx].any()


def test_oracle_catches_greater_or_equal_mutation(monkeypatch):
    def wrong(values,threshold):
        z=np.zeros(len(values),bool);z[1:]=(values[:-1]<=threshold)&(values[1:]>=threshold);return z
    monkeypatch.setattr(author(),'upcross',wrong)
    with pytest.raises(AssertionError):test_exact_balance_threshold_does_not_cross()


def test_cpr_downside_cancel_is_permanent_but_not_arming_bar():
    np.testing.assert_array_equal(author().accepted_corridor(np.array([10.2,9.,11.]),np.array([20.,10.,100.]),10.,10.4,120.,.1),[False,False,False])
    np.testing.assert_array_equal(author().accepted_corridor(np.array([10.2,10.4,11.]),np.array([20.,10.,100.]),10.,10.4,120.,.1),[False,False,True])
    np.testing.assert_array_equal(author().accepted_corridor(np.array([10.2,10.,11.]),np.array([20.,10.,100.]),10.,10.4,120.,.1),[False,False,True])
