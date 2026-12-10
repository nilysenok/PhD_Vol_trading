"""Known C100 synthetic events; no market data or network."""
import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

RESEARCH=Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0,str(RESEARCH))
import c100_independent as independent


def author():
    return importlib.import_module('c100_signals')


def fixture(name):
    rows=[]
    for day in pd.bdate_range('2020-01-02',periods=23):
        for j in range(12):
            rows.append((day+pd.Timedelta(hours=10,minutes=10*j),10.,11.,9.,10.,10.))
    b=pd.DataFrame(rows,columns=['vremya','open','high','low','close','volume'])
    target=b.index[-12:]
    if name.startswith('S5'):
        b.loc[target,'volume']=20
        b.loc[target[6]:,'close']=14
        b.loc[target[6]:,'high']=15
        hit=6 if name!='S5-1' else 6
    elif name=='S6-1':
        b.loc[target[:4],'volume']=100
        b.loc[target[4],['high','close']]=[41,40]
        b.loc[target[6],'close']=9
        b.loc[target[7],['high','close']]=[12,11]
        hit=7
    elif name=='S6-2':
        b.loc[target[2],'volume']=100
        b.loc[target[3],'close']=9
        b.loc[target[4],['high','close']]=[12,11]
        hit=4
    else:
        for j in range(6):
            b.loc[target[j],['open','close']]=[9.,10.] if j%2==0 else [10.,9.5]
        b.loc[target[6],['open','high','close']]=[9.,12.,11.]
        hit=6
    return b,target,hit


@pytest.mark.parametrize('name',['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'])
def test_six_known_events(name):
    b,idx,hit=fixture(name)
    expected=independent.signals(b,name)
    assert expected[idx[hit]],(name,np.flatnonzero(expected))
    actual=author().signals(b,name)
    np.testing.assert_array_equal(actual,expected)
    # Injected implementation error: a signal formed one bar early must fail.
    wrong=np.roll(actual,-1)
    assert not np.array_equal(wrong,expected)


@pytest.mark.parametrize('name',['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'])
def test_future_prices_cannot_change_past(name):
    b,idx,_=fixture(name)
    first=author().signals(b,name)
    damaged=b.copy();cut=idx[8]
    damaged.loc[cut:,['open','high','low','close']]*=7
    damaged.loc[cut:,'volume']*=11
    second=author().signals(damaged,name)
    np.testing.assert_array_equal(first[:cut],second[:cut])


@pytest.mark.parametrize('name',['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'])
def test_zero_volume_current_bar_cannot_signal(name):
    b,idx,hit=fixture(name)
    b.loc[idx[hit],'volume']=0
    assert not author().signals(b,name)[idx[hit]]


def test_execution_next_bar_quota_and_dividend():
    times=pd.to_datetime(['2020-01-02 11:00','2020-01-02 11:10','2020-01-02 11:20','2020-01-03 10:00','2020-01-03 10:20','2020-01-03 10:40'])
    b=pd.DataFrame({'vremya':times,'zapret_div':[False,True,False,False,False,False]})
    raw=np.array([True,True,False,False,False,False])
    # Forbidden first fill does not consume quota; signal11:10 fills11:20.
    np.testing.assert_array_equal(author().execute(b,raw,'S5'),[0,0,1,1,1,0])
    np.testing.assert_array_equal(author().execute(b,raw,'S6'),[0,0,1,1,0,0])
    # Injected same-bar fill is explicitly distinguishable from the known answer.
    assert not np.array_equal(raw.astype(float),author().execute(b,raw,'S5'))


def test_signal_last_bar_has_no_next_day_fill():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2020-01-02 17:50','2020-01-03 10:00'])})
    np.testing.assert_array_equal(author().execute(b,np.array([True,False]),'S5'),[0,0])


def test_missing_exit_bar_falls_back_to_first_bar_after_day():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2020-01-02 11:00','2020-01-02 11:10','2020-01-03 10:00','2020-01-06 10:00'])})
    np.testing.assert_array_equal(author().execute(b,np.array([True,False,False,False]),'S5'),[0,1,1,0])


def test_missing_historical_slot_is_not_zero_volume():
    b,idx,hit=fixture('S6-2')
    # Remove anchor's clock slot on one of the preceding20days.
    b=b.drop(idx[2]-12).reset_index(drop=True)
    assert not author().signals(b,'S6-2')[-12+hit]


def test_fewer_than_three_sellers_prevents_split_vwap_entry():
    b,idx,hit=fixture('S6-3')
    b.loc[idx[1],'open']=b.loc[idx[1],'close']
    assert not author().signals(b,'S6-3')[idx[hit]]


def test_one_filled_entry_per_day_even_many_signals():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2020-01-02 11:00','2020-01-02 11:10','2020-01-02 11:20','2020-01-02 11:30','2020-01-03 10:30'])})
    np.testing.assert_array_equal(author().execute(b,np.ones(5,bool),'S5'),[0,1,1,1,0])


def test_signal_formed_while_held_does_not_reenter_at_exit():
    b=pd.DataFrame({'vremya':pd.to_datetime(['2020-01-02 11:00','2020-01-02 11:10','2020-01-03 11:00','2020-01-03 11:10'])})
    # Gap first next-day bar already exceeds exit time; no signal while held yesterday can fill today.
    raw=np.array([True,True,False,False])
    np.testing.assert_array_equal(author().execute(b,raw,'S5'),[0,1,0,0])


@pytest.mark.parametrize('name',['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'])
def test_known_oracle_catches_injected_early_signal(monkeypatch,name):
    actual=author().signals
    monkeypatch.setattr(author(),'signals',lambda b,n:np.roll(actual(b,n),-1))
    with pytest.raises(AssertionError):
        test_six_known_events(name)


def test_execution_oracle_catches_injected_same_bar_fill(monkeypatch):
    monkeypatch.setattr(author(),'execute',lambda b,s,k:s.astype(float))
    with pytest.raises(AssertionError):
        test_execution_next_bar_quota_and_dividend()


def test_aged_level_only_first_cross_even_before_entry_window():
    b,idx,_=fixture('S5-2')
    b.loc[idx[2],['high','close']]=[15.,14.]
    b.loc[idx[3]:idx[5],'close']=10.
    raw=author().signals(b,'S5-2')
    np.testing.assert_array_equal(np.flatnonzero(raw[idx]),[2])
    # First crossing is10:20, so a later rebound after11 cannot generate an entry.
    assert not author().execute(b,raw,'S5')[idx].any()


def test_anchor_only_first_cross_after_wait():
    b,idx,_=fixture('S6-2')
    b.loc[idx[5],'close']=9.
    b.loc[idx[6],['high','close']]=[12.,11.]
    np.testing.assert_array_equal(np.flatnonzero(author().signals(b,'S6-2')[idx]),[4])


def test_twenty_known_zero_volume_slots_can_form_anchor():
    b,idx,_=fixture('S6-2')
    old_slot=(b.vremya.dt.hour==10)&(b.vremya.dt.minute==0)
    b.loc[old_slot,'volume']=0.
    b.loc[idx[0],'volume']=10.
    b.loc[idx[2],'volume']=10.
    b.loc[idx[1],'close']=9.
    b.loc[idx[2],['high','close']]=[12.,11.]
    assert author().signals(b,'S6-2')[idx[2]]


def test_split_vwap_only_first_qualified_cross():
    b,idx,_=fixture('S6-3')
    b.loc[idx[7],['open','close']]=[10.,9.5]
    b.loc[idx[8],['open','high','close']]=[9.,12.,11.]
    np.testing.assert_array_equal(np.flatnonzero(author().signals(b,'S6-3')[idx]),[6])
