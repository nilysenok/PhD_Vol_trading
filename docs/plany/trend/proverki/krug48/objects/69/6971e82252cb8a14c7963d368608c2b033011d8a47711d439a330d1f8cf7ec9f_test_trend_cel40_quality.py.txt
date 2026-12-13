"""Known answers for full-history SMA and signed, timestamped opening gap."""
from types import SimpleNamespace
import copy
import numpy as np
import pandas as pd
import pytest
import cel_sel40 as S
from test_trend_cel40 import sma_oracle,caught


def check_sma():
    rng=np.random.default_rng(140)
    for w in (63,126):
        for k in (10,21):
            c=100+np.cumsum(rng.normal(.15,1,400))
            c[210]=np.nan
            got,why,means=S.sma_rising(c,w,k)
            assert np.array_equal(got,sma_oracle(c,w,k))
            assert not got[:w+k-1].any()
            assert not got[210:210+w+k].any()
            trend=100+np.arange(400,dtype=float)
            allowed,_,_=S.sma_rising(trend,w,k)
            assert not allowed[:w+k-1].any() and allowed[w+k-1:].all()
            flat=np.full(400,100.)
            assert not S.sma_rising(flat,w,k)[0].any()
            # Positive price-vs-mean is insufficient: periodic windows have zero slope.
            equal=np.tile(np.arange(k,dtype=float)+100,50)
            assert np.array_equal(S.sma_rising(equal,w,k)[0],sma_oracle(equal,w,k))
            # Equal C and SMA fails even if the historical slope is positive.
            trend[w+k+4]=trend[w+k+5-w:w+k+4].mean()
            assert not S.sma_rising(trend,w,k)[0][w+k+4]


def test_sma_full_windows_strict_both_inequalities_and_missing_history():
    check_sma()


def test_sma_future_shift_and_partial_window_mutations_are_observable(monkeypatch):
    real=S.sma_rising
    for variant in ('partial','future'):
        def wrong(c,w,k,variant=variant):
            mean=pd.Series(c).rolling(w,min_periods=1 if variant=='partial' else w).mean()
            past=mean.shift(k if variant=='partial' else -k)
            return np.asarray((c>mean)&(mean>past)),np.full(len(c),'bad'),mean.values
        with monkeypatch.context() as m:
            m.setattr(S,'sma_rising',wrong)
            assert caught(check_sma)
    assert S.sma_rising is real


OPEN=np.datetime64('2020-01-03T10:00:00')
DECISION=np.datetime64('2020-01-03T13:59:59')


def gap(o=110.,close=100.,atr=10.,z=1.,ot=OPEN,dt=DECISION):
    return S.gap_flag(o,close,atr,z,ot,dt)[0]


def check_gap():
    assert gap() and not gap(z=.5)
    assert gap(o=105.,z=.5) and not gap(o=105.0001,z=.5)
    assert gap(o=90.,z=.5) and gap(o=10.,z=.5)
    assert gap(ot=DECISION)  # available exactly at decision is not future.
    for atr in (0.,-1.,np.nan,np.inf):assert not gap(atr=atr)
    for o in (np.nan,np.inf):assert not gap(o=o)
    assert gap(o=55.,close=50.,atr=5.)  # one consistent adjusted market.
    with pytest.raises(ValueError):gap(ot=DECISION+np.timedelta64(1,'ns'))
    for absent in (None,np.datetime64('NaT')):
        with pytest.raises(ValueError):gap(ot=absent)
        with pytest.raises(ValueError):gap(dt=absent)


def test_gap_signed_inclusive_units_missing_atr_and_clock_errors():
    check_gap()


def test_gap_absolute_strict_and_zunits_mutations_caught(monkeypatch):
    real=S.gap_flag
    for variant in ('absolute','strict','percent','clock'):
        def bad(o,c,a,z,ot,dt,variant=variant):
            if variant=='clock':return True,'bad'
            if variant=='absolute':return real(c+abs(o-c),c,a,z,ot,dt)
            if variant=='percent':return real(o,c,a,z*100,ot,dt)
            value,reason=real(o,c,a,z,ot,dt)
            return (False if np.isfinite(a) and a>0 and (o-c)/a==z else value),reason
        with monkeypatch.context() as m:
            m.setattr(S,'gap_flag',bad)
            assert caught(check_gap)


def episode_fixture():
    days=np.datetime64('2020-12-29')+np.arange(5)
    b=np.array([0,1,1,1,0,1,1,0,1,1],bool);m=np.array([1,.5,.5,.5,1,1,1,1,.5,.5])
    return b,m,np.repeat(days,2),days,np.array([True,True,True,False,True]),np.array(['accepted','accepted','accepted','threshold','accepted'])


def check_episode():
    b,m,bd,dd,a,r=episode_fixture();q,m2,_=S.episode_filter(b,m,bd,dd,a,r)
    # First episode lacks completed day; second starts day2 using accepted day1;
    # third starts day4 using rejected day3 and cannot recover on allowed day4.
    assert q.tolist()==[False,False,False,False,False,True,True,False,False,False]
    assert np.array_equal(m,m2)


def test_episode_rejected_phase_no_midphase_open_and_multiplier_preserved(monkeypatch):
    check_episode()
    def each_bar(b,m,bd,dd,a,r):
        ix=np.searchsorted(dd,bd)-1;ok=(ix>=0)&a[np.maximum(ix,0)]
        return b&ok,m.copy(),np.full(len(b),'bad')
    monkeypatch.setattr(S,'episode_filter',each_bar)
    assert caught(check_episode)


def test_episode_lookup_is_strictly_previous_day_and_no_current_mutant(monkeypatch):
    b,m,bd,dd,a,r=episode_fixture()
    expected=S.episode_filter(b,m,bd,dd,a,r)[0]
    # Altering today's/future daily quality cannot change the episode admission today.
    for day in dd:
        altered=a.copy();altered[dd>=day]=~altered[dd>=day]
        got=S.episode_filter(b,m,bd,dd,altered,r)[0]
        assert np.array_equal(got[bd<=day],expected[bd<=day])
    real=S.episode_filter
    monkeypatch.setattr(S,'episode_filter',lambda b,m,bd,dd,a,r:real(b,m,bd+np.timedelta64(1,'D'),dd,a,r))
    assert caught(check_episode)


def test_passing_episode_no_place_reset_and_preserves_every_original_weight():
    b,m,bd,dd,a,r=episode_fixture();a[:]=True
    q,got,_=S.episode_filter(b,m,bd,dd,a,r)
    # Missing history at phase inception blocks that entire first phase,
    # even once yesterday's indicator becomes available on the following day.
    assert q.tolist()==[False,False,False,False,False,True,True,False,True,True]
    assert np.array_equal(got,m)
    assert not np.shares_memory(got,m)
    # Place changes have no input to the episode filter and cannot rearm rejection.
    rejected=S.episode_filter(b,m,bd,dd,~a,r)[0]
    assert not rejected.any()




def test_gap_first_h4_next_h1_and_current_atr_mutations_are_caught(monkeypatch):
    import test_trend_cel40_time as TM
    real=S.gap_for_bar;clock=S.timing_for_bar
    def wrong_next(mk,p,t,bar):
        def shifted(mk,t,bar):
            j,a,b,c=clock(mk,t,bar);return j+1,a,b,c
        with monkeypatch.context() as m:
            m.setattr(S,'timing_for_bar',shifted)
            return real(mk,p,t,bar)
    def wrong_h4(mk,p,t,bar):
        j,*_=clock(mk,t,bar);old=mk.bars['H1'][t].o[j]
        try:
            mk.bars['H1'][t].o[j]=mk.bars['H4'][t].o[bar]
            return real(mk,p,t,bar)
        finally:mk.bars['H1'][t].o[j]=old
    def wrong_today(mk,p,t,bar):
        j,ot,at,_=clock(mk,t,bar);db=mk.bars['D'][t]
        i=np.searchsorted(db.days,mk.bars['H4'][t].day[bar])
        return S.gap_flag(mk.bars['H1'][t].o[j],db.c[i-1],db.h[i]-db.l[i],p.q40_y/100,ot,at)
    for wrong in (wrong_next,wrong_h4,wrong_today):
        with monkeypatch.context() as m:
            m.setattr(S,'gap_for_bar',wrong)
            assert caught(TM.test_gap_uses_previous_completed_atr_and_first_daily_h1_open_only)
