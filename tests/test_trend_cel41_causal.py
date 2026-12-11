"""Original phases, previous-day quality and market/parameter cache isolation."""

def test_accepted_overnight_episode_retains_gap_dividend_commission_and_no_late_entry():
    import cel_sel41 as S
    import cel_grid41 as G
    import cel_metr as M
    from test_trend_cel40_time import hourly40
    h,days=hourly40(40);mk=from_hourly(h);pt=G.make41('G41A',14,50)
    b=mk.bars['H4']['AFLT'];start=30*3;later=32*3
    base=np.zeros(len(b.c),bool);base[start:36*3]=True
    mult=np.full(len(base),.5)
    # Large gap on a later day rejects NEW phases only, not the held phase.
    first=np.flatnonzero(mk.bars['H1']['AFLT'].day==b.day[later])[0]
    mk.bars['H1']['AFLT'].o[first]+=50
    q,m=S.filter_states(mk,pt,{'AFLT':(base,mult)})['AFLT']
    assert np.array_equal(q,base) and np.array_equal(m,mult)
    b.o[later]+=50;b.c[later]+=50;b.div=np.zeros(len(b.c));b.div[later]=5
    wanted=M.bar_series(b,base*mult);got=M.bar_series(b,q*m)
    for key in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(got[key],wanted[key])
    assert wanted['cost'].sum()>0 and np.abs(wanted['g_close']).sum()>0
import copy
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
import cel_sel41 as S
import cel_grid41 as G
import cel_dannye as D
from test_trend_cel import caught
from test_trend_cel40_time import from_hourly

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






def cache_markets():
    n=180;i=np.arange(n);days=np.datetime64('2020-01-01')+i
    markets=[]
    for direction in (-1,1):
        c=100*np.exp(direction*(.001*i+.00001*i*i));o=c*np.exp(-direction*.002)
        db=SimpleNamespace(o=o,c=c,h=np.maximum(o,c)*1.01,l=np.minimum(o,c)*.99,days=days)
        markets.append(SimpleNamespace(bars={'D':{'AFLT':db},'H4':{'AFLT':SimpleNamespace(day=np.repeat(days,2))}}))
    return markets


def check_cache():
    raw,dv=cache_markets();cache={};changed=set()
    for p in G.dv_points()+G.dv_points()[::-1]:
        for mk in (raw,dv,raw):
            expected=S.daily_flags(mk.bars['D']['AFLT'],p)
            actual=S.daily_for_market(mk,p,'AFLT',cache)
            assert all(np.array_equal(a,b,equal_nan=True) if a.dtype.kind=='f' else np.array_equal(a,b) for a,b in zip(expected,actual))
        if not np.array_equal(S.daily_flags(raw.bars['D']['AFLT'],p)[0],S.daily_flags(dv.bars['D']['AFLT'],p)[0]):changed.add(p.q41_kind)
    assert changed=={'rsi','accel','ido'}


def test_raw_dv_reverse_parameter_order_and_shared_cache_mutation(monkeypatch):
    check_cache();saved={}
    def wrong(mk,p,t,cache=None):
        key=(p.q41_kind,p.q41_x,p.q41_y)
        if key not in saved:saved[key]=S.daily_flags(mk.bars['D'][t],p)
        return saved[key]
    monkeypatch.setattr(S,'daily_for_market',wrong)
    assert caught(check_cache)


def test_all_three_filters_change_days_and_preserve_original_m_without_midphase_reentry():
    raw,dv=cache_markets();days=raw.bars['D']['AFLT'].days
    base=np.tile([0,1,1,1],90).astype(bool);mult=np.tile([1.,.5,.5,.5],90)
    for fam,(_,ws,qs) in G.SPECS.items():
        p=G.make41(fam,ws[0],qs[0]);answers=[]
        for mk in (raw,dv):
            allowed,_,_=S.daily_flags(mk.bars['D']['AFLT'],p)
            expected=[];accepted=False
            for i,on in enumerate(base):
                if on and (i==0 or not base[i-1]):
                    j=np.searchsorted(days,mk.bars['H4']['AFLT'].day[i])-1
                    accepted=bool(j>=0 and allowed[j])
                expected.append(bool(on and accepted))
                if not on:accepted=False
            q,m=S.filter_states(mk,p,{'AFLT':(base,mult)},{})['AFLT']
            assert np.array_equal(q,expected) and np.array_equal(m,mult)
            answers.append(q)
        assert answers[1].sum()>0 and answers[1].sum()>answers[0].sum()


def test_current_daily_valid_ohlc_mutation_cannot_change_previous_lookup():
    raw,dv=cache_markets();days=dv.bars['D']['AFLT'].days
    i=140;base=np.array([0,1,1],bool);bars=np.array([days[i-1],days[i],days[i]])
    mk=copy.deepcopy(dv);mk.bars['H4']['AFLT'].day=bars
    for p in G.dv_points():
        expected=S.filter_states(mk,p,{'AFLT':(base,np.ones(3))},{})['AFLT']
        changed=copy.deepcopy(mk);db=changed.bars['D']['AFLT']
        for key in ('o','h','l','c'):getattr(db,key)[i:]*=2
        actual=S.filter_states(changed,p,{'AFLT':(base,np.ones(3))},{})['AFLT']
        assert all(np.array_equal(a,b) for a,b in zip(expected,actual))

def test_full_positions_prefix_survives_intraday_later_h1_and_future_references():
    import cel_sel25 as A25
    import cel_grid41 as G
    import cel_metr as M
    days=pd.bdate_range('2020-01-02',periods=210);rng=np.random.default_rng(140)
    frames=[]
    for j,t in enumerate(D.TICKERS):
        c=100*np.exp(np.cumsum(.0025+.01*rng.normal(size=len(days))))
        for hr in range(9):
            value=c*(1+.00001*hr)
            frames.append(pd.DataFrame(dict(ticker=t,datetime=days+pd.Timedelta(hours=10+hr),
                            open=value,high=value*1.001,low=value*.999,close=value,volume=1.)))
    h=pd.concat(frames,ignore_index=True).sort_values(['ticker','datetime']).reset_index(drop=True)
    mk=from_hourly(h);boundary=days[190]+pd.Timedelta(hours=13)
    badh=h.copy();future=badh.datetime>boundary
    badh.loc[future,['open','high','low','close']]*=1.3
    bad=from_hourly(badh)
    # Provenance uses real altered frames, never an invented timestamp flag.
    bad.rate.loc[bad.rate.index>boundary.normalize()]=.9
    idxdates,idxclose=bad.ref['idx'];idxclose[idxdates>np.datetime64(boundary.date())]*=3
    for db in bad.bars['D'].values():db.fmkt[db.days>np.datetime64(boundary.date())]=-1
    active=False
    for p in (G.make41('G41A',14,50),G.make41('G41B',21,0),G.make41('G41C',21,0)):
        a,b=A25.positions25(mk,p,{}),A25.positions25(bad,p,{})
        for positions in (a,b):
            assert (np.abs(np.array([positions[t] for t in D.TICKERS])).sum(axis=0)/17).max()<=1+1e-9
        for t in D.TICKERS:
            clock=mk.ref['time40'][t]
            keep=clock['signal_last_ts']<=np.datetime64(boundary)
            assert np.array_equal(a[t][keep],b[t][keep])
            active |= bool(np.any(a[t][keep]))
            old=M.bar_series(mk.bars['H4'][t],a[t]);new=M.bar_series(bad.bars['H4'][t],b[t])
            prior=mk.bars['H4'][t].days<np.datetime64(boundary.date())
            for k in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(old[k][prior],new[k][prior])
    assert active
