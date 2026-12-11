"""Own rank and temporal phase oracles, original unfiltered WPA shadow."""
from math import exp, log
from copy import deepcopy
import numpy as np
import pytest
from adapter44 import module
from fixtures44 import bars,market
from oracle44 import percentile_mean,giveback

G=module('cel_grid44')
S=module('cel_sel44')
D=module('cel_dannye')


def rank_market(n=130):
    out={}
    for j,t in enumerate(D.TICKERS):
        # Return126 ordering is opposite to return63 for several names.
        path=np.ones(n)*100
        path[:n-126]=50+j*6
        path[n-64:]=np.linspace(140-j*3,100+j,n-(n-64))
        out[t]=bars(path)
    return market(out)


@pytest.mark.parametrize('length',[63,126])
def test_rank_own_midplaces_and_past_only(length):
    mk=rank_market();p=G.make44('G44A',4,length)
    f=mk.bars['D'][D.TICKERS[0]].days[-1]+np.timedelta64(1,'D')
    hh=[];mom=[]
    for t in D.TICKERS:
        c=mk.bars['D'][t].c
        hh.append(c[-1]/max(c[-126:]))
        mom.append(log(c[-1]/c[-1-length]))
    expected=percentile_mean(hh,mom)
    assert np.allclose(S.scores44(mk,p,f),expected,atol=1e-12,rtol=0)
    bad=deepcopy(mk)
    for db in bad.bars['D'].values():
        for key in ('c','o','h','l'):
            setattr(db,key,np.r_[getattr(db,key),100000.])
        db.day=db.days=np.r_[db.day,f]
    # Current review-day OHLC is excluded from all rank components.
    assert np.allclose(S.scores44(bad,p,f),expected,atol=1e-12,rtol=0)


def test_rank126_requires127_prior_close_and_does_not_change_abs63():
    mk=rank_market(126);p=G.make44('G44A',5,126)
    f=mk.bars['D'][D.TICKERS[0]].days[-1]+np.timedelta64(1,'D')
    assert np.isneginf(S.scores44(mk,p,f)).all()
    # The descriptor's old absolute-momentum components are inherited exactly.
    for name in ('am','lm','sel','wp','wp_win','wp_level_pct'):
        if hasattr(G.BASE,name):assert getattr(p,name)==getattr(G.BASE,name)


def test_rank63_and126_can_change_composite_order():
    mk=rank_market();f=mk.bars['D'][D.TICKERS[0]].days[-1]+np.timedelta64(1,'D')
    a=S.scores44(mk,G.make44('G44A',4,63),f)
    b=S.scores44(mk,G.make44('G44A',4,126),f)
    assert not np.array_equal(a,b)


@pytest.mark.parametrize('window',[63,126])
def test_tail_phase_rejected_until_original_zero_then_rechecked(window):
    close=[100.]
    for i in range(window+9):
        close.append(close[-1]*exp(-.01 if i<3 else 0))
    db=bars(close)
    hb=bars(np.ones(7)*100,db.days[window+1:window+8])
    mk=market({'AFLT':db},{'AFLT':hb})
    base=np.array([1,1,1,1,0,1,1],bool);mult=np.array([.5,1,1,0,1,.5,1])
    p=G.make44('G44C',window,75)
    q,m,reasons=S.phase_result(mk,p,'AFLT',base,mult)
    assert list(q)==[0,0,0,0,0,1,1]
    assert reasons[0]=='threshold'
    assert np.array_equal(m,mult)


def test_tail_rejects_insufficient_previous_history_even_with_full_current_day():
    db=bars(np.linspace(100,101,64));hb=bars([100],db.days[-1:])
    p=G.make44('G44C',63,50)
    q,m,reasons=S.phase_result(market({'AFLT':db},{'AFLT':hb}),p,'AFLT',np.ones(1,bool),np.ones(1))
    assert not q[0] and reasons[0]=='history'


def test_tail_past_own_sessions_not_global_calendar_length():
    db=bars(np.linspace(100,101,64))
    db.days=db.day=np.datetime64('2017-01-01')+np.arange(64).astype('timedelta64[D]')*3
    hb=bars([100],db.days[-1:]+np.timedelta64(1,'D'))
    q,_,reasons=S.phase_result(market({'AFLT':db},{'AFLT':hb}),G.make44('G44C',63,50),'AFLT',np.ones(1,bool),np.ones(1))
    assert q[0] and reasons[0]=='accepted'


def test_giveback_uses_H4_close_not_high_and_ignores_seat():
    hb=bars([100,106,104,102,111]);hb.h[:]=10000
    mk=market({'AFLT':bars([100]*5)},{'AFLT':hb})
    p=G.make44('G44B',2,50);base=np.ones(5,bool);mult=np.ones(5)
    q,_,_=S.phase_result(mk,p,'AFLT',base,mult)
    assert np.array_equal(q,giveback(hb.c,base,2,50))
    assert list(q)==[1,1,1,0,0]


def test_WPA_shadow_is_exact_legacy_C02_not_filtered_new_point(monkeypatch):
    calls=[];sentinel=object()
    def spy(mk,descriptor,cache):
        calls.append(descriptor)
        return sentinel
    monkeypatch.setattr(S.S37,'wp_series',spy)
    for p in G.dv_points():
        assert S.wp_series44(object(),p,{}) is sentinel
        assert calls[-1].name==G.CONTROL
        assert getattr(calls[-1],'q44_kind','')==''
        assert calls[-1].wp_win==504 and calls[-1].wp_level_pct==50


def test_test_catches_current_day_tail_lookahead_mutation(monkeypatch):
    orig=S.phase_result
    def mutant(mk,pt,t,b,m,cache=None):
        q,z,r=orig(mk,pt,t,b,m,cache)
        return np.ones(len(q),bool),z,np.full(len(q),'accepted')
    monkeypatch.setattr(S,'phase_result',mutant)
    with pytest.raises(AssertionError):
        test_tail_rejects_insufficient_previous_history_even_with_full_current_day()


def controlled_allocator(monkeypatch):
    import cel_sel25 as ALLOC
    import cel_sel38 as WPA
    daily={t:bars(np.linspace(100,120,130)) for t in D.TICKERS}
    h4={t:bars([100,106,102,111],daily[t].days[-4:]) for t in D.TICKERS}
    mk=market(daily,h4);mk.cal={'D':daily[D.TICKERS[0]].days}
    state={t:(np.ones(4,bool),np.ones(4)) for t in D.TICKERS}
    monkeypatch.setattr(ALLOC.S22,'states22',lambda mk,p,cache=None:state)
    calls=[]
    def fixed_shadow(mk,descriptor,cache=None):
        calls.append(descriptor.name)
        assert descriptor.name==G.CONTROL
        return {'synthetic-shadow':True}
    monkeypatch.setattr(S.S37,'wp_series',fixed_shadow)
    monkeypatch.setattr(WPA,'wp_values',lambda series,f,p:np.ones(17))
    monkeypatch.setattr(ALLOC.SEL4,'abs_flags',lambda mk,w:('absolute-window',w))
    def absolute(mk,f,flags):
        assert flags==('absolute-window',63)
        return np.ones(17,bool)
    monkeypatch.setattr(ALLOC.SEL4,'abs_pass',absolute)
    rank=np.arange(17,0,-1,dtype=float)
    old_scores=ALLOC.scores25
    def fixed_scores(mk,p,f,level=None):
        if level is not None:
            assert np.asarray(level).shape==(17,)
            assert np.asarray(level,dtype=bool).all()
        return rank.copy()
    monkeypatch.setattr(S,'scores44',fixed_scores)
    monkeypatch.setattr(ALLOC,'scores25',lambda mk,p,f:rank.copy() if p.q44_kind!='rank' else old_scores(mk,p,f))
    return ALLOC,mk,calls


@pytest.mark.parametrize('places',[4,5])
def test_real_allocator_wiring_N_changes_ticker_days_not_only_scale(monkeypatch,places):
    ALLOC,mk,calls=controlled_allocator(monkeypatch)
    pos=ALLOC.positions25(mk,G.make44('G44A',places,126),{})
    values=np.column_stack([pos[t]/17 for t in D.TICKERS])
    assert np.allclose(values[:,:places],1/places,rtol=0,atol=1e-12)
    assert np.array_equal(values[:,places:],np.zeros((4,17-places)))
    assert np.all(values.sum(axis=1)<=1+1e-12)
    assert calls and set(calls)=={G.CONTROL}


def test_real_allocator_wiring_B_latch_removes_real_days_before_seats(monkeypatch):
    ALLOC,mk,calls=controlled_allocator(monkeypatch)
    pos=ALLOC.positions25(mk,G.make44('G44B',2,50),{})
    values=np.column_stack([pos[t]/17 for t in D.TICKERS])
    assert np.allclose(values[:2,:3],1/3,rtol=0,atol=1e-12)
    assert np.array_equal(values[2:],np.zeros((2,17)))
    assert calls and set(calls)=={G.CONTROL}
