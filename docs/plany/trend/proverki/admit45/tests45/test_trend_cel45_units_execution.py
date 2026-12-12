"""Two masks, real selector wiring, held-money refusal and scalar cash oracle."""
import numpy as np
import pandas as pd
import pytest
import oracle45 as O
from fixtures45 import TICKERS,bars,market,market17
from adapter45 import module


@pytest.fixture
def G():return module('cel_grid45')
@pytest.fixture
def S():return module('cel_sel45')


def known_unit_market(end='2015-01-21'):
    global_days=pd.bdate_range('2014-01-01',end).values.astype('datetime64[D]')
    pre=pd.bdate_range('2014-01-01','2014-12-18').values.astype('datetime64[D]')
    post=pd.bdate_range('2015-01-20',end).values.astype('datetime64[D]')
    own=np.r_[pre,post];price=np.r_[np.linspace(.005,.0071,len(pre)),np.linspace(.79,1.1,len(post))]
    daily={t:bars(price,own) if t=='IRAO' else bars(np.ones(len(global_days))*100,global_days) for t in TICKERS}
    return market(daily)


def old_base_states(mk):
    result={}
    for t,b in mk.bars['H4'].items():
        on=np.zeros(len(b.c),bool)
        if t=='IRAO':on[100:]=True
        result[t]=(on,np.ones(len(b.c)))
    return result


def test_invalid_LEVEL_removed_before_percentile_not_high_rank(G,S):
    mk=known_unit_market();f=np.datetime64('2015-01-22')
    got=S.scores45(mk,G.make45('G45B',60,4),f)
    j=TICKERS.index('IRAO')
    assert np.isneginf(got[j])
    assert np.allclose(np.delete(got,j),.5,rtol=0,atol=1e-12)


def test_bad_USED_WPA_scalar_does_not_remove_correct_LEVEL_rank(G,S,monkeypatch):
    mk=known_unit_market('2015-12-01');ALLOC=module('cel_sel25')
    monkeypatch.setattr(ALLOC.S22,'states22',lambda mk,p,cache=None:old_base_states(mk))
    point=G.make45('G45B',50,4);f=np.datetime64('2015-12-01')
    got=S.scores45(mk,point,f)
    j=TICKERS.index('IRAO');assert np.isfinite(got[j])
    keys,firsts,ranks,oks=ALLOC.review25(mk,point,{})
    i=int(np.flatnonzero(np.asarray(firsts,dtype='datetime64[D]')==f)[0])
    assert not oks[i,j], 'selected cross-unit WPA scalar admitted'
    assert j in ranks[i], 'WPA scalar invalid wrongly excluded correct LEVEL from rank'


def test_old_WPA_min20_and_truncated504_unchanged(G,S):
    S38=module('cel_sel38');S37=module('cel_sel37')
    days=pd.bdate_range('2017-01-01',periods=90).values.astype('datetime64[D]')
    first=np.zeros(90,bool);first[-20:]=True;up=np.ones(90,bool)
    series={t:(days,first.copy(),up.copy()) for t in TICKERS}
    point=G.make45('G45B',60,2);f=days[-1]+np.timedelta64(1,'D')
    assert np.all(S38.wp_values(series,f,point)==1.)
    series[TICKERS[0]][1][-20]=False
    got=S38.wp_values(series,f,point)
    assert np.isnan(got[0]) and np.all(got[1:]==1.)


def controlled_allocator(monkeypatch,S):
    ALLOC=module('cel_sel25');S38=module('cel_sel38');S37=module('cel_sel37')
    full=market17(220);daily=full.bars['D']
    h4={t:bars([100.,100.,100.,100.],daily[t].days[-4:]) for t in TICKERS}
    mk=market(daily,h4);state={t:(np.ones(4,bool),np.ones(4)) for t in TICKERS}
    shadow=[]
    def fixed_shadow(mk,descriptor,cache=None):
        assert descriptor.name==O.C02 and descriptor.o('top')==3
        assert descriptor.wp_win==504 and descriptor.wp_level_pct==50
        shadow.append(descriptor.name);return {}
    def scores(mk,p,f,unit_level=None):
        if unit_level is not None:assert np.asarray(unit_level,bool).all()
        return np.arange(17,0,-1,dtype=float)
    monkeypatch.setattr(ALLOC.S22,'states22',lambda mk,p,cache=None:state)
    monkeypatch.setattr(S37,'wp_series',fixed_shadow)
    monkeypatch.setattr(S38,'wp_values',lambda series,f,p:np.ones(17))
    monkeypatch.setattr(S,'scores45',scores)
    monkeypatch.setattr(ALLOC.SEL4,'abs_flags',lambda mk,w:('known63',w))
    def absolute(mk,f,flags):
        assert flags==('known63',63)
        return np.ones(17,bool)
    monkeypatch.setattr(ALLOC.SEL4,'abs_pass',absolute)
    return ALLOC,mk,state,shadow,S38


@pytest.mark.parametrize('n',[2,4])
def test_N_changes_real_ticker_days_with_S50_cap(G,S,monkeypatch,n):
    ALLOC,mk,state,shadow,S38=controlled_allocator(monkeypatch,S)
    out=ALLOC.positions25(mk,G.make45('G45B',50,n),{})
    got=np.column_stack([out[t]/17 for t in TICKERS])
    assert np.allclose(got[:,:n],1/n,rtol=0,atol=1e-12)
    assert np.array_equal(got[:,n:],np.zeros((4,17-n)))
    assert np.all(got.sum(axis=1)<=1+1e-12)
    assert shadow and set(shadow)=={O.C02}


def test_p60_false_does_not_replace_first_ranked_slot(G,S,monkeypatch):
    ALLOC,mk,state,shadow,S38=controlled_allocator(monkeypatch,S)
    values=np.ones(17);values[0]=.55
    monkeypatch.setattr(S38,'wp_values',lambda series,f,p:values.copy())
    a=ALLOC.positions25(mk,G.make45('G45B',50,2),{})
    b=ALLOC.positions25(mk,G.make45('G45B',60,2),{})
    assert np.all(a[TICKERS[0]]>0) and np.all(a[TICKERS[1]]>0)
    assert not b[TICKERS[0]].any() and np.all(b[TICKERS[1]]==17/2)
    assert not b[TICKERS[2]].any(), 'replaced absent signal outside fixedN slots'


def test_frozen_mf_applied_after_weights_without_residual_redistribution(G,S,monkeypatch):
    ALLOC,mk,state,shadow,S38=controlled_allocator(monkeypatch,S)
    state[TICKERS[0]][1][:]=.5
    out=ALLOC.positions25(mk,G.make45('G45B',50,4),{})
    got=np.column_stack([out[t]/17 for t in TICKERS])
    assert np.allclose(got[:,0],.125,rtol=0,atol=1e-12)
    assert np.allclose(got[:,1:4],.25,rtol=0,atol=1e-12)
    assert np.allclose(got.sum(axis=1),.875,rtol=0,atol=1e-12)


def test_q45_actual_cash_refused_before_money_engine(G,S,monkeypatch):
    mk=known_unit_market();ALLOC=module('cel_sel25');M=module('cel_metr')
    monkeypatch.setattr(ALLOC.S22,'states22',lambda mk,p,cache=None:old_base_states(mk))
    point=G.make45('G45B',50,2)
    tk,keys,grid,held,mul=ALLOC.held_grid25(mk,point,{})
    j=TICKERS.index('IRAO');key=keys['IRAO'][-3];i=np.searchsorted(grid,key)
    assert held[i,j] and mul[i,j]>0,'fixture never held pre-unit cash'
    calls=[]
    def forbidden(*a,**kw):calls.append(True);raise AssertionError('cash engine reached before refusal')
    monkeypatch.setattr(M,'bar_series',forbidden)
    with pytest.raises(ValueError) as caught:ALLOC.positions25(mk,point,{})
    assert type(caught.value).__name__=='UnitPricingError'
    assert calls==[]


def test_close_next_cm_xc_dividend_and_fee_match_own_scalar_oracle():
    M=module('cel_metr');b=bars([100.,100.,90.,91.,92.],opening=[100.,100.,85.,90.,91.])
    b.div=np.array([0.,0.,8.7,0.,0.]);b.cm=np.array([1.,.5,1.,1.,1.]);b.xc=np.array([0.,1.,0.,0.,0.])
    state=np.array([1.,1.,0.,1.,0.])
    expected=O.money(b.c,b.o,state,b.div,b.cm,b.xc);got=M.bar_series(b,state)
    for key in ('pos','g_close','g_next','cost','entries'):
        assert np.allclose(got[key],expected[key],rtol=0,atol=1e-12)


def test_removed_unit_finance_UNKNOWN_not_zero(G,S,monkeypatch):
    mk=known_unit_market();ALLOC=module('cel_sel25')
    states=old_base_states(mk);states['IRAO'][0][:]=True
    monkeypatch.setattr(ALLOC.S22,'states22',lambda mk,p,cache=None:states)
    report=S.diagnostics(mk,G.make45('G45A',42,50),{})
    row=report['episode_diagnostics']['IRAO']['2015']
    assert row['unknown_finance_days']>0
    assert row['blocked_positive_pct'] is None
    assert not row['attribution_known'] and 'unit' in row['attribution_reason']
