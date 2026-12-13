"""Card45 original episode timing and immutable N3/p50 shadow contract."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
import oracle45 as O
from fixtures45 import bars,market,market17,close_from_losses
from adapter45 import module


@pytest.fixture
def G():return module('cel_grid45')
@pytest.fixture
def S():return module('cel_sel45')


@pytest.mark.parametrize('w',[42,84])
def test_tail_episode_cannot_reenter_after_later_feature_improves(G,S,w):
    db=bars(close_from_losses([.03]*3+[0.]*(w+7)))
    hb=bars(np.full(7,100.),db.days[w+1:w+8]);mk=market({'AFLT':db},{'AFLT':hb})
    base=np.array([1,1,1,1,0,1,1],bool);mult=np.array([0.,.5,1.,1.,0.,.5,1.])
    q,m,why=S.phase_result(mk,G.make45('G45A',w,75),'AFLT',base,mult)
    expected=O.phase(base,hb.day,db.days,O.tail(db.c,w),.75)
    assert np.array_equal(q,expected) and list(q)==[0,0,0,0,0,1,1]
    assert np.array_equal(m,mult)


def joint_market(w):
    n=150;low=np.ones(n)*99;high=np.ones(n)*101
    for k in range(81,n):low[k],high[k]=(99,100) if k%2 else (100,101)
    db=bars(np.full(n,100.),high=high,low=low)
    hb=bars(np.full(29,100.),db.days[81:110]);mk=market({'AFLT':db},{'AFLT':hb})
    base=np.ones(29,bool);base[25]=False
    return mk,db,hb,base


@pytest.mark.parametrize('w',[10,20])
@pytest.mark.parametrize('threshold',[50,75])
def test_joint_filters_share_original_start_and_k_not_daily_or_seat(G,S,w,threshold):
    mk,db,hb,base=joint_market(w);mult=np.ones(len(base));mult[:w+2]=0
    tail=O.tail(db.c,63);ov=O.overlap(db.h,db.l,w)
    expected=O.phase(base,hb.day,db.days,tail,.75,ov,threshold/100)
    q,m,why=S.phase_result(mk,G.make45('G45C',w,threshold),'AFLT',base,mult)
    assert not expected[:25].any() and expected[26:].all()
    assert np.array_equal(q,expected)
    assert np.array_equal(m,mult) and not q[25]


@pytest.mark.parametrize('family,x,y',[('G45A',42,50),('G45A',84,75),
    ('G45B',60,4),('G45C',10,50),('G45C',20,75)])
def test_exact_threshold_predicate_and_base_zero(G,S,monkeypatch,family,x,y):
    db=bars(np.full(140,100.));hb=bars(np.full(4,100.),db.days[-4:])
    mk=market({'AFLT':db},{'AFLT':hb});base=np.array([0,1,1,0],bool)
    tq=y/100 if family=='G45A' else .75
    monkeypatch.setattr(S,'tail_concentration',lambda c,w,return_valid=None:np.full(len(c),tq))
    monkeypatch.setattr(S,'overlap_feature',lambda h,l,w,pair_valid=None:np.full(len(h),y/100))
    q,m,why=S.phase_result(mk,G.make45(family,x,y),'AFLT',base,np.ones(4))
    assert np.array_equal(q,base)


@pytest.mark.parametrize('w',[42,84])
def test_current_own_day_cannot_complete_missing_feature_history(G,S,w):
    db=bars(np.linspace(100,101,w+1));hb=bars([100.],db.days[-1:])
    mk=market({'AFLT':db},{'AFLT':hb})
    q,_,why=S.phase_result(mk,G.make45('G45A',w,75),'AFLT',np.ones(1,bool),np.ones(1))
    assert not q[0] and 'history' in str(why).lower()


def test_own_sessions_not_global_calendar_length(G,S):
    days=np.datetime64('2017-01-02')+np.arange(85).astype('timedelta64[D]')*3
    db=bars(np.linspace(100,101,85),days);hb=bars([100.],days[-1:]+np.timedelta64(1,'D'))
    q,_,_=S.phase_result(market({'AFLT':db},{'AFLT':hb}),G.make45('G45A',84,50),'AFLT',np.ones(1,bool),np.ones(1))
    assert q[0]


def test_current_and_future_daily_changes_do_not_change_earlier_phase(G,S):
    mk,db,hb,base=joint_market(10);point=G.make45('G45C',10,50)
    q,_,_=S.phase_result(mk,point,'AFLT',base,np.ones(len(base)))
    bad=deepcopy(mk);cut=hb.day[10]
    for tf,per in bad.bars.items():
        for b in per.values():
            future=b.day>cut
            for key in ('c','o','h','l'):getattr(b,key)[future]*=10
    changed,_,_=S.phase_result(bad,point,'AFLT',base,np.ones(len(base)))
    assert np.array_equal(q[hb.day<=cut],changed[hb.day<=cut])


def test_unit_allow_is_not_position_and_phase_latches_until_original_zero(G,S,monkeypatch):
    days=pd.bdate_range('2014-01-01','2015-05-04').values.astype('datetime64[D]')
    db=bars(np.ones(len(days))*100,days)
    hd=np.array(['2014-12-17','2014-12-18','2015-01-20','2015-01-21','2015-01-22','2015-05-04'],dtype='datetime64[D]')
    hb=bars(np.ones(6)*100,hd);mk=market({'IRAO':db},{'IRAO':hb})
    base=np.array([0,1,1,1,0,1],bool)
    monkeypatch.setattr(S,'tail_concentration',lambda c,w,return_valid=None:np.zeros(len(c)))
    q,_,_=S.phase_result(mk,G.make45('G45A',42,75),'IRAO',base,np.ones(6))
    expected=O.phase(base,hd,days,np.zeros(len(days)),.75,allow=O.phase_allow('IRAO',base,hd))
    assert np.array_equal(q,expected) and list(q)==[0,1,0,0,0,1]


def test_shadow_uses_exact_C02_N3_p50_for_all_points(G,S,monkeypatch):
    calls=[];marker={'synthetic-shadow':object()}
    old=module('cel_sel37')
    def spy(mk,descriptor,cache=None):
        calls.append(descriptor)
        assert descriptor.name==O.C02 and descriptor.o('top')==3
        assert descriptor.wp_win==504 and descriptor.wp_level_pct==50
        for key in ('q45_kind','q44_kind','q43_kind'):assert not getattr(descriptor,key,'')
        return marker
    monkeypatch.setattr(old,'wp_series',spy)
    for point in G.dv_points():
        assert S.shadow_descriptor(point).name==O.C02
        assert S.wp_series45(object(),point,{}) is marker
    assert len(calls)==12


def test_B_phase_states_equal_across_N_and_threshold(G,S):
    mk=market17(220);t='AFLT';base=np.ones(220,bool);base[:80]=False;mult=np.ones(220)
    values=[]
    for p in (50,60):
        for n in (2,4):values.append(S.phase_result(mk,G.make45('G45B',p,n),t,base,mult)[:2])
    assert all(np.array_equal(values[0][j],v[j]) for v in values for j in (0,1))
    assert values[0][0][80:].all()
