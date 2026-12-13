"""Range/close-age known answers, actual phase changes and causal trade arrays."""
import copy
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
import cel_sel43 as S
import cel_grid43 as G
import cel_ref43 as REF
import cel_dannye as D
import oracle43 as O
from test_trend_cel import caught
from test_trend_cel43_reference import bundle43


def check_overlap():
    h=np.array([12,12,14,18,18,19,19.]);l=np.array([10,10,12,18,18,19,19.])
    for w in (1,2,3):
        got=S.range_overlap(h,l,w);want=O.overlap_values(h,l,w)
        assert np.allclose(got,[np.nan if x is None else x for x in want],equal_nan=True)
    assert S.range_overlap([10,10],[10,10],1)[1]==1
    assert S.range_overlap([10,11],[10,11],1)[1]==0
    assert S.range_overlap([13,15],[10,11],1)[1]==pytest.approx(.4)


def test_overlap_union_not_sumwidth_flat1_complete_transitions_and_mutations(monkeypatch):
    check_overlap();real=S.range_overlap
    for kind in ('flat0','sumwidth','partial'):
        def wrong(h,l,w,kind=kind):
            v=real(h,l,w).copy()
            if kind=='flat0':v[np.isfinite(v)&(v==1)]=0
            elif kind=='sumwidth':v*=.5
            else:v[:w]=0.
            return v
        with monkeypatch.context() as m:
            m.setattr(S,'range_overlap',wrong);assert caught(check_overlap)


def check_age():
    c=[100,110,105,110,108,107,106,110]
    for w in (1,3,5):
        assert np.allclose(S.latest_high_age(c,w),[np.nan if x is None else x for x in O.maximum_age(c,w)],equal_nan=True)
    assert S.latest_high_age(c,5)[4]==1
    assert np.isnan(S.latest_high_age([100]*4,5)).all()
    assert S.latest_high_age([100]*5,5)[4]==0


def test_last_tied_max_close_full_history_session_age_and_mutations(monkeypatch):
    check_age();real=S.latest_high_age
    for kind in ('first','ratio','partial'):
        def wrong(c,w,kind=kind):
            v=real(c,w).copy()
            for i in range(w-1,len(c)):
                window=np.array(c[i-w+1:i+1])
                if kind=='first':v[i]=w-1-np.argmax(window)
                if kind=='ratio':v[i]=c[i]/max(window)
            if kind=='partial':v[:w-1]=0
            return v
        with monkeypatch.context() as m:
            m.setattr(S,'latest_high_age',wrong);assert caught(check_age)


def test_b_c_equal_threshold_previous_completed_close_not_high_or_calendar_days():
    days=pd.bdate_range('2020-01-01',periods=140).values.astype('datetime64[D]')
    c=np.full(140,100.);c[60]=110;c[62]=110
    db=SimpleNamespace(days=days,o=c.copy(),h=np.full(140,1000.),l=np.full(140,1.),c=c)
    mk=SimpleNamespace(bars={'D':{'AFLT':db},'H4':{'AFLT':SimpleNamespace(day=days[[1,2,68,69,70,71,72]])}})
    pt=G.make43('G43C',63,5);b=np.array([1,1,0,1,1,1,1],bool);m=np.full(7,.5)
    dates,allowed,reasons,values=S.features(mk,pt,'AFLT')
    assert values[67]==5 and allowed[67] and values[68]==6 and not allowed[68]
    # phase begins day69 -> previous day68 -> age6 rejected, no revival.
    q,mm,_=S.phase_result(mk,pt,'AFLT',b,m)
    assert not q.any() and np.array_equal(mm,m)
    mk.bars['H4']['AFLT'].day=days[[1,2,67,68,69,70,71]]
    q,mm,_=S.phase_result(mk,pt,'AFLT',b,m)
    assert q.tolist()==[False,False,False,True,True,True,True]
    # Exact overlap Q=.5; current-day change must not alter admission.
    db.h[:]=13;db.l[:]=10;db.h[1::2]=14;db.l[1::2]=11;db.o[:]=12;db.c[:]=12
    pt=G.make43('G43B',10,50)
    assert np.all(S.features(mk,pt,'AFLT')[3][10:]==.5)
    assert S.features(mk,pt,'AFLT')[1][10:].all()


def test_missing_latest_global_interval_cannot_fallback_to_old_valid_window():
    b=bundle43(cash=False);r=REF.prepare_reference(b);ticker=D.TICKERS[0];day=r.days[100]
    assert REF.excess_flags(r,63,0)[0][99]
    r.present[100,16]=False;r.valid[100:102]=False;r.returns[100:102]=np.nan;r.cache.clear()
    # own last date deliberately sparse: global missing day100 must still win lookup.
    b.mk.bars['D'][ticker].days=r.days[:100]
    bars=SimpleNamespace(day=r.days[[99,101,102]])
    b.mk.bars['H4'][ticker]=bars
    q,_,why=S.phase_result(b.mk,G.make43('G43A',63,0),ticker,np.array([0,1,1],bool),np.ones(3))
    assert not q.any() and why[1]=='quotes'


def test_full_future_reference_tamper_position_prefix_weights_and_overnight():
    import cel_sel25 as A25
    import cel_metr as M
    from test_trend_cel43_integration import synthetic_timed_gate,synthetic_bundle_factory
    # This fixture has an explicit 2021 phase reset after full warm-up, so
    # phase rejection before history exists cannot make prefix checks vacuous.
    with D.gate():
        b=synthetic_bundle_factory(synthetic_timed_gate('vorota'),'vorota')
        a=REF.prepare_reference(b);bad=copy.deepcopy(b);r=REF.prepare_reference(bad)
    cut=np.datetime64('2023-01-03')
    r.returns[r.days>cut]=.5;r.rate_values[r.rate_days>cut]=.9;r.cache.clear()
    for db in bad.mk.bars['D'].values():
        keep=db.days>cut
        for field in ('o','h','l','c'):getattr(db,field)[keep]*=1.5
    active=False
    for pt in (G.make43('G43A',63,0),G.make43('G43B',10,75),G.make43('G43C',63,10)):
        p=A25.positions25(b.mk,pt,{});q=A25.positions25(bad.mk,pt,{})
        assert np.array([np.abs(p[t]) for t in D.TICKERS]).sum(axis=0).max()/17<=1+1e-12
        for t in D.TICKERS:
            bars=b.mk.bars['H4'][t];keep=bars.day<=cut
            assert np.array_equal(p[t][keep],q[t][keep]);active|=bool(np.any(p[t][keep]))
            x,y=[M.bar_series(bars,pos) for pos in (p[t],q[t])]
            prior=bars.days<cut
            for k in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(x[k][prior],y[k][prior])
    assert active
    # Accepted original phase preserves actual overnight/dividend/commission exactly.
    pt=G.make43('G43C',63,10);bars=b.mk.bars['H4']['AFLT'];base=np.zeros(len(bars.c),bool);base[300:330]=True
    q,m,_=S.phase_result(b.mk,pt,'AFLT',base,np.full(len(base),.5));assert q[300:330].all()
    bars.div=np.zeros(len(base));bars.div[310]=5
    x,y=[M.bar_series(bars,pos) for pos in (q*m,base*.5)]
    assert any(x['cost']>0) and any(x['g_close']>0)
    for k in ('pos','g_close','g_next','cost','entries'):assert np.array_equal(x[k],y[k])


def test_direct_current_day_and_daily_mask_mutations_cannot_revive_rejected_phase(monkeypatch):
    days=np.datetime64('2020-01-01')+np.arange(12)
    mk=SimpleNamespace(bars={'H4':{'AFLT':SimpleNamespace(day=days[[1,2,3,4,5,6,7,8]])}})
    allow=np.array([0,1,1,1,1,1,1,1,1,1,1,1],bool)
    monkeypatch.setattr(S,'features',lambda *args:(days,allow,np.where(allow,'accepted','threshold'),allow.astype(float)))
    b=np.array([1,1,1,0,1,1,0,1],bool);m=np.array([.5,.25,.5,.5,.25,.5,.5,.25])
    def check():
        for fam,x,y in [('G43A',63,0),('G43B',10,50),('G43C',63,5)]:
            q,mm,_=S.phase_result(mk,G.make43(fam,x,y),'AFLT',b,m)
            assert q.tolist()==[False,False,False,False,True,True,False,True]
            assert np.array_equal(mm,m)
    check();real=S.episode_filter
    def current(b,m,bd,dd,a,r):return real(b,m,bd,dd-np.timedelta64(1,'D'),a,r)
    with monkeypatch.context() as mp:
        mp.setattr(S,'episode_filter',current);assert caught(check)
    def daily(b,m,bd,dd,a,r):
        ix=np.searchsorted(dd,bd,side='left')-1
        return b&a[np.maximum(0,ix)],m.copy(),r[np.maximum(0,ix)]
    with monkeypatch.context() as mp:
        mp.setattr(S,'episode_filter',daily);assert caught(check)

