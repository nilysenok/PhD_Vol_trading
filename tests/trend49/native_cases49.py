"""Desired-only anchor identity, common pool, final aggregate guard and actual money."""
import copy
import numpy as np
import pytest
from .fixtures_runtime49 import bundle49,make_market


@pytest.mark.parametrize('r',[0,1])
def test_teacher_pool_fixed17_over3_rotate_and_anchor_zero(api,r):
    safe=np.zeros((4,17),bool);mask=np.zeros_like(safe);mask[:,:3]=True
    safe[0,0]=True;safe[1,:2]=True;safe[2,:3]=True;safe[3,4]=True
    actual=api['S'].teacher_native49(safe,mask,r)
    want=np.zeros_like(actual)
    for i,k in enumerate((1,2,3,0)):
        if k:want[i,:k]=min(17/k,8.5) if r else 17/3
    np.testing.assert_array_equal(actual,want)
    assert np.count_nonzero(actual)>0  # common C02 pool remains useful when nA is zero
    combined=api['S'].affine_native49(np.zeros_like(actual),actual,1/3)
    np.testing.assert_array_equal(combined,actual*(1/3))
    assert np.max(actual.sum(axis=1)/17)<=1 and np.max(actual/17)<=.5


@pytest.mark.parametrize('r',[True,False,2,.0])
def test_teacher_budget_rejects_not_genuine_binary_int(api,r):
    a=np.zeros((2,17),bool)
    with pytest.raises(ValueError):api['S'].teacher_native49(a,a,r)


@pytest.mark.parametrize('alpha',[0.,1/3,2/3,1.])
def test_ordered_affine_exact_endpoints_and_nonalias(api,alpha):
    a=np.full((2,17),.1);b=np.full((2,17),.2)
    out=api['S'].affine_native49(a,b,alpha)
    want=a.copy() if alpha==0 else b.copy() if alpha==1 else np.add(a,np.multiply(np.float64(alpha),np.subtract(b,a)))
    np.testing.assert_array_equal(out,want)
    out[0,0]=7;assert a[0,0]==.1 and b[0,0]==.2


@pytest.mark.parametrize('suffix',['dv','raw'])
def test_actual_old48_native_bitidentity_and_no_standalone_money_guard(api,monkeypatch,suffix):
    bundle,_=bundle49(api,n=650);mk=bundle.market('dv') if suffix=='dv' else bundle.mk
    old=api['G48'].make48('G48A',2,1)
    if suffix=='raw':old=api['G48'].all_by_name48()[old.name[:-3]]
    # Old whole reference is actually safe/admissible and retains its real guard.
    reference=api['A48'].book_grid48(mk,old,{})
    point=api['G'].krug49()[0 if suffix=='dv' else 4]
    cash_real=api['U'].cash_issues44;money_real=api['M'].bar_series;calls=[]
    def cash(b,s,t):calls.append(('cash',t,np.asarray(s).copy()));return cash_real(b,s,t)
    def money(*a,**kw):calls.append(('money',));return money_real(*a,**kw)
    monkeypatch.setattr(api['U'],'cash_issues44',cash);monkeypatch.setattr(api['M'],'bar_series',money)
    actual=api['S'].anchor_native49(mk,point,{})
    np.testing.assert_array_equal(actual['native'],reference['native'])
    assert calls==[], 'desired-only anchor must not execute a standalone financial preflight'
    assert actual['common_mask'].dtype.kind=='b' and actual['common_mask'].shape==actual['native'].shape
    assert np.max(actual['common_mask'].sum(axis=1))<=3


def test_book_native_final_guard_delegates_real_actual_aggregate_only(api,monkeypatch):
    bundle,_=bundle49(api,n=650);mk=bundle.market('dv');point=api['G'].krug49()[2]
    real=api['U'].cash_issues44;calls=[]
    def cash(b,s,t):calls.append((t,np.asarray(s).copy()));return real(b,s,t)
    monkeypatch.setattr(api['U'],'cash_issues44',cash)
    out=api['S'].book_grid49(mk,point,{})
    expected=api['S'].affine_native49(out['books'][0],out['books'][1],2/3)
    np.testing.assert_array_equal(out['native'],expected)
    assert len(out['books'])==len(out['held'])==2 and len(out['anchor_internals']['books'])==2
    assert out['book_weights']==[1-2/3,2/3]
    assert len(calls)==len(out['tickers'])
    for t,s in calls:
        j=api['D'].TICKERS.index(t);ix=np.searchsorted(out['grid'],out['keys'][t])
        np.testing.assert_array_equal(s,out['native'][ix,j])
    for label,a in out['effective'].items():
        assert label in ('s','p','pp') and np.isfinite(a).all()
        assert (abs(a)/17<=.5+1e-9).all() and (abs(a).sum(axis=1)/17<=1+1e-9).all()


def test_foreign_union_events_freeze_teacher_phase_safe_mult(api):
    mk=make_market(api,n=270,omit=('AFLT',260,5));out=api['S'].book_grid49(mk,api['G'].krug49()[0],{})
    for t in out['tickers']:
        e=out['events'][t];teacher=api['S'].teacher49(mk,t,{})
        for name,key in [('teacher_j','j'),('teacher_phase','phase'),('teacher_safe','safe'),('teacher_mult','mult')]:
            np.testing.assert_array_equal(e[name],teacher[key])



def test_actual_one_money_fee_cm_lag_xc_and_dividend(api):
    mk=make_market(api,n=3);b=mk.bars['H4']['AFLT'];n=len(b.c)
    for name in ('o','h','l','c'):setattr(b,name,np.full(n,100.))
    b.cm=np.array([1.,.5,1.,1.,0.,1.]);b.xc=np.array([0.,1.,0.,0.,0.,0.]);b.div=np.array([0.,0.,1.,0.,0.,0.])
    a=np.zeros((n,17));t=np.zeros_like(a);a[:3,0]=8.5;t[3:,0]=8.5
    # Opposite rotations leave material aggregate unchanged at alpha=.5.
    final=api['S'].affine_native49(a,t,.5)[:,0]
    got=api['M'].bar_series(b,final)
    eff,p,pp=api['U'].effective44(b,final)
    cnt=np.bincount(b.didx,minlength=len(b.days))
    cost=.0005*np.bincount(b.didx,weights=np.abs(np.diff(p,prepend=0.)),minlength=len(b.days))
    np.testing.assert_array_equal(got['pos'],np.bincount(b.didx,weights=p)/cnt)
    np.testing.assert_array_equal(got['cost'],cost)
    ec=p*np.log1p(b.div/100.);en=pp*np.log1p(b.div/100.)
    np.testing.assert_array_equal(got['g_close'],np.bincount(b.didx,weights=ec))
    np.testing.assert_array_equal(got['g_next'],np.bincount(b.didx,weights=en))
    # No book-wise monetary averaging: real aggregate fee cannot charge the cancelled rotation.
    flat=copy.deepcopy(b);flat.cm=None;flat.xc=None;flat.div=None
    combined=api['M'].bar_series(flat,final)
    separate=(api['M'].bar_series(flat,a[:,0])['cost']+api['M'].bar_series(flat,t[:,0])['cost'])/2
    assert combined['cost'].sum()<separate.sum()


def test_real_money_router_calls_once_per_ticker_and_context(api,monkeypatch):
    bundle,_=bundle49(api,n=650);real=api['M'].bar_series;calls=[]
    def money(b,s,*a,**kw):calls.append((id(b),np.asarray(s).copy()));return real(b,s,*a,**kw)
    monkeypatch.setattr(api['M'],'bar_series',money)
    wc,wn=api['R13'].wides13(bundle,api['G'].krug49()[0])
    api['RUN'].validate_native49(wc,wn)
    assert len(calls)==17 and len({i for i,s in calls})==17
    assert wc.scale==wn.scale==17/3


def test_proper_raw_and_dv_market_identity_no_shared_cache_substitution(api,monkeypatch):
    bundle,_=bundle49(api,n=650);raw=bundle.mk;dv=bundle.market('dv');assert raw is not dv
    real=api['S'].S22.states22;seen=[]
    def states(mk,pt,cache=None):seen.append((id(mk),pt.tf));return real(mk,pt,cache)
    monkeypatch.setattr(api['S'].S22,'states22',states)
    shared={}
    for mk,pt in ((dv,api['G'].krug49()[0]),(raw,api['G'].krug49()[4])):
        api['S'].anchor_native49(mk,pt,shared)
        api['S'].teacher49(mk,'AFLT',shared)
    assert (id(raw),'H1') in seen and (id(dv),'H1') in seen
    assert (id(raw),'H4') in seen and (id(dv),'H4') in seen


def test_actual_needed_cash_issue_reports_combined_exposure_zero_not_needed(api):
    import pandas as pd
    mk=make_market(api,pd.to_datetime(['2015-01-19','2015-01-20','2015-01-21']))
    b=mk.bars['H4']['IRAO'];keys={'IRAO':api['S12'].bar_keys(b)};grid=keys['IRAO']
    a=np.zeros((len(grid),17));t=np.zeros_like(a);t[:,api['D'].TICKERS.index('IRAO')]=8.5
    final=api['S'].affine_native49(a,t,1/3)
    with pytest.raises(api['A48'].UnitRefusal48) as error:
        api['A48']._guard(mk,['IRAO'],keys,grid,final)
    record=api['A48'].validate_refusal48(error.value.record,True)
    assert record['needed'] is True
    assert all(v['exposure']==8.5*(1/3) for v in record['evidence']['issues'])
    zero=api['A48']._guard(mk,['IRAO'],keys,grid,np.zeros_like(final))
    assert all(not np.any(v) for v in zero.values())


@pytest.mark.parametrize('last_cm,refuse',[(1.,False),(3.,True)])
def test_last_cm_target_cap_before_any_real_money(api,monkeypatch,last_cm,refuse):
    """Controlled desired inputs; actual final49 guard must inspect s as well as p/pp.
    No claim that these forced books are the actual A strategy result.
    """
    mk=make_market(api,n=260);S=api['S'];pt=api['G'].krug49()[0]
    base=S.anchor_native49(mk,pt,{})
    desired=np.zeros_like(base['native']);desired[-1,0]=8.5
    controlled=copy.deepcopy(base);controlled['native']=desired
    controlled['internals']['native']=desired.copy()
    controlled['internals']['books']=[desired.copy(),desired.copy()]
    controlled['internals']['held']=[desired>0,desired>0]
    controlled['common_mask']=np.zeros_like(desired,bool);controlled['common_mask'][-1,0]=True
    # These are signal/native input seams, never a validator or a successful verdict stub.
    monkeypatch.setattr(S,'anchor_native49',lambda *a,**kw:copy.deepcopy(controlled))
    monkeypatch.setattr(S,'teacher_native49',lambda safe,mask,r:np.zeros_like(desired))
    b=mk.bars['H4']['AFLT'];b.cm=np.ones(len(b.c));b.cm[-1]=last_cm
    money=[];real_money=api['M'].bar_series
    def counted(*a,**kw):money.append(1);return real_money(*a,**kw)
    monkeypatch.setattr(api['M'],'bar_series',counted)
    if refuse:
        with pytest.raises(ValueError):S.book_grid49(mk,pt,{})
    else:
        actual=S.book_grid49(mk,pt,{})
        np.testing.assert_array_equal(actual['native'],np.add(desired,np.multiply(np.float64(1/3),np.subtract(np.zeros_like(desired),desired))))
        assert actual['effective']['s'][-1,0]<=8.5
    assert money==[]
