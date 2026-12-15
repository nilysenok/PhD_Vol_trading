"""Synthetic K578: conditional permutation identities, masks and fixed queries."""
from fractions import Fraction
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
import krug575 as m


def test_small_masks_two_conditional_expectations():
    for maskbits in range(1,32):
        valid=np.array([(maskbits>>j)&1 for j in range(5)],bool)
        N=int(valid.sum());where=np.flatnonzero(valid);edge=valid[:-1]&valid[1:];e=int(edge.sum())
        if e==0:continue
        D=np.zeros(5,int);D[where[::2]]=1;d=int(D[valid].sum())
        for a in range(N+1):
            overlaps=[];pairs=[]
            for selected in combinations(where,a):
                A=np.zeros(5,int);A[list(selected)]=1
                _,z=m.states(D,np.ones(5,int),A,valid)
                overlaps.append(z['m']);pairs.append(int((A[:-1]*A[1:])[edge].sum()))
            assert Fraction(sum(overlaps),len(overlaps))==Fraction(d*a,N)
            assert Fraction(sum(pairs),len(pairs))==Fraction(e*a*(a-1),N*(N-1))


def test_order_reversal_preserves_mask_but_flips_lead():
    C=np.array([1,0,1,1,0]);B=np.array([1,1,1,0,0]);A=np.array([0,1,0,1,1]);valid=np.array([1,1,0,1,1],bool)
    x,v=m.states(C,B,A,valid);xx,w=m.states(C[::-1],B[::-1],A[::-1],valid[::-1])
    assert v['lead']==-w['lead'] and v['lead']!=0
    assert x[0]==xx[0] and x[2]==xx[2]


def test_gaps_do_not_create_edges():
    x,d=m.states([1,1,1],[1,1,1],[1,1,1],[1,0,1]);assert np.isnan(x).all() and d['N']==2 and d['e']==0
    x,d=m.states([1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,0,1]);assert d['e']==1 and d['pairs']==1
    assert x[0]==x[2]==0  # equal to their conditional expectations, strict comparison


def price_panels(C,B,A):
    out=[]
    for states,direction in [(C,1),(B,-1),(A,-1)]:
        n=len(states);p=np.full((1,51),np.nan);p[0,:n+1]=100+np.r_[0,np.cumsum(np.where(np.asarray(states),direction,-direction))]
        out.append(p)
    return out


def test_prices_and_mirror_not_boolean_complement():
    arrays=price_panels([1,0,1],[1,0,0],[0,1,0]);a=m.market_features(arrays)
    x,d=m.states([1,0,1],[1,0,0],[0,1,0],np.ones(3,bool))
    t,_=m.states([0,1,0],[0,1,1],[1,0,1],np.ones(3,bool))
    np.testing.assert_array_equal(a[0,:3],x);np.testing.assert_array_equal(a[0,3:6],t)
    flat=[np.full((1,51),100.) for _ in range(3)]
    z=m.market_features(flat);np.testing.assert_array_equal(z[0,:6],0);assert z[0,6]==50 and z[0,7]==49
    one=[np.full((1,51),np.nan) for _ in range(3)]
    for p in one:p[0,:2]=100
    z=m.market_features(one);assert np.isnan(z[0,:6]).all() and z[0,6]==1 and z[0,7]==0


def test_price_units_and_strict_zero_direction():
    panels=price_panels([1,0,1,1],[0,0,1,0],[1,0,0,1]);a=m.market_features(panels)
    np.testing.assert_array_equal(a,m.market_features([p*k for p,k in zip(panels,[1e4,.001,5])]))
    panels[1][0,2]=panels[1][0,1]
    out=m.market_features(panels);assert np.isfinite(out[0,:6]).all()


def test_stock_calendar_not_previous_valid_external_day():
    days=pd.date_range('2015-03-01',periods=4)
    values=np.tile([0,1,0,1,0,1,4,3.],(4,1));values[1,:]=np.nan
    tab=pd.DataFrame(values,index=days,columns=m.FIELDS)
    q=pd.DataFrame({'ticker':['a','a'],'date':[days[2],days[3]],'B':[1.,1.]})
    x=m.append({'a':tab},q)
    assert x.loc[0,list(m.FIELDS)].isna().all()  # last personal day had no market coverage
    assert x.feature_source.iloc[0]==days[1]
    assert x.x5.iloc[1]==0 and x.feature_source.iloc[1]==days[2]
    cut=days[3];b=m.append({'a':tab[tab.index<cut]},q)
    pd.testing.assert_frame_equal(x,b)
    changed=tab.copy();changed.loc[cut:]=999
    pd.testing.assert_frame_equal(x,m.append({'a':changed},q))


def test_balanced_preserves_mean_empty_groups_zero_targets():
    z=np.array([.5,1.,2.,5.,4.]);x=np.array([0,0,0,1,1])
    a=m.balanced(z,x)
    assert abs(np.dot(a['counts'],a['values'])/len(z)-z.mean())<1e-14
    expected=6/(6+22*5)
    np.testing.assert_allclose(a['values'],z.mean()+expected*(np.array([z[x==0].mean(),z[x==1].mean()])-z.mean()),rtol=1e-14)
    a=m.balanced(z,np.zeros(5,int));np.testing.assert_array_equal(a['values'],z.mean());assert a['contrast']==0
    a=m.balanced(np.zeros(5),x);assert a['mean']==0;np.testing.assert_array_equal(a['values'],1.)
    with pytest.raises(AssertionError):m.balanced(np.array([-1.,2]),np.array([0,1]))


def test_fit_future_removal_fixed_queries(monkeypatch):
    monkeypatch.setattr(m,'H',(1,));monkeypatch.setattr(m,'TICKERS',('a',))
    monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
    monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    days=pd.date_range('2015-02-01',periods=70);y=np.resize([0.,2.,5.],70)
    p=pd.DataFrame(dict(ticker='a',date=days,tp=days+pd.Timedelta(days=1),h=1,B=1.,rv=y,target_jump=np.minimum(.1,y),e=1.,N=2.))
    for k in m.K:p[f'x{k}']=np.arange(70)%2;p[f't{k}']=1-np.arange(70)%2
    cut=days[40];query=p[p.date.ge(cut)].copy().reset_index(drop=True)
    expected=m.predict(query,m.fit(p,cut),True)
    changed=p.copy();changed.loc[changed.tp.ge(cut),['B','rv','target_jump','e']]=[1e3,1e8,1e8,0]
    for history in [changed,p[p.tp.lt(cut)]]:
        result=m.predict(query,m.fit(history,cut),True)
        for a,b in zip(expected,result):np.testing.assert_array_equal(a,b)
    missing=query.copy();cols=['x5','x22','x63','t5','t22','t63'];missing[cols]=missing[cols].astype(float);missing.loc[:,cols]=np.nan;missing.e=0
    P,D,I,T,V,ready=m.predict(missing,m.fit(p,cut))
    assert not ready.any()
    for a in [P,T,V]:np.testing.assert_array_equal(a,np.repeat(I[:,None],3,1))


def test_before_permission_no_real_io():
    for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
        with pytest.raises(AssertionError):m.read_raw(end)
        with pytest.raises(AssertionError):m.markets(end)
