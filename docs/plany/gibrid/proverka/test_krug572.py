"""K575 synthetic audit; no market/source I/O."""
from itertools import combinations
from fractions import Fraction
from math import comb
import numpy as np
import pandas as pd
import pytest
import krug572 as m


def test_exact_last_position_tail():
    equality=False
    for M in range(2,9):
        for N in range(2,M+1):
            sets=list(combinations(range(1,M+1),N))
            ages=[M-max(v) for v in sets]
            for c in range(M-N+1):
                assert Fraction(sum(x>=c for x in ages),len(ages))==Fraction(comb(M-c,N),comb(M,N))
                assert m.pause(M,N,c)==int(2*sum(x>=c for x in ages)<=len(ages))
                equality|=2*comb(M-c,N)==comb(M,N)
    assert equality


def test_missing_not_short_and_all_events():
    assert m.pause(5,1,3)==-1
    assert m.pause(5,0,5)==-1
    assert m.pause(5,5,0)==0
    with pytest.raises(AssertionError):m.pause(3,2,2)
    with pytest.raises(AssertionError):m.pause(3.,2,0)


def synthetic_profile():
    return pd.DataFrame({'M':[4,4,4,np.nan,4,4],'N':[2]*6,'age':[0,2,2,np.nan,0,2]},index=pd.date_range('2015-02-01',periods=6))


def test_two_actual_adjacent_dates_and_unknown_gap():
    s=m.history(synthetic_profile())
    assert list(s.Z)==[0,1,1,-1,0,1]
    assert list(s.b)==[-1,2,3,-1,-1,2]
    q=pd.DataFrame({'ticker':['a']*3,'date':pd.to_datetime(['2015-02-03','2015-02-05','2015-02-06'])})
    z=m.assign({'a':s},q)
    assert list(z.b)==[2,-1,-1]
    assert (z.state_source<z.date).all()


def test_prefix_and_future_mutation():
    p=synthetic_profile();q=pd.DataFrame({'ticker':['a'],'date':[p.index[3]]})
    a=m.assign({'a':m.history(p)},q)
    b=m.assign({'a':m.history(p.iloc[:3])},q)
    changed=p.copy();changed.iloc[3:]=[100,2,50]
    c=m.assign({'a':m.history(changed)},q)
    pd.testing.assert_frame_equal(a,b);pd.testing.assert_frame_equal(a,c)


def test_target_boundaries_zero_and_drop():
    s={'a':m.history(synthetic_profile())}
    q=pd.DataFrame({'ticker':['a']*6,'date':[pd.Timestamp('2015-02-04')]*6,'tp':[pd.Timestamp('2015-02-06')]*6,'B':[1.]*6,'rv':[1.,2.,2.,0.,3.,3.],'target_jump':[1.,1.,1.01,0.,0.,3.],'drop_train':[False]*5+[True]})
    v=m.assign(s,q,True)
    assert list(v.kind)==[2,1,0,2,1,-1]
    new=q.copy();new.loc[:,'rv']=10.;new.loc[:,'target_jump']=0.
    pd.testing.assert_frame_equal(v[['b','a','state_source']],m.assign(s,new,True)[['b','a','state_source']])


def sample(t='a'):
    return pd.DataFrame({'ticker':[t]*24,'b':np.tile(np.arange(4),6),'kind':np.tile([0,1,2],8),'r':np.linspace(.2,3.,24)})


def test_single_name_empty_groups_and_probability_geometry():
    own=sample();donor=own.iloc[:0];a=m.parameters(own,donor)
    for (b,k),(p,t,x,y,d,c) in a.items():
        assert abs(p.sum()-1)<1e-12 and abs(t.sum()-1)<1e-12
        assert min(x,y,d)>0
        if k==63:np.testing.assert_array_equal(p,t)
        if k==5:assert p[0]/p[:2].sum()==pytest.approx(t[0]/t[:2].sum())
        if k==22:assert p[:2].sum()==pytest.approx(t[:2].sum())
        assert c.sum()==6
    absent=own.copy();absent.kind=2
    for (b,k),cell in m.parameters(absent,donor).items():
        assert np.isfinite(np.r_[cell[0],cell[1],cell[2:5]]).all()


def test_no_self_donor_and_leave_name_transfer():
    own=sample();other=sample('b')
    with pytest.raises(AssertionError):m.parameters(own,own)
    before=m.parameters(own,other)
    other.r*=7
    after=m.parameters(own,other)
    assert before[0,63][2]!=after[0,63][2]
    changed=own.copy();changed.ticker='b'
    with pytest.raises(AssertionError):m.parameters(changed,other)


def test_three_coordinates_changed_separately():
    own=sample();other=sample('b');other.kind=2
    cells=m.parameters(own,other)
    for b in range(4):
        P5,T,x,y,v,_=cells[b,5];P22,TT,xx,yy,vv,_=cells[b,22];P63,TTT,xxx,yyy,vvv,_=cells[b,63]
        np.testing.assert_array_equal(T,TT);np.testing.assert_array_equal(T,TTT);np.testing.assert_array_equal(P63,T)
        assert y==yy==yyy and v==vv==vvv
        # Component A/D split unchanged for P5, H probability unchanged for P22.
        assert P5[0]/(P5[0]+P5[1])==pytest.approx(T[0]/(T[0]+T[1]))
        assert P22[2]==T[2]


def test_exactly_empty_subgroup_inherits_parent():
    own=sample();own.b=0;other=own.iloc[:0]
    cells=m.parameters(own,other)
    for k in m.K:
        p,t,x,y,v,_=cells[1,k]
        np.testing.assert_array_equal(p,t);assert x==y
    own.kind=2;own.r=1.
    for cell in m.parameters(own,other).values():assert cell[2]==cell[3]==cell[4]==1.


def test_maturity_and_zero_are_distinct():
    q=pd.DataFrame({'date':pd.to_datetime(['2015-02-01']*3),'tp':pd.to_datetime(['2015-02-02','2015-02-03','2015-02-04']),'B':[1.]*3,'rv':[0.,1.,2.],'h':[1]*3,'ticker':['a']*3,'drop_train':[False]*3})
    cut=pd.Timestamp('2015-02-03');a=m.mature(q,cut)
    assert len(a)==1 and a.rv.item()==0
    changed=q.copy();changed.loc[1:,'rv']=999
    pd.testing.assert_frame_equal(a,m.mature(changed,cut))
    changed=q.copy();changed.loc[0,'drop_train']=True
    assert m.mature(changed,cut).empty


def test_guards_before_io():
    for end in ['2016-12-31','2018-12-31','2019-12-31','2026-03-02','2026-11-10']:
        with pytest.raises(AssertionError):m.read_raw(end)


def test_training_future_deletion_with_queries_held_fixed(monkeypatch):
    monkeypatch.setattr(m,'TICKERS',('a','b'));monkeypatch.setattr(m,'H',(1,))
    monkeypatch.setattr(m.clock.mass.prev.earlier,'legacy_fit',lambda p,c:{})
    monkeypatch.setattr(m.clock.mass.prev.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
    dates=pd.date_range('2015-02-01',periods=60)
    frames=[]
    for ticker in ('a','b'):
        y=np.resize([.5,2.,4.],60);jump=np.resize([0.,.5,3.],60)
        frames.append(pd.DataFrame(dict(ticker=ticker,date=dates,tp=dates+pd.Timedelta(days=1),h=1,B=1.,rv=y,target_jump=jump,kind=np.resize([2,1,0],60),b=np.arange(60)%4)))
    p=pd.concat(frames,ignore_index=True);cut=dates[35]
    query=p[p.date.ge(cut)].copy().reset_index(drop=True)
    expected=m.decide(query,m.fit(p,cut))
    # The query table remains unchanged, even though its corresponding history
    # rows are removed or relabelled. This avoids masking leaks by dropping queries.
    deleted=p[p.tp.lt(cut)].copy()
    mutated=p.copy();future=mutated.tp.ge(cut)
    mutated.loc[future,['rv','target_jump','kind','b']]=[1e9,1e9,0,3]
    for history in (deleted,mutated):
        actual=m.decide(query,m.fit(history,cut))
        for a,b in zip(expected,actual):np.testing.assert_array_equal(a,b)
