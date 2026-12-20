"""Synthetic panels for the second half of the plan."""
import numpy as np
from test_book import fixture
from book import Scenario,exit_slot


def test_separate_exit_times():
    import rules79
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.market[120,5:7,3]=[99,98]
    p.close[120,0,5:9]=[96,94,97,101]
    r=rules79.rules(p)
    def slot(k):
        return exit_slot(p,120,0,r[k],4,Scenario())[0]
    assert [slot(k) for k in 'ABCD']==[9,7,8,19]
    p.market[120,5,3]=np.nan
    assert slot('B')==slot('C')==19


def test_one_budget_and_duplicate_alarms():
    import rules80
    n=np.array([[2,1,1],[0,0,0]])
    r=rules80.allocate(n,np.array([[3.9,3.2,2.1]]*2),np.array([[2,3,20]]*2),np.array([True,False]))
    assert all(r[k].sum()==1 for k in 'ABCD')
    assert [r[k][0,0] for k in 'ABCDE']==[0,1/3,1,.5,1]
    assert r['A'][0,1]==1


def test_group_and_cross():
    from rules81 import divide,rules
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.market[120,5,3]=99
    assert exit_slot(p,120,0,rules(p)['A'],4,Scenario())[0]==6
    w=divide(np.ones((1,17),bool))
    assert w[0,0]==1 and w[0,-1]==.5 and w[0,2]==1/3


def test_universe():
    from rules82 import weights
    l=np.arange(1.,18.)[None,:]
    e=np.isin(l,[1,15,17])
    w=weights(e,l,l>1)
    assert w['A'].sum()==1.5 and w['B'].sum()==1
    assert w['C'][0,0]==.75 and w['C'][0,-1]==.375
    assert w['D'][0,0]<.5


def test_overlap_and_maturity():
    import rules83
    a=rules83.allocations(np.array([1,1,0],bool),np.array([1,0,1],bool),True)
    assert a['C'].tolist()==[0,1,1] and a['A'].tolist()==[1,.5,.5]
    p=fixture()
    p.market=np.full((122,54,4),100.)
    r=rules83.rules(p)['A']
    for state,slot in ((1,19),(0,9)):
        r.anchor[120,0]=state
        assert exit_slot(p,120,0,r,3,Scenario(delay=1))[0]==slot


def test_boundary_liquidity():
    from rules84 import filters
    a=filters(np.array([2/3,1/3,.5]),np.array([.5,2,.5]),np.array([.5,.9,1.]))
    assert np.array_equal(np.stack([a[k] for k in 'ABC']),np.eye(3,dtype=bool))


def test_paths():
    from rules85 import filters
    d=np.array([[0,0,-4],[-1,-1,-1],[-1,-3,1]])
    z=filters(*d.T,d.sum(1),np.ones(3))
    assert np.array_equal(np.stack([z[k] for k in 'ABC']),np.eye(3,dtype=bool))


def test_calendar_break():
    import rules86
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:120,:,3]=p.close[:120,:,1]
    p.close[120,0,1:4]=[99,98,97]
    p.market[120,2]=np.nan
    r=rules86.rules(p)
    assert [r[k].accept[120,0] for k in 'ABCDF']==[False,True,True,True,True]


def test_third_strict_tie_and_age():
    from rules87 import third
    x=np.arange(123,dtype=float)[:,None]
    x[60:]=np.nan
    x[1]=0
    q=third(x)
    assert q[60,0]==q[120,0]==2
    assert np.isnan(q[59,0]) and np.isnan(q[121,0])


def test_beta_vs_cash():
    from rules88 import allocations
    z=np.arange(-8.,9.)[None,:]
    beta=np.ones_like(z)
    beta[0,0]=3
    w=allocations(z,z,beta)
    assert w['A'][0,0]==1 and w['B'][0,0]==.25 and w['C'][0,0]==.5


def test_matched_tie_and_veto():
    from rules89 import choose
    z=np.array([[-3,-1,-1,-.1]]*2)
    a,b,d=choose(z,np.array([[1,1,1,-1]]*2),np.array([[1,2,2,1],[1,3,3,1]]),1)
    assert a.sum()==b.sum()==1 and b[0,1] and d[0]==-1


def test_training_minimum():
    from rules90 import estimate
    x=np.array([[1,np.nan],[0,2],[2,1]])
    m,s=estimate(x,3)
    assert m[0]==1 and s[0]==1.4826 and np.isnan(s[1])


def test_expiry_before_retouch():
    import rules91
    from limit_order import route
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.low[120,0,3:5]=[97,96]
    p.close[120,0,3]=99
    p.market[120,3,3]=99
    r=rules91.rules(p)
    assert [route(p,120,0,3,r[k],1)[3] for k in 'ABCD']==['phase','depleted','follows','limit2']
    assert route(p,120,0,4,r['A'],1)[3]=='phase'


def test_group_transfer():
    from rules92 import select
    z=np.array([-3,-2,-1,-1.7])
    assert select(z,z<0,lambda j:z>=-2)==(0,1)
    assert select(z,z<0,lambda j:z>-1.7)==(0,None)


def test_partial_and_net():
    from book import execute
    from rules93 import rules
    p=fixture()
    p.close[:120,:,2]=p.close[:120,:,1]
    p.close[120,0,6]=99
    r=rules(p)
    rows=[execute(p,r[k],Scenario())[0] for k in 'ABC']
    assert rows[1]['partial']==rows[1]['q']//20*10>0
    p.volume[120,0,7]=10
    p.volume[120,0,19]=1e8
    assert execute(p,r['B'],Scenario())[0]['over_out']
    assert not execute(p,r['C'],Scenario())[0]['over_out']
    assert rows[2]['saved']>0 and rows[2]['partial']==0 and rows[2]['net']==rows[0]['net']


def test_shared_risk_ties():
    from rules94 import weights,prior
    x=np.array([[1,1,2,4]])
    w=weights(x,x<4)
    assert w.tolist()==[[.625,.625,.25,0]]
    assert prior(np.ones((123,1)))[-1,0]==120


def test_block_balance():
    from rules95 import draws
    a,b=draws(65,23)
    assert (a.sum(1)==0).all() and (b.sum(1)==0).all()


def test_priority_limited():
    from rules96 import priority
    r=np.array([[.2,.2,.1],[np.nan,.5,.3]])
    mask=np.array([[True,True,False],[True,False,False]])
    assert priority(mask,r).tolist()==[[True,False,False],[False,False,False]]


def test_switch_no_double():
    from rules97 import filters
    a=np.array([True,False,True])
    b=filters(a,~a,np.array([0,-1,1]),np.array([.4,.5,1]),np.ones(3))
    assert b['C'].tolist()==[True,True,False]
