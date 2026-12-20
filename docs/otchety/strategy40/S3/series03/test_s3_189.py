import numpy as np
from livecheck3 import market,author70,peer70
from nightcheck import check
import gate189,detail3


def uniform():
    d=market()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    return d


def test_future():
    d=market()
    check(189,d)
    expected=detail3.twice(189,d)
    for i in [12,16,85]:
        clip={k:v[:i+1].copy() for k,v in d.items()}
        clip['hour_k'][i]=False
        for group,refs in zip(detail3.twice(189,clip),expected):
            for k,v in group.items():
                np.testing.assert_array_equal(v,refs[k][:i+1])


def test_reset():
    d=uniform()
    d['hour_k'][12,:,:3]=False
    d['k'][12,:3]=False
    d['hour_o'][13,0,0]=110
    d['hour_o'][13,0,1]=90
    r,m,t=check(189,d)
    assert not r['A'][13].any() and sum(t['A'][14]==3)==3
    d['hour_o'][13,0,0]=100
    assert not check(189,d)[0]['A'][14].any()


def test_hold():
    d=uniform()
    d['hour_o'][12,0,0]=105
    r,m,t=check(189,d)
    assert t['B'][13,0]==2 and r['B'][13,0] and not r['I'][13,0]
    assert not r['B'][18,0]


def test_gate():
    right=np.ones((27,2),bool)
    ban = np.zeros_like(right)
    ban[9:18] = True
    orders = np.zeros_like(right)
    orders[7:,0]=True
    orders[:,1]=True
    orders[11:13,1]=False
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        with gate189.restrict(ban):
            a,b=(m.execute(np.ones_like(right,float),orders,right.copy(),np.zeros(27),*lag)
                 for m in (author70,peer70))
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
        assert not a['held'][9:18,0].any()
        assert a['held'][10,1] and not a['held'][16,1]
        assert not (a['orders'][9:18]>0).any() and a['held'][-1].all()


def test_limits():
    d=uniform()
    for t,j in enumerate((3,4,5,6),13):
        d['hour_k'][t-1,:,j]=False
        d['c'][t,j]=130
        d['hh'][t,j]=1
    r,m,t=check(189,d)
    assert t['C'][17,6]==6 and t['J'][17,6]==5
    d['hour_k'][15,1,3]=False
    assert check(189,d)[2]['C'][17,6]==5


def test_random_queues():
    d=market()
    r,m,t=detail3.twice(189,d)
    right=r['B'].repeat(9,axis=0)
    gate=(t['B']==2).repeat(9,axis=0)
    clock=np.r_[0,np.cumsum((right[1:]!=right[:-1]).any(1))]
    for lag in ((1,1),(2,1),(1,2),(2,2)):
        with gate189.restrict(gate):
            a,b=(module.execute(d['hour_o'].reshape(-1,17),d['hour_k'].reshape(-1,17),
                               right.copy(),clock,*lag) for module in (author70,peer70))
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
        assert not (a['fills'][gate]>0).any() and not (b['orders'][gate]>0).any()
