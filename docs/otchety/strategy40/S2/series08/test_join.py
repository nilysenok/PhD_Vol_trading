import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .priority import build
from .join import run
from .rules376 import Policy,KEYS
from k12dev import NAMES


def example_join(keys=KEYS,policy=Policy):
    p,m=example()
    y=p.close[:,:,45]
    n=np.zeros_like(m)
    late=np.zeros_like(n)
    m[:]=False
    r=order(p,y,y,m,224)
    rules=build(p,r,np.full(m.shape,10),n,late,keys,policy)
    p.rights_m=np.zeros_like(n[p.first:])
    p.rights_d=p.rights_m.copy()
    p.rights_l=p.rights_m.copy()
    return p,rules


@pytest.mark.parametrize('delay',[0,1])
def test376_eligible_before_purchase_and_late_clock(delay):
    p,r=example_join()
    j,l=map(NAMES.index,('SBER','VTBR'))
    p.late[120,j]=True
    r['C'].signal[124,l]=r['C'].signal[125,j]=True
    p.rights_d[4,l]=p.rights_d[5,j]=True
    cfg=Scenario(delay=delay)
    def sim():
        return run(p,'C',r['C'],cfg)
    x,v=sim()
    assert x[0]['due']==440 and x[1]['due']==224 and not v['accepted'][5,j]
    p.rights_m[4,j]=True
    y,w=sim()
    assert y[0]['due']==224 and y[0]['nday']==4 and y[1]['due']==224 and y[2]['due']==224
    assert y[0]['posted']==x[0]['posted'] and w['neighbors'][4,l] and not w['neighbors'][5,l]
    p.open[120,j,51+delay]=110.
    z,m=sim()
    assert z[0]['status']=='guard' and z[0]['release']==8 and z[1]['due']==440
    assert m['reason'][5,j]==5
    p.open[120,j,51+delay]=100.
    p.rights_m[4,j]=False
    p.rights_m[5,j]=True
    w,z=sim()
    assert w[0]['due']==440
    short,mask=run(p,'J',r['J'],cfg,(w,z))
    assert short[0]['due']==224 and short[0]['release']==8
    assert np.array_equal(mask['accepted'],z['accepted'])


def test376_own_wallet_mirror():
    from .rules376 import trade,detail,GROUPS
    from book import matrices
    p,r=example_join()
    p.split=10
    p.rights_d[0,0]=r['A'].signal[120,0]=True
    p.late[121,1]=True
    cfg=Scenario()
    b=trade(p,r,cfg,GROUPS)
    z=detail(p,b,{k:matrices(p,x,cfg) for k,x in b.items()},cfg)
    assert z['C']['actions'][0].tolist()==[1,1,0,0]


@pytest.mark.parametrize('delay',[0,1])
def test377_clock_conflict_and_no_same_day_retry(delay):
    from .rules377 import Policy,KEYS
    p,r=example_join(KEYS,Policy)
    p.strong=np.zeros_like(p.rights_m)
    p.rights_m[0,0]=p.rights_l[0,0]=True
    r['C'].signal[120,0]=True
    p.late[120,0]=True
    p.open[120,0,2+delay]=110.
    cfg=Scenario(delay=delay)
    def sim(key):
        return run(p,key,r[key],cfg)[0][0]
    for k in 'ABC':
        a=sim(k)
        assert a['status']=='guard' and a['release']==4 and a['origin']==3
    p.late[120,0]=False
    assert sim('B')['origin']==3
    p.rights_m[0,0]=False
    assert sim('B')['origin']==4
    p.rights_l[0,0]=False
    p.late[124,0]=True
    a=sim('C')
    assert a['due']==440
    p.rights_l[4,0]=True
    b=sim('C')
    assert b['due']==224 and b['nday']==4 and a['posted']==b['posted']
    p.late[120,0]=True
    assert sim('C')['nday']==0 and sim('A')['due']==440
    p.n[123,0]=True
    assert sim('C')['nday']==3 and sim('A')['nday']==3
    assert sim('W')['status']=='guard'
    p.open[120,0,2+delay]=100.
    assert sim('W')['due']==62
