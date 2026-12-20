import numpy as np
import pytest
from series04.test_holds import Scenario,example
from .rules372 import option,prepare,widen
from .test_horizon import synthetic
from .horizon import conditional,setup,trade,GROUPS
from series04.longbook import order


@pytest.mark.parametrize('delay',[0,1])
def test372_capacity_and_late_clock(delay):
    p,m=example()
    y=p.close[:,:,45]
    r=order(p,y,y,m,224)
    cfg=Scenario(delay=delay)
    p.volume[:124,0,8]=100.
    p.volume[:124,0,46+delay]=200.
    n=np.zeros_like(m)
    rules=widen(setup(p,r,np.full(m.shape,43),n,conditional(option)))
    prepare(p)
    assert option(p,'C',120,0,0,20,0,cfg)==440
    assert option(p,'C',120,0,0,21,0,cfg)==424
    p.vol[8][124,0]=np.nan
    assert option(p,'C',120,0,0,21,0,cfg)==440
    prepare(p)
    b=trade(p,rules,cfg,GROUPS)
    assert [b[k][0]['sell'] for k in 'ABC']==[434+delay,478+delay,424+delay]
    p.volume[124:,0,:]=1.
    p.open[128,0,:]=80.
    p.present[128,0,46:52]=False
    p.med={}
    prepare(p)
    x=trade(p,rules,cfg,GROUPS)
    for k in 'ABC':
        assert x[k][0]['due']==b[k][0]['due']
    assert x['B'][0]['sell']==484


@pytest.mark.parametrize('delay',[0,1])
def test373_eighth_gap(delay):
    from .rules373 import option,detail
    from book import matrices
    p,m=example()
    p.split=10
    p.open[128,0,:]=97.
    p.present[128,0,1:3]=False
    p.close[128,0,1:3]=np.nan
    p.nbars=p.present.sum(2)
    y=p.close[:,:,45]
    r=order(p,y,y,m,224)
    cfg=Scenario(delay=delay)
    rules=widen(setup(p,r,np.full(m.shape,43),np.zeros_like(m),conditional(option)))
    b=trade(p,rules,cfg,GROUPS)
    assert b['A'][0]['sell']==424+delay and b['B'][0]['sell']==435
    assert b['C'][0]['sell']==478+delay
    z=detail(p,b,{k:matrices(p,x,cfg) for k,x in b.items()},cfg)
    assert z['B']['last'][0,2]<0 and z['B']['last'][0,3]>0


def test374_one_peer_and_earliest_price():
    from .rules374 import choose,peer,OTHERS,regular
    p,m=example()
    p.fall=np.zeros_like(m)
    j=next(j for j,g in OTHERS.items() if len(g)==2)
    a,b=sorted(OTHERS[j])
    p.fall[123,[a,b]]=True
    p.close[123,[a,b],50]=98.
    def when(k):
        return choose(p,k,120,j,-1,100,10,0,Scenario())
    assert peer(p,123,j)==a and when('A')==440 and when('B')==224
    p.close[124,a,1]=np.nan
    assert when('C')==278
    p.present[123,j,49]=False
    assert when('A')==224
    p.fall[123,j]=True
    p.fall[123,b]=False
    assert when('B')==440
    assert not regular(p)[-8:].any()
    assert all(np.all(np.diff(np.flatnonzero(x))>=12) for x in regular(p).T)
