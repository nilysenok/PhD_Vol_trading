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
