import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .panel_exit import build,run
from .rules369 import GROUPS81,decision,prepare


def market():
    p,m=example()
    a,b=sorted(GROUPS81[0])
    m[:]=False
    m[120,a]=m[121,b]=m[125,a]=True
    y=p.close[:,:,45]
    r=order(p,y,y,m,224)
    p.close[121:124,:,-1]=np.array([100.,98.,96.])[:,None]
    p.close[123,a,-1]=92.
    prepare(p)
    return p,build(p,r,np.full(m.shape,10),np.zeros_like(m),decision),a,b


@pytest.mark.parametrize('delay',[0,1])
def test369_losses_and_older_owners(delay):
    p,r,a,b=market()
    def sim(key):
        return run(p,key,r[key],Scenario(delay=delay))
    for k in 'ABC':
        x,z=sim(k)
        assert x[0]['due']==224 and z['accepted'][5,a]
        assert x[0]['owners']==2**a+2**b
    x,z=sim('T')
    assert x[0]['due']==440 and z['reason'][5,a]==3
    p.open[121,b,10+delay]=102.
    x,z=sim('A')
    assert x[0]['due']==440 and x[0]['owners']==2**a
    p.last[123,a]=150.
    assert sim('B')[0][0]['due']==224 and sim('C')[0][0]['due']==440
    p.last[123,0]=np.nan
    assert sim('B')[0][0]['due']==440
    p.last[124:]=5.
    p.open[128,a,8]=50.
    assert sim('A')[0][0]['posted']==x[0]['posted']


def test370_only_paid_before_review():
    from .rules370 import decision
    p,_,a,b=market()
    p.months=np.array([11,11,11,12,12,12])
    p.paid=np.array([[0,a,100,100],[1,b,200,100],[2,a,150,100],[3,a,0,500],[4,b,10,90]])
    x=dict(last_paid=-1)
    def go(k,d):
        return decision(p,k,d,a,None,x,None)
    assert not go('A',1) and x['training']==1 and x['result']==0
    assert go('A',3) and x['result']==50 and x['last_paid']==2
    assert go('B',3) and x['training']==1 and x['result']==100 and x['last_paid']==1
    assert go('C',3) and x['result']==150
    p.paid[3:,2]=123456
    assert go('C',3) and x['result']==150
    assert go('C',1) and x['training']==0
    assert not go('B',1)
