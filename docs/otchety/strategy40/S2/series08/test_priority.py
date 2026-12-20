import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .priority import build,run
from .rules365 import Policy,KEYS


def synth(policy=Policy,keys=KEYS):
    p,m=example()
    y=p.close[:,:,45]
    n=m.copy()
    late=np.zeros_like(n)
    m[125,0]=m[130,0]=True
    r=order(p,y,y,m,224)
    rules=build(p,r,np.where(m,10,2),n,late,keys,policy)
    return p,rules


@pytest.mark.parametrize('delay',[0,1])
def test365_no_advance_or_reuse(delay):
    p,r=synth()
    def sim(key):
        return run(p,key,r[key],Scenario(delay=delay))
    p.morning[125,0]=p.late[125,0]=True
    p.late[124,0]=True
    a,z=sim('A')
    assert a[1]['origin']==1 and a[1]['buy']==10+delay
    b,z=sim('B')
    assert b[1]['source_day']==0 and b[1]['buy']==2+delay and z['reason'][5,0]==6
    c,z=sim('C')
    assert z['reason'][5,0]==7 and c[1]['day']==10
    p.close[125,0,9]=99.
    p.open[125,0,10+delay]=99.
    c,z=sim('C')
    assert c[1]['source_day']==0 and c[1]['q']
    p.open[125,0,2+delay]=120.
    y,z=sim('B')
    assert y[1]['status']=='guard' and y[1]['posted']==b[1]['posted'] and z['reason'][5,0]==6
    r['A'].signal[125,0]=False
    a,z=sim('A')
    assert a[1]['origin']==2 and a[1]['buy']==51+delay
    p.n[:]=False
    a,z=sim('A')
    assert a[0]['release']==8 and a[1]['day']==10
    p.n[123,0]=True
    p.lot[120,0]=0
    a,z=sim('A')
    assert a[0]['release']==8 and a[1]['day']==10
