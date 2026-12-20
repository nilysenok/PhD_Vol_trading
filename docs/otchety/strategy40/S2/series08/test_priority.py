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


@pytest.mark.parametrize('delay',[0,1])
def test366_previous_day_required_and_late_does_not_use_next_day(delay):
    from . import rules366 as m
    p,r=synth(m.Policy,m.KEYS)
    p.late[124:127,0]=True
    p.late[131,0]=True
    def sim(key):
        return run(p,key,r[key],Scenario(delay=delay))
    a,z=sim('A')
    assert a[1]['day']==5 and a[1]['origin']==1
    p.open[125,0,10+delay]=103.
    x,z=sim('B')
    assert x[1]['status']=='guard' and len(x)==3
    r['A'].signal[125,0]=False
    a,z=sim('B')
    assert a[1]['source_day']==0 and a[1]['buy']==51+delay
    assert a[2]['day']==10 and a[2]['origin']==1
    r['A'].signal[130,0]=False
    b,z=sim('B')
    assert len(b)==2 and b[1]==a[1]
    c,z=sim('C')
    assert c[1]['sell']==62 and c[1]['release']==6
    r['A'].signal[120,0]=False
    assert not len(sim('B')[0]) and sim('A')[0][0]['origin']==2


@pytest.mark.parametrize('delay',[0,1])
def test367_one_owner_until_actual_sale(delay):
    from . import rules367 as m
    p,r=synth(m.Policy,m.KEYS)
    p.daytime=r['X'].signal
    def sim(key):
        return run(p,key,r[key],Scenario(delay=delay))
    p.late[122,0]=True
    a,z=sim('A')
    assert a[0]['sell']==224 and not z['accepted'][2,0]
    b,z=sim('B')
    assert b[0]['sell']==62 and b[1]['buy']==51+delay
    p.n[:]=False
    p.n[127,0]=True
    b,z=sim('B')
    assert b[0]['sell']==440 and b[0]['nday']==7
    p.daytime[120,0]=False
    p.open[125,0,10+delay]=103.
    c,z=sim('C')
    assert c[0]['sell']==386 and c[0]['nday']==5 and z['reason'][5,0]==3
    p.daytime[125,0]=False
    y,z=sim('C')
    assert y[0]['sell']==440 and y[0]['posted']==c[0]['posted']
    p.open[122,0,51+delay]=110.
    y,z=sim('C')
    assert y[0]['release']==10 and not y[0]['q'] and z['reason'][10,0]==5
