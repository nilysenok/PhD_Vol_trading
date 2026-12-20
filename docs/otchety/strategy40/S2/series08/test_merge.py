import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from series07.at_open import mixed
from .rules375 import GROUPS,install


@pytest.mark.parametrize('delay',[0,1])
def test375_first_clock_and_late_loss(delay):
    p,day=example()
    y=p.close[:,:,45].copy()
    y[120,0]=101.
    t=np.roll(day,4,0)
    t[128,0]=True
    m=order(p,y,y,t,224,2)
    from dataclasses import replace
    src=replace(order(p,y,y,day,224,10),reference=y)
    n=np.roll(t,-1,0)
    def run():
        rules=install(p,m,t,src,n)
        return mixed(p,rules,Scenario(delay=delay),GROUPS)
    b=run()
    assert len(b['B'])==len(b['A'])==1
    assert b['A'][0]['buy']==8+delay and b['A'][0]['trigger_day']==0
    assert b['B'][0]['buy']==2+delay and b['B'][0]['trigger_day']==3
    assert b['A'][0]['nday']==3 and b['C'][0]['due']==62 and b['B'][0]['due']==224
    p.close[124,0,7]=np.nan
    p.open[124,0,8:10]=150.
    z=run()
    assert z['A'][0]['status']=='filter' and z['A'][0]['release']==8
    for field in ('buy','origin','q','posted','guard','trigger_day'):
        assert z['B'][0][field]==b['B'][0][field]
    p.close[124,0,1]=101.
    p.close[123,0,45]=101.
    a=run()
    assert a['A'][0]['origin']==1 and a['C'][0]['due']==224
