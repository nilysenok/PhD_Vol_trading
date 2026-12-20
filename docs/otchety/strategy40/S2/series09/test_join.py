import numpy as np
import pytest
from series04.test_holds import example,Scenario
from series04.longbook import order
from series07.at_open import mixed
from .rules413 import combine,GROUPS


@pytest.mark.parametrize('delay',[0,1])
def test413_morning(delay):
    p,events=example()
    y=np.ones_like(events,float)
    first=order(p,y,y,events,224,2)
    hour=np.zeros_like(events,int)
    hour[120,:2]=4
    def run():
        rules=combine(p,first,first,hour,events)
        return mixed(p,rules,Scenario(delay=delay),GROUPS)
    a=run()
    assert a['C'][0]['sell']==62 and a['A'][0]['sell']==224
    assert a['A'][1]['buy']==4+delay and a['B'][1]['buy']==5+delay
    p.open[120,0,2+delay]=103.
    assert run()['A'][0]['status']=='guard'
    hour[120,0]=0
    assert run()['A'][0]['status']=='guard'
    p.close[120,1,4]=np.nan
    assert run()['B'][1]['status']=='filter'
