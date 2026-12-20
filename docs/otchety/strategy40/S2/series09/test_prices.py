import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series07.at_open import mixed
from .corridor import choose,departure,install
from .rules378 import exit_order
from .verify_prices import standard,assignment


def shock():
    p,_=example()
    p.split=10
    p.close[120,0,9]=98.
    p.close[120,0,10:]=98.
    p.open[120,0,10:]=98.
    return p


def test378_strict_cost_and_horizon():
    p=shock()
    def clock():
        h=choose(p,dict(A=departure))['A']
        assert np.array_equal(h,assignment(p,standard))
        return h[120,0]
    assert clock()==10
    p.close[120,0,9]=99.
    assert clock()==0
    p.close[120,0,9]=98.
    p.close[120,0,1]=102.
    assert clock()==0
    p.close[120,0,1]=100.
    p.close[120,0,7]=np.nan
    p.present[120,0,7]=False
    assert clock()==0


@pytest.mark.parametrize('delay',[0,1])
def test378_hit_and_transfer(delay):
    p=shock()
    cfg=Scenario(delay=delay)
    def run():
        h=choose(p,dict(A=departure))['A']
        r=install(p,dict.fromkeys('ABCT',h),exit_order)
        return mixed(p,r,cfg,[tuple('ABCT')])
    p.close[120,0,10]=100.
    p.close[120,0,50]=100.
    x=run()
    a=x['C'][0]
    assert x['A'][0]['sell']==16+delay and x['B'][0]['sell']==62
    assert a['hit']==(50 if delay else 10) and a['sell']==(52 if delay else 11)
    assert not a['next_net'] and not a['future_net'].any()
    p.close[120,0,10]=98.
    p.volume[120:,0,10:]=1.
    p.close[120,0,51:53]=p.open[120,0,51:53]=np.nan
    p.present[120,0,51:53]=False
    p.present[121,0,8:52]=False
    p.open[121,0,8:52]=p.close[121,0,8:52]=np.nan
    p.nbars=p.present.sum(2)
    y=run()['C'][0]
    assert y['hit']==50 and y['early_due']==51+delay and y['early_miss']
    assert y['sell']==106 and y['due']==62 and y['next_net']==y['future_net'][0]
    for field in ('q','guard','limit','posted','release','known_at'):
        assert y[field]==a[field]
    p.open[120,0,10+delay]=100.
    z=run()['C'][0]
    assert z['status']=='guard' and z['hit']==-1 and not z['early_due']
