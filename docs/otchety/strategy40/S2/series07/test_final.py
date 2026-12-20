

"""Synthetic tests for the final sequence of execution policies."""
import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .rules332 import setup,trade,GROUPS


@pytest.mark.parametrize('delay',[0,1])
def test_shock_at_last_evening_cannot_extend_reserve_or_change_first_quantity(delay):
    p,m=example()
    m[125,0]=True
    m[130,0]=True
    n=np.zeros_like(m)
    y=p.close[:,:,45]
    r=order(p,y,y,m,224)
    def run(h=43):
        rules=setup(p,r,np.full(m.shape,h),n)
        return trade(p,rules,Scenario(delay=delay),GROUPS)
    b=run()
    assert len(b['X'])==3 and len(b['A'])==2 and b['A'][0]['release']==8
    n[123,0]=True
    p.close[124,0,1]=99.
    p.present[128,0,8]=False
    a=run()
    for k in 'ABCTU':
        assert a[k][0]['buy']==43+delay
        for field in ('q','guard','posted','release','debit','o'):
            assert a[k][0][field]==b[k][0][field]
    assert a['A'][0]['nday']==3 and a['A'][0]['due']==440 and a['A'][0]['sell']==441
    assert a['B'][0]['sell']==a['C'][0]['sell']==224
    n[123,0]=False
    n[120,0]=True
    p.close[121,0,1]=np.nan
    p.present[121,0,1]=False
    p.present[121,0,8]=False
    c=run()
    assert c['A'][0]['sell']==224 and c['B'][0]['sell']==c['C'][0]['sell']==63
    assert not c['C'][0]['future_net'][1:].any()
    p.close[121,0,1]=100.
    assert run()['C'][0]['sell']==224
    with pytest.raises(AssertionError):
        run(46)
