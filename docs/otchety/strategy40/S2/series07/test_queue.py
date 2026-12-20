

"""Chronological priority, simultaneous decisions, delayed orders and sale boundaries."""
import pytest
import numpy as np
from series04.test_holds import Scenario,example
from series04.longbook import order
from .at_open import mixed


@pytest.mark.parametrize('delay',[0,1])
def test_new_evening_order_cannot_replace_the_earlier_recovery(delay):
    from .rules335 import calendars,install,GROUPS
    p,h=example()
    y=p.close[:,:,45]
    r=order(p,y,y,h,224)
    src={1:(r,46),2:(r,51),3:(r,51)}
    e=h.copy()
    h[122,0]=True
    def run():
        return mixed(p,install(p,src,calendars(p,h,e)),Scenario(delay=delay),GROUPS)
    b=run()
    x,z=b['B']
    assert x['origin']==1 and x['release']==4 and x['sell']==62
    assert z['origin']==3 and z['episode']==0 and z['sell']==116 and z['buy']==51+delay
    assert b['A'][1]['origin']==1
    assert b['C'][0]['sell']==62 and b['U'][0]['sell']==224
    e[120,0]=False
    c=run()
    for name in ('posted','guard','q','o','sell','net'):
        assert x[name]==c['B'][0][name]
    e[120,0]=True
    p.close[122,0,50]=np.nan
    assert run()['B'][1]['status']=='filter'
    p.close[122,0,50]=101.
    p.open[120,0,46+delay]=110.
    a=run()
    assert a['B'][0]['status']=='guard' and a['B'][1]['effective']==0
    assert not a['B'][1]['q'] and a['B'][1]['release']==4


def test_recovery_replay_consumes_the_four_field_independent_reconstruction():
    from .rules335 import rules
    from .verify_queue import verify335
    p,_=example()
    data={}
    for k,r in rules(p).items():
        for name,src in (('entry',p.entries),('origin',p.origin),('release',p.release)):
            data[k+name]=src[k][p.first:]
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            data[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    out=verify335(p,data)
    assert set(out)==set('ABCTU')
