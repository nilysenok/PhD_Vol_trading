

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


def test_only_same_slot_competes_and_future_auction_cannot_change_winner():
    from .rules336 import setup,GROUPS,GROUP
    p,m=example()
    y=p.close[:,:,45]
    r=order(p,y,y,m,224)
    peers=np.flatnonzero(GROUP==GROUP[0])
    assert len(peers)>1
    h=int(peers[1])
    j=next(x for x in range(17) if x not in (0,h))
    m[120,h]=m[120,j]=True
    later=np.zeros_like(m)
    later[120,h]=later[120,j]=True
    p.volume[:120,h,2]=200000.
    def run():
        p.med={}
        empty=order(p,y,y,np.zeros_like(m),224)
        src={1:(r,2),2:(empty,13),3:(empty,46),4:(order(p,y,y,later,224),51)}
        return mixed(p,setup(p,src),Scenario(),GROUPS)
    b=run()
    assert b['A'][0]['effective']==0 and (b['B']['effective']==.333333).all()
    assert (b['C']['effective']==.5).all() and (b['T']['cohort']==3).all()
    p.open[120,h,2]=102.
    p.volume[120,h,2]=0.
    later[:]=False
    c=run()
    assert c['A'][0]['effective']==0 and np.array_equal(c['A']['posted'],b['A']['posted'])


@pytest.mark.parametrize('delay',[0,1])
def test_first_reservation_survives_short_sale_and_failed_close_at_evening_tie(delay):
    from .rules337 import setup,GROUPS
    p,m=example()
    y=p.close[:,:,45]
    def make(*days):
        h=np.zeros_like(m)
        h[list(days),0]=True
        return order(p,y,y,h,224)
    def run():
        src={1:(make(),2),2:(make(125),43),3:(make(122,125,130),46),4:(make(123,125,132),51)}
        return mixed(p,setup(p,src,make(120)),Scenario(delay=delay),GROUPS)
    b=run()
    assert b['C']['origin'].tolist()==[1,2,3,4]
    assert b['A']['origin'].tolist()==[1,4,4]
    assert tuple(b['C']['sell'])==(62,224,62,224)
    assert b['C'][1]['buy']==46+delay
    assert b['V'][1]['sell']==62 and b['V'][1]['release']==9
    p.close[125,0,45]=np.nan
    c=run()
    assert c['C'][1]['status']=='filter' and c['C'][1]['release']==9
    assert c['C']['origin'].tolist()==[1,2,3,4]
    assert c['A'][1]['q'] and c['A'][1]['buy']==51+delay
