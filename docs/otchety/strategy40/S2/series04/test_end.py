"""Small calendars with known outcomes and no external inputs."""
import numpy as np


def test_calendar_collision_keeps_first_and_uses_previous_gaps():
    from .rules211 import schedule
    m=np.repeat(np.arange(6),20)
    d=np.array([2,8,15,24,31,42])
    assert schedule(d,m,'C')==[(2,20),(24,40),(42,60)]
    assert schedule(d,m,'B')==[(42,49)]
    assert len(schedule(d,m,'A'))==6


def test_two_names_share_capacity_and_charge_previous_loss():
    from .test_holds import example,Scenario,order,trade
    p,e=example()
    e[125,0]=True
    p.open[124,1,8]=50.
    p.volume[100:120,1,2]=50000
    p.peer={(k,d,j):1-j for k,j in zip('AD',[0,1]) for d in [120,125]}
    r={k:order(p,e,e,np.roll(e,j,axis=1),224,2) for k,j in zip('AD',[0,1])}
    b=trade(p,r,Scenario(),[('A','D')])
    assert np.array_equal(b['A']['limit'],b['D']['limit'])
    assert b['A']['limit'][0]==50000000 and b['A']['limit'][1]<40000000
    p.med={}
    p.low[:120,1,2]=np.nan
    b=trade(p,r,Scenario(),[('A','D')])
    assert not b['A']['q'].any() and not b['D']['q'].any()
