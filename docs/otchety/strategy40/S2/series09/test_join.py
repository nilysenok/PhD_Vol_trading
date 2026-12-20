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


def test415_rejection():
    from .rules415 import available
    history=dict(failed={(3,0)},held={(5,0)},day={(6,0)})
    assert available('B',4,0,history,False)
    assert not available('B',3,0,history,True)
    assert not available('B',5,0,history,False)
    assert not available('A',5,0,history,True)
    assert available('A',6,0,history,False)
    assert available('C',5,0,history,True)
    assert not available('C',5,0,history,False)
    assert not available('C',6,0,history,True)


def test415_missing_history():
    from .verify_join import streams
    p,_=example()
    p.close[120,0,1]=np.nan
    p.present[120,0,1]=False
    values=streams(p)[0][7][1]
    assert all(np.isnan(x[120,0]) for x in values)


def test416_choice():
    from .rules416 import priority,exit_time
    p,m=example()
    t=np.zeros(m.shape,int)
    t[120,:2]=10
    x=t>0
    h=t.copy()
    h[120,1]=13
    ix=priority(p,m,t,x,h,m,t)
    assert list(ix['B'][120,:2])==[4,5] and list(ix['A'][120,:2])==[1,5]
    p.origin,p.entries,p.basis=ix,dict(B=t),np.full(t.shape,100.)
    p.close[120:124,1]=99.
    p.close[120,1,10]=100.
    assert exit_time(p,'B',120,1,98,1,1,Scenario(),224)==62
    assert exit_time(p,'B',120,1,98,1,1,Scenario(delay=1),224)==224
    assert exit_time(p,'C',120,0,98,1,1,Scenario(),224)==62
    p.close[121,0,1]=98.
    assert exit_time(p,'C',120,0,98,1,1,Scenario(),224)==224


@pytest.mark.parametrize('delay',[0,1])
def test417_other(delay):
    from .rules417 import schedule
    p,_=example()
    y=np.zeros(p.close.shape[:2],int)
    y[120,:2]=10
    p.entries=dict.fromkeys('ABCT',y)
    p.close[120,:2,10:]=102.
    p.close[120,1,10]=100.
    p.close[120,0,20]=100.
    p.row={}
    cfg=Scenario(delay=delay)
    assert schedule(p,'A',120,0,98.,1,cfg)
    assert p.quick==(21 if delay else 11)
    assert schedule(p,'B',120,0,98.,1,cfg) and p.quick==21
    p.close[120,0,20]=101.
    assert not schedule(p,'B',120,0,98.,1,cfg)
    assert schedule(p,'C',120,0,98.,1,cfg) and p.quick==51


def test417_slots():
    from .verify_join import minutes417
    test=dict(day=np.int32(1700),buy=np.int16(43),sell=np.int16(224))
    assert minutes417(test)==(91843,92024)
