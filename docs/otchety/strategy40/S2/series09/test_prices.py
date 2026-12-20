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


@pytest.mark.parametrize('delay',[0,1])
def test379_first_ineligible_and_future_order(delay):
    from .rules379 import rules,GROUPS
    from .verify_select import eligibility
    p=shock()
    p.close[120,0,1]=101.
    p.close[120,0,18]=96.
    p.open[120,0,19:21]=96.
    cfg=Scenario(delay=delay)
    r=rules(p)
    for k in 'ABCT':
        h=assignment(p,lambda p,t:eligibility(p,t,k))
        assert p.entries[k][120,0]==h[120,0] or not h[120,0]
    b=mixed(p,r,cfg,GROUPS)
    assert b['T'][0]['buy']==10+delay and b['A'][0]['buy']==19+delay
    assert b['A'][0]['initial']==10
    p.open[120,0,19:21]=101.
    new=mixed(p,rules(p),cfg,GROUPS)
    assert new['A'][0]['status']=='guard'
    assert b['T'][0]['net']==new['T'][0]['net']
    p.close[120,0,9]=99.
    assert not eligibility(p,10,'T')[120,0]


@pytest.mark.parametrize('delay',[0,1])
def test380_midpoint_and_future_clock(delay):
    from .rules380 import rules,clocks,GROUPS
    from .verify_select import references
    p=shock()
    p.close[120,0,1:7]=[100.,102.,100.,102.,100.,102.]
    p.volume[120,0,1:7]=[3,3,2,2,1,1]
    ref=references(p,10)
    times,y=clocks(p)
    for k in 'ABCT':
        assert np.isclose(y[k][120,0],ref[k][120,0])
    assert y['A'][120,0]==y['C'][120,0]==100.
    p.volume[120,0,1:7]=[2,10,1,1,1,1]
    p.close[120,0,9]=99.99
    p.open[120,0,10:12]=100.
    b=mixed(p,rules(p),Scenario(delay=delay),GROUPS)
    assert b['A'][0]['initial']==0 and b['A'][0]['basis']==102.
    assert b['A'][0]['buy']==10+delay
    p.volume[120,0,3]=0.
    assert not references(p,10)['A'][120,0]>0
    assert clocks(p)[0]['A'][120,0]!=10


@pytest.mark.parametrize('delay',[0,1])
def test381_minimum_and_boundaries(delay):
    from .rules381 import rules,GROUPS
    p=shock()
    p.close[120,0,1]=101.
    p.low[120,0,7:10]=[99.,97.,97.5]
    p.open[120,0,9]=99.
    def eligible():
        rules(p)
        return ''.join(k for k in 'ABC' if p.entries[k][120,0]==10)
    assert eligible()=='ABC'
    p.low[120,0,1]=98.
    assert eligible()=='BC'
    p.open[120,0,9]=100.
    assert eligible()=='C'
    p.low[120,0,9]=97.
    assert eligible()==''
    p.low[120,0,9]=97.5
    cfg=Scenario(delay=delay)
    a=mixed(p,rules(p),cfg,GROUPS)['C'][0]
    assert a['buy']==10+delay and a['sell']==16+delay
    p.low[120,0,10:]=50.
    p.open[120,0,10+delay]=100.
    b=mixed(p,rules(p),cfg,GROUPS)['C'][0]
    assert a['posted']==b['posted'] and b['status']=='guard'
    p.low[120,0,8]=97.1
    assert eligible()==''


@pytest.mark.parametrize('delay',[0,1])
def test382_two_moves(delay):
    from .rules382 import rules,GROUPS,clocks
    p=shock()
    cfg=Scenario(delay=delay)
    p.close[120,0,10:22]=100.
    p.open[120,0,12:22]=100.
    p.close[120,0,15]=98.
    p.open[120,0,16:18]=98.
    h,_,_=clocks(p)
    assert h['B'][120,0]==16 and not h['A'][120,0]
    p.close[120,0,15]=100.
    p.close[120,0,10]=99.
    p.close[120,0,21]=98.
    p.open[120,0,22:24]=98.
    b=mixed(p,rules(p),cfg,GROUPS)
    for k in 'ABC':
        r=b[k][0]
        assert r['initial']==10 and r['reset']==11 and r['buy']==22+delay
    p.close[120,0,11:13]=99.
    h,_,_=clocks(p)
    assert h['B'][120,0]==22 and not h['C'][120,0]
    p.open[120,0,22+delay]=99.
    p.close[120,0,24:31]=100.
    x=mixed(p,rules(p),cfg,GROUPS)
    assert len(x['B'])==1 and x['B'][0]['status']=='guard'
    assert b['T'][0]['net']==x['T'][0]['net']


def test383_shapes():
    from .rules383 import rules
    p=shock()
    def eligible():
        rules(p)
        return ''.join(k for k in 'ABCT' if p.entries[k][120,0]==10)
    assert eligible()=='T'
    p.close[120,0,1]=101.
    p.open[120,0,9]=101.
    assert eligible()=='AT'
    p.open[120,0,9]=100.
    p.close[120,0,7:9]=[99.,100.]
    assert eligible()=='T'
    p.close[120,0,8]=99.5
    assert eligible()=='BT'
    p.close[120,0,7:9]=[99.5,98.75]
    assert eligible()=='T'
    p.close[120,0,8]=99.
    p.close[120,0,10:]=115.
    assert eligible()=='CT'
    p.present[120,0,8]=False
    assert eligible()==''


def test384_last_slot_delay():
    from .rules384 import rules,GROUPS
    p,_=example()
    p.split=10
    p.close[120,0,44:]=98.
    p.open[120,0,45:]=98.
    def run():
        return mixed(p,rules(p),Scenario(delay=1),GROUPS)['C'][0]
    x=run()
    assert x['buy']==46 and x['sell']==52 and x['initial']==0
    p.open[120,0,52]=p.close[120,0,52]=np.nan
    p.present[120,0,52]=False
    p.nbars=p.present.sum(2)
    a=run()
    assert a['early_due']==52 and a['early_miss'] and a['sell']==62
    assert a['posted']==x['posted']
    p.close[120,0,14:]=98.
    p.open[120,0,15:52]=98.
    p.open[120,0,15]=100.
    assert run()['initial']==0 and run()['buy']==16
    p.close[120,0,15]=100.
    assert run()['initial']==0 and run()['buy']==16


def test385_same_previous_day():
    from .rules385 import rules
    p=shock()
    def choose_today():
        rules(p)
        return ''.join(k for k in 'ABCTU' if p.entries[k][120,0]==10)
    p.close[119,0,9:53]=98.
    assert choose_today()=='ACT'
    p.close[119,0,52]=100.
    assert choose_today()=='ABCTU'
    p.close[120,0,10:]=50.
    assert choose_today()=='ABCTU'
    p.close[119,0,3]=np.nan
    p.present[119,0,3]=False
    assert choose_today()=='CT'
    p.close[119,0,53]=np.nan
    assert choose_today()=='T'
    p.close[119,0,53]=200.
    p.close[120,0,1:7]=205.
    p.open[120,0,7]=205.
    p.close[120,0,9]=198.
    assert choose_today()=='T'


def test385_missing_before_sorting():
    from .verify_prices import basis,complete_prior
    p=shock()
    p.close[119,0,1]=np.nan
    assert np.isfinite(basis(p,10)[1][119,0])
    assert not complete_prior(p,10)[119,0]


@pytest.mark.parametrize('delay',[0,1])
def test386_guard_preserves_size(delay):
    from .rules386 import rules,GROUPS,conditions
    p=shock()
    p.close[120,0,9]=98.95
    p.close[120,0,1]=99.1
    assert conditions(99.1,100.,98.95)==(False,False)
    cfg=Scenario(delay=delay)
    def run(x):
        p.open[120,0,10+delay]=x
        return mixed(p,rules(p),cfg,GROUPS)
    b=run(99.)
    assert b['A'][0]['status']==b['C'][0]['status']=='filter'
    assert b['B'][0]['status']=='guard' and b['T'][0]['q']==b['B'][0]['posted']
    p.close[120,0,1]=100.
    g=98.95*1.005
    b=run(round(g,5))
    assert b['B'][0]['q']==b['T'][0]['q']>0
    p.present[120,0,10+delay]=False
    assert run(np.nan)['B'][0]['status']=='no_open'


@pytest.mark.parametrize('delay',[0,1])
def test387_fixed_response(delay):
    from .rules387 import rules,GROUPS
    p=shock()
    p.low[120,0,9:11]=[98.,97.]
    p.high[120,0,10]=99.
    def run():
        return mixed(p,rules(p),Scenario(delay=delay),GROUPS)
    b=run()
    assert b['A'][0]['status']=='filter' and b['B'][0]['q'] and b['C'][0]['q']
    p.high[120,0,10]=100.
    p.low[120,0,10]=98.
    p.close[120,0,10]=99.
    a=run()
    assert a['C'][0]['status']==a['B'][0]['status']=='filter'
    assert a['A'][0]['buy']==11+delay and a['U'][0]['buy']==10+delay
    assert a['U'][0]['net']==b['U'][0]['net']
    p.open[120,0,11+delay]=100.
    assert run()['A'][0]['status']=='guard'
    p.present[120,0,10]=False
    p.close[120,0,10]=p.open[120,0,10]=np.nan
    assert run()['T'][0]['status']=='filter'
    p,_=example()
    p.split=10
    p.close[120,0,42:44]=[98.,99.]
    p.open[120,0,43:47]=98.
    r=run()['A'][0]
    assert r['known_at']==44 and r['sell']==50+delay
