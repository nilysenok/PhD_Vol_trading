"""Execution deadlines and missing prices."""
import numpy as np
from series04.test_holds import example,Scenario
from .at_open import mixed


def trial(p,e,slots=43):
    from .rules267 import run
    z=np.zeros((*e.shape,12))
    d=np.zeros_like(z,bool)
    d[:,:,(slots-10)//3]=e
    return run(p,z,z,[d]*4)


def test_same_day_waits_for_last_price_or_returns_to_original_deadline():
    from .rules282 import early,execute,GROUPS
    p,e=example()
    p.early,p.execute=early,execute
    rules=trial(p,e)
    p.open[120,0,49:52]=np.nan
    p.present=np.isfinite(p.open)
    x=mixed(p,rules,Scenario(),GROUPS)
    assert [int(x[k]['sell'][0]) for k in 'ABCD']==[52,52,56,224]
    assert x['A'][0]['early_due']==49 and x['B'][0]['early_due']==51
    p.open[120,0,52]=p.close[121,0,1]=np.nan
    p.present=np.isfinite(p.open)
    x=mixed(p,rules,Scenario(delay=1),GROUPS)
    assert x['A'][0]['buy']==44 and x['A'][0]['early_due']==50
    assert x['B'][0]['early_due']==52 and x['B'][0]['early_miss']
    assert all(x[k][0]['sell']==224 for k in x)
    assert not x['C']['early_due'].any() and not x['D']['early_due'].any()
    p.open[120,0,44]=np.nan
    p.present=np.isfinite(p.open)
    y=mixed(p,rules,Scenario(delay=1),GROUPS)
    assert all(not x[0]['early_due'] and x[0]['sell']==-1 for x in y.values())


def test_fixed_tomorrow_time_uses_shock_not_delayed_purchase():
    from .rules283 import execute,GROUPS
    p,e=example()
    p.execute=execute
    p.restored=np.zeros_like(e)
    r=trial(p,e,slots=10)
    x=mixed(p,r,Scenario(delay=1),GROUPS)
    assert [int(x[k]['sell'][0]) for k in 'ABCD']==[61,64,62,62]
    p.restored[121,0]=True
    x=mixed(p,r,Scenario(),GROUPS)
    assert x['C']['sell'][0]==64 and x['C']['buy'][0]==10


def test_recovery_after_missing_sale_waits_to_long_deadline():
    from .rules284 import early,execute,GROUPS
    p,e=example()
    p.early,p.execute=early,execute
    rules=trial(p,e)
    p.close[120,0,42]=98.
    p.close[120,0,45]=100.
    p.close[120,0,40]=101.
    p.close[121,0,45]=102.
    x=mixed(p,rules,Scenario(delay=1),GROUPS)
    assert [int(x[k]['sell'][0]) for k in 'ABCD']==[47,47,101,224]
    p.open[120,0,46:53]=np.nan
    p.present=np.isfinite(p.open)
    x=mixed(p,rules,Scenario(),GROUPS)
    assert x['A']['early_miss'][0] and x['B']['early_miss'][0]
    assert [int(x[k]['sell'][0]) for k in 'ABCD']==[224,224,100,224]


def test_turnover_clock_is_frozen_and_sale_waits_one_extra_bar_when_delayed():
    from .rules285 import setup,execute
    p,e=example()
    trial(p,e)
    p.volume[120:123,0,40:43]=10.
    p.volume[121,0,43]=1e8
    setup(p)
    cfg=Scenario(delay=1)
    args=(120,0,100.,1,1,cfg,224)
    assert execute(p,'A',*args)==224
    assert execute(p,'B',*args)==3*54+44
    assert execute(p,'C',*args)==62
    p.close[120,0,39]=99.
    p.close[120,0,42]=98.
    assert execute(p,'C',*args)==224
    p.normal[120,0,13]=np.nan
    assert execute(p,'C',*args)==62


def test_friday_decisions_divide_at_equality_without_needing_next_open():
    from .rules286 import early,execute
    p,e=example()
    trial(p,e)
    p.week=np.zeros(139,int)
    p.week[120]=4
    p.open[121,0]=np.nan
    args=(120,0,100.,1,Scenario())
    assert early(p,'C',*args) and not early(p,'A',*args)
    p.close[120,0,45]=np.nan
    assert not early(p,'A',*args) and not early(p,'C',*args)
    p.week[120:122]=[3,4]
    p.close[121,0,45]=99.
    assert execute(p,'A',120,0,100.,1,1,Scenario(),224)==100
    assert execute(p,'C',120,0,100.,1,1,Scenario(),224)==224
