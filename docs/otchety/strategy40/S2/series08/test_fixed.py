import numpy as np
from book import Scenario
from series04.test_holds import example
from series07.at_open import mixed
from . import rules347 as fixed
from .verify_fixed import verify347


def packed(p,rules):
    sig={}
    for k,r in rules.items():
        sig[k+'entry']=p.entries[k][p.first:]
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            sig[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    return sig


def fixed_case():
    p,_=example()
    p.split=10
    for z in [24,45]:
        p.close[:120,:,z]+=np.linspace(-.2,.2,120)[:,None]
        p.close[120:,:,z]=96
        p.open[120:,:,z+1:z+3]=96
    p.close[120:,0,42]=101
    p.close[120:,1,42]=99
    return p


def test_window_release_guard_and_regular_calendar():
    p=fixed_case()
    p.close[120,2,42]=101
    p.present[120,2,41]=False
    p.close[120,2,41]=np.nan
    p.open[120,0,25]=97
    r=fixed.rules(p)
    verify347(p,packed(p,r))
    assert np.flatnonzero(r['A'].signal[:,0]).tolist()==[120,129]
    assert np.flatnonzero(r['X'].signal[:,0]).tolist()==[120,125,130]
    assert np.flatnonzero(r['B'].signal[120]).tolist()==[0]
    assert np.flatnonzero(r['C'].signal[120]).tolist()==[1]
    assert r['W'].signal[120,0] and not r['H'].signal[120,0]
    for delay in (0,1):
        b=mixed(p,r,Scenario(delay=delay),fixed.GROUPS)
        assert b['A'][0]['status']==('guard' if not delay else 'carry')
        assert b['B'][0]['buy']==46+delay and b['C'][0]['release']==8
        assert np.array_equal(b['A']['q'],b['T']['q'])
        assert b['B'][0]['sell']==440 and b['U'][0]['sell']==224
    p.close[120,:,25:]=90
    p.close[121:]=94
    new=fixed.rules(p)
    assert np.array_equal(new['A'].signal[120],r['A'].signal[120])


def delayed_case(p,n,slots=None):
    from series04.longbook import order
    from .rules348 import setup
    m=np.zeros_like(n)
    m[[120,125,130],:8]=True
    src=order(p,np.where(m,-.1,np.nan),np.where(m,.01,np.nan),m,224)
    src.reference=np.where(m,100.,np.nan)
    return setup(p,src,np.full_like(m,10,int),n,slots or dict.fromkeys('ABCW',8),slots is None)


def test_late_purchase_retains_block_and_prior_reason():
    p,n=example()
    n[:]=False
    n[123,0]=True
    n[124,1]=True
    p.close[124,2,7]=np.nan
    p.close[124,3,1]=np.nan
    p.close[124,4,1]=99.
    p.open[124,4,8]=101.
    p.present[124,5,8]=False
    p.present[128,6,8]=False
    p.present[124,7,9]=False
    from .rules348 import GROUPS
    rules=delayed_case(p,n)
    for delay in (0,1):
        b=mixed(p,rules,Scenario(delay=delay),GROUPS)
        x=b['A']
        assert (x['trigger_day'][:8]==0).all() and (x['day'][:8]==4).all()
        assert x[0]['reason']=='N' and x[0]['nday']==3 and x[0]['release']==8
        assert x[1]['q'] and x[1]['nday']==-1 and x[1]['buy']==8+delay
        assert x[2]['reason']=='no_guard'
        assert b['B'][1]['reason']=='no_confirm' and b['C'][3]['reason']=='no_price'
        assert x[4]['status']==('guard' if delay==0 else 'carry')
        assert x[5 if not delay else 7]['status']=='no_open'
        assert x[6]['sell']==225 and x[8]['trigger_day']==10
    posted=x[1]['posted']
    p.volume[124,1,8:]=0
    p.open[124,1,8:]=150
    p.present[124,1,8:]=False
    import pytest
    with pytest.raises(ValueError,match='missing sale'):
        mixed(p,delayed_case(p,n),Scenario(delay=1),GROUPS)
    p.present[124,1,52]=True
    r=delayed_case(p,n)
    b=mixed(p,r,Scenario(delay=1),GROUPS)
    assert b['A'][1]['posted']==posted and b['A'][1]['status']=='no_open'
    assert b['A'][1]['guard']==100.5


def test_reconcile_period_boundary():
    import pandas as pd
    from .rules348 import bridge,GROUPS
    from .verify_fixed import check_bridge
    p,n=example()
    p.days=pd.date_range('2018-12-29',periods=19)
    p.split=3
    n[:]=False
    cfg=Scenario()
    b=mixed(p,delayed_case(p,n),cfg,GROUPS)
    args=(p,b['A'],b['U'],b['T'],cfg)
    v=bridge(*args)
    assert v['year']==v['half'] and v['year'][0]==8
    check_bridge(*args,v)


def test_retiming_after_day_four():
    from .rules349 import GROUPS,SLOTS
    p,n=example()
    n[:]=False
    p.close[124,2,0]=np.nan
    p.close[124,3,1]=np.nan
    p.close[124,4,50]=np.nan
    def replay():
        return mixed(p,delayed_case(p,n,SLOTS),Scenario(delay=1),GROUPS)
    b=replay()
    assert b['A'][2]['q'] and b['A'][3]['reason']=='no_guard'
    assert b['C'][4]['reason']=='no_guard'
    for k,t in SLOTS.items():
        assert b[k][0]['buy']==t+1 and b[k][0]['sell']==224
        assert b[k][0]['release']==8 and b[k][8]['trigger_day']==10
    p.close[124,0,51]=10
    p.open[124,0,52]=101
    p.volume[124,0,52]=1
    p.present[124,1,52]=False
    x=replay()['C']
    assert x[0]['status']=='guard' and x[1]['status']=='no_open'
    assert x[0]['guard']==100.5 and x[0]['posted']==b['C'][0]['posted']
    assert not x[0]['future_net'].any() and x[0]['release']==8
