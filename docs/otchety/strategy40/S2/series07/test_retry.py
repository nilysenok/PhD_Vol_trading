

"""Only synthetic sessions, including late decisions and expired orders."""
import pytest
import numpy as np
from series04.test_holds import Scenario,example
from .rules326 import trade,assign,GROUPS


def trial(p,m,cfg):
    return {k:x[0] for k,x in trade(p,assign(p,m),cfg,GROUPS).items()}


@pytest.mark.parametrize('delay',[0,1])
def test_first_price_expiry_and_zero_size(delay):
    p,m=example()
    k=46+delay
    p.open[120,0,k]=100.5
    p.close[121,0,0]=101.
    cfg=Scenario(delay=delay)
    b=trial(p,m,cfg)
    assert all(b[h]['q'] and b[h]==b['U'] for h in 'ABC')
    assert all(b[h]['reason']=='skipped' and b[h]['q'] for h in 'TVW')
    p.open[120,0,k]=101.
    y=trial(p,m,cfg)
    for h,t in zip('ABC','TVW'):
        x=y[h]
        assert x['reason']=='guard' and x['first_posted']==b[h]['q']
        assert x['expired']==k+1 and x['retry']>=x['expired'] and x['q']==y[t]['q']>0
        assert int(x['day'])*54+int(x['sell'])==224
    assert y['A']['buy']==k+1+delay and y['B']['buy']==k+2+delay
    assert y['C']['day']==1 and y['C']['buy']==2+delay
    p.lot[120,0]=1000000
    z=trial(p,m,cfg)
    assert all(z[h]['status']=='sub_lot' and not z[h]['retry'] for h in 'ABC')
    p.lot[120,0]=0
    z=trial(p,m,cfg)
    assert all(z[h]['status']=='no_budget' and not z[h]['retry'] for h in 'ABC')


def test_missing_first_intervening_closes_and_delayed_boundary():
    p,m=example()
    cfg=Scenario(delay=1)
    p.open[120,0,47]=np.nan
    p.present[120,0,47:49]=False
    p.close[120,0,47:49]=np.nan
    p.close[120,0,49]=100.5
    p.close[120,0,50]=100.499
    y=trial(p,m,cfg)
    assert y['A']['status']=='no_open' and y['T']['status']=='filter'
    assert y['B']['reason']=='no_open' and y['B']['buy']==52 and y['B']['q']
    assert y['C']['status']=='no_open' and not y['C']['retry']
    p.open[120,0,52]=110.
    z=trial(p,m,cfg)
    assert z['B']['status']=='guard' and z['B']['posted']==y['B']['posted'] and not z['B']['q']


@pytest.mark.parametrize('delay',[0,1])
def test_first_cash_cannot_increase_after_expiry(delay):
    p,m=example()
    cfg=Scenario(delay=delay)
    p.volume[:120,0,46+delay]=10000.
    p.open[120,0,46+delay]=101.
    p.close[121,0,0]=101.
    b=trial(p,m,cfg)
    for k in 'ABCTVW':
        assert b[k]['frozen']==b[k]['limit']==10000000
    p.volume[120:,0,:]=2000000.
    p.close[120,0,46:]=99.
    p.open[120,0,48:]=101.
    p.open[121,0,2:4]=np.nan
    p.present[121,0,2:4]=False
    c=trial(p,m,cfg)
    for k in 'ABCU':
        for name in ('frozen','primary','first_guard','first_posted','expired','reason'):
            assert b[k][name]==c[k][name]
        assert c[k]['limit']<=c[k]['frozen']
    assert c['C']['status']=='no_open' and c['C']['retry']==56+delay


@pytest.mark.parametrize('delay',[0,1])
def test_standing_limit_excludes_a_touch_and_cancellation_precedes_next_bar(delay):
    from .rules327 import assign,GROUPS
    from .at_open import mixed
    p,m=example()
    cfg=Scenario(delay=delay)
    h=46+delay
    p.volume[:120,0,h+1]=10000.
    p.low[120,0,h+1]=98.
    p.open[120,0,h+1]=99.
    def run():
        return {k:x[0] for k,x in mixed(p,assign(p,m),cfg,GROUPS).items()}
    b=run()
    assert b['A']['status']=='no_fill'
    for k in 'BCVW':
        x=b[k]
        assert x['buy']==h+1 and x['q']==x['posted']==1000 and x['o']==100.
        assert x['frozen']==10000000 and x['expired']==h+2 and x['route']=='limit'
    p.close[120,0,h]=101.
    p.volume[120,0,h:h+2]=123.
    c=run()
    assert c['B']['q'] and c['C']['status']=='rebound' and c['C']['cancelled']==h+1
    assert all(c[k]['posted']==b[k]['posted'] and c[k]['frozen']==b[k]['frozen'] for k in 'ABCTVW')
    p.low[120,0,h]=99.
    d=run()
    assert all(d[k]['q'] and d[k]['buy']==h and not d[k]['cancelled'] for k in 'ABC')
    assert all(d[k]['status']=='uncertain' and d[k]['buy']==h for k in 'TVW')
    p.open[120,0,h]=np.nan
    p.present[120,0,h]=False
    a=run()
    for k in 'ABCTVW':
        assert a[k]['status']=='no_open' and a[k]['posted']==b[k]['posted']
        assert a[k]['buy']==h and not a[k]['future_net'].any()


def test_no_future_history_means_no_two_slot_budget():
    from .rules327 import assign,GROUPS
    from .at_open import mixed
    p,m=example()
    p.low[99:120,0,47]=np.nan
    p.low[120,0,46]=99.
    b=mixed(p,assign(p,m),Scenario(),GROUPS)
    assert b['A'][0]['q']>0
    assert all(b[k][0]['status']=='no_budget' for k in 'BCVW')


@pytest.mark.parametrize('delay',[0,1])
def test_preceding_evening_high_and_past_refusals_do_not_see_changes(delay):
    from .rules328 import assign,GROUPS
    from .at_open import mixed
    p,m=example()
    h=46+delay
    p.open[60:62,0,h]=[100.5,100.51]
    p.high[120,0,43]=101.
    p.volume[:120,0,8]=10000.
    def run():
        p.med={}
        return {k:x[0] for k,x in mixed(p,assign(p,m),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['B']['warnings']==1 and b['B']['effective']==1
    assert b['C']['limit']==10000000 and b['A']['guard']==101.
    p.open[119,0,h]=np.nan
    p.present[119,0,h]=False
    c=run()
    assert c['B']['warnings']==2 and c['B']['effective']==.5
    p.volume[120:,0,:]=300
    p.open[120:,0,h]=101.
    p.high[120,0,46:]=120.
    a=run()
    assert a['A']['q'] and a['U']['status']=='guard'
    for k in 'ABCU':
        for name in ('warnings','guard','posted','effective','limit'):
            assert a[k][name]==c[k][name]
