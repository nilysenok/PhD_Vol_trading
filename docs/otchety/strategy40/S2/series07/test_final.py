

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


@pytest.mark.parametrize('delay',[0,1])
def test_evening_only_after_expired_guard_or_realized_morning_sale(delay):
    from .rules333 import setup,GROUPS
    from .at_open import mixed
    p,m=example()
    y=p.close[:,:,45]
    r=order(p,y,y,m,224,2)
    s=np.zeros_like(m)
    e=m.copy()
    e[122,0]=True
    def run():
        p.med={}
        return mixed(p,setup(p,r,s,e),Scenario(delay=delay),GROUPS)
    b=run()
    assert b['B'][0]['q'] and not b['B'][0]['retry']
    assert b['C'][0]['sell']==62 and b['C'][1]['sell']==116 and b['C'][1]['episode']==0
    assert b['C'][1]['release']==4 and b['C'][1]['buy']==51+delay
    p.open[120,0,2+delay]=101.
    c=run()
    assert c['B'][0]['reason']=='guard' and c['B'][0]['buy']==51+delay and c['B'][0]['q']
    assert c['B'][0]['expired']==3+delay and c['B'][0]['sell']==224
    assert not c['C'][1]['q'] and not c['C'][1]['effective']
    p.volume[120,0,51+delay]=2.
    p.open[120,0,51+delay]=102.
    d=run()
    assert d['B'][0]['status']=='guard'
    for field in ('primary','frozen','first_posted','first_guard','posted','limit'):
        assert d['B'][0][field]==c['B'][0][field]
    p.open[120,0,2+delay]=np.nan
    p.present[120,0,2+delay]=False
    a=run()
    assert not a['B'][0]['retry'] and a['B'][0]['status']=='no_open'
    assert a['A'][0]['buy']==51+delay
    s[120,0]=True
    f=run()
    assert f['A'][0]['buy']==2+delay and len(f['C'])==1


def test_mixed_calendar_dependencies_all_resolve_in_the_series_folder():
    from .runner import FOLDER,sources
    from . import rules333
    assert all((FOLDER/path).is_file() for path in sources(333,rules333))


def test_shared_evening_purchase_does_not_imply_a_common_sale():
    from .rules333 import setup,GROUPS,changes
    from .verify_final import flow_check
    from .at_open import mixed
    p,m=example()
    p.split=10
    e=np.zeros_like(m)
    e[122,0]=True
    p.open[126,0,8]=102.
    y=p.close[:,:,45]
    r=order(p,y,y,m,224,2)
    cfg=Scenario()
    b=mixed(p,setup(p,r,np.zeros_like(m),e),cfg,GROUPS)
    assert b['C'][1]['sell']==116 and b['U'][0]['sell']==224
    t=changes(p,b['C'],b['U'],cfg)
    assert t['term'][0]<0 and t['flow'][0,1]==1
    flow_check(p,b['C'],b['U'],t,cfg)


@pytest.mark.parametrize('lots',[1,3,6])
@pytest.mark.parametrize('delay',[0,1])
@pytest.mark.parametrize('missing',[False,True])
def test_acceleration_and_rounding_under_two_sales(lots,delay,missing):
    from .rules334 import setup,GROUPS
    from .at_open import mixed
    from .verify_trim_day import replay
    from book import matrices
    p,m=example()
    y=p.close[:,:,45]
    y[120:124,0]=[100,99,97,96]
    p.volume[:120,0,10+delay]=lots*10+1.
    p.open[122,0,46+delay]=98.735
    p.open[124,0,8]=101.675
    if missing:
        p.open[122,0,46+delay:53]=np.nan
        p.close[122,0,46+delay:53]=np.nan
        p.present[122,0,46+delay:53]=False
        p.nbars[122,0]=p.present[122,0].sum()
    cfg=Scenario(delay=delay)
    r=order(p,y,y,m,224)
    b=mixed(p,setup(p,r,np.full(m.shape,10)),cfg,GROUPS)
    x=b['B'][0]
    assert x['q']==lots and x['trim_q']==(0 if missing else lots//2)
    assert x['trim_miss']==(missing and lots>=2)
    assert x['fee']==x['fee_buy']+x['trim_fee']+x['fee_final']
    args=(cfg.reserve,p,cfg,'B',120,0,10+delay,x['o'],lots,1)
    net,exp,_=replay(x,*args)
    a=matrices(p,b['B'],cfg)
    assert np.array_equal(net,a['net'][:5,0]) and np.allclose(exp,a['exp'][:5,0])
    if x['trim_q']:
        x['trim_fee']+=1
        with pytest.raises(AssertionError):
            replay(x,*args)
    p.market[121,45,3]=np.nan
    assert not mixed(p,setup(p,r,np.full(m.shape,10)),cfg,GROUPS)['B'][0]['trim_q']
