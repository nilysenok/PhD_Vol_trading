import numpy as np
import pytest
from series07.at_open import mixed
from book import matrices
from .test_prices import shock,Scenario
from .rules408 import rules,GROUPS


@pytest.mark.parametrize('delay',[0,1])
def test408_sale(delay):
    p=shock()
    cfg=Scenario(delay=delay)
    k=10+delay
    f=51+delay
    p.volume[100:120,0,k+3]=1.e9
    p.present[100,0,f]=False
    p.open[100,0,f]=np.nan
    p.close[120,0,49]=100.
    p.lot[120,0]=100
    def run():
        p.nbars=p.present.sum(2)
        return mixed(p,rules(p),cfg,GROUPS)
    b=run()
    a=b['C'][0]
    assert b['A'][0]['sell']==k+3 and b['B'][0]['sell']==f-1
    assert a['trim_sell']==f-1 and a['trim_q']==a['q']//200*100>0
    assert a['trim_bars']==f-1-k and a['bars']==f-k
    assert not a['future_net'].any() and a['fee']==a['fee_buy']+a['trim_fee']+a['fee_final']
    p.present[120,0,f:53]=False
    p.open[120,0,f:53]=p.close[120,0,f:53]=np.nan
    c=run()['C']
    a=c[0]
    assert a['early_miss'] and a['trim_q'] and a['sell']==62
    m=matrices(p,c,cfg)
    ratio=a['trim_q']/a['q']
    assert np.isclose(m['exp'][0,0],(a['bars']-ratio*(a['bars']-a['trim_bars']))*
                      a['debit']/cfg.reserve/p.nbars[120,0])
    assert np.isclose(m['exp'][1,0],8*(1-ratio)*a['debit']/cfg.reserve/54)
    p.present[120,0,f-1]=False
    p.open[120,0,f-1]=p.close[120,0,f-1]=np.nan
    a=run()['C'][0]
    assert a['trim_miss'] and not a['trim_q'] and not a['trim_credit']
    p.close[120,0,49]=98.
    assert not run()['C'][0]['trim_due']


@pytest.mark.parametrize('delay',[0,1])
def test409_owner(delay):
    from .rules409 import trade,rules,GROUPS
    p=shock()
    cfg=Scenario(delay=delay)
    for j in (2,3):
        p.close[120,j,9]=98.
        p.open[120,j,10+delay]=98.
    p.close[120,11,15]=97.
    p.open[120,11,16+delay]=97.
    def run():
        b=trade(p,rules(p),cfg,GROUPS)
        return {k:{int(r['j']):r for r in x} for k,x in b.items()}
    a=run()
    assert a['A'][2]['q'] and not a['A'][3]['q']
    assert a['B'][3]['effective']==1/3 and a['C'][3]['q']
    assert a['C'][11]['status']=='filter' and a['C'][11]['occupied']&(1<<2)
    p.open[120,2,10+delay]=100.
    b=run()
    assert b['A'][2]['status']=='guard' and b['A'][3]['status']=='filter'
    assert a['B'][3]['posted']==b['B'][3]['posted']
    p.open[120,11,16+delay]=100.
    p.close[120,11,15]=100.
    p.close[120,11,18]=97.
    p.open[120,11,19+delay]=97.
    assert run()['C'][11]['q']


@pytest.mark.parametrize('delay',[0,1])
def test410_reset(delay):
    from .rules410 import trade,rules,GROUPS
    p=shock()
    cfg=Scenario(delay=delay)
    for t in (121,122):
        p.close[t,0,9]=98.
        p.open[t,0,10+delay]=98.
    def run():
        return trade(p,rules(p),cfg,GROUPS)
    p.close[120,0,51]=100.
    z=run()
    assert [a['day'] for a in z['A']]==[0,2]
    assert len(z['B'])==len(z['C'])==1 and len(z['U'])==3
    p.close[120,0,51]=101.
    p.market[121,1:7,3]=101.
    b=run()
    assert b['B'][1]['day']==b['C'][1]['day']==1
    p.open[120,0,10+delay]=100.
    c=run()
    assert all(v[0]['status']=='guard' for v in c.values())
    assert c['T'][1]['day']==2 and c['A'][1]['day']==1 and c['A'][1]['previous']==-1
    p.open[120,0,10+delay]=98.
    p.present[120,0,16+delay:53]=False
    p.open[120,0,16+delay:53]=p.close[120,0,16+delay:53]=np.nan
    a=run()
    assert a['U'][0]['sell']==62 and a['U'][1]['day']==2


def test411_before():
    from .rules411 import forms,rules
    x=np.ones(20)
    x[-5:]=2
    assert forms(x,100.,98.)==(True,False,False)
    x[-1]=.9
    assert forms(x,100.,98.)[-1] and not forms(x,100.,99.5)[-1]
    x[-2:]=[.9,1.1]
    assert forms(x,100.,98.)[1]
    assert not any(forms(x[1:],100.,98.))
    p=shock()
    a=rules(p)['A']
    assert a.signal[120,0]
    p.volume[120:,0,10]=5
    assert rules(p)['A'].signal[120,0]
    p.present[119,0,53]=False
    assert not rules(p)['A'].signal[120,0]
    p.present[119,0,53]=True
    p.low[119,0,10]=np.nan
    assert not rules(p)['A'].signal[120,0]
