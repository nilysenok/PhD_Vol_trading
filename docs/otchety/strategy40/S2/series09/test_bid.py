import numpy as np
import pytest
from series07.at_open import mixed
from .test_prices import shock,Scenario
from .rules406 import rules,GROUPS


@pytest.mark.parametrize('delay',[0,1])
def test406_retry(delay):
    p=shock()
    cfg=Scenario(delay=delay)
    k=10+delay
    retry=k+2+delay
    def run():
        return {key:v[0] for key,v in mixed(p,rules(p),cfg,GROUPS).items()}
    p.low[120,0,9]=97.
    p.low[120,0,k]=98.
    p.low[120,0,k+1]=96.
    a=run()
    assert a['C']['retry']==retry and a['C']['buy']==retry and a['X']['q']
    assert a['A']['reason']=='no_fill'
    assert a['C']['sell']==16+delay and a['C']['route']=='market'
    assert a['B']['o']==97. and a['W']['reason']=='uncertain'
    p.close[120,0,k+1]=100.
    assert not run()['C']['retry']
    p.close[120,0,k+1]=98.
    p.volume[120,0,retry]=1.
    p.open[120,0,retry]=102.
    b=run()
    assert b['C']['status']=='guard'
    assert a['C']['posted']==b['C']['posted'] and a['C']['frozen']==b['C']['frozen']
    p.low[120,0,k]=97.5
    c=run()
    assert c['A']['q']==c['C']['q'] and c['C']['route']=='limit'
    assert c['X']['reason']=='uncertain' and not c['X']['retry']
    p.open[120,0,k]=np.nan
    p.present[120,0,k]=False
    d=run()
    assert d['C']['reason']=='no_open' and not d['C']['retry']
