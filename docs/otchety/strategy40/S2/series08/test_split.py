import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .split import build,trade,GROUPS
from .rules362 import choice


def sample(cfg,choose=choice,fixed=True):
    p,m=example()
    y=p.close[:,:,45]
    r=order(p,y,y,m,224)
    n=np.zeros_like(m)
    rules=build(p,r,np.full(m.shape,43),n,choose,fixed)
    def run(group=GROUPS):
        return trade(p,{k:rules[k] for g in group for k in g},cfg,group)
    return p,n,run


@pytest.mark.parametrize('delay',[0,1])
def test362_quantity_and_sale_dates(delay):
    cfg=Scenario(delay=delay)
    p,n,run=sample(cfg)
    p.vol8[124,0]=50.
    p.present[124,0,8:52]=False
    p.open[124,0,52]=107.233
    p.open[128,0,8]=101.124
    p.close[121:124,0,45]=99.
    b=run()
    a=b['A'][0]
    assert a['buy']==43+delay and a['trim_sell']==268 and a['sell']==440
    assert a['trim_q']==a['q']//2 and a['fee']==a['fee_buy']+a['trim_fee']+a['fee_final']
    assert b['B'][0]['trim_q']==a['q']-5 and not b['C'][0]['trim_q']
    p.vol8[124,0]=np.nan
    p.close[122,0,45]=100.
    z=run()
    assert z['B'][0]['sell']==268 and z['B'][0]['trim_q']==0
    assert z['C'][0]['net']==a['net']
    p.present[124,0,52]=False
    missed=run([('A',)])['A'][0]
    assert missed['trim_miss'] and not missed['trim_q'] and missed['net']==b['U'][0]['net']
    p.present[124,0,52]=True
    p.lot[120,0]=4000
    small=run()['A'][0]
    assert small['q']==4000 and not small['trim_target']
    n[123,0]=True
    assert run()['A'][0]['sell']==268
