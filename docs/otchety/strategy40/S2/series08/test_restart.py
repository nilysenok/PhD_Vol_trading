import numpy as np
from series04.test_holds import example
from series04.longbook import order
from book import Scenario
from . import rules350 as two


def example350():
    p,n=example()
    n[:]=False
    n[122,6]=True
    p.split=10
    m=np.zeros_like(n)
    m[[120,125,130],:8]=True
    src=order(p,np.where(m,-.1,np.nan),np.where(m,.01,np.nan),m,224)
    src.reference=np.where(m,100.,np.nan)
    p.close[125,:,1]=99.
    p.open[125,:,2:4]=99.
    hits=np.zeros_like(n,int)
    hits[:,0:7]=13
    p.present[124,0,8:51]=False
    p.present[124,1,8:50]=False
    p.present[124,2,8:10]=False
    p.present[124,3,8]=False
    p.open[120,4,10:12]=110.
    r=two.setup(p,src,np.full_like(m,10,int),n,hits)
    return p,r


def test_cutoff_before_first_bar_and_appointment():
    p,r=example350()
    for delay in (0,1):
        cfg=Scenario(delay=delay)
        b=two.trade(p,r,cfg,two.GROUPS)
        a=b['A']
        assert a[0]['effective']==0 and a[1]['q'] and a[1]['source_sell']==50
        assert b['B'][2]['effective']==0 and b['B'][3]['q'] and b['B'][3]['source_sell']==9
        assert b['B'][7]['reason']=='no_hit' and not b['B'][7]['q']
        assert b['C'][0]['q'] and b['C'][0]['sell']==170 and b['C'][0]['source_sell']==51
        for k in 'ABCW':
            assert not b[k][4]['effective'] and not b[k][4]['q']
            assert b[k][6]['reason']=='N' and not b[k][6]['q']
            assert b[k][5]['debit']<cfg.reserve/2
        assert b['T'][5]['debit']<cfg.reserve/2
        assert b['X'][5]['debit']>cfg.reserve/2


def test_proceeds_cannot_alter_second_order():
    p,r=example350()
    def run():
        return two.trade(p,r,Scenario(),two.GROUPS)
    b=run()
    p.open[124,5,8]=60
    p.open[124,1,51]=101
    m=run()
    assert m['T'][5]['net']<b['T'][5]['net']
    assert np.array_equal(b['T'][1],m['T'][1]) and m['A'][1]['status']=='guard'
    for k in 'ABCW':
        assert np.array_equal(b[k][5],m[k][5])
    for h in (51,52):
        assert two.available('A',dict(q=1,sell=216+h))==-1
    assert two.available('A',dict(q=0,sell=216+8))==-1


def test_long_calendar_comparison():
    from .verify_restart import compare350
    p,r=example350()
    cfg=Scenario()
    b=two.trade(p,r,cfg,two.GROUPS)
    p.market=np.tile(p.market,(8,1,1))
    p.split=800
    for v in b.values():
        v['trigger_day']+=700
        v['day']+=700
    for k in 'ABC':
        x,y=b[k],b['W']
        assert 54*int(x[0]['day'])>32767
        compare350(p,x,y,two.contrast(p,x,y,cfg),cfg)
