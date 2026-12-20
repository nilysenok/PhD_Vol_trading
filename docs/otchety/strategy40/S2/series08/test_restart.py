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


def second_case():
    import pandas as pd
    from . import rules351
    p,n=example()
    p.days=pd.date_range('2018-12-29',periods=19)
    p.split=3
    n[:]=False
    n[122,6]=True
    m=np.zeros_like(n)
    m[[120,125,130],:8]=True
    src=order(p,np.where(m,-.1,np.nan),np.where(m,.01,np.nan),m,224)
    src.reference=np.where(m,100.,np.nan)
    p.close[126,:,1]=99.9
    p.open[126,:,2:4]=99.9
    p.open[126,1,2:4]=100.
    p.present[124,2,8:51]=False
    p.open[120,3,10:12]=110.
    p.open[124,4,8]=90.
    p.close[126,5,1]=np.nan
    hits=np.zeros_like(n,int)
    hits[:,0:7]=22
    r=rules351.setup(p,src,np.full_like(m,10,int),n,hits)
    return p,r


def test_second_requires_fill_and_sold_funds():
    from . import rules351 as repeat
    from .verify_restart import prove351
    from series07.at_open import mixed
    p,r=second_case()
    for delay in (0,1):
        cfg=Scenario(delay=delay)
        b=mixed(p,r,cfg,repeat.GROUPS)
        for k in 'ABC':
            x=b[k]
            y=x[x['phase']==2]
            assert y[3]['reason']=='no_first' and y[6]['reason']=='N'
            assert y[2]['source_sell']==51
            assert y[0]['trigger_day']==0 and y[0]['release']==8
            if k=='C':
                assert y[1]['status']=='guard' and y[1]['guard']==100
                assert y[0]['q'] and y[0]['guard']==100
                assert y[4]['reason']=='no_confirm' and y[5]['reason']=='no_guard'
            elif k=='B':
                assert y[7]['reason']=='no_hit'
            else:
                assert y[4]['posted']<y[0]['posted']
            v=repeat.breakdown(p,x,b['U'],b['T'],cfg)
            from book import matrices
            for label,key in [('short','T'),('frequent','X')]:
                a=matrices(p,x,cfg)['net']-matrices(p,b[key],cfg)['net']
                v[label]=[z.sum()/100 for z in np.split(a,[p.split])]
            prove351(p,x,b['T'],b['U'],b['X'],cfg,v)


def test_delayed_first_mark_and_next_opening():
    from .test_fixed import delayed_case
    from .rules352 import GROUPS,exit_date
    from series07.at_open import mixed
    p,n=example()
    n[:]=False
    p.close[124,0,8]=98.
    p.close[125,0,1]=99.
    p.close[125,1,1]=np.nan
    p.close[125,3,0]=np.nan
    p.close[126:128,0,1]=101.
    p.present[125,2,2:4]=False
    p.execute=exit_date
    p.trigger_price=np.full_like(n,100.,float)
    r=delayed_case(p,n,dict.fromkeys('ABCLW',8))
    def run(delay):
        return mixed(p,r,Scenario(delay=delay),GROUPS)
    a=run(0)
    b=run(1)
    assert a['C'][0]['sell']==224 and b['C'][0]['sell']==57
    assert a['B'][0]['sell']==110 and a['B'][1]['sell']==110
    assert a['C'][3]['sell']==110
    assert b['B'][2]['due']==57 and b['B'][2]['sell']==58
    p.open[125,2,4:]*=.9
    p.close[125,2,2:]=1
    assert run(1)['B'][2]['due']==57


def test_prescribed_slot_ceiling_and_no_use_of_current_volume():
    from .test_fixed import delayed_case
    from .rules353 import install,GROUPS
    from series07.at_open import mixed
    p,n=example()
    n[:]=False
    p.volume[:120,0,10:12]=10000.
    p.volume[:124,1,8]=1015.
    p.volume[:124,2,8]=np.nan
    p.volume[:124,3,8]=10001.
    p.lot[:,1]=10
    def run(delay):
        rules=delayed_case(p,n,dict.fromkeys('ABCL',8))
        install(p)
        return mixed(p,rules,Scenario(delay=delay),GROUPS)
    for delay in (0,1):
        p.med={}
        b=run(delay)
        assert 0<b['A'][0]['q']<b['L'][0]['q']
        assert b['B'][1]['exit_cap']==100 and b['B'][1]['posted']<=100
        assert b['C'][3]['status']=='no_budget'
        assert b['C'][2]['status']=='no_budget'
        assert b['B'][2]['status']==('sub_lot' if delay else 'no_budget')
    p.volume[124:,1,8:]=1.
    p.open[124,1,9]=110.
    p.med={}
    y=run(1)
    assert y['B'][1]['status']=='guard' and y['B'][1]['posted']==b['B'][1]['posted']
