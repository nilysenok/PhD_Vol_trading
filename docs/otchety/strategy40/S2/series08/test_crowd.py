import numpy as np
from dataclasses import replace
from book import Scenario
from series04.test_holds import example
from series04.longbook import order
from .crowd import run,build
from .rules360 import choice,GROUPS81


def example360():
    p,events=example()
    events[:]=False
    a,b=sorted(GROUPS81[0])
    c,d=sorted(set(range(17))-{a,b})[:2]
    events[120,a]=events[120,c]=events[121,b]=events[124,d]=True
    h=np.full_like(events,13,int)
    h[120,c]=10
    n=np.zeros_like(events)
    n[120,a]=True
    rule=replace(order(p,np.zeros_like(events,float),np.ones_like(events,float),events,224),
                 reference=np.full_like(events,100.,float))
    return p,build(p,rule,h,n,choice),a,b,c,d


def test360_owners_at_eight():
    p,r,a,b,c,d=example360()
    p.present[124,a,8:52]=False
    x=run(p,'A',r['A'],Scenario())
    first=x[x['j']==a][0]
    assert first['sell']==268 and first['owners']==2**a+2**b+2**c and first['ready']==2**c
    assert x[x['j']==b][0]['due']==440
    p.n[:]=False
    x=run(p,'A',r['A'],Scenario())
    assert x[x['j']==a][0]['due']==224
    p.open[124,d,13]=102.
    p.open[124:,a,52]=80.
    p.close[124:,c,2:]=110.
    y=run(p,'A',r['A'],Scenario())
    assert y[0]['kept']==x[0]['kept'] and y[0]['owners']==x[0]['owners']
    p.present[121,b,13]=False
    z=run(p,'A',r['A'],Scenario())
    assert z[z['j']==a][0]['due']==440 and z[z['j']==b][0]['review_at']==-1


def test360_first_or_discount():
    p,r,a,b,c,d=example360()
    p.n[:]=False
    for k,j in (('B',min(a,c)),('C',c)):
        x=run(p,k,r[k],Scenario(delay=1))
        assert x[0]['kept']==2**j and x[0]['review_at']==224
    p.close[124,a,1]=95.
    assert run(p,'B',r['B'],Scenario())[0]['kept']==2**a
    p.close[124,a,1]=np.nan
    assert run(p,'B',r['B'],Scenario())[0]['kept']==2**c


def test361_pair_ranks_and_unavailable():
    from .rules361 import choice,history
    p,events=example()
    p.raw=np.full_like(events,100.,float)
    p.close[124,:3,1]=[98.,97.,95.]
    p.volume[121:124,0,:]=20000
    history(p)
    for k,selected in zip('ABCTU',({1},{0},{0},set(),{0,1})):
        ready={j:dict(buy=10 if j<2 else 13,q=10) for j in range(3)}
        assert choice(p,k,124,ready,set(ready),Scenario())==selected
        assert ready[0]['mate']==1 and ready[1]['pair_id']==1 and 'mate' not in ready[2]
        p.volume[124:]=5
        history(p)
        assert choice(p,k,124,ready,set(ready),Scenario())==selected
    p.vol8[124,1]=np.nan
    assert not choice(p,'C',124,ready,set(ready),Scenario())
    p.close[124,1:,1]=100.
    assert not choice(p,'A',124,ready,set(ready),Scenario())


def test368_observation_and_budget():
    from . import rules368 as m
    p,r,a,b,c,d=example360()
    p.choice=m.choice
    m.install(p)
    p.volume[80:120,a,13]=50
    p.open[120,a,13]=101.
    p.entries['A'][120,c]=13
    x=run(p,'A',r['A'],Scenario())
    assert x[0]['cohort']==2 and x[0]['limit']==x[1]['limit']
    p.volume[120:,a,13]=180000.
    p.med={}
    y=run(p,'A',r['A'],Scenario())
    assert x[0]['posted']==y[0]['posted']
    p.vol8[124,c]=1000.
    z=run(p,'B',r['B'],Scenario())
    assert z[z['j']==c][0]['sell']==224
    p.open[120,a,13]=100.
    q=run(p,'C',r['C'],Scenario())
    assert q[q['j']==b][0]['effective']==.5
    old=q[q['j']==a][0].copy()
    fresh=q[q['j']==b][0].copy()
    fresh['day']=4
    old['sell']=4*54+int(p.entries['C'][124,b])
    m.before(p,'C',fresh,Scenario(delay=1),{a:old})
    assert fresh['effective']==.5
    old['sell']-=1
    m.before(p,'C',fresh,Scenario(delay=1),{a:old})
    assert fresh['effective']==1.
    p.vol8[124,c]=1000.
    assert m.choice(p,'B',124,{c:dict(q=100)},set(),Scenario())=={c}


def test368_comparison_uses_both_ledger_parts():
    from .rules368 import checks
    m=dict(over_sell=2,over_buy=1,annual_pct=1.)
    z=dict(A=dict(adjusted=[20.,1.],frequent=[1.,1.],scaled=[1.,1.]),U=dict(adjusted=[10.,1.]))
    sc=dict.fromkeys(('base','m50','m100'),dict(extra=z,arms=dict(A=m,U=m)))
    assert not checks('A',sc)['cash']
    z['A']['adjusted'][1]=1.01
    assert checks('A',sc)['cash']
