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
