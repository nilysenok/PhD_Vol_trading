"""Turnover guards and precommitted lots."""
import numpy as np
from series04.test_holds import example,Scenario
from .test_exits import trial


def test_only_last_five_completed_shock_dates_and_past_bars_limit_amount():
    from .rules287 import ceiling
    p,e=example()
    trial(p,e)
    p.historical=np.zeros_like(e,int)
    p.historical[114:121,0]=10
    p.volume[114:121,0,10]=[1,2,3,4,5,6,1]
    assert ceiling(p,'B',120,0,Scenario(),1000)==300
    p.present[119,0,53]=False
    assert ceiling(p,'B',120,0,Scenario(),1000)==200
    p.volume[120,0,43]=0.
    assert ceiling(p,'C',120,0,Scenario(),1000)==1000
    p.volume[120,0,37:40]=1.
    assert ceiling(p,'C',120,0,Scenario(),1000)==0


def test_posted_is_unchanged_under_better_unavailable_or_expensive_open():
    from .rules288 import submit
    from decimal import Decimal
    p,e=example()
    trial(p,e)
    cfg=Scenario(delay=1)
    for k in 'ABC':
        for opening in [101.,99.,np.nan,100.]:
            p.open[120,0,44]=opening
            p.present[120,0,44]=np.isfinite(opening)
            p.volume[120,0,44]=opening*100.
            row={}
            order=submit(p,k,120,0,44,Decimal(10000),1,cfg,row)
            assert row['posted']==99 and row['guard']==(100. if k=='B' else 100.5)
            if opening<=100.:
                assert order[-1]==99
            else:
                assert order is None and row['status'] in ('no_open','guard')


def test_late_better_candidate_cannot_replace_the_first_hour_order():
    from .rules289 import choose
    t={1:10,2:10,3:13,4:16}
    z={1:-5.,2:-6.,3:-50.,4:-3.}
    v={1:5.,2:1.,3:500.,4:np.nan}
    a,b,c=choose(t,z,{j:1. for j in t},v)
    assert a=={2,4} and b=={1,4} and 1 in c
    v[2]=v[1]
    z[2]=z[1]
    assert choose(t,z,{j:1. for j in t},v)[:2]==({1,4},{1,4})


def test_paired_reservation_survives_missing_price_and_one_sided_fill():
    from .rules290 import pair,OTHERS,tag
    from .rules267 import choose
    from .at_open import mixed
    p,_=example()
    p.peer,p.entries={},{}
    j=next(iter(OTHERS))
    v=OTHERS[j][0]
    z=np.full((139,17,12),np.nan)
    z[120:126,j,0]=-1.
    z[120:126,v,0]=1.
    h=z<0
    s=np.ones_like(z)
    c,u=pair(p,z,s,h)
    r={k:choose(p,k,z,s,m) for k,m in zip('CU',[c,u])}
    p.extra_fields=[('pair_id','i4'),('mate','i2')]
    p.prepare=tag
    p.open[120,j,10]=np.nan
    p.present=np.isfinite(p.open)
    p.open[124,v,8]=50.
    b=mixed(p,r,Scenario(),[('C','U')])
    x,y=b['C'],b['U']
    assert list(x['day'])==[0,5] and list(y['pair_id'])==[1,6]
    assert x[0]['q']==0<y[0]['q'] and x[0]['mate']==v and y[0]['mate']==j
    assert x[1]['limit']==y[1]['limit']<x[0]['limit']


def test_year_control_excludes_last_december_if_liquidation_in_january():
    from .rules291 import choice,GROUP
    from book import FIELDS
    p,e=example()
    e[130,0]=True
    trial(p,e)
    p.year=np.full(139,2015)
    p.year[130:]=2016
    h=np.zeros(21,dtype=FIELDS)
    h['sell']=224
    h['day'][-1]=6
    h['j']=np.flatnonzero(GROUP!=GROUP[0])[0]
    h['buy']=40
    h['over_in'][:7]=True
    assert choice(p,'A',130,0,Scenario(),h)==(1,1,20)
    assert choice(p,'B',130,0,Scenario(),h)==(0,0,20)
    h['day'][-1]=5
    assert choice(p,'B',130,0,Scenario(),h)==(0,0,21)
    h['over_in'][0]=False
    assert choice(p,'B',130,0,Scenario(),h)==(1,0,21)
